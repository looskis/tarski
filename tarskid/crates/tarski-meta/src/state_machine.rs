use std::io::{self, Cursor};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use futures_util::{Stream, StreamExt};
use openraft::entry::RaftEntry;
use openraft::impls::EntryPayload;
use openraft::storage::{EntryResponder, RaftSnapshotBuilder, RaftStateMachine};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use tarski_proto::{
    Digest, EnrollmentTokenRecord, JobEvent, JobEventKind, JobId, JobRecord, JobStatus,
    MetaCommand, MetaResponse, NodeId, RaftNodeInfo, RaftRole, TenantId, TenantRecord, decode_cbor,
    encode_cbor,
};

use crate::types::{
    LogId, Snapshot, SnapshotData, SnapshotMeta, StoredMembership, TypeConfig,
};

fn io_err(e: impl std::fmt::Display) -> io::Error {
    io::Error::other(e.to_string())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedSnapshot {
    meta: SnapshotMeta,
    payload: Vec<u8>,
}

/// Complete deterministic snapshot of the SQLite state machine for Raft compaction & catch-up.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct MetaSnapshotPayload {
    last_applied: Option<LogId>,
    last_membership: StoredMembership,
    rev_epoch: u64,
    nodes: Vec<RaftNodeInfo>,
    tenants: Vec<TenantRecord>,
    enrollment_tokens: Vec<EnrollmentTokenRecord>,
    jobs: Vec<JobRecord>,
}

/// Read-only handle into the local replicated SQLite WAL database (`meta.db`).
#[derive(Clone)]
pub struct MetaReader {
    conn: Arc<Mutex<Connection>>,
}

impl MetaReader {
    pub fn rev_epoch(&self) -> Result<u64, io::Error> {
        let guard = self.conn.lock().map_err(io_err)?;
        read_rev_epoch(&guard)
    }

    pub fn list_nodes(&self) -> Result<Vec<RaftNodeInfo>, io::Error> {
        let guard = self.conn.lock().map_err(io_err)?;
        query_all_nodes(&guard)
    }

    pub fn get_node(&self, node_id: NodeId) -> Result<Option<RaftNodeInfo>, io::Error> {
        let guard = self.conn.lock().map_err(io_err)?;
        let row: Option<(String, String, String, String, String, i64)> = guard
            .query_row(
                "SELECT node_id, name, ctrl_addr, raft_role, profile_json, joined_at_ms
                 FROM nodes WHERE node_id = ?1",
                params![node_id.to_string()],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                    ))
                },
            )
            .optional()
            .map_err(io_err)?;
        row.map(parse_node_row).transpose()
    }

    pub fn list_tenants(&self) -> Result<Vec<TenantRecord>, io::Error> {
        let guard = self.conn.lock().map_err(io_err)?;
        query_all_tenants(&guard)
    }

    pub fn get_tenant_by_name(&self, name: &str) -> Result<Option<TenantRecord>, io::Error> {
        let guard = self.conn.lock().map_err(io_err)?;
        let row: Option<(String, String, i64, i64, i64, i64)> = guard
            .query_row(
                "SELECT tenant_id, name, quota_vram_mib, quota_storage_gib, priority_weight, created_at_ms
                 FROM tenants WHERE name = ?1",
                params![name],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)),
            )
            .optional()
            .map_err(io_err)?;
        row.map(parse_tenant_row).transpose()
    }

    pub fn get_job(&self, job_id: JobId) -> Result<Option<JobRecord>, io::Error> {
        let guard = self.conn.lock().map_err(io_err)?;
        query_job(&guard, job_id)
    }

    pub fn list_jobs(&self, tenant_id: Option<TenantId>) -> Result<Vec<JobRecord>, io::Error> {
        let guard = self.conn.lock().map_err(io_err)?;
        query_jobs(&guard, tenant_id)
    }
}

/// Embedded SQLite WAL OpenRaft state machine (`meta.db`, hard-capped to 4 MiB page cache).
#[derive(Clone)]
pub struct SqliteStateMachine {
    conn: Arc<Mutex<Connection>>,
    snapshot_path: PathBuf,
}

impl SqliteStateMachine {
    pub fn open(meta_dir: &Path) -> Result<Self, io::Error> {
        std::fs::create_dir_all(meta_dir)?;
        let db_path = meta_dir.join("meta.db");
        let conn = Connection::open(&db_path).map_err(io_err)?;
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA cache_size = -4000;
            PRAGMA temp_store = MEMORY;
            PRAGMA busy_timeout = 5000;
            PRAGMA foreign_keys = ON;

            CREATE TABLE IF NOT EXISTS sm_meta (
                k TEXT PRIMARY KEY,
                v BLOB NOT NULL
            );

            CREATE TABLE IF NOT EXISTS nodes (
                node_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                ctrl_addr TEXT NOT NULL,
                raft_role TEXT NOT NULL,
                profile_json TEXT NOT NULL,
                joined_at_ms INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tenants (
                tenant_id TEXT PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                quota_vram_mib INTEGER NOT NULL,
                quota_storage_gib INTEGER NOT NULL,
                priority_weight INTEGER NOT NULL,
                created_at_ms INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS enrollment_tokens (
                token_hash TEXT PRIMARY KEY,
                role TEXT NOT NULL,
                expires_at_ms INTEGER NOT NULL,
                used_by TEXT
            );

            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                title TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL,
                updated_at_ms INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS job_events (
                job_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                ts_ms INTEGER NOT NULL,
                event_json TEXT NOT NULL,
                PRIMARY KEY (job_id, seq)
            );
            ",
        )
        .map_err(io_err)?;

        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            snapshot_path: meta_dir.join("snapshot.bin"),
        })
    }

    pub fn reader(&self) -> MetaReader {
        MetaReader {
            conn: self.conn.clone(),
        }
    }
}

fn read_sm_meta<T: serde::de::DeserializeOwned>(
    conn: &Connection,
    key: &str,
) -> Result<Option<T>, io::Error> {
    let raw: Option<Vec<u8>> = conn
        .query_row("SELECT v FROM sm_meta WHERE k = ?1", params![key], |r| r.get(0))
        .optional()
        .map_err(io_err)?;
    match raw {
        Some(bytes) => decode_cbor(&bytes).map(Some).map_err(io_err),
        None => Ok(None),
    }
}

fn write_sm_meta<T: serde::Serialize>(
    conn: &Connection,
    key: &str,
    val: &T,
) -> Result<(), io::Error> {
    let bytes = encode_cbor(val).map_err(io_err)?;
    conn.execute(
        "INSERT INTO sm_meta(k, v) VALUES(?1, ?2)
         ON CONFLICT(k) DO UPDATE SET v = excluded.v",
        params![key, bytes],
    )
    .map_err(io_err)?;
    Ok(())
}

fn read_rev_epoch(conn: &Connection) -> Result<u64, io::Error> {
    Ok(read_sm_meta::<u64>(conn, "rev_epoch")?.unwrap_or(1))
}

fn role_to_str(role: RaftRole) -> &'static str {
    match role {
        RaftRole::Voter => "voter",
        RaftRole::Learner => "learner",
    }
}

fn str_to_role(s: &str) -> Result<RaftRole, io::Error> {
    match s {
        "voter" => Ok(RaftRole::Voter),
        "learner" => Ok(RaftRole::Learner),
        other => Err(io_err(format!("invalid raft role: {other}"))),
    }
}

fn status_to_str(s: JobStatus) -> &'static str {
    match s {
        JobStatus::Running => "running",
        JobStatus::WaitingApproval => "waiting_approval",
        JobStatus::Completed => "completed",
        JobStatus::Failed => "failed",
        JobStatus::Cancelled => "cancelled",
    }
}

fn str_to_status(s: &str) -> Result<JobStatus, io::Error> {
    match s {
        "running" => Ok(JobStatus::Running),
        "waiting_approval" => Ok(JobStatus::WaitingApproval),
        "completed" => Ok(JobStatus::Completed),
        "failed" => Ok(JobStatus::Failed),
        "cancelled" => Ok(JobStatus::Cancelled),
        other => Err(io_err(format!("invalid job status: {other}"))),
    }
}

fn parse_node_row(
    r: (String, String, String, String, String, i64),
) -> Result<RaftNodeInfo, io::Error> {
    Ok(RaftNodeInfo {
        node_id: r.0.parse().map_err(io_err)?,
        name: r.1,
        ctrl_addr: r.2,
        raft_role: str_to_role(&r.3)?,
        profile: serde_json::from_str(&r.4).map_err(io_err)?,
        joined_at_ms: r.5 as u64,
    })
}

fn parse_tenant_row(
    r: (String, String, i64, i64, i64, i64),
) -> Result<TenantRecord, io::Error> {
    Ok(TenantRecord {
        id: r.0.parse().map_err(io_err)?,
        name: r.1,
        quota_vram_mib: r.2 as u64,
        quota_storage_gib: r.3 as u64,
        priority_weight: r.4 as u32,
        created_at_ms: r.5 as u64,
    })
}

fn query_all_nodes(conn: &Connection) -> Result<Vec<RaftNodeInfo>, io::Error> {
    let mut stmt = conn
        .prepare(
            "SELECT node_id, name, ctrl_addr, raft_role, profile_json, joined_at_ms
             FROM nodes ORDER BY joined_at_ms ASC, node_id ASC",
        )
        .map_err(io_err)?;
    let rows = stmt
        .query_map([], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?))
        })
        .map_err(io_err)?;
    let mut out = Vec::new();
    for row in rows {
        out.push(parse_node_row(row.map_err(io_err)?)?);
    }
    Ok(out)
}

fn query_all_tenants(conn: &Connection) -> Result<Vec<TenantRecord>, io::Error> {
    let mut stmt = conn
        .prepare(
            "SELECT tenant_id, name, quota_vram_mib, quota_storage_gib, priority_weight, created_at_ms
             FROM tenants ORDER BY created_at_ms ASC, name ASC",
        )
        .map_err(io_err)?;
    let rows = stmt
        .query_map([], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?))
        })
        .map_err(io_err)?;
    let mut out = Vec::new();
    for row in rows {
        out.push(parse_tenant_row(row.map_err(io_err)?)?);
    }
    Ok(out)
}

fn query_all_tokens(conn: &Connection) -> Result<Vec<EnrollmentTokenRecord>, io::Error> {
    let mut stmt = conn
        .prepare("SELECT token_hash, role, expires_at_ms, used_by FROM enrollment_tokens")
        .map_err(io_err)?;
    let rows = stmt
        .query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?,
                r.get::<_, Option<String>>(3)?,
            ))
        })
        .map_err(io_err)?;
    let mut out = Vec::new();
    for row in rows {
        let (hash_s, role_s, exp, used) = row.map_err(io_err)?;
        out.push(EnrollmentTokenRecord {
            token_hash: hash_s.parse::<Digest>().map_err(io_err)?,
            role: str_to_role(&role_s)?,
            expires_at_ms: exp as u64,
            used_by: used.map(|s| s.parse::<NodeId>().map_err(io_err)).transpose()?,
        });
    }
    Ok(out)
}

fn query_job_events(conn: &Connection, job_id: JobId) -> Result<Vec<JobEvent>, io::Error> {
    let mut stmt = conn
        .prepare("SELECT seq, ts_ms, event_json FROM job_events WHERE job_id = ?1 ORDER BY seq ASC")
        .map_err(io_err)?;
    let rows = stmt
        .query_map(params![job_id.to_string()], |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?, r.get::<_, String>(2)?))
        })
        .map_err(io_err)?;
    let mut out = Vec::new();
    for row in rows {
        let (seq, ts_ms, json) = row.map_err(io_err)?;
        let kind: JobEventKind = serde_json::from_str(&json).map_err(io_err)?;
        out.push(JobEvent {
            seq: seq as u64,
            ts_ms: ts_ms as u64,
            kind,
        });
    }
    Ok(out)
}

fn query_job(conn: &Connection, job_id: JobId) -> Result<Option<JobRecord>, io::Error> {
    let row: Option<(String, String, String, String, i64, i64)> = conn
        .query_row(
            "SELECT job_id, tenant_id, title, status, created_at_ms, updated_at_ms
             FROM jobs WHERE job_id = ?1",
            params![job_id.to_string()],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)),
        )
        .optional()
        .map_err(io_err)?;
    match row {
        Some((jid, tid, title, status, created, updated)) => {
            let id: JobId = jid.parse().map_err(io_err)?;
            let events = query_job_events(conn, id)?;
            Ok(Some(JobRecord {
                id,
                tenant_id: tid.parse().map_err(io_err)?,
                title,
                status: str_to_status(&status)?,
                created_at_ms: created as u64,
                updated_at_ms: updated as u64,
                events,
            }))
        }
        None => Ok(None),
    }
}

fn query_jobs(conn: &Connection, tenant_id: Option<TenantId>) -> Result<Vec<JobRecord>, io::Error> {
    let mut out = Vec::new();
    let ids: Vec<JobId> = match tenant_id {
        Some(tid) => {
            let mut stmt = conn
                .prepare("SELECT job_id FROM jobs WHERE tenant_id = ?1 ORDER BY created_at_ms ASC")
                .map_err(io_err)?;
            let rows = stmt
                .query_map(params![tid.to_string()], |r| r.get::<_, String>(0))
                .map_err(io_err)?;
            rows.map(|r| r.map_err(io_err)?.parse().map_err(io_err))
                .collect::<Result<_, _>>()?
        }
        None => {
            let mut stmt = conn
                .prepare("SELECT job_id FROM jobs ORDER BY created_at_ms ASC")
                .map_err(io_err)?;
            let rows = stmt
                .query_map([], |r| r.get::<_, String>(0))
                .map_err(io_err)?;
            rows.map(|r| r.map_err(io_err)?.parse().map_err(io_err))
                .collect::<Result<_, _>>()?
        }
    };
    for id in ids {
        if let Some(job) = query_job(conn, id)? {
            out.push(job);
        }
    }
    Ok(out)
}

fn apply_command(conn: &Connection, cmd: &MetaCommand) -> Result<MetaResponse, io::Error> {
    match cmd {
        MetaCommand::RegisterNode(info) => {
            let profile_json = serde_json::to_string(&info.profile).map_err(io_err)?;
            conn.execute(
                "INSERT INTO nodes(node_id, name, ctrl_addr, raft_role, profile_json, joined_at_ms)
                 VALUES(?1, ?2, ?3, ?4, ?5, ?6)
                 ON CONFLICT(node_id) DO UPDATE SET
                    name = excluded.name,
                    ctrl_addr = excluded.ctrl_addr,
                    raft_role = excluded.raft_role,
                    profile_json = excluded.profile_json",
                params![
                    info.node_id.to_string(),
                    info.name,
                    info.ctrl_addr,
                    role_to_str(info.raft_role),
                    profile_json,
                    info.joined_at_ms as i64,
                ],
            )
            .map_err(io_err)?;
            Ok(MetaResponse::Ack)
        }
        MetaCommand::UpsertTenant(t) => {
            conn.execute(
                "INSERT INTO tenants(tenant_id, name, quota_vram_mib, quota_storage_gib, priority_weight, created_at_ms)
                 VALUES(?1, ?2, ?3, ?4, ?5, ?6)
                 ON CONFLICT(name) DO UPDATE SET
                    quota_vram_mib = excluded.quota_vram_mib,
                    quota_storage_gib = excluded.quota_storage_gib,
                    priority_weight = excluded.priority_weight",
                params![
                    t.id.to_string(),
                    t.name,
                    t.quota_vram_mib as i64,
                    t.quota_storage_gib as i64,
                    t.priority_weight as i64,
                    t.created_at_ms as i64,
                ],
            )
            .map_err(io_err)?;
            // Return the canonical stored row (preserving original tenant_id on conflict).
            let row = conn
                .query_row(
                    "SELECT tenant_id, name, quota_vram_mib, quota_storage_gib, priority_weight, created_at_ms
                     FROM tenants WHERE name = ?1",
                    params![t.name],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)),
                )
                .map_err(io_err)?;
            Ok(MetaResponse::Tenant(parse_tenant_row(row)?))
        }
        MetaCommand::CreateEnrollmentToken(tok) => {
            conn.execute(
                "INSERT INTO enrollment_tokens(token_hash, role, expires_at_ms, used_by)
                 VALUES(?1, ?2, ?3, NULL)
                 ON CONFLICT(token_hash) DO NOTHING",
                params![
                    tok.token_hash.to_string(),
                    role_to_str(tok.role),
                    tok.expires_at_ms as i64,
                ],
            )
            .map_err(io_err)?;
            Ok(MetaResponse::Ack)
        }
        MetaCommand::ConsumeEnrollmentToken {
            token_hash,
            node_id,
            now_ms,
        } => {
            let row: Option<(String, i64, Option<String>)> = conn
                .query_row(
                    "SELECT role, expires_at_ms, used_by FROM enrollment_tokens WHERE token_hash = ?1",
                    params![token_hash.to_string()],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .optional()
                .map_err(io_err)?;
            let Some((role_s, exp_ms, used_by)) = row else {
                return Ok(MetaResponse::TokenRejected {
                    reason: "unknown enrollment token".into(),
                });
            };
            if let Some(prev) = used_by {
                return Ok(MetaResponse::TokenRejected {
                    reason: format!("enrollment token already consumed by {prev}"),
                });
            }
            if *now_ms > exp_ms as u64 {
                return Ok(MetaResponse::TokenRejected {
                    reason: "enrollment token expired".into(),
                });
            }
            conn.execute(
                "UPDATE enrollment_tokens SET used_by = ?1 WHERE token_hash = ?2",
                params![node_id.to_string(), token_hash.to_string()],
            )
            .map_err(io_err)?;
            Ok(MetaResponse::TokenConsumed {
                role: str_to_role(&role_s)?,
            })
        }
        MetaCommand::BumpRevocationEpoch { .. } => {
            let next = read_rev_epoch(conn)?.saturating_add(1);
            write_sm_meta(conn, "rev_epoch", &next)?;
            Ok(MetaResponse::RevocationEpoch(next))
        }
        MetaCommand::CreateJob {
            id,
            tenant_id,
            title,
            prompt,
            channel,
            ts_ms,
        } => {
            conn.execute(
                "INSERT INTO jobs(job_id, tenant_id, title, status, created_at_ms, updated_at_ms)
                 VALUES(?1, ?2, ?3, ?4, ?5, ?5)
                 ON CONFLICT(job_id) DO NOTHING",
                params![
                    id.to_string(),
                    tenant_id.to_string(),
                    title,
                    status_to_str(JobStatus::Running),
                    *ts_ms as i64,
                ],
            )
            .map_err(io_err)?;
            let ev_json = serde_json::to_string(&JobEventKind::Created {
                prompt: prompt.clone(),
                channel: *channel,
            })
            .map_err(io_err)?;
            conn.execute(
                "INSERT INTO job_events(job_id, seq, ts_ms, event_json)
                 VALUES(?1, 1, ?2, ?3)
                 ON CONFLICT(job_id, seq) DO NOTHING",
                params![id.to_string(), *ts_ms as i64, ev_json],
            )
            .map_err(io_err)?;
            let job = query_job(conn, *id)?
                .ok_or_else(|| io_err("created job missing immediately after insert"))?;
            Ok(MetaResponse::Job(job))
        }
        MetaCommand::AppendJobEvent {
            job_id,
            kind,
            ts_ms,
        } => {
            let Some(existing) = query_job(conn, *job_id)? else {
                return Ok(MetaResponse::Error(format!("job {job_id} not found")));
            };
            let next_seq = existing.events.last().map(|e| e.seq + 1).unwrap_or(1);
            let new_status = match kind {
                JobEventKind::ApprovalRequested { .. } => JobStatus::WaitingApproval,
                JobEventKind::ApprovalResolved { approved: true, .. } => JobStatus::Running,
                JobEventKind::ApprovalResolved {
                    approved: false, ..
                } => JobStatus::Cancelled,
                JobEventKind::Finished { status, .. } => *status,
                _ => existing.status,
            };
            let ev_json = serde_json::to_string(kind).map_err(io_err)?;
            conn.execute(
                "INSERT INTO job_events(job_id, seq, ts_ms, event_json) VALUES(?1, ?2, ?3, ?4)",
                params![job_id.to_string(), next_seq as i64, *ts_ms as i64, ev_json],
            )
            .map_err(io_err)?;
            conn.execute(
                "UPDATE jobs SET status = ?1, updated_at_ms = ?2 WHERE job_id = ?3",
                params![status_to_str(new_status), *ts_ms as i64, job_id.to_string()],
            )
            .map_err(io_err)?;
            let updated = query_job(conn, *job_id)?
                .ok_or_else(|| io_err("job missing after append"))?;
            Ok(MetaResponse::Job(updated))
        }
    }
}

impl RaftSnapshotBuilder<TypeConfig> for SqliteStateMachine {
    type SnapshotData = SnapshotData;

    async fn build_snapshot(&mut self) -> Result<Snapshot, io::Error> {
        let conn = self.conn.clone();
        let snap_path = self.snapshot_path.clone();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock().map_err(io_err)?;
            let last_applied: Option<LogId> = read_sm_meta(&guard, "last_applied")?;
            let last_membership: StoredMembership =
                read_sm_meta(&guard, "last_membership")?.unwrap_or_default();
            let rev_epoch = read_rev_epoch(&guard)?;
            let seq = read_sm_meta::<u64>(&guard, "snapshot_seq")?.unwrap_or(0) + 1;
            write_sm_meta(&guard, "snapshot_seq", &seq)?;

            let payload_struct = MetaSnapshotPayload {
                last_applied,
                last_membership: last_membership.clone(),
                rev_epoch,
                nodes: query_all_nodes(&guard)?,
                tenants: query_all_tenants(&guard)?,
                enrollment_tokens: query_all_tokens(&guard)?,
                jobs: query_jobs(&guard, None)?,
            };
            let payload = encode_cbor(&payload_struct).map_err(io_err)?;
            let meta = SnapshotMeta {
                last_log_id: last_applied,
                last_membership,
            };
            let persisted = PersistedSnapshot {
                meta: meta.clone(),
                payload: payload.clone(),
            };
            let tmp = snap_path.with_extension("tmp");
            std::fs::write(&tmp, encode_cbor(&persisted).map_err(io_err)?)?;
            std::fs::rename(&tmp, &snap_path)?;
            Ok(Snapshot {
                meta,
                snapshot: Cursor::new(payload),
            })
        })
        .await
        .map_err(io_err)?
    }
}

impl RaftStateMachine<TypeConfig> for SqliteStateMachine {
    type SnapshotData = SnapshotData;
    type SnapshotBuilder = Self;

    async fn applied_state(&mut self) -> Result<(Option<LogId>, StoredMembership), io::Error> {
        let conn = self.conn.clone();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock().map_err(io_err)?;
            let last_applied: Option<LogId> = read_sm_meta(&guard, "last_applied")?;
            let last_membership: StoredMembership =
                read_sm_meta(&guard, "last_membership")?.unwrap_or_default();
            Ok((last_applied, last_membership))
        })
        .await
        .map_err(io_err)?
    }

    async fn apply<Strm>(&mut self, mut entries: Strm) -> Result<(), io::Error>
    where
        Strm: Stream<Item = Result<EntryResponder<TypeConfig>, io::Error>>
            + Unpin
            + openraft::OptionalSend,
    {
        while let Some(item) = entries.next().await {
            let (entry, responder) = item?;
            let log_id = entry.log_id();
            let conn = self.conn.clone();
            let resp = tokio::task::spawn_blocking(move || {
                let mut guard = conn.lock().map_err(io_err)?;
                let tx = guard.transaction().map_err(io_err)?;
                let response = match entry.payload {
                    EntryPayload::Blank => MetaResponse::Ack,
                    EntryPayload::Normal(ref cmd) => apply_command(&tx, cmd)?,
                    EntryPayload::Membership(ref mem) => {
                        let stored = StoredMembership::new(Some(log_id), mem.clone());
                        write_sm_meta(&tx, "last_membership", &stored)?;
                        // Sync node raft_role column with committed Raft membership.
                        for (nid, node_info) in mem.nodes() {
                            let role = if mem.voter_ids().any(|v| v == *nid) {
                                RaftRole::Voter
                            } else {
                                RaftRole::Learner
                            };
                            let mut updated = node_info.clone();
                            updated.raft_role = role;
                            let _ = apply_command(&tx, &MetaCommand::RegisterNode(updated))?;
                        }
                        MetaResponse::Ack
                    }
                };
                write_sm_meta(&tx, "last_applied", &log_id)?;
                tx.commit().map_err(io_err)?;
                Ok::<_, io::Error>(response)
            })
            .await
            .map_err(io_err)??;

            if let Some(responder) = responder {
                responder.send(resp);
            }
        }
        Ok(())
    }

    async fn get_snapshot_builder(&mut self) -> Self::SnapshotBuilder {
        self.clone()
    }

    async fn install_snapshot(
        &mut self,
        meta: &SnapshotMeta,
        snapshot: Self::SnapshotData,
    ) -> Result<(), io::Error> {
        let meta = meta.clone();
        let bytes = snapshot.into_inner();
        let conn = self.conn.clone();
        let snap_path = self.snapshot_path.clone();

        tokio::task::spawn_blocking(move || {
            let decoded: MetaSnapshotPayload = decode_cbor(&bytes).map_err(io_err)?;
            let mut guard = conn.lock().map_err(io_err)?;
            let tx = guard.transaction().map_err(io_err)?;
            tx.execute_batch(
                "DELETE FROM nodes;
                 DELETE FROM tenants;
                 DELETE FROM enrollment_tokens;
                 DELETE FROM job_events;
                 DELETE FROM jobs;",
            )
            .map_err(io_err)?;

            for node in &decoded.nodes {
                let _ = apply_command(&tx, &MetaCommand::RegisterNode(node.clone()))?;
            }
            for tenant in &decoded.tenants {
                let _ = apply_command(&tx, &MetaCommand::UpsertTenant(tenant.clone()))?;
            }
            for tok in &decoded.enrollment_tokens {
                tx.execute(
                    "INSERT INTO enrollment_tokens(token_hash, role, expires_at_ms, used_by)
                     VALUES(?1, ?2, ?3, ?4)",
                    params![
                        tok.token_hash.to_string(),
                        role_to_str(tok.role),
                        tok.expires_at_ms as i64,
                        tok.used_by.map(|n| n.to_string()),
                    ],
                )
                .map_err(io_err)?;
            }
            for job in &decoded.jobs {
                tx.execute(
                    "INSERT INTO jobs(job_id, tenant_id, title, status, created_at_ms, updated_at_ms)
                     VALUES(?1, ?2, ?3, ?4, ?5, ?6)",
                    params![
                        job.id.to_string(),
                        job.tenant_id.to_string(),
                        job.title,
                        status_to_str(job.status),
                        job.created_at_ms as i64,
                        job.updated_at_ms as i64,
                    ],
                )
                .map_err(io_err)?;
                for ev in &job.events {
                    let ev_json = serde_json::to_string(&ev.kind).map_err(io_err)?;
                    tx.execute(
                        "INSERT INTO job_events(job_id, seq, ts_ms, event_json)
                         VALUES(?1, ?2, ?3, ?4)",
                        params![
                            job.id.to_string(),
                            ev.seq as i64,
                            ev.ts_ms as i64,
                            ev_json,
                        ],
                    )
                    .map_err(io_err)?;
                }
            }

            write_sm_meta(&tx, "rev_epoch", &decoded.rev_epoch)?;
            if let Some(last) = meta.last_log_id {
                write_sm_meta(&tx, "last_applied", &last)?;
            }
            write_sm_meta(&tx, "last_membership", &meta.last_membership)?;
            tx.commit().map_err(io_err)?;

            let persisted = PersistedSnapshot {
                meta,
                payload: bytes,
            };
            let tmp = snap_path.with_extension("tmp");
            std::fs::write(&tmp, encode_cbor(&persisted).map_err(io_err)?)?;
            std::fs::rename(&tmp, &snap_path)?;
            Ok(())
        })
        .await
        .map_err(io_err)?
    }

    async fn get_current_snapshot(&mut self) -> Result<Option<Snapshot>, io::Error> {
        let snap_path = self.snapshot_path.clone();
        tokio::task::spawn_blocking(move || {
            if !snap_path.exists() {
                return Ok(None);
            }
            let raw = std::fs::read(&snap_path)?;
            let persisted: PersistedSnapshot = decode_cbor(&raw).map_err(io_err)?;
            Ok(Some(Snapshot {
                meta: persisted.meta,
                snapshot: Cursor::new(persisted.payload),
            }))
        })
        .await
        .map_err(io_err)?
    }
}
