use std::fmt::Debug;
use std::io;
use std::ops::{Bound, RangeBounds};
use std::path::Path;
use std::sync::{Arc, Mutex};

use openraft::entry::RaftEntry;
use openraft::storage::{IOFlushed, LogState, RaftLogReader, RaftLogStorage};
use rusqlite::{Connection, OptionalExtension, params};
use tarski_proto::{decode_cbor, encode_cbor};

use crate::types::{Entry, LogId, TypeConfig, Vote};

fn io_err(e: impl std::fmt::Display) -> io::Error {
    io::Error::other(e.to_string())
}

/// Persistent SQLite WAL Raft log & vote store (`raft_log.db`, hard-capped to 4 MiB cache).
#[derive(Clone)]
pub struct SqliteLogStore {
    conn: Arc<Mutex<Connection>>,
}

impl SqliteLogStore {
    pub fn open(meta_dir: &Path) -> Result<Self, io::Error> {
        std::fs::create_dir_all(meta_dir)?;
        let db_path = meta_dir.join("raft_log.db");
        let conn = Connection::open(&db_path).map_err(io_err)?;
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = FULL;
            PRAGMA cache_size = -4000;
            PRAGMA temp_store = MEMORY;
            PRAGMA busy_timeout = 5000;

            CREATE TABLE IF NOT EXISTS raft_meta (
                k TEXT PRIMARY KEY,
                v BLOB NOT NULL
            );

            CREATE TABLE IF NOT EXISTS raft_logs (
                idx INTEGER PRIMARY KEY,
                entry BLOB NOT NULL
            );
            ",
        )
        .map_err(io_err)?;

        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    fn read_meta<T: serde::de::DeserializeOwned>(
        conn: &Connection,
        key: &str,
    ) -> Result<Option<T>, io::Error> {
        let raw: Option<Vec<u8>> = conn
            .query_row(
                "SELECT v FROM raft_meta WHERE k = ?1",
                params![key],
                |row| row.get(0),
            )
            .optional()
            .map_err(io_err)?;
        match raw {
            Some(bytes) => decode_cbor(&bytes).map(Some).map_err(io_err),
            None => Ok(None),
        }
    }

    fn write_meta<T: serde::Serialize>(
        conn: &Connection,
        key: &str,
        val: &T,
    ) -> Result<(), io::Error> {
        let bytes = encode_cbor(val).map_err(io_err)?;
        conn.execute(
            "INSERT INTO raft_meta(k, v) VALUES(?1, ?2)
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![key, bytes],
        )
        .map_err(io_err)?;
        Ok(())
    }

    fn delete_meta(conn: &Connection, key: &str) -> Result<(), io::Error> {
        conn.execute("DELETE FROM raft_meta WHERE k = ?1", params![key])
            .map_err(io_err)?;
        Ok(())
    }
}

#[derive(Clone)]
pub struct SqliteLogReader {
    conn: Arc<Mutex<Connection>>,
}

impl RaftLogReader<TypeConfig> for SqliteLogReader {
    async fn try_get_log_entries<RB>(&mut self, range: RB) -> Result<Vec<Entry>, io::Error>
    where
        RB: RangeBounds<u64> + Clone + Debug + openraft::OptionalSend,
    {
        let start: i64 = match range.start_bound() {
            Bound::Included(&n) => n as i64,
            Bound::Excluded(&n) => (n.saturating_add(1)) as i64,
            Bound::Unbounded => 0,
        };
        let end: i64 = match range.end_bound() {
            Bound::Included(&n) => n as i64,
            Bound::Excluded(&n) => {
                if n == 0 {
                    return Ok(Vec::new());
                }
                (n - 1) as i64
            }
            Bound::Unbounded => i64::MAX,
        };
        if start > end {
            return Ok(Vec::new());
        }

        let conn = self.conn.clone();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock().map_err(io_err)?;
            let mut stmt = guard
                .prepare(
                    "SELECT entry FROM raft_logs WHERE idx >= ?1 AND idx <= ?2 ORDER BY idx ASC",
                )
                .map_err(io_err)?;
            let rows = stmt
                .query_map(params![start, end], |row| row.get::<_, Vec<u8>>(0))
                .map_err(io_err)?;
            let mut entries = Vec::new();
            for row in rows {
                let bytes = row.map_err(io_err)?;
                let entry: Entry = decode_cbor(&bytes).map_err(io_err)?;
                entries.push(entry);
            }
            Ok(entries)
        })
        .await
        .map_err(io_err)?
    }

    async fn read_vote(&mut self) -> Result<Option<Vote>, io::Error> {
        let conn = self.conn.clone();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock().map_err(io_err)?;
            SqliteLogStore::read_meta(&guard, "vote")
        })
        .await
        .map_err(io_err)?
    }
}

impl RaftLogStorage<TypeConfig> for SqliteLogStore {
    type LogReader = SqliteLogReader;

    async fn get_log_state(&mut self) -> Result<LogState<TypeConfig>, io::Error> {
        let conn = self.conn.clone();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock().map_err(io_err)?;
            let last_purged_log_id: Option<LogId> = Self::read_meta(&guard, "last_purged")?;
            let last_entry_bytes: Option<Vec<u8>> = guard
                .query_row(
                    "SELECT entry FROM raft_logs ORDER BY idx DESC LIMIT 1",
                    [],
                    |row| row.get(0),
                )
                .optional()
                .map_err(io_err)?;
            let last_log_id = match last_entry_bytes {
                Some(bytes) => {
                    let entry: Entry = decode_cbor(&bytes).map_err(io_err)?;
                    Some(entry.log_id())
                }
                None => last_purged_log_id,
            };
            Ok(LogState {
                last_purged_log_id,
                last_log_id,
            })
        })
        .await
        .map_err(io_err)?
    }

    async fn get_log_reader(&mut self) -> Self::LogReader {
        SqliteLogReader {
            conn: self.conn.clone(),
        }
    }

    async fn save_vote(&mut self, vote: &Vote) -> Result<(), io::Error> {
        let vote = *vote;
        let conn = self.conn.clone();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock().map_err(io_err)?;
            Self::write_meta(&guard, "vote", &vote)
        })
        .await
        .map_err(io_err)?
    }

    async fn save_committed(&mut self, committed: Option<LogId>) -> Result<(), io::Error> {
        let conn = self.conn.clone();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock().map_err(io_err)?;
            match committed {
                Some(id) => Self::write_meta(&guard, "committed", &id),
                None => Self::delete_meta(&guard, "committed"),
            }
        })
        .await
        .map_err(io_err)?
    }

    async fn read_committed(&mut self) -> Result<Option<LogId>, io::Error> {
        let conn = self.conn.clone();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock().map_err(io_err)?;
            Self::read_meta(&guard, "committed")
        })
        .await
        .map_err(io_err)?
    }

    async fn append<I>(
        &mut self,
        entries: I,
        callback: IOFlushed<TypeConfig>,
    ) -> Result<(), io::Error>
    where
        I: IntoIterator<Item = Entry> + openraft::OptionalSend,
        I::IntoIter: openraft::OptionalSend,
    {
        let batch: Vec<(i64, Vec<u8>)> = entries
            .into_iter()
            .map(|entry| {
                let idx = entry.index() as i64;
                let bytes = encode_cbor(&entry).map_err(io_err)?;
                Ok((idx, bytes))
            })
            .collect::<Result<_, io::Error>>()?;

        let conn = self.conn.clone();
        let res = tokio::task::spawn_blocking(move || {
            let mut guard = conn.lock().map_err(io_err)?;
            let tx = guard.transaction().map_err(io_err)?;
            {
                let mut stmt = tx
                    .prepare(
                        "INSERT INTO raft_logs(idx, entry) VALUES(?1, ?2)
                         ON CONFLICT(idx) DO UPDATE SET entry = excluded.entry",
                    )
                    .map_err(io_err)?;
                for (idx, bytes) in batch {
                    stmt.execute(params![idx, bytes]).map_err(io_err)?;
                }
            }
            tx.commit().map_err(io_err)?;
            Ok::<_, io::Error>(())
        })
        .await
        .map_err(io_err)?;

        match res {
            Ok(()) => {
                callback.io_completed(Ok(()));
                Ok(())
            }
            Err(e) => {
                let msg = e.to_string();
                callback.io_completed(Err(io::Error::other(msg)));
                Err(e)
            }
        }
    }

    async fn truncate_after(&mut self, last_log_id: Option<LogId>) -> Result<(), io::Error> {
        let conn = self.conn.clone();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock().map_err(io_err)?;
            match last_log_id {
                Some(id) => {
                    guard
                        .execute(
                            "DELETE FROM raft_logs WHERE idx > ?1",
                            params![id.index as i64],
                        )
                        .map_err(io_err)?;
                }
                None => {
                    guard.execute("DELETE FROM raft_logs", []).map_err(io_err)?;
                }
            }
            Ok(())
        })
        .await
        .map_err(io_err)?
    }

    async fn purge(&mut self, log_id: LogId) -> Result<(), io::Error> {
        let conn = self.conn.clone();
        tokio::task::spawn_blocking(move || {
            let mut guard = conn.lock().map_err(io_err)?;
            let tx = guard.transaction().map_err(io_err)?;
            Self::write_meta(&tx, "last_purged", &log_id)?;
            tx.execute(
                "DELETE FROM raft_logs WHERE idx <= ?1",
                params![log_id.index as i64],
            )
            .map_err(io_err)?;
            tx.commit().map_err(io_err)?;
            Ok(())
        })
        .await
        .map_err(io_err)?
    }
}
