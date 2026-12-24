use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_tmp_path(dst: &Path) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let name = dst
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "cas".into());
    dst.with_file_name(format!(".{name}.tmp.{pid}.{seq}"))
}

use tarski_proto::{
    BLOB_CHUNK_SIZE, BlobManifest, Digest, WorkspaceManifest, decode_cbor, encode_cbor,
};
use thiserror::Error;

use crate::reflink::{CloneMethod, cow_clone_file};

#[derive(Debug, Error)]
pub enum CasError {
    #[error("i/o error: {0}")]
    Io(#[from] io::Error),
    #[error("wire codec error: {0}")]
    Wire(#[from] tarski_proto::WireError),
    #[error("auth error: {0}")]
    Auth(#[from] tarski_auth::AuthError),
    #[error("digest mismatch: expected {expected}, got {actual}")]
    DigestMismatch { expected: Digest, actual: Digest },
    #[error("blob or chunk not found: {0}")]
    NotFound(String),
    #[error("chunk index {idx} out of range (count={count})")]
    ChunkOutOfRange { idx: u32, count: usize },
    #[error("bulk transfer error: {0}")]
    Transfer(String),
}

/// Zero-duplication BLAKE3-256 content-addressed store (RFC-0001 §5.1).
///
/// Large immutable blobs (GGUFs, rootfs images) are stored once as contiguous files in
/// `cas/blobs/<aa>/<manifest_hex>.blob` while indexed in 4 MiB BLAKE3 chunks for parallel
/// resumable P2P pulls and zero-copy APFS `clonefile` / Linux `FICLONE` materialization.
/// Smaller workspace chunks live in `cas/chunks/<aa>/<bb>/<chunk_hex>`.
#[derive(Clone)]
pub struct CasStore {
    root: PathBuf,
    models_dir: PathBuf,
}

impl CasStore {
    pub fn open(data_dir: &Path) -> Result<Self, CasError> {
        let root = data_dir.join("cas");
        let models_dir = data_dir.join("models");
        for sub in ["blobs", "chunks", "manifests", "ws_manifests", "staging"] {
            fs::create_dir_all(root.join(sub))?;
        }
        fs::create_dir_all(&models_dir)?;
        Ok(Self { root, models_dir })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    pub fn blob_path(&self, manifest_digest: Digest) -> PathBuf {
        let h = hex::encode(manifest_digest.as_bytes());
        self.root
            .join("blobs")
            .join(&h[..2])
            .join(format!("{h}.blob"))
    }

    pub fn manifest_path(&self, manifest_digest: Digest) -> PathBuf {
        let h = hex::encode(manifest_digest.as_bytes());
        self.root
            .join("manifests")
            .join(&h[..2])
            .join(format!("{h}.cbor"))
    }

    pub fn ws_manifest_path(&self, manifest_digest: Digest) -> PathBuf {
        let h = hex::encode(manifest_digest.as_bytes());
        self.root
            .join("ws_manifests")
            .join(&h[..2])
            .join(format!("{h}.cbor"))
    }

    pub fn chunk_path(&self, digest: Digest) -> PathBuf {
        let h = hex::encode(digest.as_bytes());
        self.root
            .join("chunks")
            .join(&h[..2])
            .join(&h[2..4])
            .join(h)
    }

    pub fn staging_blob_path(&self, manifest_digest: Digest) -> PathBuf {
        let h = hex::encode(manifest_digest.as_bytes());
        self.root.join("staging").join(format!("{h}.part"))
    }

    /// Compute the deterministic `manifest_digest` over `(total_bytes, chunk_size, chunks[])`.
    pub fn compute_blob_manifest_digest(
        total_bytes: u64,
        chunk_size: u32,
        chunks: &[Digest],
    ) -> Digest {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"tarski-blob-manifest-v1\0");
        hasher.update(&total_bytes.to_le_bytes());
        hasher.update(&chunk_size.to_le_bytes());
        for c in chunks {
            hasher.update(c.as_bytes());
        }
        Digest(*hasher.finalize().as_bytes())
    }

    /// Hash and ingest a local file (e.g. a GGUF model) into the CAS using zero-copy CoW clone
    /// (`clonefile` on APFS / `FICLONE` on Btrfs) when on the same filesystem.
    pub fn import_blob(
        &self,
        src_path: &Path,
        original_name: Option<String>,
    ) -> Result<(BlobManifest, CloneMethod), CasError> {
        let mut file = File::open(src_path)?;
        let total_bytes = file.metadata()?.len();
        let chunk_size = BLOB_CHUNK_SIZE as u32;
        let mut buf = vec![0u8; BLOB_CHUNK_SIZE];
        let mut chunks = Vec::new();

        loop {
            let n = read_full_or_eof(&mut file, &mut buf)?;
            if n == 0 {
                break;
            }
            chunks.push(Digest::hash(&buf[..n]));
        }
        drop(file);

        let manifest_digest = Self::compute_blob_manifest_digest(total_bytes, chunk_size, &chunks);
        let manifest = BlobManifest {
            manifest_digest,
            total_bytes,
            chunk_size,
            chunks,
            original_name: original_name.or_else(|| {
                src_path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
            }),
        };

        let dst_blob = self.blob_path(manifest_digest);
        let method = if dst_blob.exists() {
            // Exact content already cached locally -> zero bytes written!
            CloneMethod::ApfsClonefile
        } else {
            if let Some(parent) = dst_blob.parent() {
                fs::create_dir_all(parent)?;
            }
            let tmp_blob = unique_tmp_path(&dst_blob);
            let m = cow_clone_file(src_path, &tmp_blob)?;
            fs::rename(&tmp_blob, &dst_blob)?;
            m
        };

        self.save_blob_manifest(&manifest)?;
        Ok((manifest, method))
    }

    pub fn save_blob_manifest(&self, manifest: &BlobManifest) -> Result<(), CasError> {
        let path = self.manifest_path(manifest.manifest_digest);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = unique_tmp_path(&path);
        fs::write(&tmp, encode_cbor(manifest)?)?;
        fs::rename(&tmp, &path)?;
        Ok(())
    }

    pub fn get_blob_manifest(
        &self,
        manifest_digest: Digest,
    ) -> Result<Option<BlobManifest>, CasError> {
        let path = self.manifest_path(manifest_digest);
        if !path.exists() {
            return Ok(None);
        }
        let raw = fs::read(path)?;
        Ok(Some(decode_cbor(&raw)?))
    }

    pub fn has_blob(&self, manifest_digest: Digest) -> bool {
        self.blob_path(manifest_digest).exists() && self.manifest_path(manifest_digest).exists()
    }

    /// List all complete blobs stored locally.
    pub fn list_local_blobs(&self) -> Result<Vec<BlobManifest>, CasError> {
        let mut out = Vec::new();
        let mroot = self.root.join("manifests");
        if !mroot.exists() {
            return Ok(out);
        }
        for shard in fs::read_dir(&mroot)? {
            let shard = shard?;
            if !shard.file_type()?.is_dir() {
                continue;
            }
            for entry in fs::read_dir(shard.path())? {
                let entry = entry?;
                if entry.path().extension().and_then(|e| e.to_str()) != Some("cbor") {
                    continue;
                }
                if let Ok(raw) = fs::read(entry.path())
                    && let Ok(m) = decode_cbor::<BlobManifest>(&raw)
                    && self.blob_path(m.manifest_digest).exists()
                {
                    out.push(m);
                }
            }
        }
        out.sort_by_key(|m| m.manifest_digest);
        Ok(out)
    }

    /// Zero-copy materialize a cached blob into `dst_path` (e.g. `models/<slug>.gguf`).
    pub fn materialize_blob(
        &self,
        manifest_digest: Digest,
        dst_path: &Path,
    ) -> Result<CloneMethod, CasError> {
        let src = self.blob_path(manifest_digest);
        if !src.exists() {
            return Err(CasError::NotFound(manifest_digest.to_string()));
        }
        let tmp = unique_tmp_path(dst_path);
        let method = cow_clone_file(&src, &tmp)?;
        fs::rename(&tmp, dst_path)?;
        Ok(method)
    }

    /// Materialize a named model slug inside `<data_dir>/models/<slug>` using zero-copy CoW clone.
    pub fn materialize_model_slug(
        &self,
        slug: &str,
        manifest_digest: Digest,
    ) -> Result<PathBuf, CasError> {
        let safe_name = slug.replace(['/', '\\'], "_");
        let dst = self.models_dir.join(safe_name);
        self.materialize_blob(manifest_digest, &dst)?;
        Ok(dst)
    }

    /// Read a single 4 MiB chunk directly from the contiguous blob file at its exact byte offset.
    pub fn read_blob_chunk(
        &self,
        manifest_digest: Digest,
        chunk_idx: u32,
    ) -> Result<Vec<u8>, CasError> {
        let manifest = self
            .get_blob_manifest(manifest_digest)?
            .ok_or_else(|| CasError::NotFound(manifest_digest.to_string()))?;
        let idx = chunk_idx as usize;
        if idx >= manifest.chunks.len() {
            return Err(CasError::ChunkOutOfRange {
                idx: chunk_idx,
                count: manifest.chunks.len(),
            });
        }
        let offset = (idx as u64) * (manifest.chunk_size as u64);
        let expected_len = std::cmp::min(
            manifest.chunk_size as u64,
            manifest.total_bytes.saturating_sub(offset),
        ) as usize;
        let mut f = File::open(self.blob_path(manifest_digest))?;
        f.seek(SeekFrom::Start(offset))?;
        let mut buf = vec![0u8; expected_len];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Prepare a preallocated staging blob and return which chunk indices still need to be pulled
    /// (enabling resumable P2P transfers after interrupted USB4/LAN links).
    pub fn prepare_staging_blob(&self, manifest: &BlobManifest) -> Result<Vec<u32>, CasError> {
        let expected_digest = Self::compute_blob_manifest_digest(
            manifest.total_bytes,
            manifest.chunk_size,
            &manifest.chunks,
        );
        if expected_digest != manifest.manifest_digest {
            return Err(CasError::DigestMismatch {
                expected: expected_digest,
                actual: manifest.manifest_digest,
            });
        }
        let stage_path = self.staging_blob_path(manifest.manifest_digest);
        let existed = stage_path.exists()
            && fs::metadata(&stage_path)
                .map(|m| m.len() == manifest.total_bytes)
                .unwrap_or(false);

        let mut f = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(!existed)
            .open(&stage_path)?;
        if !existed {
            f.set_len(manifest.total_bytes)?;
            return Ok((0..manifest.chunks.len() as u32).collect());
        }

        // Resuming an interrupted transfer: verify each existing chunk slot and only pull missing ones.
        let mut missing = Vec::new();
        let mut buf = vec![0u8; manifest.chunk_size as usize];
        for (i, expected_chunk) in manifest.chunks.iter().enumerate() {
            let offset = (i as u64) * (manifest.chunk_size as u64);
            let len = std::cmp::min(
                manifest.chunk_size as u64,
                manifest.total_bytes.saturating_sub(offset),
            ) as usize;
            f.seek(SeekFrom::Start(offset))?;
            if f.read_exact(&mut buf[..len]).is_err()
                || Digest::hash(&buf[..len]) != *expected_chunk
            {
                missing.push(i as u32);
            }
        }
        Ok(missing)
    }

    /// Verify a received blob chunk against `manifest` and write it directly at its preallocated offset.
    pub fn write_staging_chunk(
        &self,
        manifest: &BlobManifest,
        chunk_idx: u32,
        data: &[u8],
    ) -> Result<(), CasError> {
        let idx = chunk_idx as usize;
        let expected = *manifest.chunks.get(idx).ok_or(CasError::ChunkOutOfRange {
            idx: chunk_idx,
            count: manifest.chunks.len(),
        })?;
        let actual = Digest::hash(data);
        if actual != expected {
            return Err(CasError::DigestMismatch { expected, actual });
        }
        let offset = (idx as u64) * (manifest.chunk_size as u64);
        let stage_path = self.staging_blob_path(manifest.manifest_digest);
        let mut f = OpenOptions::new().write(true).open(&stage_path)?;
        f.seek(SeekFrom::Start(offset))?;
        f.write_all(data)?;
        Ok(())
    }

    /// Atomically commit a completed staging blob into `cas/blobs/` and save its manifest.
    pub fn finalize_staging_blob(&self, manifest: &BlobManifest) -> Result<(), CasError> {
        let stage_path = self.staging_blob_path(manifest.manifest_digest);
        let f = OpenOptions::new().write(true).open(&stage_path)?;
        f.sync_all()?;
        drop(f);

        let final_path = self.blob_path(manifest.manifest_digest);
        if let Some(parent) = final_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::rename(&stage_path, &final_path)?;
        self.save_blob_manifest(manifest)?;
        Ok(())
    }

    // --- FastCDC Workspace Chunk Operations ---

    pub fn put_chunk(&self, data: &[u8]) -> Result<Digest, CasError> {
        let digest = Digest::hash(data);
        let path = self.chunk_path(digest);
        if path.exists() {
            return Ok(digest);
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = unique_tmp_path(&path);
        fs::write(&tmp, data)?;
        fs::rename(&tmp, &path)?;
        Ok(digest)
    }

    pub fn put_chunk_verified(&self, expected: Digest, data: &[u8]) -> Result<(), CasError> {
        let actual = Digest::hash(data);
        if actual != expected {
            return Err(CasError::DigestMismatch { expected, actual });
        }
        let _ = self.put_chunk(data)?;
        Ok(())
    }

    pub fn has_chunk(&self, digest: Digest) -> bool {
        self.chunk_path(digest).exists()
    }

    pub fn get_chunk(&self, digest: Digest) -> Result<Option<Vec<u8>>, CasError> {
        let path = self.chunk_path(digest);
        if !path.exists() {
            return Ok(None);
        }
        let data = fs::read(path)?;
        let actual = Digest::hash(&data);
        if actual != digest {
            return Err(CasError::DigestMismatch {
                expected: digest,
                actual,
            });
        }
        Ok(Some(data))
    }

    pub fn save_ws_manifest(&self, manifest: &WorkspaceManifest) -> Result<(), CasError> {
        let path = self.ws_manifest_path(manifest.manifest_digest);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = unique_tmp_path(&path);
        fs::write(&tmp, encode_cbor(manifest)?)?;
        fs::rename(&tmp, &path)?;
        Ok(())
    }

    pub fn get_ws_manifest(
        &self,
        manifest_digest: Digest,
    ) -> Result<Option<WorkspaceManifest>, CasError> {
        let path = self.ws_manifest_path(manifest_digest);
        if !path.exists() {
            return Ok(None);
        }
        let raw = fs::read(path)?;
        Ok(Some(decode_cbor(&raw)?))
    }

    /// Return the subset of `digests` present locally (checking both blobs and FastCDC chunks).
    pub fn stat_digests(&self, digests: &[Digest]) -> Vec<Digest> {
        digests
            .iter()
            .copied()
            .filter(|&d| self.has_blob(d) || self.has_chunk(d))
            .collect()
    }

    /// Evict oldest unpinned blobs until total cached blob bytes <= `max_bytes`.
    pub fn evict_lru(&self, max_bytes: u64, pinned: &HashSet<Digest>) -> Result<u64, CasError> {
        let blobs = self.list_local_blobs()?;
        let mut total: u64 = blobs.iter().map(|b| b.total_bytes).sum();
        if total <= max_bytes {
            return Ok(0);
        }
        let mut candidates: Vec<(SystemTime, Digest, u64)> = blobs
            .into_iter()
            .filter(|b| !pinned.contains(&b.manifest_digest))
            .map(|b| {
                let mtime = fs::metadata(self.blob_path(b.manifest_digest))
                    .and_then(|m| m.modified())
                    .unwrap_or(SystemTime::UNIX_EPOCH);
                (mtime, b.manifest_digest, b.total_bytes)
            })
            .collect();
        candidates.sort_by_key(|(ts, _, _)| *ts);

        let mut reclaimed = 0u64;
        for (_, digest, sz) in candidates {
            if total <= max_bytes {
                break;
            }
            let _ = fs::remove_file(self.blob_path(digest));
            let _ = fs::remove_file(self.manifest_path(digest));
            total = total.saturating_sub(sz);
            reclaimed += sz;
        }
        Ok(reclaimed)
    }
}

fn read_full_or_eof<R: Read>(r: &mut R, buf: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        let n = r.read(&mut buf[filled..])?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    Ok(filled)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blob_import_dedup_materialize_and_resumable_staging() {
        let dir1 = tempfile::tempdir().unwrap();
        let dir2 = tempfile::tempdir().unwrap();
        let cas1 = CasStore::open(dir1.path()).unwrap();
        let cas2 = CasStore::open(dir2.path()).unwrap();

        // Create a 9 MiB synthetic GGUF (3 chunks: 4 MiB + 4 MiB + 1 MiB).
        let src = dir1.path().join("fake-gemma.gguf");
        let payload: Vec<u8> = (0..(9 * 1024 * 1024)).map(|i| (i % 251) as u8).collect();
        fs::write(&src, &payload).unwrap();

        let (manifest, _) = cas1.import_blob(&src, None).unwrap();
        assert_eq!(manifest.chunks.len(), 3);
        assert_eq!(manifest.total_bytes, payload.len() as u64);
        assert!(cas1.has_blob(manifest.manifest_digest));

        // Simulate partial transfer of chunks 0 and 1, then resume!
        let missing1 = cas2.prepare_staging_blob(&manifest).unwrap();
        assert_eq!(missing1, vec![0, 1, 2]);
        for idx in [0u32, 1u32] {
            let data = cas1.read_blob_chunk(manifest.manifest_digest, idx).unwrap();
            cas2.write_staging_chunk(&manifest, idx, &data).unwrap();
        }
        let missing2 = cas2.prepare_staging_blob(&manifest).unwrap();
        assert_eq!(missing2, vec![2]);

        let c2 = cas1.read_blob_chunk(manifest.manifest_digest, 2).unwrap();
        cas2.write_staging_chunk(&manifest, 2, &c2).unwrap();
        cas2.finalize_staging_blob(&manifest).unwrap();

        let out = dir2.path().join("materialized.gguf");
        cas2.materialize_blob(manifest.manifest_digest, &out)
            .unwrap();
        assert_eq!(fs::read(&out).unwrap(), payload);
    }

    #[test]
    fn concurrent_put_chunk_has_no_tmp_rename_race() {
        let dir = tempfile::tempdir().unwrap();
        let cas = std::sync::Arc::new(CasStore::open(dir.path()).unwrap());
        let mut handles = Vec::new();
        for _ in 0..8 {
            let cas = cas.clone();
            handles.push(std::thread::spawn(move || {
                for i in 0..32u32 {
                    let data = format!("concurrent-chunk-payload-{i}").into_bytes();
                    let d = cas.put_chunk(&data).unwrap();
                    assert_eq!(cas.get_chunk(d).unwrap().unwrap(), data);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }
}
