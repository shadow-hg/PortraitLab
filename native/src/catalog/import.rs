//! Directory enumeration and metadata-only catalog writes. No photo decoder runs here.
use super::{normalize_catalog_path, Catalog};
use crate::image_io::{is_raw_path, is_supported_path};
use crate::recipe::Recipe;
use anyhow::{Context, Result};
use rusqlite::{params, Connection, OpenFlags, OptionalExtension, TransactionBehavior};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant, UNIX_EPOCH};
use walkdir::WalkDir;

const BATCH: usize = 128;

#[derive(Default)]
pub struct ImportProgress {
    pub cancel: AtomicBool,
    pub scanned: AtomicUsize,
    pub indexed: AtomicUsize,
}

impl ImportProgress {
    pub fn stop(&self) {
        self.cancel.store(true, Ordering::Release);
    }

    pub fn stopped(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
    }
}

#[derive(Debug, Default)]
pub struct ImportReport {
    pub indexed: usize,
    pub skipped: usize,
    pub failed: usize,
    pub cancelled: bool,
}

pub struct ImportTask {
    pub progress: Arc<ImportProgress>,
    pub result: mpsc::Receiver<Result<ImportReport, String>>,
}

impl ImportTask {
    pub fn start(root: PathBuf, paths: Vec<PathBuf>) -> Self {
        let progress = Arc::new(ImportProgress::default());
        let state = progress.clone();
        let (tx, result) = mpsc::channel();
        std::thread::spawn(move || {
            let res = scan(&root, &paths, &state).map_err(|e| format!("{e:#}"));
            let _ = tx.send(res);
        });
        Self { progress, result }
    }
}

impl Drop for ImportTask {
    fn drop(&mut self) {
        self.progress.stop();
    }
}

struct Entry {
    path: PathBuf,
    size: i64,
    mtime: i64,
    key: String,
    sidecar: Option<(Recipe, u8, i8, String)>,
}

fn index_key(path: &std::path::Path, size: u64, modified: std::time::Duration) -> String {
    let mut key = Sha256::new();
    key.update(path.to_string_lossy().to_lowercase().as_bytes());
    key.update(size.to_le_bytes());
    key.update(modified.as_nanos().to_le_bytes());
    format!("idx_{}", hex::encode(key.finalize()))
}

pub(super) fn verify_disk(row: &super::PhotoRecord) -> Result<()> {
    let path = row.disk_path();
    let current = if row.hash.starts_with("idx_") {
        let md = path.metadata()?;
        index_key(
            path,
            md.len(),
            md.modified()?
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default(),
        )
    } else {
        crate::image_io::sha256_file(path)?
    };
    anyhow::ensure!(current == row.hash, "{} 原片已更改，请重新扫描", row.name);
    Ok(())
}

impl Entry {
    fn stat(file: walkdir::DirEntry, has_sidecar: bool) -> Result<Self> {
        let md = file.metadata()?;
        let modified = md
            .modified()?
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let path = file.into_path();
        // This is a cache identity, not a content digest. Never open the original here.
        let key = index_key(&path, md.len(), modified);
        // Preserve existing edits on a fresh catalog. Only a pre-existing small JSON
        // sidecar is read, and never while holding a database write lock.
        let sidecar = if has_sidecar {
            Catalog::read_sidecar(&path)
        } else {
            None
        };
        Ok(Self {
            path,
            size: md.len() as i64,
            mtime: modified.as_secs() as i64,
            key,
            sidecar,
        })
    }

    fn write(&self, db: &Connection) -> Result<bool> {
        let path = self.path.to_string_lossy();
        let prior = db
            .prepare_cached("SELECT id,size,mtime,hash FROM photos WHERE path=?1 COLLATE NOCASE")?
            .query_row([path.as_ref()], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, i64>(2)?,
                    r.get::<_, String>(3)?,
                ))
            })
            .optional()?;
        if let Some((id, size, mtime, hash)) = prior {
            let restored = db.execute("DELETE FROM removed WHERE pid=?", [id])? > 0;
            // Reuse existing v0.20.1 SHA-256 thumbnail names without hashing the file.
            if size == self.size
                && mtime == self.mtime
                && (!hash.starts_with("idx_") || hash == self.key)
            {
                return Ok(restored);
            }
            db.prepare_cached(
                "UPDATE photos SET hash=?1,size=?2,mtime=?3,width=0,height=0,meta='{}',
                 embed='[]',issue='',rev=rev+1,cull_note='',cull_score=0,review='' WHERE id=?4 OR parent_id=?4",
            )?
            .execute(params![self.key, self.size, self.mtime, id])?;
            // An undo on the replacement must not reconnect to a batch
            // whose predecessor cursor belongs to the previous source.
            db.execute(
                "UPDATE batch_items SET dismissed=1 WHERE pid IN
                 (SELECT id FROM photos WHERE id=?1 OR parent_id=?1)",
                [id],
            )?;
            db.execute("DELETE FROM settings WHERE k IN (SELECT 'pending_ai_'||id FROM photos WHERE id=?1 OR parent_id=?1)", [id])?;
            db.execute("DELETE FROM suggestions WHERE pid IN (SELECT id FROM photos WHERE id=?1 OR parent_id=?1)",[id])?;
            db.execute("DELETE FROM cull_undo WHERE pid IN (SELECT id FROM photos WHERE id=?1 OR parent_id=?1)",[id])?;
            return Ok(true);
        }
        let name = self.path.file_name().unwrap_or_default().to_string_lossy();
        let folder = self.path.parent().unwrap_or(Path::new(""));
        let scene = folder.file_name().unwrap_or_default().to_string_lossy();
        let (recipe, stars, flag, label, rev) = match &self.sidecar {
            Some((r, s, f, l)) => (
                serde_json::to_string(r)?,
                *s,
                *f,
                l.as_str(),
                i64::from(*r != Recipe::default()),
            ),
            None => ("{}".into(), 0, 0, "", 0),
        };
        db.prepare_cached(
            "INSERT INTO photos(path,name,folder,hash,size,mtime,raw,scene,recipe,stars,flag,color_label,rev)
             VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)"
        )?.execute(params![path,name,folder.to_string_lossy(),self.key,self.size,self.mtime,
            is_raw_path(&self.path),scene,recipe,stars,flag,label,rev])?;
        if rev > 0 {
            let pid = db.last_insert_rowid();
            db.prepare_cached(
                "INSERT INTO history(pid,prev,label,recipe,created) VALUES(?1,0,'导入配方',?2,?3)",
            )?
            .execute(params![pid, recipe, chrono::Utc::now().timestamp_millis()])?;
            db.prepare_cached("UPDATE photos SET cursor=?1 WHERE id=?2")?
                .execute(params![db.last_insert_rowid(), pid])?;
        }
        Ok(true)
    }
}

fn flush(
    db: &mut Connection,
    pending: &mut Vec<Entry>,
    progress: &ImportProgress,
    report: &mut ImportReport,
) -> Result<()> {
    if pending.is_empty() {
        return Ok(());
    }
    // Keep SQLite lock waits interruptible even if another task is editing the catalog.
    let start = Instant::now();
    let tx = loop {
        if progress.stopped() {
            return Ok(());
        }
        match db.transaction_with_behavior(TransactionBehavior::Immediate) {
            Ok(tx) => break tx,
            Err(e)
                if e.sqlite_error_code() == Some(rusqlite::ErrorCode::DatabaseBusy)
                    && start.elapsed() < Duration::from_secs(5) =>
            {
                continue
            }
            Err(e) => return Err(e.into()),
        }
    };
    let mut indexed = 0;
    for entry in pending.iter() {
        if progress.stopped() {
            return Ok(());
        }
        indexed += usize::from(entry.write(&tx)?);
    }
    if progress.stopped() {
        return Ok(());
    }
    tx.commit()?;
    report.indexed += indexed;
    report.skipped += pending.len() - indexed;
    progress.indexed.store(report.indexed, Ordering::Release);
    pending.clear();
    Ok(())
}

fn scan(root: &Path, paths: &[PathBuf], progress: &ImportProgress) -> Result<ImportReport> {
    // The main catalog already initialized the schema. Avoid repeating migrations.
    let mut db =
        Connection::open_with_flags(root.join("catalog.db"), OpenFlags::SQLITE_OPEN_READ_WRITE)
            .context("无法打开图库索引")?;
    db.busy_timeout(Duration::from_millis(10))?;
    db.pragma_update(None, "synchronous", "NORMAL")?;
    let root = normalize_catalog_path(root);
    let mut pending = Vec::with_capacity(BATCH);
    let mut report = ImportReport::default();
    // Avoid one extra disk seek for every missing sidecar in a large folder.
    // Only retain sidecar names, never buffer the photo list.
    let mut sidecars: HashMap<PathBuf, HashSet<String>> = HashMap::new();
    'paths: for path in paths {
        if progress.stopped() {
            break;
        }
        let target = normalize_catalog_path(path);
        if target.starts_with(&root) {
            continue;
        }
        let mut walk = WalkDir::new(target).follow_links(false).into_iter();
        // Check before advancing the iterator, even for non-images or nested folders.
        while !progress.stopped() {
            let Some(next) = walk.next() else { break };
            let Ok(file) = next else {
                report.failed += 1;
                continue;
            };
            if file.file_type().is_dir() {
                if file.path() == root {
                    walk.skip_current_dir();
                }
                continue;
            }
            if !file.file_type().is_file() || !is_supported_path(file.path()) {
                continue;
            }
            if progress.stopped() {
                break 'paths;
            }
            progress.scanned.fetch_add(1, Ordering::Relaxed);
            let has_sidecar = if file.depth() == 0 {
                Catalog::sidecar_path(file.path()).is_file()
            } else {
                let parent = file.path().parent().unwrap_or(Path::new(""));
                if !sidecars.contains_key(parent) {
                    let mut names = HashSet::new();
                    if let Ok(entries) = std::fs::read_dir(parent) {
                        for entry in entries {
                            if progress.stopped() {
                                break 'paths;
                            }
                            let Ok(entry) = entry else { continue };
                            let name = entry.file_name();
                            let name = name.to_string_lossy();
                            if let Some(base) = name.to_lowercase().strip_suffix(".plab.json") {
                                names.insert(base.to_owned());
                            }
                        }
                    }
                    sidecars.insert(parent.to_path_buf(), names);
                }
                let names = &sidecars[parent];
                !names.is_empty()
                    && names.contains(&file.file_name().to_string_lossy().to_lowercase())
            };
            if progress.stopped() {
                break;
            }
            match Entry::stat(file, has_sidecar) {
                Ok(entry) => pending.push(entry),
                Err(_) => report.failed += 1,
            }
            if pending.len() >= BATCH {
                flush(&mut db, &mut pending, progress, &mut report)?;
            }
        }
    }
    flush(&mut db, &mut pending, progress, &mut report)?;
    report.cancelled = progress.stopped();
    Ok(report)
}

#[cfg(test)]
pub(super) fn import_one(root: &Path, path: &Path) -> Result<(usize, usize)> {
    let r = scan(root, &[path.to_owned()], &ImportProgress::default())?;
    Ok((r.indexed, r.failed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn scan_is_metadata_only_and_thumbnail_cache_follows_source() -> Result<()> {
        let root = std::env::temp_dir().join(format!("pl-lazy-{}", uuid::Uuid::new_v4()));
        let dir = root.join("input");
        fs::create_dir_all(&dir)?;
        let src = dir.join("test.png");
        let image = image::RgbaImage::from_pixel(800, 400, image::Rgba([120, 100, 80, 255]));
        image.save(&src)?;
        let before = fs::read(&src)?;
        let db = Catalog::open(root.join("catalog"))?;

        // Windows still permits directory enumeration while file data is inaccessible.
        #[cfg(windows)]
        let exclusive = {
            use std::os::windows::fs::OpenOptionsExt;
            fs::OpenOptions::new().read(true).share_mode(0).open(&src)?
        };
        assert_eq!(db.import_path(&dir)?, (1, 0));
        #[cfg(windows)]
        drop(exclusive);
        assert_eq!(fs::read_dir(&dir)?.count(), 1);
        assert_eq!(fs::read_dir(&db.thumb_dir)?.count(), 0);
        let first = db.library_items()?.pop().unwrap();
        let original = db.get_photo(first.id)?;
        assert_eq!((original.width, original.height), (0, 0));
        assert!(first.embed.is_empty());
        let preview = first.load_thumb(&db.thumb_dir)?;
        assert_eq!(preview.dimensions(), (360, 180));
        assert_eq!(fs::read_dir(&db.thumb_dir)?.count(), 1);
        assert_eq!(fs::read(&src)?, before);
        assert_eq!(db.import_path(&dir)?, (0, 0));
        assert_eq!(db.get_photo(first.id)?.width, 0);

        db.record_decode(first.id, &first.hash, 800, 400, &original.meta)?;
        assert_eq!(db.get_photo(first.id)?.width, 800);
        image::RgbaImage::new(30, 50).save(&src)?;
        assert_eq!(db.import_path(&dir)?, (1, 0));
        let replacement = db.library_items()?.pop().unwrap();
        assert_eq!(first.id, replacement.id);
        assert_ne!(first.thumb_key(), replacement.thumb_key());
        assert_eq!(db.get_photo(first.id)?.width, 0);
        assert_eq!(
            replacement.load_thumb(&db.thumb_dir)?.dimensions(),
            (30, 50)
        );
        drop(db);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn cancellation_interrupts_sqlite_wait_and_retry_is_idempotent() -> Result<()> {
        let root = std::env::temp_dir().join(format!("pl-cancel-{}", uuid::Uuid::new_v4()));
        let dir = root.join("input");
        fs::create_dir_all(&dir)?;
        for n in 0..BATCH + 1 {
            fs::write(dir.join(format!("{n}.jpg")), b"undecodable")?;
        }
        let db = Catalog::open(root.join("catalog"))?;
        db.conn.execute_batch("BEGIN IMMEDIATE")?;
        let task = ImportTask::start(db.root_dir.clone(), vec![dir.clone()]);
        let wait = Instant::now();
        while task.progress.scanned.load(Ordering::Acquire) < BATCH {
            assert!(wait.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(20));
        task.progress.stop();
        let report = task.result.recv_timeout(Duration::from_secs(1))?.unwrap();
        assert!(report.cancelled);
        assert_eq!(report.indexed, 0);
        db.conn.execute_batch("ROLLBACK")?;
        assert!(db.library_items()?.is_empty());
        assert_eq!(db.import_path(&dir)?, (BATCH + 1, 0));
        assert_eq!(db.import_path(&dir)?, (0, 0));
        assert_eq!(db.library_items()?.len(), BATCH + 1);
        assert_eq!(fs::read_dir(&db.thumb_dir)?.count(), 0);
        drop(db);
        fs::remove_dir_all(root)?;
        Ok(())
    }
}
