pub mod import;
pub mod chat;

use crate::image_io::{sha256_file, PhotoMeta};
use crate::recipe::{merge_preserving_locks, Recipe};
use anyhow::{bail, Context, Result};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use walkdir::WalkDir;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhotoRecord {
    pub id: i64,
    pub path: String,
    pub name: String,
    pub folder: String,
    pub hash: String,
    pub width: u32,
    pub height: u32,
    pub mtime: i64,
    pub raw: bool,
    pub stars: u8,
    /// Pick/Reject flag: 1 = 留用(Pick), -1 = 淘汰(Reject), 0 = 无.
    pub flag: i8,
    /// Color label: "", "red", "yellow", "green", "blue", "purple".
    pub color_label: String,
    /// AI culling composite quality score (0..100).
    pub cull_score: f32,
    /// AI culling diagnosis note (focus/exposure/duplicate).
    pub cull_note: String,
    /// Visual semantic search descriptor vector.
    pub embed: Vec<f32>,
    /// Virtual copy parent photo ID (None for original master).
    pub parent_id: Option<i64>,
    /// Virtual copy label (empty for master).
    pub copy_name: String,
    pub tags: String,
    pub scene: String,
    pub state: String,
    pub review: String,
    pub rev: i64,
    pub cursor: i64,
    pub recipe: Recipe,
    pub locks: Vec<String>,
    pub meta: PhotoMeta,
    pub issue: String,
}

impl PhotoRecord {
    pub fn refresh_metadata(&mut self, row: &Self) {
        if self.id == row.id && self.hash == row.hash {
            self.stars = row.stars;
            self.flag = row.flag;
            self.tags.clone_from(&row.tags);
            self.state.clone_from(&row.state);
            self.scene.clone_from(&row.scene);
            self.locks.clone_from(&row.locks);
            self.color_label.clone_from(&row.color_label);
        }
    }

    /// True source file path on disk (strips `#vc_<id>` suffix on virtual copies).
    pub fn disk_path(&self) -> &Path {
        if self.parent_id.is_some() {
            if let Some((real, _)) = self.path.rsplit_once("#vc_") {
                return Path::new(real);
            }
        }
        Path::new(&self.path)
    }
}

// Library rendering never needs a full recipe, edit history or EXIF for every row.
#[derive(Debug)]
pub struct LibraryItem {
    pub edited: bool,
    pub id: i64,
    pub path: String,
    pub name: String,
    pub folder: String,
    pub hash: String,
    pub raw: bool,
    pub stars: u8,
    pub flag: i8,
    pub color_label: String,
    pub tags: String,
    pub scene: String,
    pub state: String,
    pub review: String,
    pub rev: i64,
    pub mtime: i64,
    pub cull_score: f32,
    pub cull_note: String,
    pub embed: Vec<f32>,
    pub copy_name: String,
}

impl LibraryItem {
    pub fn disk_path(&self) -> &Path {
        Path::new(&self.path)
    }

    /// Called only on the bounded preview worker, never by the folder scanner.
    #[cfg(test)]
    pub fn load_thumb(&self, dir: &Path) -> Result<image::RgbaImage> {
        self.load_preview(dir, 0)
    }

    pub fn load_preview(&self, dir: &Path, models: u8) -> Result<image::RgbaImage> {
        if self.edited {
            let path = edited_cache_path(dir, self.id, self.rev, &self.hash, models);
            return Ok(image::open(path)?.into_rgba8());
        }
        let path = dir.join(format!("{}.jpg", self.hash));
        if let Ok(img) = image::open(&path) {
            return Ok(img.into_rgba8());
        }
        let rgba = crate::image_io::library_preview(self.disk_path(), 360)?;
        // A cache failure must not prevent browsing (e.g. a full system disk).
        if let Ok(bytes) = crate::image_io::encode_jpeg_bytes(&rgba, rgba.width(), rgba.height(), 84) {
            let _ = std::fs::write(path, bytes);
        }
        Ok(rgba)
    }

    pub fn thumb_key(&self) -> String {
        if self.edited {
            format!("ed_{}_{}_{}", self.id, self.rev, self.hash)
        } else {
            self.hash.clone()
        }
    }
}

fn edited_cache_path(dir: &Path, id: i64, rev: i64, hash: &str, models: u8) -> PathBuf {
    dir.join(format!("edit3_{id}_{rev}_{models}_{hash}.jpg"))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PresetRecord {
    pub id: i64,
    pub category: String,
    pub name: String,
    pub description: String,
    pub swatch: [[u8; 3]; 3],
    pub recipe: Recipe,
    pub builtin: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditActor {
    User,
    Batch,
    Ai,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SceneTaste {
    pub samples: u32,
    pub exposure_bias: f32,
    pub contrast_bias: f32,
    pub saturation_bias: f32,
    pub warmth_bias_k: f32,
    pub clarity_bias: f32,
    pub shadow_bias: f32,
    pub highlight_bias: f32,
}

impl SceneTaste {
    fn record_clamped(&mut self, ai_recipe: &Recipe, user_recipe: &Recipe) {
        // Conservative learning rate + Huber/Winsorized outlier clamping prevents single-photo overfitting!
        let alpha = (1.0 / (self.samples as f32 + 2.0)).clamp(0.10, 0.25);
        let d_exp = (user_recipe.tone.exposure - ai_recipe.tone.exposure).clamp(-0.5, 0.5);
        let d_con = (user_recipe.tone.contrast - ai_recipe.tone.contrast).clamp(-20.0, 20.0);
        let d_sat = (user_recipe.color.saturation - ai_recipe.color.saturation).clamp(-15.0, 15.0);
        let d_tmp = (user_recipe.wb.temp - ai_recipe.wb.temp).clamp(-350.0, 350.0);
        let d_cla = (user_recipe.tone.clarity - ai_recipe.tone.clarity).clamp(-15.0, 15.0);
        let d_shd = (user_recipe.tone.shadows - ai_recipe.tone.shadows).clamp(-25.0, 25.0);
        let d_hig = (user_recipe.tone.highlights - ai_recipe.tone.highlights).clamp(-25.0, 25.0);
        self.exposure_bias = self.exposure_bias * (1.0 - alpha) + d_exp * alpha;
        self.contrast_bias = self.contrast_bias * (1.0 - alpha) + d_con * alpha;
        self.saturation_bias = self.saturation_bias * (1.0 - alpha) + d_sat * alpha;
        self.warmth_bias_k = self.warmth_bias_k * (1.0 - alpha) + d_tmp * alpha;
        self.clarity_bias = self.clarity_bias * (1.0 - alpha) + d_cla * alpha;
        self.shadow_bias = self.shadow_bias * (1.0 - alpha) + d_shd * alpha;
        self.highlight_bias = self.highlight_bias * (1.0 - alpha) + d_hig * alpha;
        self.samples = self.samples.saturating_add(1);
    }

    fn format_hints(&self) -> Vec<String> {
        let mut hints = Vec::new();
        if self.exposure_bias.abs() > 0.08 {
            hints.push(format!("曝光偏好 {:+.2}EV", self.exposure_bias));
        }
        if self.contrast_bias.abs() > 3.0 {
            hints.push(format!("反差偏好 {:+.0}", self.contrast_bias));
        }
        if self.saturation_bias.abs() > 3.0 {
            hints.push(format!("饱和度偏好 {:+.0}", self.saturation_bias));
        }
        if self.warmth_bias_k.abs() > 120.0 {
            hints.push(format!("色温偏好 {:+.0}K", self.warmth_bias_k));
        }
        if self.clarity_bias.abs() > 3.0 {
            hints.push(format!("清晰度偏好 {:+.0}", self.clarity_bias));
        }
        if self.shadow_bias.abs() > 4.0 {
            hints.push(format!("阴影层次偏好 {:+.0}", self.shadow_bias));
        }
        if self.highlight_bias.abs() > 4.0 {
            hints.push(format!("高光压控偏好 {:+.0}", self.highlight_bias));
        }
        hints
    }
}

/// Learned photographer personal aesthetic preference profile (scene-bucketed & outlier-clamped).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TasteProfile {
    pub samples: u32,
    pub exposure_bias: f32,
    pub contrast_bias: f32,
    pub saturation_bias: f32,
    pub warmth_bias_k: f32,
    pub clarity_bias: f32,
    pub shadow_bias: f32,
    pub highlight_bias: f32,
    /// Per-scene buckets (`portrait`, `landscape`, `night`, `general`) so genres never cross-contaminate!
    pub scenes: HashMap<String, SceneTaste>,
}

impl TasteProfile {
    #[cfg(test)]
    pub fn record_delta(&mut self, ai_recipe: &Recipe, user_recipe: &Recipe) {
        self.record_delta_for_scene("general", ai_recipe, user_recipe);
    }

    pub fn record_delta_for_scene(&mut self, scene: &str, ai_recipe: &Recipe, user_recipe: &Recipe) {
        // Ignore pure non-tonal edits (crop/heal/mask-only) so they never dilute tonal taste with 7 zeros!
        let any_tonal_change = (user_recipe.tone.exposure - ai_recipe.tone.exposure).abs() > 0.02
            || (user_recipe.tone.contrast - ai_recipe.tone.contrast).abs() > 1.0
            || (user_recipe.color.saturation - ai_recipe.color.saturation).abs() > 1.0
            || (user_recipe.wb.temp - ai_recipe.wb.temp).abs() > 35.0
            || (user_recipe.tone.clarity - ai_recipe.tone.clarity).abs() > 1.0
            || (user_recipe.tone.shadows - ai_recipe.tone.shadows).abs() > 1.5
            || (user_recipe.tone.highlights - ai_recipe.tone.highlights).abs() > 1.5;
        if !any_tonal_change {
            return;
        }
        self.record_observation_for_scene(scene, ai_recipe, user_recipe);
    }

    /// Record either a refinement delta OR an explicit zero-delta confirmation (prevents positive-feedback drift!).
    pub fn record_observation_for_scene(&mut self, scene: &str, ai_recipe: &Recipe, user_recipe: &Recipe) {
        let key = match scene {
            "portrait" | "landscape" | "night" => scene,
            _ => "general",
        };
        let bucket = self.scenes.entry(key.to_string()).or_default();
        bucket.record_clamped(ai_recipe, user_recipe);

        let alpha = (1.0 / (self.samples as f32 + 2.0)).clamp(0.10, 0.25);
        self.exposure_bias = self.exposure_bias * (1.0 - alpha)
            + (user_recipe.tone.exposure - ai_recipe.tone.exposure).clamp(-0.5, 0.5) * alpha;
        self.contrast_bias = self.contrast_bias * (1.0 - alpha)
            + (user_recipe.tone.contrast - ai_recipe.tone.contrast).clamp(-20.0, 20.0) * alpha;
        self.saturation_bias = self.saturation_bias * (1.0 - alpha)
            + (user_recipe.color.saturation - ai_recipe.color.saturation).clamp(-15.0, 15.0) * alpha;
        self.warmth_bias_k = self.warmth_bias_k * (1.0 - alpha)
            + (user_recipe.wb.temp - ai_recipe.wb.temp).clamp(-350.0, 350.0) * alpha;
        self.clarity_bias = self.clarity_bias * (1.0 - alpha)
            + (user_recipe.tone.clarity - ai_recipe.tone.clarity).clamp(-15.0, 15.0) * alpha;
        self.shadow_bias = self.shadow_bias * (1.0 - alpha)
            + (user_recipe.tone.shadows - ai_recipe.tone.shadows).clamp(-25.0, 25.0) * alpha;
        self.highlight_bias = self.highlight_bias * (1.0 - alpha)
            + (user_recipe.tone.highlights - ai_recipe.tone.highlights).clamp(-25.0, 25.0) * alpha;
        self.samples = self.samples.saturating_add(1);
    }

    #[cfg(test)]
    pub fn prompt_summary(&self) -> String {
        self.prompt_summary_for_scene("general")
    }

    /// Emit prompt guidance ONLY when the matching scene bucket has >= 3 samples (or global aggregate
    /// strictly for `"general"` scenes), preventing 1-sample noise overfitting and cross-genre contamination.
    pub fn prompt_summary_for_scene(&self, scene: &str) -> String {
        let (label, samples, hints) = if let Some(b) = self.scenes.get(scene).filter(|b| b.samples >= 3) {
            let lbl = match scene {
                "portrait" => "人像",
                "landscape" => "风光",
                "night" => "夜景",
                _ => "通用",
            };
            (lbl, b.samples, b.format_hints())
        } else if scene == "general" && self.samples >= 3 {
            let agg = SceneTaste {
                samples: self.samples,
                exposure_bias: self.exposure_bias,
                contrast_bias: self.contrast_bias,
                saturation_bias: self.saturation_bias,
                warmth_bias_k: self.warmth_bias_k,
                clarity_bias: self.clarity_bias,
                shadow_bias: self.shadow_bias,
                highlight_bias: self.highlight_bias,
            };
            ("通用", self.samples, agg.format_hints())
        } else {
            return String::new();
        };
        if hints.is_empty() {
            return String::new();
        }
        format!(
            "【已学习的摄影师「{}」审美档案（基于 {} 次定稿统计）】{}。请在合理范围内自然贴合这些习惯。",
            label,
            samples,
            hints.join("、")
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LutEntry {
    pub hash: String,
    pub name: String,
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NamedVersion {
    pub id: i64,
    pub label: String,
    pub recipe: Recipe,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FolderSummary {
    pub folder: String,
    pub total: usize,
    pub edited: usize,
    pub confirmed: usize,
    pub skipped: usize,
    pub raw: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchUndoResult {
    pub restored: usize,
    pub skipped: usize,
}

pub struct Catalog {
    conn: Connection,
    pub root_dir: PathBuf,
    pub thumb_dir: PathBuf,
    pub lut_dir: PathBuf,
}

/// Normalize paths cleanly on Windows (strip `\\?\` extended prefix after canonicalize).
pub fn normalize_catalog_path(path: &Path) -> PathBuf {
    let abs = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    #[cfg(windows)]
    {
        let s = abs.to_string_lossy();
        if let Some(network_path) = s.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{network_path}"));
        }
        if let Some(stripped) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(stripped);
        }
    }
    abs
}

impl Catalog {
    pub fn open(root_dir: PathBuf) -> Result<Self> {
        std::fs::create_dir_all(&root_dir)?;
        let thumb_dir = root_dir.join("thumbs");
        let lut_dir = root_dir.join("luts");
        std::fs::create_dir_all(&thumb_dir)?;
        std::fs::create_dir_all(&lut_dir)?;

        let db_path = root_dir.join("catalog.db");
        let conn = Connection::open(&db_path)
            .with_context(|| format!("无法打开图库数据库: {}", db_path.display()))?;
        conn.pragma_update(None, "busy_timeout", 5000)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS settings(
                k TEXT PRIMARY KEY,
                v TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chat_sessions(
                id TEXT PRIMARY KEY, title TEXT NOT NULL, photo INTEGER,
                updated INTEGER NOT NULL, pinned INTEGER NOT NULL DEFAULT 0, body TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_chat_photo ON chat_sessions(photo,updated DESC);
            CREATE TABLE IF NOT EXISTS photos(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT UNIQUE NOT NULL COLLATE NOCASE,
                name TEXT NOT NULL,
                folder TEXT NOT NULL,
                hash TEXT NOT NULL,
                size INTEGER NOT NULL DEFAULT 0,
                mtime INTEGER NOT NULL DEFAULT 0,
                width INTEGER NOT NULL DEFAULT 0,
                height INTEGER NOT NULL DEFAULT 0,
                raw INTEGER NOT NULL DEFAULT 0,
                stars INTEGER NOT NULL DEFAULT 0,
                tags TEXT NOT NULL DEFAULT '',
                scene TEXT NOT NULL DEFAULT '',
                state TEXT NOT NULL DEFAULT '',
                review TEXT NOT NULL DEFAULT '',
                rev INTEGER NOT NULL DEFAULT 0,
                cursor INTEGER NOT NULL DEFAULT 0,
                recipe TEXT NOT NULL DEFAULT '{}',
                locks TEXT NOT NULL DEFAULT '[]',
                meta TEXT NOT NULL DEFAULT '{}',
                issue TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_photos_folder ON photos(folder);
            CREATE INDEX IF NOT EXISTS idx_photos_scene ON photos(scene);
            CREATE INDEX IF NOT EXISTS idx_photos_state ON photos(state);
            CREATE TABLE IF NOT EXISTS history(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pid INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
                prev INTEGER NOT NULL,
                label TEXT NOT NULL,
                recipe TEXT NOT NULL,
                batch_id TEXT,
                created INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_history_pid ON history(pid);
            CREATE INDEX IF NOT EXISTS idx_history_pid_prev ON history(pid, prev);
            CREATE INDEX IF NOT EXISTS idx_history_batch ON history(batch_id);
            CREATE TABLE IF NOT EXISTS versions(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pid INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
                label TEXT NOT NULL,
                recipe TEXT NOT NULL,
                created INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS batch_items(
                batch_id TEXT NOT NULL,
                pid INTEGER NOT NULL,
                prev_cursor INTEGER NOT NULL,
                new_cursor INTEGER NOT NULL,
                prev_recipe TEXT NOT NULL,
                new_rev INTEGER NOT NULL,
                dismissed INTEGER NOT NULL DEFAULT 0,
                created INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(batch_id, pid)
            );
            CREATE TABLE IF NOT EXISTS presets(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                recipe TEXT NOT NULL,
                created INTEGER NOT NULL
            );
CREATE TABLE IF NOT EXISTS removed(seq INTEGER PRIMARY KEY AUTOINCREMENT,pid INTEGER UNIQUE REFERENCES photos(id) ON DELETE CASCADE,batch TEXT);
CREATE TABLE IF NOT EXISTS sync_errors(path TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS suggestions(pid INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,flag INTEGER,source TEXT);
CREATE TABLE IF NOT EXISTS cull_undo(pid INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,flag INTEGER);
CREATE TABLE IF NOT EXISTS fingerprints(cache_key TEXT PRIMARY KEY,digest TEXT NOT NULL);

            ",
        )?;
        // Forward-compatible migrations for existing catalog.db
        for alter in [
            "ALTER TABLE batch_items ADD COLUMN dismissed INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE batch_items ADD COLUMN created INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE photos ADD COLUMN flag INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE photos ADD COLUMN color_label TEXT NOT NULL DEFAULT ''",
            "ALTER TABLE photos ADD COLUMN cull_score REAL NOT NULL DEFAULT 0.0",
            "ALTER TABLE photos ADD COLUMN cull_note TEXT NOT NULL DEFAULT ''",
            "ALTER TABLE photos ADD COLUMN embed TEXT NOT NULL DEFAULT '[]'",
            "ALTER TABLE photos ADD COLUMN parent_id INTEGER",
            "ALTER TABLE photos ADD COLUMN copy_name TEXT NOT NULL DEFAULT ''",
            "ALTER TABLE presets ADD COLUMN category TEXT NOT NULL DEFAULT '我的'",
            "CREATE INDEX IF NOT EXISTS idx_batch_items_pid ON batch_items(pid,new_cursor)",
            "CREATE INDEX IF NOT EXISTS idx_batch_items_created ON batch_items(created DESC)",
            "CREATE INDEX IF NOT EXISTS idx_photos_parent ON photos(parent_id)",
        ] {
            let _ = conn.execute(alter, []);
        }

        Ok(Self {
            conn,
            root_dir,
            thumb_dir,
            lut_dir,
        })
    }

    pub fn default_root() -> PathBuf {
        if let Some(proj) = directories::ProjectDirs::from("studio", "PortraitLab", "PortraitLab") {
            return proj.data_local_dir().to_path_buf();
        }
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(".portraitlab-data")
    }

    pub fn get_setting(&self, key: &str) -> Option<String> {
        self.conn
            .query_row("SELECT v FROM settings WHERE k=?1", [key], |r| r.get(0))
            .optional()
            .ok()
            .flatten()
    }

    pub fn set_setting(&self, key: &str, val: &str) -> Result<()> {
        self.conn.execute(
            "INSERT INTO settings(k, v) VALUES(?1, ?2) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
            params![key, val],
        )?;
        Ok(())
    }

    pub fn del_setting(&self, key: &str) -> Result<()> {
        self.conn.execute("DELETE FROM settings WHERE k=?1", [key])?;
        Ok(())
    }

    pub fn save_edited_thumb(&self, photo: &PhotoRecord, jpg_bytes: &[u8], models: u8) {
        if photo.rev <= 0 {
            return;
        }
        let path = edited_cache_path(&self.thumb_dir, photo.id, photo.rev, &photo.hash, models);
        if std::fs::write(path, jpg_bytes).is_ok() && photo.rev > 1 {
            let _ = std::fs::remove_file(edited_cache_path(
                &self.thumb_dir,
                photo.id,
                photo.rev - 1,
                &photo.hash,
                models,
            ));
        }
    }

    pub fn sidecar_path(disk_path: &Path) -> PathBuf {
        let mut s = disk_path.as_os_str().to_os_string();
        s.push(".plab.json");
        PathBuf::from(s)
    }

    fn sync_sidecar(
        &self,
        disk_path: &Path,
        recipe: &Recipe,
        stars: u8,
        flag: i8,
        color_label: &str,
    ) {
        let path = disk_path.to_string_lossy();
        if Self::write_sidecar(disk_path, recipe, stars, flag, color_label).is_err() {
            let _ = self.conn.execute(
                "INSERT OR IGNORE INTO sync_errors VALUES(?1)",
                [path.as_ref()],
            );
        } else {
            let _ = self
                .conn
                .execute("DELETE FROM sync_errors WHERE path=?1", [path.as_ref()]);
        }
    }
    pub fn pending_sidecars(&self, retry: bool) -> usize {
        if retry {
            if let Ok(mut stmt) = self
                .conn
                .prepare("SELECT id FROM photos JOIN sync_errors USING(path)")
            {
                let ids: Vec<i64> = stmt
                    .query_map([], |r| r.get(0))
                    .into_iter()
                    .flatten()
                    .flatten()
                    .collect();
                for id in ids {
                    if let Ok(p) = self.get_photo(id) {
                        self.sync_sidecar(
                            p.disk_path(),
                            &p.recipe,
                            p.stars,
                            p.flag,
                            &p.color_label,
                        );
                    }
                }
            }
        }
        self.conn
            .query_row("SELECT count(*) FROM sync_errors", [], |r| r.get(0))
            .unwrap_or_default()
    }
    pub fn write_sidecar(
        disk_path: &Path,
        recipe: &Recipe,
        stars: u8,
        flag: i8,
        color_label: &str,
    ) -> Result<()> {
        if !disk_path.is_file() {
            bail!("原片离线");
        }
        let sc = Self::sidecar_path(disk_path);
        let payload = serde_json::json!({
            "version": 1,
            "stars": stars,
            "flag": flag,
            "color_label": color_label,
            "recipe": recipe
        });
        let tmp = sc.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4()));
        let bytes = serde_json::to_vec_pretty(&payload)?;
        let result = std::fs::write(&tmp, bytes).and_then(|_| std::fs::rename(&tmp, &sc));
        if result.is_err() {
            let _ = std::fs::remove_file(tmp);
        }
        Ok(result?)
    }

    pub fn read_sidecar(disk_path: &Path) -> Option<(Recipe, u8, i8, String)> {
        let sc = Self::sidecar_path(disk_path);
        let text = std::fs::read_to_string(&sc).ok()?;
        let v: serde_json::Value = serde_json::from_str(&text).ok()?;
        let mut recipe: Recipe = serde_json::from_value(v.get("recipe")?.clone()).ok()?;
        // Imported files never grant access to other photos in this catalog.
        recipe.stack=None;
        let stars = v.get("stars").and_then(|x| x.as_u64()).unwrap_or(0) as u8;
        let flag = v.get("flag").and_then(|x| x.as_i64()).unwrap_or(0) as i8;
        let color_label = v
            .get("color_label")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        Some((recipe, stars, flag, color_label))
    }

    #[cfg(test)]
    pub(crate) fn import_path(&self, target: &Path) -> Result<(usize, usize)> {
        import::import_one(&self.root_dir, target)
    }

    pub fn record_decode(&self, id: i64, hash: &str, width: u32, height: u32, meta: &PhotoMeta) -> Result<()> {
        self.conn.execute(
            "UPDATE photos SET width=?1,height=?2,meta=?3
             WHERE hash=?4 AND (id=?5 OR parent_id=?5) AND (width=0 OR height=0)",
            params![width, height, serde_json::to_string(meta)?, hash, id],
        )?;
        Ok(())
    }

    pub fn library_items(&self) -> Result<Vec<Arc<LibraryItem>>> {
        Self::query_library(&self.conn)
    }

    pub fn read_library(root: &Path) -> Result<Vec<Arc<LibraryItem>>> {
        let db = Connection::open_with_flags(
            root.join("catalog.db"), rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )?;
        Self::query_library(&db)
    }

    fn query_library(db: &Connection) -> Result<Vec<Arc<LibraryItem>>> {
        let mut stmt = db.prepare(
            "SELECT id,path,name,folder,hash,raw,stars,flag,color_label,tags,scene,state,
                    review,rev,mtime,cull_score,cull_note,embed,copy_name,parent_id,cursor<>0
             FROM photos WHERE id NOT IN (SELECT pid FROM removed) ORDER BY folder COLLATE NOCASE,name COLLATE NOCASE,id"
        )?;
        let rows = stmt.query_map([], |r| {
            let mut path: String = r.get(1)?;
            if r.get::<_, Option<i64>>(19)?.is_some() {
                if let Some(pos) = path.rfind("#vc_") { path.truncate(pos); }
            }
            let embed = r.get_ref(17)?.as_str().unwrap_or("[]");
            Ok(Arc::new(LibraryItem {
                edited: r.get(20)?,
                id: r.get(0)?, path, name: r.get(2)?, folder: r.get(3)?, hash: r.get(4)?,
                raw: r.get(5)?, stars: r.get(6)?, flag: r.get(7)?, color_label: r.get(8)?,
                tags: r.get(9)?, scene: r.get(10)?, state: r.get(11)?, review: r.get(12)?,
                rev: r.get(13)?, mtime: r.get(14)?, cull_score: r.get(15)?, cull_note: r.get(16)?,
                embed: serde_json::from_str(embed).unwrap_or_default(), copy_name: r.get(18)?,
            }))
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    fn map_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<PhotoRecord> {
        let recipe_s: String = r.get(17)?;
        let locks_s: String = r.get(18)?;
        let meta_s: String = r.get(19)?;
        let embed_s: String = r.get(24)?;
        Ok(PhotoRecord {
            id: r.get(0)?,
            path: r.get(1)?,
            name: r.get(2)?,
            folder: r.get(3)?,
            hash: r.get(4)?,
            width: r.get::<_, i64>(5)? as u32,
            height: r.get::<_, i64>(6)? as u32,
            mtime: r.get(7)?,
            raw: r.get::<_, i64>(8)? != 0,
            stars: r.get::<_, i64>(9)? as u8,
            tags: r.get(10)?,
            scene: r.get(11)?,
            state: r.get(12)?,
            review: r.get(13)?,
            rev: r.get(14)?,
            cursor: r.get(15)?,
            issue: r.get(16)?,
            recipe: serde_json::from_str(&recipe_s).unwrap_or_default(),
            locks: serde_json::from_str(&locks_s).unwrap_or_default(),
            meta: serde_json::from_str(&meta_s).unwrap_or_default(),
            flag: r.get::<_, i64>(20)? as i8,
            color_label: r.get(21)?,
            cull_score: r.get::<_, f64>(22)? as f32,
            cull_note: r.get(23)?,
            embed: serde_json::from_str(&embed_s).unwrap_or_default(),
            parent_id: r.get(25)?,
            copy_name: r.get(26)?,
        })
    }

    const SELECT_COLS: &'static str =
        "id,path,name,folder,hash,width,height,mtime,raw,stars,tags,scene,state,review,rev,cursor,issue,recipe,locks,meta,flag,color_label,cull_score,cull_note,embed,parent_id,copy_name";

    pub fn list_photos(&self) -> Result<Vec<PhotoRecord>> {
        let sql = format!(
            "SELECT {} FROM photos WHERE id NOT IN (SELECT pid FROM removed) ORDER BY folder COLLATE NOCASE, name COLLATE NOCASE, id",
            Self::SELECT_COLS
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt
            .query_map([], Self::map_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn get_photo(&self, id: i64) -> Result<PhotoRecord> {
        let sql = format!("SELECT {} FROM photos WHERE id=?1", Self::SELECT_COLS);
        self.conn
            .query_row(&sql, [id], Self::map_row)
            .with_context(|| format!("找不到照片 #{id}"))
    }

    pub fn summarize_folders(photos: &[Arc<LibraryItem>]) -> Vec<FolderSummary> {
        let mut map: HashMap<String, FolderSummary> = HashMap::new();
        for p in photos {
            let key = p.folder.to_lowercase();
            let entry = map.entry(key).or_insert_with(|| FolderSummary {
                folder: p.folder.clone(),
                total: 0,
                edited: 0,
                confirmed: 0,
                skipped: 0,
                raw: 0,
            });
            entry.total += 1;
            if p.edited {
                entry.edited += 1;
            }
            if p.state == "已确认" {
                entry.confirmed += 1;
            }
            if p.state == "跳过" {
                entry.skipped += 1;
            }
            if p.raw {
                entry.raw += 1;
            }
        }
        let mut out: Vec<FolderSummary> = map.into_values().collect();
        out.sort_by(|a, b| b.total.cmp(&a.total).then_with(|| a.folder.cmp(&b.folder)));
        out
    }

    pub fn save_recipe(
        &mut self,
        id: i64,
        expected_rev: i64,
        recipe: &Recipe,
        label: &str,
        batch_id: Option<&str>,
    ) -> Result<PhotoRecord> {
        self.save_recipe_for(id, expected_rev, recipe, label, batch_id, EditActor::User)
    }

    /// Atomic CAS recipe commit inside an `IMMEDIATE` SQLite transaction.
    /// Enforces BOTH section locks AND photo protection (`已确认` / `跳过`) for `EditActor::Ai` at the DB boundary!
    pub fn save_recipe_for(
        &mut self,
        id: i64,
        expected_rev: i64,
        recipe: &Recipe,
        label: &str,
        batch_id: Option<&str>,
        actor: EditActor,
    ) -> Result<PhotoRecord> {
        let now = chrono::Utc::now().timestamp_millis();
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let (cur_rev, cur_cursor, cur_state, cur_recipe_s, locks_s): (i64, i64, String, String, String) =
            tx.query_row(
                "SELECT rev, cursor, state, recipe, locks FROM photos WHERE id=?1",
                [id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .with_context(|| format!("找不到照片 #{id}"))?;

        if actor != EditActor::User && (cur_state == "已确认" || cur_state == "跳过") {
            bail!("照片 #{id} 已标记为「{cur_state}」，受保护不可批量改写");
        }
        if cur_rev != expected_rev {
            bail!("照片版本已变化（期望 {expected_rev}，当前 {cur_rev}）");
        }
        let current_recipe: Recipe = serde_json::from_str(&cur_recipe_s).unwrap_or_default();
        let current_locks: Vec<String> = serde_json::from_str(&locks_s).unwrap_or_default();
        // Strictly enforce section locks at the persistence boundary.
        let safe_recipe = merge_preserving_locks(&current_recipe, recipe, &current_locks);
        if current_recipe == safe_recipe {
            drop(tx);
            return self.get_photo(id);
        }
        let prev_json = serde_json::to_string(&current_recipe)?;
        let next_json = serde_json::to_string(&safe_recipe)?;

        tx.execute(
            "INSERT INTO history(pid,prev,label,recipe,batch_id,created) VALUES(?1,?2,?3,?4,?5,?6)",
            params![id, cur_cursor, label, next_json, batch_id, now],
        )?;
        let new_cursor = tx.last_insert_rowid();
        let new_rev = cur_rev + 1;
        let preserve_state = i64::from(actor != EditActor::User);
        let changed = tx.execute(
            "UPDATE photos SET rev=?1, recipe=?2, cursor=?3,
             state=CASE WHEN ?4=1 THEN state WHEN state='跳过' THEN state ELSE '' END
             WHERE id=?5 AND rev=?6",
            params![new_rev, next_json, new_cursor, preserve_state, id, expected_rev],
        )?;
        if changed != 1 {
            bail!("并发写入冲突：照片 #{id} 版本已变化");
        }
        if let Some(bid) = batch_id {
            tx.execute(
                "INSERT INTO batch_items(batch_id,pid,prev_cursor,new_cursor,prev_recipe,new_rev,created)
                 VALUES(?1,?2,?3,?4,?5,?6,?7)
                 ON CONFLICT(batch_id,pid) DO UPDATE SET
                   prev_cursor=CASE WHEN new_cursor=?3 THEN prev_cursor ELSE excluded.prev_cursor END,
                   prev_recipe=CASE WHEN new_cursor=?3 THEN prev_recipe ELSE excluded.prev_recipe END,
                   new_cursor=excluded.new_cursor, new_rev=excluded.new_rev,
                   created=excluded.created, dismissed=0",
                params![bid, id, cur_cursor, new_cursor, prev_json, new_rev, now],
            )?;
        }
        tx.commit()?;
        let updated = self.get_photo(id)?;
        // Sync non-destructive .plab.json sidecar for master photos so recipes survive folder moves!
        if updated.parent_id.is_none() {
            self.sync_sidecar(
                updated.disk_path(),
                &updated.recipe,
                updated.stars,
                updated.flag,
                &updated.color_label,
            );
        }
        Ok(updated)
    }

    pub fn can_undo_redo(&self, id: i64) -> (bool, bool) {
        let Ok(p) = self.get_photo(id) else {
            return (false, false);
        };
        let can_undo = p.cursor > 0;
        let can_redo = self
            .conn
            .query_row(
                "SELECT 1 FROM history WHERE pid=?1 AND prev=?2 LIMIT 1",
                params![id, p.cursor],
                |_| Ok(true),
            )
            .unwrap_or(false);
        (can_undo, can_redo)
    }

    pub fn undo(&mut self, id: i64) -> Result<PhotoRecord> {
        let p = self.get_photo(id)?;
        if p.cursor == 0 {
            return Ok(p);
        }
        let prev_id: i64 = self.conn.query_row(
            "SELECT prev FROM history WHERE id=?1 AND pid=?2",
            params![p.cursor, id],
            |r| r.get(0),
        )?;
        let prev_recipe: Recipe = if prev_id == 0 {
            Recipe::default()
        } else {
            let s: String = self.conn.query_row(
                "SELECT recipe FROM history WHERE id=?1 AND pid=?2",
                params![prev_id, id],
                |r| r.get(0),
            )?;
            serde_json::from_str(&s).unwrap_or_default()
        };
        let safe = merge_preserving_locks(&p.recipe, &prev_recipe, &p.locks);
        let safe_s = serde_json::to_string(&safe)?;
        self.conn.execute(
            "UPDATE photos SET rev=rev+1, recipe=?1, cursor=?2 WHERE id=?3",
            params![safe_s, prev_id, id],
        )?;
        let updated = self.get_photo(id)?;
        if updated.parent_id.is_none() {
            self.sync_sidecar(
                updated.disk_path(),
                &updated.recipe,
                updated.stars,
                updated.flag,
                &updated.color_label,
            );
        }
        Ok(updated)
    }

    pub fn redo(&mut self, id: i64) -> Result<PhotoRecord> {
        let p = self.get_photo(id)?;
        let next: Option<(i64, String)> = self
            .conn
            .query_row(
                "SELECT id, recipe FROM history WHERE pid=?1 AND prev=?2 ORDER BY id DESC LIMIT 1",
                params![id, p.cursor],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let Some((next_id, recipe_s)) = next else {
            return Ok(p);
        };
        let target: Recipe = serde_json::from_str(&recipe_s).unwrap_or_default();
        let safe = merge_preserving_locks(&p.recipe, &target, &p.locks);
        let safe_s = serde_json::to_string(&safe)?;
        self.conn.execute(
            "UPDATE photos SET rev=rev+1, recipe=?1, cursor=?2 WHERE id=?3",
            params![safe_s, next_id, id],
        )?;
        let updated = self.get_photo(id)?;
        if updated.parent_id.is_none() {
            self.sync_sidecar(
                updated.disk_path(),
                &updated.recipe,
                updated.stars,
                updated.flag,
                &updated.color_label,
            );
        }
        Ok(updated)
    }

    pub fn toggle_lock(&mut self, id: i64, section: &str) -> Result<PhotoRecord> {
        let p = self.get_photo(id)?;
        let mut locks = p.locks;
        if let Some(pos) = locks.iter().position(|x| x == section) {
            locks.remove(pos);
        } else {
            locks.push(section.to_string());
        }
        let json = serde_json::to_string(&locks)?;
        // Do NOT increment `rev` on lock toggle: `rev` tracks recipe revisions for batch undo & edited thumbs!
        self.conn.execute(
            "UPDATE photos SET locks=?1 WHERE id=?2",
            params![json, id],
        )?;
        self.get_photo(id)
    }

    pub fn set_meta(
        &self,
        id: i64,
        stars: Option<u8>,
        tags: Option<&str>,
        scene: Option<&str>,
        state: Option<&str>,
    ) -> Result<PhotoRecord> {
        self.set_meta_for(id, stars, tags, scene, state, EditActor::User)
    }

    pub fn set_meta_for(
        &self,
        id: i64,
        stars: Option<u8>,
        tags: Option<&str>,
        scene: Option<&str>,
        state: Option<&str>,
        actor: EditActor,
    ) -> Result<PhotoRecord> {
        self.set_meta_checked(id, stars, tags, scene, state, actor, None)
    }

    pub fn set_meta_checked(
        &self,
        id: i64,
        stars: Option<u8>,
        tags: Option<&str>,
        scene: Option<&str>,
        state: Option<&str>,
        actor: EditActor,
        expected: Option<&PhotoRecord>,
    ) -> Result<PhotoRecord> {
        if stars.is_some_and(|x| x > 5) {
            bail!("星级应在 0 至 5 之间");
        }
        if let Some(st) = state {
            if !matches!(st, "" | "已确认" | "跳过") {
                bail!("不支持的照片状态: {st}");
            }
        }
        // One conditional statement prevents partial writes and protection races.
        let tx = self.conn.unchecked_transaction()?;
        let count = tx.execute(
            "UPDATE photos SET stars=COALESCE(?1,stars), tags=COALESCE(?2,tags),
             scene=COALESCE(?3,scene), state=COALESCE(?4,state)
             WHERE id=?5 AND (?6 OR state NOT IN ('已确认','跳过'))
             AND (?7 IS NULL OR (id=?7 AND rev=?8 AND hash=?9))",
            params![
                stars,
                tags,
                scene,
                state,
                id,
                actor == EditActor::User,
                expected.map(|p| p.id),
                expected.map(|p| p.rev),
                expected.map(|p| &p.hash)
            ],
        )?;
        if count != 1 {
            bail!("照片 #{id} 不存在、已更新或受保护，未修改标记或状态");
        }
        let updated = self.get_photo(id)?;
        tx.commit()?;
        if updated.parent_id.is_none() && stars.is_some() {
            self.sync_sidecar(
                updated.disk_path(),
                &updated.recipe,
                updated.stars,
                updated.flag,
                &updated.color_label,
            );
        }
        Ok(updated)
    }

    pub fn set_review(&self, id: i64, review: &str) -> Result<()> {
        self.conn
            .execute("UPDATE photos SET review=?1 WHERE id=?2", params![review, id])?;
        Ok(())
    }

    pub fn save_version(&self, id: i64, label: &str, recipe: &Recipe) -> Result<()> {
        let json = serde_json::to_string(recipe)?;
        let now = chrono::Utc::now().timestamp_millis();
        self.conn.execute(
            "INSERT INTO versions(pid,label,recipe,created) VALUES(?1,?2,?3,?4)",
            params![id, label, json, now],
        )?;
        Ok(())
    }

    pub fn list_versions(&self, id: i64) -> Result<Vec<NamedVersion>> {
        let mut stmt = self
            .conn
            .prepare("SELECT id,label,recipe FROM versions WHERE pid=?1 ORDER BY id DESC")?;
        let rows = stmt
            .query_map([id], |r| {
                let rs: String = r.get(2)?;
                Ok(NamedVersion {
                    id: r.get(0)?,
                    label: r.get(1)?,
                    recipe: serde_json::from_str(&rs).unwrap_or_default(),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Return the most recent AI batch ID persisted in SQLite (survives app restart!).
    pub fn batch_size(&self, batch: &str) -> usize {
        self.conn
            .query_row(
                "SELECT count(*) FROM batch_items WHERE batch_id=? AND dismissed=0",
                [batch],
                |row| row.get(0),
            )
            .unwrap_or_default()
    }

    pub fn latest_batch_id(&self) -> Option<String> {
        self.conn
            .query_row(
                "SELECT batch_id FROM batch_items WHERE dismissed=0 ORDER BY created DESC, rowid DESC LIMIT 1",
                [],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten()
    }

    /// Atomically undo an AI batch inside a single SQLite transaction, preserving locks and protected photos.
    pub fn undo_batch(&mut self, batch_id: &str) -> Result<BatchUndoResult> {
        let now = chrono::Utc::now().timestamp_millis();
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let items: Vec<(i64, String, i64, i64, i64)> = {
            let mut stmt = tx.prepare(
                "SELECT pid, prev_recipe, new_rev, prev_cursor, new_cursor FROM batch_items WHERE batch_id=?1 AND dismissed=0",
            )?;
            let rows = stmt
                .query_map([batch_id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            rows
        };
        let mut restored = 0usize;
        let mut skipped = 0usize;
        let mut restored_pids = Vec::new();

        for (pid, prev_recipe_s, batch_rev, before, after) in items {
            let row_opt: Option<(i64, i64, String, String, String)> = tx
                .query_row(
                    "SELECT rev, cursor, state, recipe, locks FROM photos WHERE id=?1",
                    [pid],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
                )
                .optional()?;
            let Some((cur_rev, cur_cursor, cur_state, cur_recipe_s, locks_s)) = row_opt else {
                skipped += 1;
                continue;
            };
            if cur_rev != batch_rev
                || cur_cursor != after
                || cur_state == "已确认"
                || cur_state == "跳过"
            {
                skipped += 1;
                continue;
            }
            let cur_recipe: Recipe = serde_json::from_str(&cur_recipe_s)?;
            let prev_recipe: Recipe = serde_json::from_str(&prev_recipe_s)?;
            let locks: Vec<String> = serde_json::from_str(&locks_s).unwrap_or_default();
            let safe = merge_preserving_locks(&cur_recipe, &prev_recipe, &locks);
            if safe != prev_recipe {
                skipped += 1;
                continue;
            }
            let next_json = serde_json::to_string(&safe)?;

            tx.execute(
                "INSERT INTO history(pid,prev,label,recipe,batch_id,created) VALUES(?1,?2,?3,?4,NULL,?5)",
                params![pid, cur_cursor, "撤销批次", next_json, now],
            )?;
            let new_cursor = tx.last_insert_rowid();
            tx.execute(
                "UPDATE photos SET rev=?1, recipe=?2, cursor=?3, review='' WHERE id=?4",
                params![cur_rev + 1, next_json, new_cursor, pid],
            )?;
            // Only an exact inverse restores the predecessor's eligibility. A manual
            // change or a partially locked inverse must never bridge this chain.
            if before != 0 {
                tx.execute(
                    "UPDATE batch_items SET new_rev=?, new_cursor=?
                     WHERE pid=? AND new_cursor=? AND dismissed=0 AND batch_id<>?",
                    params![cur_rev + 1, new_cursor, pid, before, batch_id],
                )?;
            }
            tx.execute(
                "DELETE FROM batch_items WHERE batch_id=? AND pid=?",
                params![batch_id, pid],
            )?;
            restored += 1;
            restored_pids.push(pid);
        }
        tx.execute(
            "UPDATE batch_items SET dismissed=1 WHERE batch_id=?1",
            [batch_id],
        )?;
        tx.commit()?;
        for pid in restored_pids {
            if let Ok(p) = self.get_photo(pid) {
                if p.parent_id.is_none() {
                    self.sync_sidecar(p.disk_path(), &p.recipe, p.stars, p.flag, &p.color_label);
                }
            }
        }
        Ok(BatchUndoResult { restored, skipped })
    }

    pub fn list_luts(&self) -> Vec<LutEntry> {
        let Some(raw) = self.get_setting("luts") else {
            return Vec::new();
        };
        serde_json::from_str(&raw).unwrap_or_default()
    }

    pub fn import_lut(&self, src: &Path) -> Result<LutEntry> {
        let ext = src
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let hash = sha256_file(src)?;
        let dest = self.lut_dir.join(format!("{hash}.cube"));
        let title = if matches!(ext.as_str(), "png" | "tif" | "tiff") {
            let (t, size, entries) = crate::image_io::parse_hald_clut_image(src)?;
            if !dest.exists() {
                crate::image_io::write_cube_lut_file(&dest, &t, size, &entries)?;
            }
            t
        } else {
            let parsed = crate::image_io::parse_cube_lut(src)?;
            if !dest.exists() {
                std::fs::copy(src, &dest)?;
            }
            parsed.title
        };
        let mut list = self.list_luts();
        list.retain(|l| l.hash != hash);
        let entry = LutEntry {
            hash,
            name: title,
            path: dest.to_string_lossy().to_string(),
        };
        list.push(entry.clone());
        self.set_setting("luts", &serde_json::to_string(&list)?)?;
        Ok(entry)
    }

    /// Batch import a folder of `.cube` and RawTherapee HaldCLUT `.png`/`.tif` LUTs.
    pub fn import_lut_folder(&self, dir: &Path) -> (usize, usize) {
        let mut ok = 0usize;
        let mut fail = 0usize;
        for entry in WalkDir::new(dir).max_depth(3).into_iter().flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let ext = p
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if matches!(ext.as_str(), "cube" | "png" | "tif" | "tiff") {
                if self.import_lut(p).is_ok() {
                    ok += 1;
                } else {
                    fail += 1;
                }
            }
        }
        (ok, fail)
    }

    pub fn archive(&self, ids: &[i64]) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        let batch = uuid::Uuid::new_v4().to_string();
        for id in ids {
            tx.execute(
                "INSERT OR IGNORE INTO removed(pid,batch) VALUES(?1,?2)",
                params![id, batch],
            )?;
        }
        tx.commit()?;
        Ok(())
    }
    pub fn restore_removed(&self) -> Result<usize> {
        Ok(self.conn.execute(
            "DELETE FROM removed WHERE batch=(SELECT batch FROM removed ORDER BY seq DESC LIMIT 1)",
            [],
        )?)
    }
    pub fn archived_count(&self) -> usize {
        self.conn
            .query_row("SELECT COUNT(*) FROM removed", [], |r| r.get(0))
            .unwrap_or_default()
    }
    pub fn remember_source(&self, key: &str, path: &Path) -> Result<()> {
        if key.starts_with("idx_")
            && !self.conn.query_row(
                "SELECT EXISTS(SELECT 1 FROM fingerprints WHERE cache_key=?)",
                [key],
                |r| r.get::<_, bool>(0),
            )?
        {
            self.conn.execute(
                "INSERT OR IGNORE INTO fingerprints VALUES(?,?)",
                params![key, sha256_file(path)?],
            )?;
        }
        Ok(())
    }

    pub fn mark_visible(
        &self,
        p: &PhotoRecord,
        stars: Option<u8>,
        flag: Option<i8>,
        label: Option<&str>,
    ) -> Result<bool> {
        let tx = self.conn.unchecked_transaction()?;
        let n = tx.execute("UPDATE photos SET stars=COALESCE(?1,stars),flag=COALESCE(?2,flag),color_label=COALESCE(?3,color_label)
            WHERE id=?4 AND rev=?5 AND hash=?6 AND id NOT IN (SELECT pid FROM removed)
            AND (stars<>?1 OR flag<>?2 OR color_label<>?3)",
            params![stars,flag,label,p.id,p.rev,p.hash])?;
        if flag.is_some() {
            tx.execute("DELETE FROM cull_undo WHERE pid=?", [p.id])?;
        }
        let updated = self.get_photo(p.id)?;
        anyhow::ensure!(
            updated.rev == p.rev && updated.hash == p.hash,
            "照片已更新，请重新选择"
        );
        tx.commit()?;
        if n > 0 && updated.parent_id.is_none() {
            self.sync_sidecar(
                updated.disk_path(),
                &updated.recipe,
                updated.stars,
                updated.flag,
                &updated.color_label,
            );
        }
        Ok(n > 0)
    }

    #[cfg(test)]
    pub fn set_flag(&self, id: i64, flag: i8) -> Result<PhotoRecord> {
        self.conn
            .execute("DELETE FROM cull_undo WHERE pid=?", [id])?;
        let f = flag.clamp(-1, 1) as i64;
        self.conn
            .execute("UPDATE photos SET flag=?1 WHERE id=?2", params![f, id])?;
        let p = self.get_photo(id)?;
        if p.parent_id.is_none() {
            self.sync_sidecar(p.disk_path(), &p.recipe, p.stars, p.flag, &p.color_label);
        }
        Ok(p)
    }

    #[cfg(test)]
    pub fn set_color_label(&self, id: i64, label: &str) -> Result<PhotoRecord> {
        if !matches!(label, "" | "red" | "yellow" | "green" | "blue" | "purple") {
            bail!("不支持的颜色标签: {label}");
        }
        self.conn.execute(
            "UPDATE photos SET color_label=?1 WHERE id=?2",
            params![label, id],
        )?;
        let p = self.get_photo(id)?;
        if p.parent_id.is_none() {
            self.sync_sidecar(p.disk_path(), &p.recipe, p.stars, p.flag, &p.color_label);
        }
        Ok(p)
    }

    pub fn suggest_cull(
        &self,
        photo: &PhotoRecord,
        score: f32,
        note: &str,
        flag: i8,
    ) -> Result<()> {
        let label = match flag {
            1 => "建议留用",
            -1 => "建议淘汰",
            _ => "建议复核",
        };
        let tx = self.conn.unchecked_transaction()?;
        let id = photo.id;
        let changed = tx.execute(
            "UPDATE photos SET cull_score=?,cull_note=? WHERE id=? AND hash=? AND rev=?",
            params![
                score,
                format!("{label} · {note}"),
                id,
                photo.hash,
                photo.rev
            ],
        )?;
        anyhow::ensure!(changed == 1, "选片期间照片 #{id} 已变更，请重新分析");
        tx.execute(
            "INSERT OR REPLACE INTO suggestions SELECT id,?1,hash FROM photos WHERE id=?2",
            params![flag, id],
        )?;
        tx.commit()?;
        Ok(())
    }
    pub fn apply_suggestions(&self, visible: Option<&[i64]>) -> Result<usize> {
        let tx = self.conn.unchecked_transaction()?;
        let mut ids = Vec::new();
        if let Some(list) = visible {
            let mut update=tx.prepare("UPDATE photos SET flag=(SELECT flag FROM suggestions WHERE pid=id) WHERE id=?1 AND flag=0 AND stars=0 AND state NOT IN ('已确认','跳过') AND id NOT IN (SELECT pid FROM removed) AND EXISTS(SELECT 1 FROM suggestions WHERE pid=id AND source=hash AND flag!=0)")?;
            for id in list {
                if update.execute([id])? > 0 {
                    if ids.is_empty() {
                        tx.execute("DELETE FROM cull_undo", [])?;
                    }
                    tx.execute(
                        "INSERT INTO cull_undo SELECT id,flag FROM photos WHERE id=?",
                        [id],
                    )?;
                    ids.push(*id);
                }
            }
        } else {
            ids=tx.prepare("SELECT pid FROM cull_undo JOIN photos ON pid=id WHERE photos.flag=cull_undo.flag AND state NOT IN ('已确认','跳过')")?.query_map([],|r|r.get(0))?.collect::<rusqlite::Result<_>>()?;
            for id in &ids {
                tx.execute("UPDATE photos SET flag=0 WHERE id=?", [id])?;
            }
            tx.execute("DELETE FROM cull_undo", [])?;
        }
        tx.commit()?;
        for id in &ids {
            if let Ok(p) = self.get_photo(*id) {
                if p.parent_id.is_none() {
                    self.sync_sidecar(p.disk_path(), &p.recipe, p.stars, p.flag, &p.color_label);
                }
            }
        }
        Ok(ids.len())
    }

    #[cfg(test)]
    pub fn set_cull_info(
        &self,
        id: i64,
        score: f32,
        note: &str,
        flag_opt: Option<i8>,
    ) -> Result<()> {
        // Respect protected (`已确认` / `跳过`) photos: record score/note without overwriting their flag!
        let cur = self.get_photo(id)?;
        let is_protected = cur.state == "已确认" || cur.state == "跳过";
        if let Some(f) = flag_opt.filter(|_| !is_protected) {
            self.conn.execute(
                "UPDATE photos SET cull_score=?1, cull_note=?2, flag=?3 WHERE id=?4",
                params![score as f64, note, f.clamp(-1, 1) as i64, id],
            )?;
            if let Ok(updated) = self.get_photo(id) {
                if updated.parent_id.is_none() {
                    self.sync_sidecar(
                        updated.disk_path(),
                        &updated.recipe,
                        updated.stars,
                        updated.flag,
                        &updated.color_label,
                    );
                }
            }
        } else {
            self.conn.execute(
                "UPDATE photos SET cull_score=?1, cull_note=?2 WHERE id=?3",
                params![score as f64, note, id],
            )?;
        }
        Ok(())
    }

    pub fn set_embed(&self, photo: &PhotoRecord, embed: &[f32]) -> Result<()> {
        let s = serde_json::to_string(embed)?;
        let n = self.conn.execute(
            "UPDATE photos SET embed=? WHERE id=? AND hash=? AND rev=?",
            params![s, photo.id, photo.hash, photo.rev],
        )?;
        anyhow::ensure!(n == 1, "索引期间照片已变更，请重新分析");
        Ok(())
    }

    /// Create a non-destructive Virtual Copy sharing the same disk source file.
    pub fn create_virtual_copy(&self, source_id: i64, copy_name: &str) -> Result<PhotoRecord> {
        let src = self.get_photo(source_id)?;
        let root_id = src.parent_id.unwrap_or(src.id);
        let disk = src.disk_path().to_string_lossy().to_string();
        let vc_path = format!("{disk}#vc_{}", &uuid::Uuid::new_v4().to_string()[..8]);
        let label = if copy_name.trim().is_empty() {
            "虚拟副本".to_string()
        } else {
            copy_name.trim().to_string()
        };
        let display_name = format!("{} [{}]", src.name.split(" [").next().unwrap_or(&src.name), label);
        let recipe_s = serde_json::to_string(&src.recipe)?;
        let meta_s = serde_json::to_string(&src.meta)?;
        let embed_s = serde_json::to_string(&src.embed)?;
        self.conn.execute(
            "INSERT INTO photos(path,name,folder,hash,size,mtime,width,height,raw,stars,flag,color_label,tags,scene,state,recipe,locks,meta,embed,parent_id,copy_name,rev)
             VALUES(?1,?2,?3,?4,0,?5,?6,?7,?8,?9,?10,?11,?12,?13,'',?14,'[]',?15,?16,?17,?18,1)",
            params![
                vc_path,
                display_name,
                src.folder,
                src.hash,
                src.mtime,
                src.width as i64,
                src.height as i64,
                i64::from(src.raw),
                src.stars as i64,
                src.flag as i64,
                src.color_label,
                src.tags,
                src.scene,
                recipe_s,
                meta_s,
                embed_s,
                root_id,
                label
            ],
        )?;
        let new_id = self.conn.last_insert_rowid();
        // Seed baseline history row for the virtual copy so first Undo restores its copied recipe instead of wiping to default!
        if src.recipe != Recipe::default() {
            let now = chrono::Utc::now().timestamp_millis();
            if self
                .conn
                .execute(
                    "INSERT INTO history(pid,prev,label,recipe,batch_id,created) VALUES(?1,0,'虚拟副本初始配方',?2,NULL,?3)",
                    params![new_id, recipe_s, now],
                )
                .is_ok()
            {
                let base_cursor = self.conn.last_insert_rowid();
                let _ = self.conn.execute(
                    "UPDATE photos SET cursor=?1 WHERE id=?2",
                    params![base_cursor, new_id],
                );
            }
        }
        self.get_photo(new_id)
    }

    /// Relink all photos (and their virtual copies) from a moved/renamed folder to `new_folder`.
    // Historical plans can refer to the original import key after a verified
    // relink. Never equate two keys based only on their path or file name.
    pub fn matches_source(&self, row: &PhotoRecord, key: &str) -> bool {
        row.hash == key
            || (!row.hash.starts_with("idx_")
                && self
                    .conn
                    .query_row(
                        "SELECT EXISTS(SELECT 1 FROM fingerprints WHERE cache_key=? AND digest=?)",
                        params![key, row.hash],
                        |r| r.get::<_, bool>(0),
                    )
                    .unwrap_or(false))
    }

    pub fn verify_source(&self, row: &PhotoRecord) -> Result<()> {
        let current = self.get_photo(row.id)?;
        anyhow::ensure!(
            current.hash == row.hash && current.path == row.path && current.rev == row.rev,
            "{} 已变更，请重新选择",
            row.name
        );
        import::verify_disk(row)
    }

    pub fn relink_folder(&self, old_folder: &str, new_folder: &Path) -> Result<usize> {
        let norm_new = normalize_catalog_path(new_folder);
        let new_folder_s = norm_new.to_string_lossy().to_string();
        let tx = self.conn.unchecked_transaction()?;
        let photos: Vec<_> = tx
            .prepare(&format!(
                "SELECT {} FROM photos WHERE folder=? COLLATE NOCASE",
                Self::SELECT_COLS
            ))?
            .query_map([old_folder], Self::map_row)?
            .collect::<rusqlite::Result<_>>()?;
        let mut updated = 0usize;
        for p in photos {
            if !p.folder.eq_ignore_ascii_case(old_folder) {
                continue;
            }
            let file_name = p
                .disk_path()
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&p.name);
            let candidate = norm_new.join(file_name);
            if !candidate.exists() {
                continue;
            }
            let digest = sha256_file(&candidate)?;
            let expected = if p.hash.starts_with("idx_") {
                if p.disk_path().is_file() {
                    sha256_file(p.disk_path())?
                } else {
                    self.conn
                        .query_row(
                            "SELECT digest FROM fingerprints WHERE cache_key=?",
                            [&p.hash],
                            |r| r.get(0),
                        )
                        .optional()?
                        .context("原片离线且缺少内容指纹，请先在原目录打开原片建立指纹")?
                }
            } else {
                p.hash.clone()
            };
            if expected != digest {
                bail!("同名文件内容不符 · {}，未更改目录", p.name);
            }
            if p.hash.starts_with("idx_") {
                tx.execute(
                    "INSERT OR IGNORE INTO fingerprints VALUES(?,?)",
                    params![p.hash, digest],
                )?;
                let known: String = tx.query_row(
                    "SELECT digest FROM fingerprints WHERE cache_key=?",
                    [&p.hash],
                    |r| r.get(0),
                )?;
                anyhow::ensure!(known == digest, "原片内容已变化，请重新扫描");
            }
            let meta = candidate.metadata()?;
            let mtime = meta
                .modified()?
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs() as i64;
            let new_path = match p.path.split_once("#vc_") {
                Some((_, suffix)) => format!("{}#vc_{suffix}", candidate.to_string_lossy()),
                None => candidate.to_string_lossy().to_string(),
            };
            tx.execute(
                "UPDATE sync_errors SET path=? WHERE path=?",
                params![new_path, p.path],
            )?;
            updated += tx.execute(
                "UPDATE photos SET path=?,folder=?,hash=?,size=?,mtime=?,issue='' WHERE id=?",
                params![new_path, new_folder_s, digest, meta.len(), mtime, p.id],
            )?;
        }
        if updated == 0 {
            bail!("新目录中没有可验证的原片");
        }
        tx.commit()?;
        Ok(updated)
    }

    pub fn list_presets(&self) -> Vec<PresetRecord> {
        let mut out: Vec<PresetRecord> = crate::recipe::builtin_presets()
            .iter()
            .enumerate()
            .map(|(i, p)| PresetRecord {
                id: -(i as i64 + 1),
                category: p.category.clone(),
                name: p.name.clone(),
                description: p.subtitle.clone(),
                swatch: p.swatch,
                recipe: p.recipe.clone(),
                builtin: true,
            })
            .collect();
        if let Ok(mut stmt) = self
            .conn
            .prepare("SELECT id,name,description,recipe,category FROM presets ORDER BY id DESC")
        {
            if let Ok(rows) = stmt.query_map([], |r| {
                let rs: String = r.get(3)?;
                let recipe: Recipe = serde_json::from_str(&rs).unwrap_or_default();
                let swatch = crate::recipe::compute_recipe_swatch(&recipe);
                let cat: String = r.get(4).unwrap_or_else(|_| "我的".into());
                Ok(PresetRecord {
                    id: r.get(0)?,
                    category: if cat.is_empty() { "我的".into() } else { cat },
                    name: r.get(1)?,
                    description: r.get(2)?,
                    swatch,
                    recipe,
                    builtin: false,
                })
            }) {
                for row in rows.flatten() {
                    out.push(row);
                }
            }
        }
        out
    }

    pub fn save_preset_with_category(
        &self,
        category: &str,
        name: &str,
        description: &str,
        recipe: &Recipe,
    ) -> Result<i64> {
        let clean = name.trim();
        if clean.is_empty() {
            bail!("预设名称不能为空");
        }
        let mut clean_recipe = recipe.clone();
        clean_recipe.geometry = Default::default();
        clean_recipe.spots.clear();
        clean_recipe.inpaint_strokes.clear();
        let json = serde_json::to_string(&clean_recipe)?;
        let now = chrono::Utc::now().timestamp_millis();
        self.conn.execute(
            "INSERT INTO presets(name,description,recipe,category,created) VALUES(?1,?2,?3,?4,?5)",
            params![clean, description.trim(), json, category.trim(), now],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Import an Adobe Lightroom / Camera Raw `.xmp` preset file directly into the user's preset library.
    pub fn import_xmp_preset(&self, path: &Path) -> Result<i64> {
        let xml = std::fs::read_to_string(path)
            .with_context(|| format!("无法读取 .xmp 预设: {}", path.display()))?;
        let fallback = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("XMP 预设");
        let (name, recipe) = crate::recipe::parse_lightroom_xmp(&xml, fallback)?;
        self.save_preset_with_category("我的", &name, "Lightroom XMP 导入", &recipe)
    }

    pub fn delete_preset(&self, id: i64) -> Result<()> {
        if id > 0 {
            self.conn.execute("DELETE FROM presets WHERE id=?1", [id])?;
        }
        Ok(())
    }

    pub fn load_taste_profile(&self) -> TasteProfile {
        self.get_setting("taste_profile")
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save_taste_profile(&self, prof: &TasteProfile) -> Result<()> {
        self.set_setting("taste_profile", &serde_json::to_string(prof)?)
    }

    pub fn clear_taste_profile(&self) -> Result<()> {
        self.del_setting("taste_profile")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};

    #[test]
    fn catalog_scan_history_locks_undo_redo_and_batch_undo() {
        let tmp = std::env::temp_dir().join(format!("pl-cat-{}", uuid::Uuid::new_v4()));
        let photo_dir = tmp.join("Trip");
        std::fs::create_dir_all(&photo_dir).unwrap();
        let img = RgbaImage::from_pixel(64, 48, Rgba([100, 120, 140, 255]));
        img.save(photo_dir.join("a.png")).unwrap();
        img.save(photo_dir.join("b.png")).unwrap();

        let mut cat = Catalog::open(tmp.join("db")).unwrap();
        let (added, failed) = cat.import_path(&photo_dir).unwrap();
        assert_eq!((added, failed), (2, 0));
        let list = cat.list_photos().unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!((list[0].width, list[0].height), (0, 0));
        assert_eq!(std::fs::read_dir(&cat.thumb_dir).unwrap().count(), 0);

        let mut r1 = Recipe::default();
        r1.tone.exposure = 0.6;
        let saved = cat.save_recipe(list[0].id, 0, &r1, "提亮", Some("b1")).unwrap();
        assert_eq!(saved.rev, 1);
        let _ = cat.save_recipe(list[1].id, 0, &r1, "提亮", Some("b1")).unwrap();
        assert_eq!(cat.latest_batch_id().as_deref(), Some("b1"));

        // Confirm photo 1 so batch undo protects it
        cat.set_meta(list[1].id, None, None, None, Some("已确认")).unwrap();
        let res = cat.undo_batch("b1").unwrap();
        assert_eq!(res.restored, 1);
        assert_eq!(res.skipped, 1);
        assert_eq!(cat.get_photo(list[0].id).unwrap().recipe.tone.exposure, 0.0);
        assert_eq!(cat.get_photo(list[1].id).unwrap().recipe.tone.exposure, 0.6);

        // Lock tone on photo 0 and verify undo respects lock!
        cat.toggle_lock(list[0].id, "tone").unwrap();
        let undone_locked = cat.undo(list[0].id).unwrap();
        assert_eq!(undone_locked.recipe.tone.exposure, 0.0);

        // Unlock tone and verify undo/redo works
        cat.toggle_lock(list[0].id, "tone").unwrap();
        let redone = cat.redo(list[0].id).unwrap();
        assert_eq!(redone.recipe.tone.exposure, 0.0);

        // Verify .plab.json sidecar was persisted alongside source image
        let sidecar = photo_dir.join("a.png.plab.json");
        assert!(sidecar.exists(), "Sidecar .plab.json must be synced on save");

        // Verify Flag, Color Label, Virtual Copy, Preset CRUD, and TasteProfile learning
        cat.set_flag(list[0].id, 1).unwrap();
        cat.set_color_label(list[0].id, "blue").unwrap();
        let p0 = cat.get_photo(list[0].id).unwrap();
        assert_eq!(p0.flag, 1);
        assert_eq!(p0.color_label, "blue");

        let vc = cat.create_virtual_copy(list[0].id, "黑白版").unwrap();
        assert_eq!(vc.parent_id, Some(list[0].id));
        assert_eq!(vc.disk_path(), p0.disk_path());

        let preset_id = cat.save_preset_with_category("我的", "我的测试预设", "desc", &r1).unwrap();
        let presets = cat.list_presets();
        assert!(presets.iter().any(|p| p.id == preset_id && p.name == "我的测试预设"));
        cat.delete_preset(preset_id).unwrap();

        let mut tp = TasteProfile::default();
        let mut r_user = r1.clone();
        r_user.tone.exposure = 0.85;
        r_user.wb.temp = 5800.0;
        tp.record_delta(&r1, &r_user);
        cat.save_taste_profile(&tp).unwrap();
        let loaded_tp = cat.load_taste_profile();
        assert_eq!(loaded_tp.samples, 1);
        assert!(loaded_tp.exposure_bias > 0.0);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn ai_protection_lock_rev_invariance_deferred_embed_and_scene_taste_work() {
        let tmp = std::env::temp_dir().join(format!("pl-cat2-{}", uuid::Uuid::new_v4()));
        let photo_dir = tmp.join("Portraits");
        std::fs::create_dir_all(&photo_dir).unwrap();
        let img = RgbaImage::from_pixel(48, 48, Rgba([220, 175, 145, 255]));
        img.save(photo_dir.join("p1.png")).unwrap();

        let mut cat = Catalog::open(tmp.join("db")).unwrap();
        cat.import_path(&photo_dir).unwrap();
        let p = cat.list_photos().unwrap().into_iter().next().unwrap();
        assert!(p.embed.is_empty(), "indexing must not run vision analysis");

        // AI saves recipe in batch "b_ai"
        let mut r_ai = Recipe::default();
        r_ai.tone.exposure = 0.4;
        let saved = cat
            .save_recipe_for(p.id, p.rev, &r_ai, "AI 提亮", Some("b_ai"), EditActor::Ai)
            .unwrap();
        assert_eq!(saved.rev, 1);

        // Toggling a lock must NOT increment rev (so undo_batch stays intact!)
        let locked = cat.toggle_lock(p.id, "color").unwrap();
        assert_eq!(locked.rev, 1, "toggle_lock must not bump rev");
        let ures = cat.undo_batch("b_ai").unwrap();
        assert_eq!(ures.restored, 1, "undo_batch must still restore after toggle_lock");

        // Mark photo "已确认" -> EditActor::Ai must be rejected on both recipe and meta, and cull keeps flag!
        cat.set_flag(p.id, 1).unwrap();
        cat.set_meta(p.id, Some(5), None, None, Some("已确认")).unwrap();
        let confirmed = cat.get_photo(p.id).unwrap();
        assert!(
            cat.save_recipe_for(p.id, confirmed.rev, &r_ai, "AI overwrite", None, EditActor::Ai)
                .is_err(),
            "AI must be blocked from editing confirmed photo"
        );
        assert!(
            cat.set_meta_for(p.id, Some(1), None, None, Some(""), EditActor::Ai)
                .is_err(),
            "AI must be blocked from altering meta/state of confirmed photo"
        );
        cat.set_cull_info(p.id, 42.0, "test", Some(-1)).unwrap();
        assert_eq!(
            cat.get_photo(p.id).unwrap().flag,
            1,
            "set_cull_info must never overwrite flag on confirmed photo"
        );

        // Scene-bucketed TasteProfile: stays silent below 3 samples, activates at >=3, clamps extreme outliers
        let mut tp = TasteProfile::default();
        let base_r = Recipe::default();
        let mut extreme = Recipe::default();
        extreme.tone.exposure = 3.0; // outlier should be Winsorized to <= 0.60
        tp.record_delta_for_scene("portrait", &base_r, &extreme);
        tp.record_delta_for_scene("portrait", &base_r, &extreme);
        assert!(
            tp.prompt_summary_for_scene("portrait").is_empty(),
            "TasteProfile must wait for >= 3 samples before injecting prompt bias"
        );
        tp.record_delta_for_scene("portrait", &base_r, &extreme);
        assert!(
            !tp.prompt_summary_for_scene("portrait").is_empty(),
            "TasteProfile must activate at 3 portrait samples"
        );
        assert!(
            tp.prompt_summary_for_scene("landscape").is_empty(),
            "Portrait taste must not leak into landscape bucket"
        );
        assert!(
            tp.scenes["portrait"].exposure_bias <= 0.65,
            "Winsorization must prevent outlier blowup"
        );
        // Exercise global prompt_summary cleanly as well
        assert!(!tp.prompt_summary().is_empty());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}

#[cfg(test)]
mod regressions;
