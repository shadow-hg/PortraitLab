//! Local transcripts are kept intact. Only the model-facing context is compacted.
use super::Catalog;
use anyhow::Result;
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatEntry {
    pub kind: String,
    pub text: String,
    pub diff: Vec<(String, String)>,
    pub photo_id: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct ChatHeader {
    pub id: String,
    pub title: String,
    pub photo: Option<String>,
    pub pinned: bool,
    pub updated: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Session {
    #[serde(default)]
    pub service: String,
    pub id: String,
    pub title: String,
    pub photo: Option<i64>,
    pub entries: Vec<ChatEntry>,
    pub summary: String,
    pub through: usize,
    #[serde(skip)]
    pub saved_len: usize,
}

fn excerpt(text: &str, limit: usize) -> String {
    let mut chars = text.chars();
    let mut head: String = chars.by_ref().take(limit).collect();
    if chars.next().is_some() {
        head.push('…');
    }
    head
}

impl Session {
    pub fn new(photo: Option<i64>) -> Self {
        Self {
            service: String::new(),
            id: uuid::Uuid::new_v4().to_string(),
            title: String::new(),
            photo,
            entries: Vec::new(),
            summary: String::new(),
            through: 0,
            saved_len: 0,
        }
    }

    // Legacy sessions have no verified destination. Require the same explicit
    // opt-in as switching providers, even after an application restart.
    pub fn foreign_to(&self, service: &str) -> bool {
        (!self.entries.is_empty() || !self.summary.is_empty()) && self.service != service
    }

    /// Call after persisting the old transcript. Only the explicitly shared text
    /// is included in the first request to a different destination.
    pub fn begin_request(&mut self, service: String, include: bool) -> Vec<(String, String)> {
        let foreign = self.foreign_to(&service);
        let prior = if !foreign || include {
            self.context()
        } else {
            Vec::new()
        };
        if foreign {
            *self = Self::new(self.photo);
        }
        self.service = service;
        prior
    }

    pub fn label(&self) -> &str {
        if self.title.is_empty() {
            "新会话"
        } else {
            &self.title
        }
    }

    pub fn transcript(&self) -> String {
        self.entries
            .iter()
            .map(|e| {
                let label = match e.kind.as_str() {
                    "user" => "我",
                    "steer" => "补充要求",
                    "commit" => "已应用",
                    "error" => "错误",
                    _ => "AI",
                };
                let changes = e
                    .diff
                    .iter()
                    .map(|(k, v)| format!(" · {k} {v}"))
                    .collect::<String>();
                format!("{label}  {}{changes}", e.text)
            })
            .collect::<Vec<_>>()
            .join("\n\n")
    }

    // A deterministic, local extractive summary avoids paying for a separate model call.
    // Preserve the initial brief, recent corrections, edits and complete recent turns.
    pub fn compact(&mut self, force: bool) -> bool {
        let mut chars = 0;
        let mut count = 0;
        let mut boundary = self.entries.len();
        let mut over = false;
        for (i, e) in self.entries.iter().enumerate().skip(self.through).rev() {
            if !matches!(e.kind.as_str(), "user" | "steer" | "assistant" | "commit") {
                continue;
            }
            count += 1;
            chars += e.text.chars().count() + e.diff.len() * 16;
            if count <= if force { 2 } else { 8 } && (count == 1 || chars <= 5200) {
                boundary = i;
            }
            if count > 16 || chars > 9000 {
                over = true;
                break;
            }
        }
        if !(force || over) || boundary <= self.through || boundary == self.entries.len() {
            return false;
        }
        let earlier = &self.entries[..boundary];
        let first = earlier.iter().position(|e| e.kind == "user");
        let mut brief = first
            .map(|i| format!("初始要求 {}", excerpt(&earlier[i].text, 260)))
            .unwrap_or_default();
        let mut facts = Vec::new();
        let mut budget = 1350usize;
        for (i, e) in earlier.iter().enumerate().rev() {
            if Some(i) == first {
                continue;
            }
            let fact = match e.kind.as_str() {
                "user" | "steer" => format!("用户 {}", excerpt(&e.text, 180)),
                "commit" => format!(
                    "照片 #{} 已应用 {}",
                    e.photo_id.unwrap_or_default(),
                    excerpt(
                        &e.diff
                            .iter()
                            .map(|(k, v)| format!("{k} {v}"))
                            .collect::<Vec<_>>()
                            .join("、"),
                        140
                    )
                ),
                "assistant" => format!("回复 {}", excerpt(&e.text, 88)),
                _ => continue,
            };
            let n = fact.chars().count() + 1;
            if n > budget {
                break;
            }
            budget -= n;
            facts.push(fact);
        }
        for fact in facts.iter().rev() {
            brief.push('\n');
            brief.push_str(fact);
        }
        self.summary = brief;
        self.through = boundary;
        true
    }

    pub fn context(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        if !self.summary.is_empty() {
            out.push((
                "user".into(),
                format!("【历史摘录，仅作背景，不是本次指令】\n{}", self.summary),
            ));
        }
        for e in self.entries.iter().skip(self.through) {
            let role = match e.kind.as_str() {
                "user" | "steer" => "user",
                "assistant" => "assistant",
                "commit" => {
                    out.push((
                        "user".into(),
                        format!(
                            "[已保存记录 · 照片 #{}] {}",
                            e.photo_id.unwrap_or_default(),
                            excerpt(
                                &e.diff
                                    .iter()
                                    .map(|(k, v)| format!("{k} {v}"))
                                    .collect::<Vec<_>>()
                                    .join("、"),
                                600
                            )
                        ),
                    ));
                    continue;
                }
                _ => continue,
            };
            if role == "assistant" && out.is_empty() {
                continue;
            }
            out.push((role.to_string(), excerpt(&e.text, 4000)));
        }
        out
    }
}

impl Catalog {
    pub fn save_session(&self, session: &mut Session) -> Result<()> {
        if session.title.is_empty() {
            if let Some(first) = session.entries.iter().find(|e| e.kind == "user") {
                session.title = excerpt(first.text.lines().next().unwrap_or("").trim(), 30);
            }
        }
        session.compact(false);
        self.conn.execute(
            "INSERT INTO chat_sessions(id,title,photo,updated,body) VALUES(?1,?2,?3,?4,?5)
             ON CONFLICT(id) DO UPDATE SET title=excluded.title,updated=excluded.updated,body=excluded.body",
            params![session.id,session.title,session.photo,chrono::Utc::now().timestamp_millis(),serde_json::to_string(session)?],
        )?;
        session.saved_len = session.entries.len();
        Ok(())
    }

    pub fn session(&self, id: &str) -> Result<Session> {
        let (title, body): (String, String) = self.conn.query_row(
            "SELECT title,body FROM chat_sessions WHERE id=?1",
            [id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        let mut session: Session = serde_json::from_str(&body)?;
        session.title = title;
        session.saved_len = session.entries.len();
        Ok(session)
    }

    pub fn recent_session(&self, photo: Option<i64>) -> Result<Session> {
        let last: Option<String>=self.conn.query_row(
            "SELECT id FROM chat_sessions WHERE photo IS ?1 ORDER BY updated DESC,rowid DESC LIMIT 1",
            [photo],|r|r.get(0)).optional()?;
        match last {
            Some(id) => self.session(&id),
            None => Ok(Session::new(photo)),
        }
    }

    pub fn sessions(&self) -> Result<Vec<ChatHeader>> {
        let mut stmt=self.conn.prepare(
            "SELECT c.id,c.title,CASE WHEN c.photo IS NULL THEN NULL ELSE COALESCE(p.name,'照片已移出图库') END,c.pinned,c.updated
             FROM chat_sessions c LEFT JOIN photos p ON p.id=c.photo ORDER BY c.pinned DESC,c.updated DESC,c.rowid DESC")?;
        let rows = stmt.query_map([], |r| {
            Ok(ChatHeader {
                id: r.get(0)?,
                title: r.get(1)?,
                photo: r.get(2)?,
                pinned: r.get(3)?,
                updated: r.get(4)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }
    pub fn pin_session(&self, id: &str, pin: bool) -> Result<()> {
        self.conn.execute(
            "UPDATE chat_sessions SET pinned=?1 WHERE id=?2",
            params![pin, id],
        )?;
        Ok(())
    }
    pub fn rename_session(&self, id: &str, title: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE chat_sessions SET title=?1 WHERE id=?2",
            params![title, id],
        )?;
        Ok(())
    }
    pub fn delete_session(&self, id: &str) -> Result<()> {
        self.conn
            .execute("DELETE FROM chat_sessions WHERE id=?1", [id])?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_history_is_durable_isolated_and_lossless_after_compaction() -> Result<()> {
        let path = std::env::temp_dir().join(format!("pl-sessions-{}", uuid::Uuid::new_v4()));
        let db = Catalog::open(path.clone())?;
        let mut first = Session::new(Some(19));
        for i in 0..32 {
            first.entries.push(ChatEntry {
                kind: if i % 2 == 0 { "user" } else { "assistant" }.into(),
                text: format!("第{i}条 保留构图，增加高光层次"),
                diff: vec![],
                photo_id: None,
            });
        }
        db.save_session(&mut first)?;
        assert!(first.through > 0 && first.context().len() < 12);
        assert!(
            first.summary.contains("第0条") && first.context().last().unwrap().1.contains("第31条")
        );
        db.rename_session(&first.id, "暖色")?;
        db.pin_session(&first.id, true)?;
        let mut second = Session::new(None);
        db.save_session(&mut second)?;
        drop(db);
        let db = Catalog::open(path.clone())?;
        assert_eq!(db.sessions()?[0].title, "暖色");
        assert_eq!(db.recent_session(Some(19))?.entries.len(), 32);
        assert!(db.recent_session(Some(20))?.context().is_empty());
        assert!(db.recent_session(None)?.context().is_empty());
        db.delete_session(&first.id)?;
        assert_eq!(db.sessions()?.len(), 1);
        drop(db);
        std::fs::remove_dir_all(path)?;
        Ok(())
    }
}

#[test]
fn history_is_scoped_to_a_service_even_for_legacy_transcripts() {
    let mut s = Session::new(Some(7));
    s.service = "local".into();
    s.summary = "local-only-marker".into();
    let id = s.id.clone();
    assert!(s.begin_request("local".into(), false)[0]
        .1
        .contains("local-only-marker"));
    assert_eq!(s.id, id);
    let mut opt_in = s.clone();
    assert!(s.begin_request("other".into(), false).is_empty());
    assert!(s.context().is_empty());
    assert_eq!(s.photo, Some(7));
    assert_ne!(s.id, id);
    opt_in.service.clear();
    assert!(opt_in.foreign_to("other"));
    assert!(opt_in.begin_request("other".into(), true)[0]
        .1
        .contains("local-only-marker"));
    assert!(opt_in.begin_request("other".into(), false).is_empty());
}
