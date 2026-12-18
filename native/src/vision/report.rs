//! Execution results belong to one AI request. Cloned preview packs share
//! the log, while ordinary UI edits, downloads and other requests do not.
use super::OnnxPackStatus;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

#[derive(Debug, Default)]
pub struct Runs {
    counts: BTreeMap<String, [u32; 2]>,
    removal: Option<Value>,
}
pub type RunLog = Arc<Mutex<Runs>>;

impl OnnxPackStatus {
    pub fn for_task(root: &std::path::Path) -> Self {
        let mut pack = Self::scan(root);
        pack.runs = Some(Default::default());
        pack
    }

    pub fn for_delivery(&self) -> Self {
        Self {
            runs: Some(Default::default()),
            ..self.clone()
        }
    }

    /// A loaded DLL or a successful session is not enough. Verify that the
    /// required maps made it to the renderer, including postprocessing.
    pub fn record_delivery_maps(&self, recipe: &crate::recipe::Recipe, vm: &super::VisionMaps) {
        if self.runs.is_none() {
            return;
        }
        let requested = Self {
            runtime_dll_found: true,
            portrait: true,
            clothes: true,
            depth_model: true,
            seg_model: true,
            ..Default::default()
        }
        .for_edit(recipe, false);
        for (needed, available, label) in [
            (requested.portrait, vm.stats.parsed, "人像"),
            (requested.depth_model, vm.depth_estimated, "深度"),
            (requested.clothes, vm.clothes_parsed, "衣物"),
            (requested.seg_model, vm.segmented, "主体"),
        ] {
            if needed {
                self.record_run(label, available);
            }
        }
    }

    pub fn delivery_warning(&self) -> Option<String> {
        let results = self.take_runs()?;
        let mut missing = Vec::new();
        for key in ["人像", "深度", "衣物", "主体"] {
            if results[key]["failed"].as_u64().unwrap_or(0) != 0 {
                missing.push(key);
            }
        }
        if results["removal"]["method"] == "builtin" {
            missing.push("消除");
        }
        (!missing.is_empty())
            .then(|| format!("{}模型未生效，已使用基础效果或跳过", missing.join("、")))
    }

    pub fn inventory(&self) -> Value {
        let uses = [
            (
                "face_id、磨皮、肤色与五官精修",
                "基础肤色蒙版，不做分人和五官处理",
            ),
            ("fabric 衣物平整", "跳过衣物调整"),
            (
                "subject / background 主体和背景蒙版",
                "内置主体估计或手动区域",
            ),
            (
                "depth_near / depth_far、lens_blur、depth_haze",
                "内置景深估计",
            ),
            (
                "remove_object 局部消除",
                "内置局部填补，复杂背景建议安装模型",
            ),
        ];
        let models = crate::models::BUNDLES.iter().enumerate().map(|(i,b)| {
            let installed = self.installed(i);
            let custom=b.files.iter().any(|a|self.custom.iter().any(|n|n==a.name));
            let state=if !installed {"missing"} else if !self.runtime_dll_found {"no_runtime"}
                else if custom {"unverified"} else {"ready"};
            let keys=b.files.iter().map(|a|a.name.trim_end_matches(".onnx")).collect::<Vec<_>>();
            json!({"id":keys.join("+"),"name":b.title,"state":state,"use":uses[i].0,"fallback":uses[i].1})
        }).collect::<Vec<_>>();
        json!({"runtimeReady":self.runtime_dll_found,"runtimeSource":if self.custom_runtime{"custom"}else if self.runtime_dll_found{"verified"}else{"missing"},"models":models})
    }

    pub(super) fn record_run(&self, name: &str, ok: bool) {
        if let Some(log) = &self.runs {
            let mut log = log.lock().unwrap_or_else(|e| e.into_inner());
            let key = name.trim_end_matches(".onnx").to_owned();
            log.counts.entry(key).or_default()[usize::from(!ok)] += 1;
        }
    }

    pub(super) fn record_removal(
        &self,
        used_model: bool,
        mask: &[bool],
        before: impl Fn(usize, usize) -> f32,
        after: &[[f32; 3]],
    ) {
        let Some(log) = &self.runs else { return };
        let mut changed = 0usize;
        let mut pixels = 0usize;
        for (i, &inside) in mask.iter().enumerate() {
            if inside {
                pixels += 1;
                if (0..3).any(|c| (before(i, c) - after[i][c]).abs() > 0.001) {
                    changed += 1;
                }
            }
        }
        let mut log = log.lock().unwrap_or_else(|e| e.into_inner());
        // The preview may also render an older "before" with its own mask.
        log.removal.get_or_insert_with(|| {
            json!({
                "method":if used_model {"lama"} else {"builtin"},
                "maskedPixels":pixels,"changedPixels":changed
            })
        });
    }

    pub fn take_runs(&self) -> Option<Value> {
        let mut guard = self
            .runs
            .as_ref()?
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let runs = std::mem::take(&mut *guard);
        if runs.counts.is_empty() && runs.removal.is_none() {
            return None;
        }
        let mut out = json!({});
        for (name, [ok, failed]) in runs.counts {
            out[name] = json!({"ok":ok,"failed":failed});
        }
        if let Some(r) = runs.removal {
            out["removal"] = r
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn runs_are_per_task_and_only_report_calls_once() {
        let p = OnnxPackStatus {
            runs: Some(Default::default()),
            models_dir: "private_folder".into(),
            portrait: true,
            ..Default::default()
        };
        let catalog = p.inventory();
        assert_eq!(catalog["models"][0]["state"], "no_runtime");
        assert_eq!(catalog["models"][4]["state"], "missing");
        assert!(!catalog.to_string().contains("private_folder"));
        let p2 = OnnxPackStatus {
            runs: Some(Default::default()),
            ..Default::default()
        };
        p.clone().record_run("parts.onnx", true);
        p.record_run("parts.onnx", false);
        assert!(p2.take_runs().is_none());
        assert_eq!(p.take_runs().unwrap()["parts"], json!({"ok":1,"failed":1}));
        assert!(p.take_runs().is_none());
    }
}
