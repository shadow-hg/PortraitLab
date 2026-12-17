//! Native port of the sequential, validated tool path of Pi Agent 1.10.0.
//! See docs/pi-agent.md and THIRD_PARTY_LICENSES.md for provenance and local policy.
use super::*;
use crate::llm::TurnOutput;

#[derive(Default, Debug, Clone, Copy, PartialEq)]
pub enum Mode {
    Advice,
    #[default]
    Preview,
    Apply,
}
#[derive(Default, Debug, Clone, Copy)]
pub struct Policy {
    pub mode: Mode,
    pub composition: bool,
    pub retouch: bool,
}

impl Policy {
    pub fn restrict(&mut self, prompt: &str) {
        let lower = prompt.to_lowercase();
        if [
            "只点评",
            "只分析",
            "仅点评",
            "只咨询",
            "只给建议",
            "不要改",
            "不要修",
            "不修改",
            "怎么修",
            "advice only",
            "do not edit",
            "don't edit",
            "critique only",
        ]
        .iter()
        .any(|s| lower.contains(s))
        {
            self.mode = Mode::Advice;
        } else if self.mode == Mode::Apply
            && ["只预览", "不要保存", "只试", "preview only"]
                .iter()
                .any(|s| lower.contains(s))
        {
            self.mode = Mode::Preview;
        }
    }
    fn allows(self, name: &str) -> bool {
        match name {
            "measure"
            | "diagnose_photo"
            | "inspect_region"
            | "list_presets"
            | "list_luts"
            | "compare_before_after"
            | "list_folders"
            | "list_photos" => true,
            "open_photo" => self.mode != Mode::Preview,
            _ if self.mode == Mode::Advice => false,
            "commit_photo" | "set_photo_meta" | "sync_style" | "process_selection"
            | "auto_cull_library" | "cluster_batch_sync" => self.mode == Mode::Apply,
            "compose" => self.composition,
            "heal_spot" | "remove_object" => self.retouch,
            "adjust"
            | "manage_mask"
            | "apply_preset"
            | "eyedropper_wb"
            | "reset_recipe"
            | "propose_three_looks"
            | "match_reference_math"
            | "auto_develop"
            | "apply_lut"
            | "revert_draft" => true,
            _ => false,
        }
    }
    pub(super) fn declarations(self, workspace: bool) -> Vec<ToolSpec> {
        harness_tools(workspace)
            .into_iter()
            .filter(|t| self.allows(t.name))
            .collect()
    }
    pub(super) fn instruction(self) -> &'static str {
        match self.mode {
            Mode::Advice=>"仅点评。描述具体画面依据和可选参数，不执行修改，也不声称已应用。",
            Mode::Preview=>"仅试修当前图，展示预览与取舍，等用户在本地确认。不可提交。",
            Mode::Apply=>"已允许在本轮指定照片范围内应用。每次调整后必须在下一轮复查预览，再保存。切换照片后重新观察。"
        }
    }
}

// Pi validateToolCall + prepareToolCall. Only compile the advertised schemas once per run.
pub(super) struct Tools(HashMap<&'static str, jsonschema::Validator>);
impl Tools {
    pub(super) fn new(list: &[ToolSpec]) -> Result<Self> {
        let mut validators = HashMap::new();
        for t in list {
            validators.insert(
                t.name,
                jsonschema::validator_for(&t.parameters)
                    .map_err(|e| anyhow::anyhow!("{}: {e}", t.name))?,
            );
        }
        Ok(Self(validators))
    }
    pub(super) fn prepare(&self, tc: &ToolCall) -> Result<()> {
        let Some(validator) = self.0.get(tc.name.as_str()) else {
            bail!("本轮未授权此工具");
        };
        if tc.parse_error.is_some()
            || !tc.arguments.is_object()
            || !validator.is_valid(&tc.arguments)
        {
            bail!("工具参数不符合声明，未执行");
        }
        Ok(())
    }
}

// runLoop / failToolCallsFromTruncatedMessage. Never run a prefix of a truncated batch.
pub(super) fn complete(out: &TurnOutput) -> bool {
    (match out.finish_reason {
        FinishReason::ToolCalls => !out.tool_calls.is_empty(),
        FinishReason::Stop => !out.text.trim().is_empty() || !out.tool_calls.is_empty(),
        _ => false,
    }) && out.tool_calls.iter().all(|c| c.parse_error.is_none())
}

pub(super) fn error_message(tc: &ToolCall, code: &str, pid: i64) -> AgentMsg {
    // The provider only receives stable error codes, never OS or decoder errors.
    AgentMsg::ToolResult {call_id:tc.id.clone(),name:tc.name.clone(),image_b64:None,
        text:json!({"isError":true,"code":code,"activePhotoId":pid,"hint":"本次操作未执行。请检查照片范围、参数、权限和预览，不得改用另一张照片。"}).to_string()}
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn least_privilege() {
        for mode in [Mode::Advice, Mode::Preview, Mode::Apply] {
            let tools = Policy {
                mode,
                ..Default::default()
            }
            .declarations(true);
            let v = Tools::new(&tools).unwrap();
            let call = |name: &str, args| {
                v.prepare(&ToolCall {
                    id: "1".into(),
                    name: name.into(),
                    arguments: args,
                    parse_error: None,
                    thought_signature: None,
                })
                .is_ok()
            };
            assert!(!call("adjust", json!({"exposure":1})));
            assert!(!call("compose", json!({})));
            assert_eq!(
                call("adjust", json!({"region":"global","exposure":1})),
                mode != Mode::Advice
            );
            assert_eq!(
                call("open_photo", json!({"photoId":2})),
                mode != Mode::Preview
            );
            assert!(!call("open_photo", json!({"photoId":"2"})));
            assert_eq!(call("commit_photo", json!({})), mode == Mode::Apply);
        }
    }
}

#[test]
fn batch_tools_require_valid_sections_distinct_ids_and_explicit_scope() {
    let policy = Policy {
        mode: Mode::Apply,
        ..Default::default()
    };
    let batch = Tools::new(&policy.declarations(true)).unwrap();
    let single = Tools::new(&policy.declarations(false)).unwrap();
    let sync = |ids, section| ToolCall {
        id: "sync".into(),
        name: "sync_style".into(),
        arguments: json!({"sourcePhotoId":1,"targetPhotoIds":ids,"include":[section]}),
        parse_error: None,
        thought_signature: None,
    };
    assert!(single.prepare(&sync(vec![2], "color")).is_err());
    assert!(batch.prepare(&sync(vec![2], "color")).is_ok());
    assert!(batch.prepare(&sync(vec![2, 2], "color")).is_err());
    assert!(batch.prepare(&sync(vec![2], "geometry")).is_err());
    assert!(batch.prepare(&sync((2..503).collect(), "tone")).is_err());
}
