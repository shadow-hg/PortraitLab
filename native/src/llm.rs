use crate::image_io::encode_jpeg_base64;
use crate::security::{is_loopback_url, scrub_secret, validate_provider_url, SafeDnsResolver};
use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use percent_encoding::{utf8_percent_encode, NON_ALPHANUMERIC};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::cell::OnceCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

const MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Protocol {
    OpenAiCompletions,
    OpenAiResponses,
    AnthropicMessages,
    GoogleGenerativeAi,
}

impl Protocol {
    pub const ALL: &'static [Protocol] = &[
        Protocol::OpenAiCompletions,
        Protocol::OpenAiResponses,
        Protocol::AnthropicMessages,
        Protocol::GoogleGenerativeAi,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Protocol::OpenAiCompletions => "OpenAI Chat Completions（通用兼容）",
            Protocol::OpenAiResponses => "OpenAI Responses",
            Protocol::AnthropicMessages => "Anthropic Messages（Claude）",
            Protocol::GoogleGenerativeAi => "Google Generative AI（Gemini）",
        }
    }
    pub fn id(self) -> &'static str {
        match self {
            Protocol::OpenAiCompletions => "openai-completions",
            Protocol::OpenAiResponses => "openai-responses",
            Protocol::AnthropicMessages => "anthropic-messages",
            Protocol::GoogleGenerativeAi => "google-generative-ai",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ProviderPreset {
    pub id: &'static str,
    pub name: &'static str,
    pub protocol: Protocol,
    pub url: &'static str,
    pub model: &'static str,
}

pub const PRESETS: &[ProviderPreset] = &[
    ProviderPreset {
        id: "openai",
        name: "OpenAI",
        protocol: Protocol::OpenAiCompletions,
        url: "https://api.openai.com/v1",
        model: "gpt-4o",
    },
    ProviderPreset {
        id: "anthropic",
        name: "Anthropic Claude",
        protocol: Protocol::AnthropicMessages,
        url: "https://api.anthropic.com",
        model: "claude-sonnet-4-20250514",
    },
    ProviderPreset {
        id: "gemini",
        name: "Google Gemini",
        protocol: Protocol::GoogleGenerativeAi,
        url: "https://generativelanguage.googleapis.com/v1beta",
        model: "gemini-2.5-pro",
    },
    ProviderPreset {
        id: "zhipu",
        name: "智谱清言 (GLM-4V)",
        protocol: Protocol::OpenAiCompletions,
        url: "https://open.bigmodel.cn/api/paas/v4",
        model: "glm-4v-plus-0111",
    },
    ProviderPreset {
        id: "dashscope",
        name: "通义千问 (DashScope)",
        protocol: Protocol::OpenAiCompletions,
        url: "https://dashscope.aliyuncs.com/compatible-mode/v1",
        model: "qwen-vl-max",
    },
    ProviderPreset {
        id: "ark",
        name: "火山方舟 (豆包)",
        protocol: Protocol::OpenAiCompletions,
        url: "https://ark.cn-beijing.volces.com/api/v3",
        model: "doubao-1.5-vision-pro-32k",
    },
    ProviderPreset {
        id: "openrouter",
        name: "OpenRouter",
        protocol: Protocol::OpenAiCompletions,
        url: "https://openrouter.ai/api/v1",
        model: "openai/gpt-4o",
    },
    ProviderPreset {
        id: "ollama",
        name: "本机 Ollama",
        protocol: Protocol::OpenAiCompletions,
        url: "http://127.0.0.1:11434/v1",
        model: "qwen2.5vl:7b",
    },
    ProviderPreset {
        id: "custom",
        name: "自定义兼容服务",
        protocol: Protocol::OpenAiCompletions,
        url: "",
        model: "",
    },
];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ProviderConfig {
    pub enabled: bool,
    pub preset: String,
    pub protocol: Protocol,
    pub url: String,
    pub model: String,
}

impl Default for ProviderConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            preset: "openai".into(),
            protocol: Protocol::OpenAiCompletions,
            url: "https://api.openai.com/v1".into(),
            model: "gpt-4o".into(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ToolSpec {
    pub name: &'static str,
    pub description: &'static str,
    pub parameters: Value,
}

#[derive(Debug, Clone)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
    /// Non-None when the model emitted malformed/truncated JSON arguments (never silently executed as `{}`).
    pub parse_error: Option<String>,
    /// Optional opaque Gemini 2.5+/3 thoughtSignature required when replaying function calls in history.
    pub thought_signature: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    ToolCalls,
    Length,
    ContentFilter,
    Other,
}

#[derive(Debug, Clone)]
pub enum AgentMsg {
    User {
        text: String,
        images_b64: Vec<String>,
    },
    Assistant {
        text: String,
        tool_calls: Vec<ToolCall>,
    },
    ToolResult {
        call_id: String,
        name: String,
        text: String,
        image_b64: Option<String>,
    },
}

#[derive(Debug, Clone)]
pub struct TurnOutput {
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
    pub tokens: u64,
    pub cached_tokens: u64,
    pub streamed: bool,
    pub finish_reason: FinishReason,
}

const STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(75);
const CONNECT_SEND_TIMEOUT: Duration = Duration::from_secs(90);

// Rust port of Pi AI mapStopReason adapters. Unknown/absent terminal events
// cannot authorize a photo write. See docs/pi-agent.md for the pinned upstream.
fn map_stop(protocol: Protocol, reason: &str) -> FinishReason {
    use Protocol::*;
    match (protocol, reason) {
        (OpenAiCompletions, "stop" | "end")
        | (OpenAiResponses, "completed")
        | (AnthropicMessages, "end_turn" | "stop_sequence")
        | (GoogleGenerativeAi, "STOP") => FinishReason::Stop,
        (OpenAiCompletions, "length")
        | (AnthropicMessages, "max_tokens")
        | (GoogleGenerativeAi, "CONTINUATION" | "MAX_TOKENS")
        | (OpenAiResponses, "max_output_tokens") => FinishReason::Length,
        (OpenAiCompletions, "tool_calls" | "function_call") | (AnthropicMessages, "tool_use") => {
            FinishReason::ToolCalls
        }
        (OpenAiCompletions | OpenAiResponses, "content_filter")
        | (AnthropicMessages, "refusal" | "sensitive")
        | (
            GoogleGenerativeAi,
            "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII" | "IMAGE_SAFETY",
        ) => FinishReason::ContentFilter,
        _ => FinishReason::Other,
    }
}

/// Each probe, model listing or AI task owns a worker thread and Tokio runtime.
/// Reuse connections within that task and pick up new proxy settings on the next one.
fn shared_client(base: &str) -> Result<reqwest::Client> {
    thread_local! {
        static LOCAL: OnceCell<reqwest::Client> = const { OnceCell::new() };
        static REMOTE: OnceCell<reqwest::Client> = const { OnceCell::new() };
    }
    let local = is_loopback_url(base);
    let pool = if local { &LOCAL } else { &REMOTE };
    pool.with(|slot| {
        if let Some(client) = slot.get() {
            return Ok(client.clone());
        }
        let mut builder = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .redirect(reqwest::redirect::Policy::none())
            .dns_resolver(Arc::new(SafeDnsResolver));
        // Never forward local models, prompts or keys to an external proxy.
        if local {
            builder = builder.no_proxy();
        }
        let client = builder.build().context("无法初始化 HTTP 客户端")?;
        Ok(slot.get_or_init(|| client).clone())
    })
}

pub fn endpoint_for(base: &str, protocol: Protocol, suffix: &str) -> Result<String> {
    let clean = validate_provider_url(base)?;
    let u = url::Url::parse(&clean)?;
    let path = u.path().trim_end_matches('/');
    let origin = format!(
        "{}://{}{}",
        u.scheme(),
        u.host_str().unwrap_or(""),
        u.port().map(|p| format!(":{p}")).unwrap_or_default()
    );
    let prefix = match protocol {
        Protocol::AnthropicMessages => {
            if path.ends_with("/v1") {
                path.to_string()
            } else if path.is_empty() {
                "/v1".to_string()
            } else {
                format!("{path}/v1")
            }
        }
        Protocol::GoogleGenerativeAi => {
            if path.is_empty() {
                "/v1beta".to_string()
            } else {
                path.to_string()
            }
        }
        Protocol::OpenAiCompletions | Protocol::OpenAiResponses => {
            if path.is_empty() {
                "/v1".to_string()
            } else {
                path.to_string()
            }
        }
    };
    Ok(format!("{origin}{prefix}{suffix}"))
}

fn encode_model_segment(model: &str) -> Result<String> {
    let m = model.trim();
    if m.is_empty() || m.contains("..") {
        bail!("模型 ID 无效");
    }
    Ok(utf8_percent_encode(m, NON_ALPHANUMERIC).to_string())
}

fn parse_tool_args(raw: &str) -> (Value, Option<String>) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return (json!({}), None);
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(v) if v.is_object() => (v, None),
        Ok(_) => (
            json!({}),
            Some("工具参数 JSON 必须为对象（请重新输出合法参数）".into()),
        ),
        Err(e) => (
            json!({}),
            Some(format!("工具参数 JSON 被截断或格式错误 ({e})，请重新调用并输出完整 JSON")),
        ),
    }
}

async fn wait_stop_flag(stop_flag: &Arc<AtomicBool>) {
    loop {
        if stop_flag.load(Ordering::Relaxed) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(45)).await;
    }
}

async fn send_cancellable(
    req: reqwest::RequestBuilder,
    stop_flag: &Arc<AtomicBool>,
    api_key: &str,
    ctx_msg: &str,
) -> Result<reqwest::Response> {
    if stop_flag.load(Ordering::Relaxed) {
        bail!("用户已停止请求");
    }
    tokio::select! {
        res = tokio::time::timeout(CONNECT_SEND_TIMEOUT, req.send()) => {
            match res {
                Ok(inner) => inner.map_err(|e| {
                    let cause = anyhow::Error::new(e.without_url());
                    let detail = scrub_secret(&format!("{cause:#}"), api_key);
                    anyhow::anyhow!("{ctx_msg}: {detail}")
                }),
                Err(_) => bail!("{ctx_msg}: 等待模型首包超时（{}s）", CONNECT_SEND_TIMEOUT.as_secs()),
            }
        }
        _ = wait_stop_flag(stop_flag) => {
            bail!("用户已停止请求")
        }
    }
}

async fn read_bounded_bytes(
    resp: reqwest::Response,
    stop_flag: &Arc<AtomicBool>,
    api_key: &str,
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut stream = resp.bytes_stream();
    loop {
        let next = tokio::select! {
            item = tokio::time::timeout(STREAM_IDLE_TIMEOUT, stream.next()) => {
                match item {
                    Ok(v) => v,
                    Err(_) => bail!("读取模型响应空闲超时（{}s）", STREAM_IDLE_TIMEOUT.as_secs()),
                }
            }
            _ = wait_stop_flag(stop_flag) => bail!("用户已停止请求"),
        };
        let Some(chunk) = next else { break };
        let bytes = chunk
            .map_err(|e| anyhow::anyhow!("读取响应中断: {}", scrub_secret(&e.to_string(), api_key)))?;
        if out.len() + bytes.len() > MAX_RESPONSE_BYTES {
            bail!("模型响应体积超过 16MB 上限");
        }
        out.extend_from_slice(&bytes);
    }
    Ok(out)
}

/// UTF-8 safe raw-byte SSE line reader: buffers raw bytes until `\n` BEFORE decoding UTF-8,
/// preventing multi-byte CJK characters split across TCP chunks from turning into U+FFFD!
async fn read_sse_lines<F>(
    resp: reqwest::Response,
    stop_flag: &Arc<AtomicBool>,
    api_key: &str,
    mut on_line: F,
) -> Result<()>
where
    F: FnMut(&str) -> Result<()>,
{
    let mut raw_buf: Vec<u8> = Vec::new();
    let mut total_bytes = 0usize;
    let mut stream = resp.bytes_stream();
    loop {
        let next = tokio::select! {
            item = tokio::time::timeout(STREAM_IDLE_TIMEOUT, stream.next()) => {
                match item {
                    Ok(v) => v,
                    Err(_) => bail!("模型流式输出空闲超时（{}s）", STREAM_IDLE_TIMEOUT.as_secs()),
                }
            }
            _ = wait_stop_flag(stop_flag) => bail!("用户已停止请求"),
        };
        let Some(chunk) = next else { break };
        let bytes = chunk
            .map_err(|e| anyhow::anyhow!("读取模型流中断: {}", scrub_secret(&e.to_string(), api_key)))?;
        total_bytes += bytes.len();
        if total_bytes > MAX_RESPONSE_BYTES {
            bail!("流式响应体积超过 16MB 上限");
        }
        raw_buf.extend_from_slice(&bytes);
        while let Some(pos) = raw_buf.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = raw_buf.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line_bytes).trim().to_string();
            on_line(&line)?;
        }
    }
    if !raw_buf.is_empty() {
        let line = String::from_utf8_lossy(&raw_buf).trim().to_string();
        if !line.is_empty() {
            on_line(&line)?;
        }
    }
    Ok(())
}

pub async fn list_models(cfg: &ProviderConfig, api_key: &str) -> Result<Vec<String>> {
    let client = shared_client(&cfg.url)?;
    let stop = Arc::new(AtomicBool::new(false));
    let url = endpoint_for(&cfg.url, cfg.protocol, "/models")?;
    let mut req = client.get(&url);
    match cfg.protocol {
        Protocol::AnthropicMessages => {
            req = req
                .header("x-api-key", api_key)
                .header("anthropic-version", "2023-06-01");
        }
        Protocol::GoogleGenerativeAi => {
            if !api_key.is_empty() {
                req = req.header("x-goog-api-key", api_key);
            }
        }
        _ => {
            if !api_key.is_empty() {
                req = req.bearer_auth(api_key);
            }
        }
    }
    let resp = send_cancellable(req, &stop, api_key, "拉取模型列表失败").await?;
    let status = resp.status();
    let bytes = read_bounded_bytes(resp, &stop, api_key).await?;
    let v: Value = serde_json::from_slice(&bytes).context("模型列表 JSON 解析失败")?;
    if !status.is_success() {
        bail!(
            "拉取失败 ({status}): {}",
            scrub_secret(&extract_error(&v), api_key)
        );
    }
    let mut out = Vec::new();
    if let Some(arr) = v.get("data").and_then(|d| d.as_array()) {
        for item in arr {
            if let Some(id) = item.get("id").and_then(|s| s.as_str()) {
                out.push(id.to_string());
            }
        }
    } else if let Some(arr) = v.get("models").and_then(|d| d.as_array()) {
        for item in arr {
            if let Some(name) = item.get("name").and_then(|s| s.as_str()) {
                out.push(name.trim_start_matches("models/").to_string());
            }
        }
    }
    out.sort();
    out.dedup();
    Ok(out)
}

/// Real multimodal connectivity probe: verifies authentication, vision input (tiny synthetic 16x16 chart),
/// streaming support, and tool schema acceptance (without touching user photos).
pub async fn probe_connection(cfg: &ProviderConfig, api_key: &str) -> Result<String> {
    let stop = Arc::new(AtomicBool::new(false));
    // A fresh challenge prevents passing a vision probe by echoing the instruction.
    let palette = [
        ("red", [236, 20, 20, 255]),
        ("green", [0, 214, 0, 255]),
        ("blue", [0, 10, 245, 255]),
        ("yellow", [255, 245, 0, 255]),
    ];
    let seed = uuid::Uuid::new_v4().as_u128() as usize;
    let left = seed % 4;
    let right = (left + 1 + (seed / 4) % 3) % 4;
    let mut rgba = Vec::<u8>::new();
    for _ in 0..128 {
        for x in 0..192 {
            rgba.extend(palette[if x < 96 { left } else { right }].1);
        }
    }
    let b64 = encode_jpeg_base64(&rgba, 192, 128, 95)?;
    let probe_tool = ToolSpec {
        name: "ping_test",
        description: "Return the two colors in the picture. No side effects.",
        parameters: json!({"type":"object","properties":{"left":{"type":"string"},"right":{"type":"string"}},"required":["left","right"]}),
    };
    let msgs = vec![AgentMsg::User {
        text:"Call ping_test with the two colors, left then right, in English lowercase. If tools are unavailable reply with just these two words.".into(),
        images_b64: vec![b64],
    }];
    let out = chat_turn(
        cfg,
        api_key,
        "You are a concise multimodal connectivity test.",
        &msgs,
        &[probe_tool],
        &stop,
        |_| {},
    )
    .await?;
    if out.text.trim().is_empty() && out.tool_calls.is_empty() {
        bail!("接口已连接，但未收到模型回复或工具调用，请检查模型 ID 和接口协议");
    }
    let call = out
        .tool_calls
        .iter()
        .find(|c| c.name == "ping_test" && c.parse_error.is_none());
    let pair = call.and_then(|c| {
        Some((
            c.arguments["left"].as_str()?,
            c.arguments["right"].as_str()?,
        ))
    });
    let expected = (palette[left].0, palette[right].0);
    let vision = pair == Some(expected)
        || out.text.trim().to_lowercase() == format!("{} {}", expected.0, expected.1);
    let complete = matches!(
        out.finish_reason,
        FinishReason::Stop | FinishReason::ToolCalls
    );
    Ok(format!(
        "连接正常 · 视觉 {} · 工具 {} · {}",
        if vision && complete {
            "通过"
        } else {
            "未通过"
        },
        if pair.is_some() && complete {
            "通过"
        } else {
            "未验证或参数错误"
        },
        if out.streamed && complete {
            "流式通过"
        } else if complete {
            "非流式"
        } else {
            "回复不完整"
        }
    ))
}

fn extract_error(v: &Value) -> String {
    v.pointer("/error/message")
        .or_else(|| v.get("message"))
        .and_then(|s| s.as_str())
        .map(String::from)
        .unwrap_or_else(|| v.to_string().chars().take(240).collect())
}

fn is_retryable_status(status: reqwest::StatusCode) -> bool {
    matches!(status.as_u16(), 429 | 502 | 503 | 504)
}

pub async fn chat_turn<F>(
    cfg: &ProviderConfig,
    api_key: &str,
    system_prompt: &str,
    messages: &[AgentMsg],
    tools: &[ToolSpec],
    stop_flag: &Arc<AtomicBool>,
    mut on_delta: F,
) -> Result<TurnOutput>
where
    F: FnMut(&str),
{
    let mut attempt = 0u32;
    loop {
        let mut emitted_any = false;
        let mut tracked_delta = |d: &str| {
            if !d.is_empty() {
                emitted_any = true;
            }
            on_delta(d);
        };
        let res = match cfg.protocol {
            Protocol::OpenAiCompletions => {
                call_openai_completions(
                    cfg,
                    api_key,
                    system_prompt,
                    messages,
                    tools,
                    stop_flag,
                    &mut tracked_delta,
                )
                .await
            }
            Protocol::OpenAiResponses => {
                call_openai_responses(
                    cfg,
                    api_key,
                    system_prompt,
                    messages,
                    tools,
                    stop_flag,
                    &mut tracked_delta,
                )
                .await
            }
            Protocol::AnthropicMessages => {
                call_anthropic(
                    cfg,
                    api_key,
                    system_prompt,
                    messages,
                    tools,
                    stop_flag,
                    &mut tracked_delta,
                )
                .await
            }
            Protocol::GoogleGenerativeAi => {
                call_gemini(
                    cfg,
                    api_key,
                    system_prompt,
                    messages,
                    tools,
                    stop_flag,
                    &mut tracked_delta,
                )
                .await
            }
        };
        match res {
            Ok(out) => return Ok(out),
            Err(e) => {
                let msg = scrub_secret(&e.to_string(), api_key);
                let retryable_http = msg.contains("(429")
                    || msg.contains("(502")
                    || msg.contains("(503")
                    || msg.contains("(504");
                let retryable_net = !emitted_any
                    && !msg.contains("SSRF 防护拦截")
                    && (msg.contains("首包超时")
                        || msg.contains("connection reset")
                        || msg.contains("timed out")
                        || msg.contains("error sending request"));
                if (retryable_http || retryable_net)
                    && !stop_flag.load(Ordering::Relaxed)
                    && attempt < 2
                {
                    attempt += 1;
                    let delay_ms = 900 * (1u64 << attempt);
                    tokio::select! {
                        _ = tokio::time::sleep(Duration::from_millis(delay_ms)) => {}
                        _ = wait_stop_flag(stop_flag) => bail!("用户已停止请求"),
                    }
                    continue;
                }
                bail!("{msg}");
            }
        }
    }
}

// Values are cumulative per request. Missing provider metadata must never imply a hit.
fn cache_read_tokens(response: &Value) -> u64 {
    [
        "/usage/input_tokens_details/cached_tokens",
        "/usage/prompt_tokens_details/cached_tokens",
        "/usage/cache_read_input_tokens",
        "/message/usage/cache_read_input_tokens",
        "/usageMetadata/cachedContentTokenCount",
    ].into_iter().find_map(|p|response.pointer(p).and_then(Value::as_u64)).unwrap_or(0)
}

// The key groups requests by reusable prefix only. Never include filenames, chat or secrets.
// Compatible gateways may reject optional OpenAI fields, so keep their payload unchanged.
fn openai_cache_prefix(body: &mut Value, url: &str, system: &str) {
    if !url.starts_with("https://api.openai.com/") {
        return;
    }
    use sha2::{Digest, Sha256};
    let mut digest = Sha256::new();
    digest.update(system.as_bytes());
    digest.update(body["tools"].to_string().as_bytes());
    body["prompt_cache_key"] = json!(format!("portraitlab-{}", hex::encode(&digest.finalize()[..12])));
}

async fn call_openai_completions(
    cfg: &ProviderConfig,
    api_key: &str,
    system_prompt: &str,
    messages: &[AgentMsg],
    tools: &[ToolSpec],
    stop_flag: &Arc<AtomicBool>,
    on_delta: &mut dyn FnMut(&str),
) -> Result<TurnOutput> {
    let client = shared_client(&cfg.url)?;
    let url = endpoint_for(&cfg.url, Protocol::OpenAiCompletions, "/chat/completions")?;
    let mut api_msgs = vec![json!({"role": "system", "content": system_prompt})];
    let mut pending_imgs: Vec<(String, String)> = Vec::new();
    let push_user_parts = |api_msgs: &mut Vec<Value>, mut new_parts: Vec<Value>| {
        if new_parts.is_empty() {
            return;
        }
        if let Some(last) = api_msgs.last_mut() {
            if last.get("role").and_then(|r| r.as_str()) == Some("user") {
                match last.get_mut("content") {
                    Some(Value::Array(arr)) => {
                        arr.append(&mut new_parts);
                        return;
                    }
                    Some(Value::String(prev)) => {
                        let mut merged = vec![json!({"type": "text", "text": prev.clone()})];
                        merged.append(&mut new_parts);
                        last["content"] = Value::Array(merged);
                        return;
                    }
                    _ => {}
                }
            }
        }
        api_msgs.push(json!({"role": "user", "content": new_parts}));
    };
    let flush_imgs = |api_msgs: &mut Vec<Value>, pending_imgs: &mut Vec<(String, String)>| {
        if pending_imgs.is_empty() {
            return;
        }
        let mut parts =
            vec![json!({"type": "text", "text": "[工具返回的最新预览画面，请结合上述统计复看]"})];
        for (_, b64) in pending_imgs.drain(..) {
            parts.push(json!({
                "type": "image_url",
                "image_url": {"url": format!("data:image/jpeg;base64,{b64}")}
            }));
        }
        push_user_parts(api_msgs, parts);
    };
    for m in messages {
        match m {
            AgentMsg::User { text, images_b64 } => {
                flush_imgs(&mut api_msgs, &mut pending_imgs);
                if images_b64.is_empty() {
                    if let Some(last) = api_msgs.last_mut() {
                        if last.get("role").and_then(|r| r.as_str()) == Some("user") {
                            push_user_parts(&mut api_msgs, vec![json!({"type": "text", "text": text})]);
                            continue;
                        }
                    }
                    api_msgs.push(json!({"role": "user", "content": text}));
                } else {
                    let mut parts = vec![json!({"type": "text", "text": text})];
                    for b64 in images_b64 {
                        parts.push(json!({
                            "type": "image_url",
                            "image_url": {"url": format!("data:image/jpeg;base64,{b64}")}
                        }));
                    }
                    push_user_parts(&mut api_msgs, parts);
                }
            }
            AgentMsg::Assistant { text, tool_calls } => {
                flush_imgs(&mut api_msgs, &mut pending_imgs);
                let mut obj = json!({"role": "assistant"});
                if !text.is_empty() {
                    obj["content"] = json!(text);
                } else {
                    obj["content"] = Value::Null;
                }
                if !tool_calls.is_empty() {
                    obj["tool_calls"] = json!(tool_calls
                        .iter()
                        .map(|tc| json!({
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.arguments.to_string()
                            }
                        }))
                        .collect::<Vec<_>>());
                }
                api_msgs.push(obj);
            }
            AgentMsg::ToolResult {
                call_id,
                text,
                image_b64,
                ..
            } => {
                api_msgs.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": text
                }));
                if let Some(b64) = image_b64 {
                    pending_imgs.push((call_id.clone(), b64.clone()));
                }
            }
        }
    }
    flush_imgs(&mut api_msgs, &mut pending_imgs);

    let mut body = json!({
        "model": cfg.model,
        "messages": api_msgs,
        "stream": true,
        "stream_options": {"include_usage": true},
        "max_tokens": 4096
    });
    if !tools.is_empty() {
        body["tools"] = json!(tools
            .iter()
            .map(|t| json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters
                }
            }))
            .collect::<Vec<_>>());
    }

    openai_cache_prefix(&mut body, &url, system_prompt);
    let mut req = client.post(&url).json(&body);
    if !api_key.is_empty() {
        req = req.bearer_auth(api_key);
    }
    let mut resp = send_cancellable(req, stop_flag, api_key, "请求模型接口失败").await?;
    // Auto-fallback if a strict OpenAI-compatible server rejects `stream_options`.
    if resp.status() == reqwest::StatusCode::BAD_REQUEST {
        let raw = read_bounded_bytes(resp, stop_flag, api_key)
            .await
            .unwrap_or_default();
        let txt = String::from_utf8_lossy(&raw).to_string();
        if txt.to_ascii_lowercase().contains("stream_options") {
            if let Some(m) = body.as_object_mut() {
                m.remove("stream_options");
            }
            let mut retry_req = client.post(&url).json(&body);
            if !api_key.is_empty() {
                retry_req = retry_req.bearer_auth(api_key);
            }
            resp = send_cancellable(retry_req, stop_flag, api_key, "请求模型接口失败").await?;
        } else {
            let msg = serde_json::from_str::<Value>(&txt)
                .map(|v| extract_error(&v))
                .unwrap_or(txt);
            bail!("模型返回错误 (400 Bad Request): {}", scrub_secret(&msg, api_key));
        }
    }
    let status = resp.status();
    let ct = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    if !status.is_success() {
        let raw = read_bounded_bytes(resp, stop_flag, api_key)
            .await
            .unwrap_or_default();
        let txt = String::from_utf8_lossy(&raw).to_string();
        let msg = serde_json::from_str::<Value>(&txt)
            .map(|v| extract_error(&v))
            .unwrap_or(txt);
        let hint = if is_retryable_status(status) { "（可重试）" } else { "" };
        bail!("模型返回错误 ({status}){hint}: {}", scrub_secret(&msg, api_key));
    }

    if !ct.contains("text/event-stream") {
        let bytes = read_bounded_bytes(resp, stop_flag, api_key).await?;
        let v: Value = serde_json::from_slice(&bytes).context("解析模型响应失败")?;
        let text = v
            .pointer("/choices/0/message/content")
            .and_then(|s| s.as_str())
            .unwrap_or("")
            .to_string();
        if !text.is_empty() {
            on_delta(&text);
        }
        let mut calls = Vec::new();
        if let Some(arr) = v
            .pointer("/choices/0/message/tool_calls")
            .and_then(|a| a.as_array())
        {
            for tc in arr {
                let id = tc
                    .get("id")
                    .and_then(|s| s.as_str())
                    .unwrap_or("call_0")
                    .to_string();
                let name = tc
                    .pointer("/function/name")
                    .and_then(|s| s.as_str())
                    .unwrap_or("")
                    .to_string();
                let args_s = tc
                    .pointer("/function/arguments")
                    .and_then(|s| s.as_str())
                    .unwrap_or("{}");
                let (arguments, parse_error) = parse_tool_args(args_s);
                if !name.is_empty() {
                    calls.push(ToolCall {
                        id,
                        name,
                        arguments,
                        parse_error,
                        thought_signature: None,
                    });
                }
            }
        }
        let tokens = v
            .pointer("/usage/total_tokens")
            .and_then(|u| u.as_u64())
            .unwrap_or(0);
        let finish_reason = map_stop(
            Protocol::OpenAiCompletions,
            v.pointer("/choices/0/finish_reason")
                .and_then(Value::as_str)
                .unwrap_or(""),
        );
        return Ok(TurnOutput {
            text,
            tool_calls: calls,
            tokens,
            cached_tokens: cache_read_tokens(&v),
            streamed: false,
            finish_reason,
        });
    }

    let mut text = String::new();
    let mut tc_acc: Vec<(String, String, String)> = Vec::new();
    let mut tokens = 0u64;
    let mut cached_tokens = 0u64;
    let mut finish_reason = FinishReason::Other;

    read_sse_lines(resp, stop_flag, api_key, |line| {
        let Some(data) = line.strip_prefix("data:") else {
            return Ok(());
        };
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            return Ok(());
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else {
            return Ok(());
        };
        cached_tokens = cached_tokens.max(cache_read_tokens(&v));
        if let Some(t) = v.pointer("/usage/total_tokens").and_then(|u| u.as_u64()) {
            tokens = t;
        }
        if let Some(fr) = v
            .pointer("/choices/0/finish_reason")
            .and_then(|s| s.as_str())
        {
            finish_reason = map_stop(Protocol::OpenAiCompletions, fr);
        }
        if let Some(d) = v.pointer("/choices/0/delta/content").and_then(|s| s.as_str()) {
            if !d.is_empty() {
                text.push_str(d);
                on_delta(d);
            }
        }
        if let Some(arr) = v
            .pointer("/choices/0/delta/tool_calls")
            .and_then(|a| a.as_array())
        {
            for item in arr {
                let idx = item.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;
                while tc_acc.len() <= idx {
                    tc_acc.push((String::new(), String::new(), String::new()));
                }
                if let Some(id) = item.get("id").and_then(|s| s.as_str()) {
                    tc_acc[idx].0.push_str(id);
                }
                if let Some(n) = item.pointer("/function/name").and_then(|s| s.as_str()) {
                    tc_acc[idx].1.push_str(n);
                }
                if let Some(a) = item.pointer("/function/arguments").and_then(|s| s.as_str()) {
                    tc_acc[idx].2.push_str(a);
                }
            }
        }
        Ok(())
    })
    .await?;

    let truncated = finish_reason == FinishReason::Length;
    let tool_calls: Vec<ToolCall> = tc_acc
        .into_iter()
        .enumerate()
        .filter(|(_, (_, name, _))| !name.is_empty())
        .map(|(i, (id, name, args_s))| {
            let (arguments, mut parse_error) = parse_tool_args(&args_s);
            if truncated && parse_error.is_none() && args_s.trim().is_empty() {
                parse_error = Some("输出因达到长度上限被截断，工具参数不完整".into());
            }
            ToolCall {
                id: if id.is_empty() { format!("call_{i}") } else { id },
                name,
                arguments,
                parse_error,
                thought_signature: None,
            }
        })
        .collect();
    Ok(TurnOutput {
        text,
        tool_calls,
        tokens,
        cached_tokens,
        streamed: true,
        finish_reason,
    })
}

async fn call_openai_responses(
    cfg: &ProviderConfig,
    api_key: &str,
    system_prompt: &str,
    messages: &[AgentMsg],
    tools: &[ToolSpec],
    stop_flag: &Arc<AtomicBool>,
    on_delta: &mut dyn FnMut(&str),
) -> Result<TurnOutput> {
    let client = shared_client(&cfg.url)?;
    let url = endpoint_for(&cfg.url, Protocol::OpenAiResponses, "/responses")?;
    let mut input = Vec::new();
    let mut pending_imgs: Vec<String> = Vec::new();
    let flush_resp_imgs = |input: &mut Vec<Value>, pending: &mut Vec<String>| {
        if pending.is_empty() {
            return;
        }
        let mut content =
            vec![json!({"type": "input_text", "text": "[工具返回的最新预览画面，请复看]"})];
        for b64 in pending.drain(..) {
            content.push(json!({"type": "input_image", "image_url": format!("data:image/jpeg;base64,{b64}")}));
        }
        input.push(json!({"role": "user", "content": content}));
    };
    for m in messages {
        match m {
            AgentMsg::User { text, images_b64 } => {
                flush_resp_imgs(&mut input, &mut pending_imgs);
                let mut content = vec![json!({"type": "input_text", "text": text})];
                for b64 in images_b64 {
                    content.push(json!({"type": "input_image", "image_url": format!("data:image/jpeg;base64,{b64}")}));
                }
                input.push(json!({"role": "user", "content": content}));
            }
            AgentMsg::Assistant { text, tool_calls } => {
                flush_resp_imgs(&mut input, &mut pending_imgs);
                if !text.is_empty() {
                    input.push(json!({"role": "assistant", "content": [{"type": "output_text", "text": text}]}));
                }
                for tc in tool_calls {
                    input.push(json!({
                        "type": "function_call",
                        "call_id": tc.id,
                        "name": tc.name,
                        "arguments": tc.arguments.to_string()
                    }));
                }
            }
            AgentMsg::ToolResult {
                call_id,
                text,
                image_b64,
                ..
            } => {
                input.push(json!({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": text
                }));
                if let Some(b64) = image_b64 {
                    pending_imgs.push(b64.clone());
                }
            }
        }
    }
    flush_resp_imgs(&mut input, &mut pending_imgs);

    let mut body = json!({
        "model": cfg.model,
        "instructions": system_prompt,
        "input": input,
        "stream": true,
        "store": false,
        "max_output_tokens": 4096
    });
    if !tools.is_empty() {
        body["tools"] = json!(tools
            .iter()
            .map(|t| json!({
                "type": "function",
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
                "strict": false
            }))
            .collect::<Vec<_>>());
    }
    openai_cache_prefix(&mut body, &url, system_prompt);
    let mut req = client.post(&url).json(&body);
    if !api_key.is_empty() {
        req = req.bearer_auth(api_key);
    }
    let resp = send_cancellable(req, stop_flag, api_key, "请求 OpenAI Responses 失败").await?;
    let status = resp.status();
    let ct = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    if !status.is_success() {
        let raw = read_bounded_bytes(resp, stop_flag, api_key)
            .await
            .unwrap_or_default();
        let txt = String::from_utf8_lossy(&raw).to_string();
        let msg = serde_json::from_str::<Value>(&txt)
            .map(|v| extract_error(&v))
            .unwrap_or(txt);
        bail!("模型返回错误 ({status}): {}", scrub_secret(&msg, api_key));
    }

    if !ct.contains("text/event-stream") {
        let bytes = read_bounded_bytes(resp, stop_flag, api_key).await?;
        let v: Value = serde_json::from_slice(&bytes).context("解析 Responses 响应失败")?;
        if !matches!(v["status"].as_str(), Some("completed" | "incomplete")) {
            bail!("Responses 缺少明确的完成状态");
        }
        return Ok(parse_responses_json(&v, on_delta));
    }

    let mut acc = ResponsesSseAcc::default();
    read_sse_lines(resp, stop_flag, api_key, |line| acc.feed_line(line, on_delta)).await?;
    Ok(acc.finish())
}

fn parse_responses_json(v: &Value, on_delta: &mut dyn FnMut(&str)) -> TurnOutput {
    let mut text = String::new();
    let mut tool_calls = Vec::new();
    if let Some(arr) = v.get("output").and_then(|o| o.as_array()) {
        for item in arr {
            match item.get("type").and_then(|s| s.as_str()) {
                Some("message") => {
                    if let Some(parts) = item.get("content").and_then(|c| c.as_array()) {
                        for p in parts {
                            if let Some(t) = p.get("text").and_then(|s| s.as_str()) {
                                text.push_str(t);
                                on_delta(t);
                            }
                        }
                    }
                }
                Some("function_call") => {
                    let id = item
                        .get("call_id")
                        .or_else(|| item.get("id"))
                        .and_then(|s| s.as_str())
                        .unwrap_or("call_0")
                        .to_string();
                    let name = item
                        .get("name")
                        .and_then(|s| s.as_str())
                        .unwrap_or("")
                        .to_string();
                    let args_s = item
                        .get("arguments")
                        .and_then(|s| s.as_str())
                        .unwrap_or("{}");
                    let (arguments, parse_error) = parse_tool_args(args_s);
                    if !name.is_empty() {
                        tool_calls.push(ToolCall {
                            id,
                            name,
                            arguments,
                            parse_error,
                            thought_signature: None,
                        });
                    }
                }
                _ => {}
            }
        }
    }
    let tokens = v
        .pointer("/usage/total_tokens")
        .and_then(|u| u.as_u64())
        .unwrap_or(0);
    let finish_reason = if v.get("status").and_then(|s| s.as_str()) == Some("incomplete") {
        match v.pointer("/incomplete_details/reason").and_then(|s| s.as_str()) {
            Some("content_filter") => FinishReason::ContentFilter,
            _ => FinishReason::Length,
        }
    } else if !tool_calls.is_empty() {
        FinishReason::ToolCalls
    } else {
        FinishReason::Stop
    };
    TurnOutput {
        text,
        tool_calls,
        tokens,
        cached_tokens: cache_read_tokens(v),
        streamed: false,
        finish_reason,
    }
}

#[derive(Default)]
struct ResponsesSseAcc {
    text: String,
    tool_calls: Vec<ToolCall>,
    pending_calls: std::collections::HashMap<String, (String, String, String)>,
    tokens: u64,
    cached_tokens: u64,
    finish_reason: Option<FinishReason>,
}

impl ResponsesSseAcc {
    fn feed_line(&mut self, line: &str, on_delta: &mut dyn FnMut(&str)) -> Result<()> {
        let Some(data) = line.strip_prefix("data:") else {
            return Ok(());
        };
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            return Ok(());
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else {
            return Ok(());
        };
        let ev = v.get("type").and_then(|s| s.as_str()).unwrap_or("");
        match ev {
            "response.output_text.delta" => {
                if let Some(d) = v.get("delta").and_then(|s| s.as_str()) {
                    if !d.is_empty() {
                        self.text.push_str(d);
                        on_delta(d);
                    }
                }
            }
            "response.output_item.added" => {
                if let Some(item) = v.get("item") {
                    if item.get("type").and_then(|s| s.as_str()) == Some("function_call") {
                        let key = item
                            .get("id")
                            .or_else(|| item.get("call_id"))
                            .and_then(|s| s.as_str())
                            .unwrap_or("fc_0")
                            .to_string();
                        let call_id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(|s| s.as_str())
                            .unwrap_or(&key)
                            .to_string();
                        let name = item
                            .get("name")
                            .and_then(|s| s.as_str())
                            .unwrap_or("")
                            .to_string();
                        let args = item
                            .get("arguments")
                            .and_then(|s| s.as_str())
                            .unwrap_or("")
                            .to_string();
                        self.pending_calls.insert(key, (call_id, name, args));
                    }
                }
            }
            "response.function_call_arguments.delta" => {
                if let Some(key) = v.get("item_id").and_then(|s| s.as_str()) {
                    if let Some(d) = v.get("delta").and_then(|s| s.as_str()) {
                        if let Some(entry) = self.pending_calls.get_mut(key) {
                            entry.2.push_str(d);
                        }
                    }
                }
            }
            "response.output_item.done" => {
                if let Some(item) = v.get("item") {
                    if item.get("type").and_then(|s| s.as_str()) == Some("function_call") {
                        let key = item
                            .get("id")
                            .or_else(|| item.get("call_id"))
                            .and_then(|s| s.as_str())
                            .unwrap_or("");
                        let pending = self.pending_calls.remove(key);
                        let id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(|s| s.as_str())
                            .map(String::from)
                            .or_else(|| pending.as_ref().map(|p| p.0.clone()))
                            .unwrap_or_else(|| "call_0".into());
                        let name = item
                            .get("name")
                            .and_then(|s| s.as_str())
                            .filter(|s| !s.is_empty())
                            .map(String::from)
                            .or_else(|| pending.as_ref().map(|p| p.1.clone()))
                            .unwrap_or_default();
                        let done_args = item
                            .get("arguments")
                            .and_then(|s| s.as_str())
                            .filter(|s| !s.is_empty());
                        let args_s = done_args
                            .map(String::from)
                            .or_else(|| pending.map(|p| p.2))
                            .unwrap_or_else(|| "{}".into());
                        let (arguments, parse_error) = parse_tool_args(&args_s);
                        if !name.is_empty() && !self.tool_calls.iter().any(|c| c.id == id) {
                            self.tool_calls.push(ToolCall {
                                id,
                                name,
                                arguments,
                                parse_error,
                                thought_signature: None,
                            });
                        }
                    }
                }
            }
            "response.completed" | "response.incomplete" => {
                if ev == "response.incomplete" {
                    let reason = v
                        .pointer("/response/incomplete_details/reason")
                        .and_then(|s| s.as_str());
                    self.finish_reason = Some(if reason == Some("content_filter") {
                        FinishReason::ContentFilter
                    } else {
                        FinishReason::Length
                    });
                }
                if let Some(resp_obj) = v.get("response") {
                    if ev == "response.completed"
                        && resp_obj["status"]
                            .as_str()
                            .is_some_and(|s| s != "completed")
                    {
                        bail!("响应状态冲突");
                    }
                    if let Some(t) = resp_obj
                        .pointer("/usage/total_tokens")
                        .and_then(|u| u.as_u64())
                    {
                        self.tokens = t;
                    }
                    let parsed = parse_responses_json(resp_obj, &mut |_| {});
                    self.cached_tokens = self.cached_tokens.max(parsed.cached_tokens);
                    if self.finish_reason.is_none() {
                        self.finish_reason = Some(parsed.finish_reason);
                    }
                    if self.text.is_empty() && !parsed.text.is_empty() {
                        on_delta(&parsed.text);
                        self.text = parsed.text;
                    }
                    for tc in parsed.tool_calls {
                        if !self.tool_calls.iter().any(|c| c.id == tc.id) {
                            self.tool_calls.push(tc);
                        }
                    }
                }
            }
            "response.failed" | "error" => {
                let msg = v
                    .pointer("/response/error/message")
                    .or_else(|| v.pointer("/error/message"))
                    .or_else(|| v.get("message"))
                    .and_then(|s| s.as_str())
                    .unwrap_or("Responses 流返回错误");
                bail!("{msg}");
            }
            _ => {}
        }
        Ok(())
    }

    fn finish(mut self) -> TurnOutput {
        // An overall completion cannot finalize an unfinished function item.
        if !self.pending_calls.is_empty() {
            self.tool_calls.clear();
            self.finish_reason = Some(FinishReason::Other);
        }
        let finish_reason = self.finish_reason.unwrap_or(FinishReason::Other);
        TurnOutput {
            text: self.text,
            tool_calls: self.tool_calls,
            tokens: self.tokens,
            cached_tokens: self.cached_tokens,
            streamed: true,
            finish_reason,
        }
    }
}

/// Build Anthropic `messages` merging any consecutive `role: "user"` blocks (prevents HTTP 400 after steer/retry).
fn build_anthropic_messages(messages: &[AgentMsg]) -> Vec<Value> {
    let mut api_msgs: Vec<(String, Vec<Value>)> = Vec::new();
    let push_blocks = |api_msgs: &mut Vec<(String, Vec<Value>)>, role: &str, mut blocks: Vec<Value>| {
        if blocks.is_empty() {
            return;
        }
        if let Some((last_role, last_blocks)) = api_msgs.last_mut() {
            if last_role == role {
                last_blocks.append(&mut blocks);
                return;
            }
        }
        api_msgs.push((role.to_string(), blocks));
    };

    for m in messages {
        match m {
            AgentMsg::User { text, images_b64 } => {
                let mut content = vec![json!({"type": "text", "text": text})];
                for b64 in images_b64 {
                    content.push(json!({
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}
                    }));
                }
                push_blocks(&mut api_msgs, "user", content);
            }
            AgentMsg::Assistant { text, tool_calls } => {
                let mut content = Vec::new();
                if !text.is_empty() {
                    content.push(json!({"type": "text", "text": text}));
                }
                for tc in tool_calls {
                    content.push(json!({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.arguments
                    }));
                }
                push_blocks(&mut api_msgs, "assistant", content);
            }
            AgentMsg::ToolResult {
                call_id,
                text,
                image_b64,
                ..
            } => {
                let mut res_content = vec![json!({"type": "text", "text": text})];
                if let Some(b64) = image_b64 {
                    res_content.push(json!({
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}
                    }));
                }
                push_blocks(
                    &mut api_msgs,
                    "user",
                    vec![json!({
                        "type": "tool_result",
                        "tool_use_id": call_id,
                        "content": res_content
                    })],
                );
            }
        }
    }

    api_msgs
        .into_iter()
        .map(|(role, content)| json!({"role": role, "content": content}))
        .collect()
}

async fn call_anthropic(
    cfg: &ProviderConfig,
    api_key: &str,
    system_prompt: &str,
    messages: &[AgentMsg],
    tools: &[ToolSpec],
    stop_flag: &Arc<AtomicBool>,
    on_delta: &mut dyn FnMut(&str),
) -> Result<TurnOutput> {
    let client = shared_client(&cfg.url)?;
    let url = endpoint_for(&cfg.url, Protocol::AnthropicMessages, "/messages")?;
    let api_msgs = build_anthropic_messages(messages);

    let mut body = json!({
        "model": cfg.model,
        "system": [{
            "type": "text",
            "text": system_prompt,
            "cache_control": {"type": "ephemeral"}
        }],
        "messages": api_msgs,
        "stream": true,
        "max_tokens": 4096
    });
    if !tools.is_empty() {
        let mut tool_defs: Vec<Value> = tools
            .iter()
            .map(|t| json!({
                "name": t.name,
                "description": t.description,
                "input_schema": t.parameters
            }))
            .collect();
        if let Some(last) = tool_defs.last_mut().and_then(|v| v.as_object_mut()) {
            last.insert("cache_control".into(), json!({"type": "ephemeral"}));
        }
        body["tools"] = Value::Array(tool_defs);
    }

    let req = client
        .post(&url)
        .header("x-api-key", api_key)
        .header("anthropic-version", "2023-06-01")
        .json(&body);
    let resp = send_cancellable(req, stop_flag, api_key, "请求 Anthropic Messages 失败").await?;
    let status = resp.status();
    let ct = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    if !status.is_success() {
        let raw = read_bounded_bytes(resp, stop_flag, api_key)
            .await
            .unwrap_or_default();
        let txt = String::from_utf8_lossy(&raw).to_string();
        let msg = serde_json::from_str::<Value>(&txt)
            .map(|v| extract_error(&v))
            .unwrap_or(txt);
        bail!("Anthropic 错误 ({status}): {}", scrub_secret(&msg, api_key));
    }

    if !ct.contains("text/event-stream") {
        let bytes = read_bounded_bytes(resp, stop_flag, api_key).await?;
        let v: Value = serde_json::from_slice(&bytes).context("解析 Anthropic 响应失败")?;
        let mut text = String::new();
        let mut tool_calls = Vec::new();
        if let Some(arr) = v.get("content").and_then(|c| c.as_array()) {
            for item in arr {
                match item.get("type").and_then(|s| s.as_str()) {
                    Some("text") => {
                        if let Some(t) = item.get("text").and_then(|s| s.as_str()) {
                            text.push_str(t);
                            on_delta(t);
                        }
                    }
                    Some("tool_use") => {
                        let id = item
                            .get("id")
                            .and_then(|s| s.as_str())
                            .unwrap_or("tu_0")
                            .to_string();
                        let name = item
                            .get("name")
                            .and_then(|s| s.as_str())
                            .unwrap_or("")
                            .to_string();
                        let arguments = item.get("input").cloned().unwrap_or_else(|| json!({}));
                        if !name.is_empty() {
                            tool_calls.push(ToolCall {
                                id,
                                name,
                                arguments,
                                parse_error: None,
                                thought_signature: None,
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
        let tokens = v
            .pointer("/usage/input_tokens")
            .and_then(|u| u.as_u64())
            .unwrap_or(0)
            + v.pointer("/usage/output_tokens")
                .and_then(|u| u.as_u64())
                .unwrap_or(0);
        let finish_reason = map_stop(
            Protocol::AnthropicMessages,
            v["stop_reason"].as_str().unwrap_or(""),
        );
        return Ok(TurnOutput {
            text,
            tool_calls,
            tokens,
            cached_tokens: cache_read_tokens(&v),
            streamed: false,
            finish_reason,
        });
    }

    // Full Anthropic SSE streaming parser
    let mut text = String::new();
    let mut blocks: std::collections::HashMap<usize, (String, String, String)> =
        std::collections::HashMap::new();
    let mut tool_calls = Vec::new();
    let mut input_tokens = 0u64;
    let mut cached_tokens = 0u64;
    let mut output_tokens = 0u64;
    let mut finish_reason = FinishReason::Other;
    let mut message_stop = false;

    read_sse_lines(resp, stop_flag, api_key, |line| {
        let Some(data) = line.strip_prefix("data:") else {
            return Ok(());
        };
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            return Ok(());
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else {
            return Ok(());
        };
        match v.get("type").and_then(|s| s.as_str()).unwrap_or("") {
            "message_start" => {
                cached_tokens = cached_tokens.max(cache_read_tokens(&v));
                if let Some(t) = v
                    .pointer("/message/usage/input_tokens")
                    .and_then(|u| u.as_u64())
                {
                    input_tokens = t;
                }
            }
            "message_stop" => message_stop = true,
            "message_delta" => {
                cached_tokens = cached_tokens.max(cache_read_tokens(&v));
                if let Some(t) = v.pointer("/usage/output_tokens").and_then(|u| u.as_u64()) {
                    output_tokens = t;
                }
                if let Some(sr) = v.pointer("/delta/stop_reason").and_then(|s| s.as_str()) {
                    finish_reason = map_stop(Protocol::AnthropicMessages, sr);
                }
            }
            "content_block_start" => {
                let idx = v.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;
                if let Some(cb) = v.get("content_block") {
                    if cb.get("type").and_then(|s| s.as_str()) == Some("tool_use") {
                        let id = cb
                            .get("id")
                            .and_then(|s| s.as_str())
                            .unwrap_or("tu_0")
                            .to_string();
                        let name = cb
                            .get("name")
                            .and_then(|s| s.as_str())
                            .unwrap_or("")
                            .to_string();
                        blocks.insert(idx, (id, name, String::new()));
                    }
                }
            }
            "content_block_delta" => {
                let idx = v.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;
                if let Some(delta) = v.get("delta") {
                    match delta.get("type").and_then(|s| s.as_str()) {
                        Some("text_delta") => {
                            if let Some(d) = delta.get("text").and_then(|s| s.as_str()) {
                                if !d.is_empty() {
                                    text.push_str(d);
                                    on_delta(d);
                                }
                            }
                        }
                        Some("input_json_delta") => {
                            if let Some(d) = delta.get("partial_json").and_then(|s| s.as_str()) {
                                if let Some(entry) = blocks.get_mut(&idx) {
                                    entry.2.push_str(d);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            "content_block_stop" => {
                let idx = v.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;
                if let Some((id, name, raw_json)) = blocks.remove(&idx) {
                    if !name.is_empty() {
                        let (arguments, parse_error) = parse_tool_args(&raw_json);
                        tool_calls.push(ToolCall {
                            id,
                            name,
                            arguments,
                            parse_error,
                            thought_signature: None,
                        });
                    }
                }
            }
            "error" => {
                let msg = extract_error(&v);
                bail!("Anthropic 流错误: {msg}");
            }
            _ => {}
        }
        Ok(())
    })
    .await?;

    if !message_stop || !blocks.is_empty() {
        finish_reason = FinishReason::Other;
    }

    Ok(TurnOutput {
        text,
        tool_calls,
        tokens: input_tokens + output_tokens,
        cached_tokens,
        streamed: true,
        finish_reason,
    })
}

/// Convert standard JSON Schema into Google Gemini OpenAPI 3.0 `Schema` format:
/// - Replaces array union types like `{"type": ["array", "null"]}` with `{"type": "ARRAY", "nullable": true}`
///   (Gemini API rejects array-valued `type` with HTTP 400 INVALID_ARGUMENT).
/// - Strips unsupported keywords (`$schema`, `additionalProperties`) and recurses into `properties`/`items`.
pub fn sanitize_schema_for_gemini(schema: &Value) -> Value {
    let Some(obj) = schema.as_object() else {
        return schema.clone();
    };
    let mut out = serde_json::Map::new();
    let mut nullable = obj
        .get("nullable")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    for (k, v) in obj {
        match k.as_str() {
            "$schema" | "additionalProperties" | "nullable" => {}
            "type" => match v {
                Value::String(s) => {
                    out.insert("type".into(), Value::String(s.to_ascii_uppercase()));
                }
                Value::Array(arr) => {
                    let mut primary: Option<String> = None;
                    for item in arr {
                        if let Some(ts) = item.as_str() {
                            if ts.eq_ignore_ascii_case("null") {
                                nullable = true;
                            } else if primary.is_none() {
                                primary = Some(ts.to_ascii_uppercase());
                            }
                        }
                    }
                    if let Some(p) = primary {
                        out.insert("type".into(), Value::String(p));
                    }
                }
                _ => {}
            },
            "properties" => {
                if let Some(pm) = v.as_object() {
                    let mut np = serde_json::Map::new();
                    for (pk, pv) in pm {
                        np.insert(pk.clone(), sanitize_schema_for_gemini(pv));
                    }
                    out.insert("properties".into(), Value::Object(np));
                }
            }
            "items" => {
                out.insert("items".into(), sanitize_schema_for_gemini(v));
            }
            _ => {
                out.insert(k.clone(), v.clone());
            }
        }
    }
    if nullable {
        out.insert("nullable".into(), Value::Bool(true));
    }
    Value::Object(out)
}

/// Build Gemini `contents` merging consecutive same-role entries (required for multi-tool `functionResponse` turns).
fn build_gemini_contents(messages: &[AgentMsg]) -> Vec<Value> {
    let mut merged: Vec<(String, Vec<Value>)> = Vec::new();
    let push_parts = |merged: &mut Vec<(String, Vec<Value>)>, role: &str, mut parts: Vec<Value>| {
        if parts.is_empty() {
            return;
        }
        if let Some((last_role, last_parts)) = merged.last_mut() {
            if last_role == role {
                last_parts.append(&mut parts);
                return;
            }
        }
        merged.push((role.to_string(), parts));
    };

    for m in messages {
        match m {
            AgentMsg::User { text, images_b64 } => {
                let mut parts = vec![json!({"text": text})];
                for b64 in images_b64 {
                    parts.push(json!({"inline_data": {"mime_type": "image/jpeg", "data": b64}}));
                }
                push_parts(&mut merged, "user", parts);
            }
            AgentMsg::Assistant { text, tool_calls } => {
                let mut parts = Vec::new();
                if !text.is_empty() {
                    parts.push(json!({"text": text}));
                }
                for tc in tool_calls {
                    let mut p = json!({"functionCall": {"name": tc.name, "args": tc.arguments}});
                    if let Some(ref sig) = tc.thought_signature {
                        p["thoughtSignature"] = Value::String(sig.clone());
                    }
                    parts.push(p);
                }
                push_parts(&mut merged, "model", parts);
            }
            AgentMsg::ToolResult {
                name,
                text,
                image_b64,
                ..
            } => {
                let mut parts = vec![json!({
                    "functionResponse": {
                        "name": name,
                        "response": {"result": text}
                    }
                })];
                if let Some(b64) = image_b64 {
                    parts.push(json!({"inline_data": {"mime_type": "image/jpeg", "data": b64}}));
                }
                push_parts(&mut merged, "user", parts);
            }
        }
    }

    merged
        .into_iter()
        .map(|(role, parts)| json!({"role": role, "parts": parts}))
        .collect()
}

async fn call_gemini(
    cfg: &ProviderConfig,
    api_key: &str,
    system_prompt: &str,
    messages: &[AgentMsg],
    tools: &[ToolSpec],
    stop_flag: &Arc<AtomicBool>,
    on_delta: &mut dyn FnMut(&str),
) -> Result<TurnOutput> {
    let client = shared_client(&cfg.url)?;
    let enc_model = encode_model_segment(&cfg.model)?;
    // Use SSE streaming endpoint + x-goog-api-key header (NEVER put API key in URL query string!)
    let url = format!(
        "{}?alt=sse",
        endpoint_for(
            &cfg.url,
            Protocol::GoogleGenerativeAi,
            &format!("/models/{enc_model}:streamGenerateContent")
        )?
    );
    let contents = build_gemini_contents(messages);
    let mut body = json!({
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {"maxOutputTokens": 8192}
    });
    if !tools.is_empty() {
        body["tools"] = json!([{
            "functionDeclarations": tools.iter().map(|t| json!({
                "name": t.name,
                "description": t.description,
                "parameters": sanitize_schema_for_gemini(&t.parameters)
            })).collect::<Vec<_>>()
        }]);
    }

    let mut req = client.post(&url).json(&body);
    if !api_key.is_empty() {
        req = req.header("x-goog-api-key", api_key);
    }
    let resp = send_cancellable(req, stop_flag, api_key, "请求 Google Gemini 失败").await?;
    let status = resp.status();
    let ct = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    if !status.is_success() {
        let raw = read_bounded_bytes(resp, stop_flag, api_key)
            .await
            .unwrap_or_default();
        let txt = String::from_utf8_lossy(&raw).to_string();
        let msg = serde_json::from_str::<Value>(&txt)
            .map(|v| extract_error(&v))
            .unwrap_or(txt);
        bail!("Gemini 错误 ({status}): {}", scrub_secret(&msg, api_key));
    }

    let mut text = String::new();
    let mut tool_calls = Vec::new();
    let mut tokens = 0u64;
    let mut cached_tokens = 0u64;
    let mut call_seq = 0usize;
    let mut finish_reason = FinishReason::Other;

    let mut consume_chunk = |v: &Value, on_delta: &mut dyn FnMut(&str)| -> Result<()> {
        if v.get("error").is_some() {
            bail!("Gemini 流错误: {}", extract_error(v));
        }
        cached_tokens = cached_tokens.max(cache_read_tokens(v));
        if let Some(t) = v
            .pointer("/usageMetadata/totalTokenCount")
            .and_then(|u| u.as_u64())
        {
            tokens = t;
        }
        if let Some(fr) = v
            .pointer("/candidates/0/finishReason")
            .and_then(|s| s.as_str())
        {
            finish_reason = map_stop(Protocol::GoogleGenerativeAi, fr);
        }
        if let Some(parts) = v
            .pointer("/candidates/0/content/parts")
            .and_then(|p| p.as_array())
        {
            for p in parts {
                let is_thought = p.get("thought").and_then(|b| b.as_bool()).unwrap_or(false);
                if !is_thought {
                    if let Some(t) = p.get("text").and_then(|s| s.as_str()) {
                        if !t.is_empty() {
                            text.push_str(t);
                            on_delta(t);
                        }
                    }
                }
                if let Some(fc) = p.get("functionCall") {
                    let name = fc
                        .get("name")
                        .and_then(|s| s.as_str())
                        .unwrap_or("")
                        .to_string();
                    let arguments = fc.get("args").cloned().unwrap_or_else(|| json!({}));
                    let thought_signature = p
                        .get("thoughtSignature")
                        .and_then(|s| s.as_str())
                        .map(String::from);
                    if !name.is_empty() {
                        tool_calls.push(ToolCall {
                            id: format!("gem_{call_seq}"),
                            name,
                            arguments,
                            parse_error: None,
                            thought_signature,
                        });
                        call_seq += 1;
                    }
                }
            }
        }
        Ok(())
    };

    if !ct.contains("text/event-stream") {
        let bytes = read_bounded_bytes(resp, stop_flag, api_key).await?;
        let v: Value = serde_json::from_slice(&bytes).context("解析 Gemini 响应失败")?;
        if let Some(arr) = v.as_array() {
            for item in arr {
                consume_chunk(item, on_delta)?;
            }
        } else {
            consume_chunk(&v, on_delta)?;
        }
        if !tool_calls.is_empty() && finish_reason == FinishReason::Stop {
            finish_reason = FinishReason::ToolCalls;
        }
        return Ok(TurnOutput {
            text,
            tool_calls,
            tokens,
            cached_tokens,
            streamed: false,
            finish_reason,
        });
    }

    read_sse_lines(resp, stop_flag, api_key, |line| {
        let Some(data) = line.strip_prefix("data:") else {
            return Ok(());
        };
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            return Ok(());
        }
        if let Ok(v) = serde_json::from_str::<Value>(data) {
            consume_chunk(&v, on_delta)?;
        }
        Ok(())
    })
    .await?;

    if !tool_calls.is_empty() && finish_reason == FinishReason::Stop {
        finish_reason = FinishReason::ToolCalls;
    }
    Ok(TurnOutput {
        text,
        tool_calls,
        tokens,
        cached_tokens,
        streamed: true,
        finish_reason,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn local_models_bypass_proxy_and_remote_https_uses_connect() {
        // Isolate proxy variables from other tests and from the desktop's real proxy.
        const CHILD: &str = "PORTRAITLAB_PROXY_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let proxy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let address = format!("http://{}", proxy.local_addr().unwrap());
            let mut child = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "llm::tests::local_models_bypass_proxy_and_remote_https_uses_connect"])
                .env(CHILD, "1")
                .env("HTTP_PROXY", &address)
                .env("HTTPS_PROXY", &address)
                .env("NO_PROXY", "unused.invalid")
                .spawn()
                .unwrap();
            use tokio::io::AsyncBufReadExt;
            proxy.set_nonblocking(true).unwrap();
            let proxy = tokio::net::TcpListener::from_std(proxy).unwrap();
            let line = tokio::time::timeout(Duration::from_secs(8), async {
                let (stream, _) = proxy.accept().await.unwrap();
                let mut lines = tokio::io::BufReader::new(stream).lines();
                lines.next_line().await.unwrap().unwrap()
            }).await.expect("missing proxy CONNECT");
            assert_eq!(line, "CONNECT model.invalid:443 HTTP/1.1");
            assert!(child.wait().unwrap().success());
            return;
        }
        let remote = "https://model.invalid";
        // The parent closes the tunnel after reading CONNECT.
        assert!(shared_client(remote).unwrap().get(remote).send().await.is_err());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1/models", listener.local_addr().unwrap());
        let request = shared_client(&url).unwrap().get(&url).send();
        let receive = async { drop(listener.accept().await.unwrap()); };
        tokio::time::timeout(Duration::from_secs(3), async {
            let _ = tokio::join!(request, receive);
        }).await.expect("local request must reach the loopback listener");
    }

    #[test]
    fn counts_cache_reads_but_never_writes_or_total_prompt_tokens() {
        for v in [
            json!({"usage":{"input_tokens_details":{"cached_tokens":101}}}),
            json!({"usage":{"prompt_tokens_details":{"cached_tokens":101}}}),
            json!({"usage":{"cache_read_input_tokens":101}}),
            json!({"message":{"usage":{"cache_read_input_tokens":101}}}),
            json!({"usageMetadata":{"cachedContentTokenCount":101}}),
        ] { assert_eq!(cache_read_tokens(&v),101); }
        assert_eq!(cache_read_tokens(&json!({"usage":{"input_tokens":500,"cache_creation_input_tokens":499}})),0);
    }

    #[test]
    fn prefix_cache_is_stable_and_compatible_with_other_providers() {
        let mut a = json!({"tools":[{"name":"adjust"}],"input":"photo A"});
        let mut b = json!({"tools":[{"name":"adjust"}],"input":"photo B"});
        let mut custom = a.clone();
        openai_cache_prefix(&mut a, "https://api.openai.com/v1/responses","style");
        openai_cache_prefix(&mut b, "https://api.openai.com/v1/chat/completions","style");
        assert!(a["prompt_cache_key"].is_string());
        assert_eq!(a["prompt_cache_key"],b["prompt_cache_key"]);
        openai_cache_prefix(&mut b, "https://api.openai.com/v1/responses","other");
        assert_ne!(a["prompt_cache_key"],b["prompt_cache_key"]);
        openai_cache_prefix(&mut custom, "https://example.com/v1/responses","style");
        assert!(custom.get("prompt_cache_key").is_none());
    }

    #[test]
    fn endpoint_builds_all_four_protocols() {
        assert_eq!(
            endpoint_for("https://api.openai.com", Protocol::OpenAiCompletions, "/chat/completions").unwrap(),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            endpoint_for("https://api.openai.com", Protocol::OpenAiResponses, "/responses").unwrap(),
            "https://api.openai.com/v1/responses"
        );
        assert_eq!(
            endpoint_for("https://api.anthropic.com", Protocol::AnthropicMessages, "/messages").unwrap(),
            "https://api.anthropic.com/v1/messages"
        );
        assert_eq!(
            endpoint_for("https://generativelanguage.googleapis.com/v1beta", Protocol::GoogleGenerativeAi, "/models").unwrap(),
            "https://generativelanguage.googleapis.com/v1beta/models"
        );
    }

    #[test]
    fn anthropic_and_gemini_merge_consecutive_user_and_tool_turns() {
        let msgs = vec![
            AgentMsg::User {
                text: "修亮".into(),
                images_b64: vec![],
            },
            AgentMsg::Assistant {
                text: "".into(),
                tool_calls: vec![
                    ToolCall {
                        id: "c1".into(),
                        name: "measure".into(),
                        arguments: json!({}),
                        parse_error: None,
                        thought_signature: None,
                    },
                    ToolCall {
                        id: "c2".into(),
                        name: "list_luts".into(),
                        arguments: json!({}),
                        parse_error: None,
                        thought_signature: None,
                    },
                ],
            },
            AgentMsg::ToolResult {
                call_id: "c1".into(),
                name: "measure".into(),
                text: "{}".into(),
                image_b64: None,
            },
            AgentMsg::ToolResult {
                call_id: "c2".into(),
                name: "list_luts".into(),
                text: "[]".into(),
                image_b64: None,
            },
            AgentMsg::User {
                text: "[用户实时纠偏] 暖一点".into(),
                images_b64: vec![],
            },
        ];

        let anth = build_anthropic_messages(&msgs);
        assert_eq!(anth.len(), 3, "Anthropic must merge tool_results + steer into ONE user turn");
        assert_eq!(anth[2]["role"], "user");
        assert_eq!(anth[2]["content"].as_array().unwrap().len(), 3);

        let gem = build_gemini_contents(&msgs);
        assert_eq!(gem.len(), 3, "Gemini must merge parallel functionResponses + steer into ONE user turn");
        assert_eq!(gem[2]["role"], "user");
        assert_eq!(gem[2]["parts"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn incomplete_tool_item_is_not_completed_by_response_event() {
        let mut acc = ResponsesSseAcc::default();
        for line in [
            r#"data: {"type":"response.output_item.added","item":{"id":"fc_1","call_id":"c1","type":"function_call","name":"adjust","arguments":"{}"}}"#,
            r#"data: {"type":"response.completed","response":{"output":[]}}"#,
        ] {
            acc.feed_line(line, &mut |_| {}).unwrap();
        }
        let out = acc.finish();
        assert!(out.tool_calls.is_empty());
        assert_eq!(out.finish_reason, FinishReason::Other);
    }

    #[test]
    fn responses_sse_parses_deltas_tool_calls_and_malformed_json_errors() {
        let mut acc = ResponsesSseAcc::default();
        let mut streamed = String::new();
        let lines = [
            r#"data: {"type":"response.output_text.delta","delta":"你好 "}"#,
            r#"data: {"type":"response.output_item.added","item":{"id":"fc_1","call_id":"call_1","type":"function_call","name":"adjust","arguments":""}}"#,
            r#"data: {"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"region\":\"global\",\"exposure\":0.4}"}"#,
            r#"data: {"type":"response.output_item.done","item":{"id":"fc_1","call_id":"call_1","type":"function_call","name":"adjust","arguments":""}}"#,
            r#"data: {"type":"response.completed","response":{"usage":{"total_tokens":123},"output":[]}}"#,
        ];
        for l in lines {
            acc.feed_line(l, &mut |d| streamed.push_str(d)).unwrap();
        }
        let out = acc.finish();
        assert_eq!(streamed, "你好 ");
        assert_eq!(out.tokens, 123);
        assert_eq!(out.tool_calls.len(), 1);
        assert!(out.tool_calls[0].parse_error.is_none());
        assert_eq!(out.tool_calls[0].arguments["exposure"], 0.4);

        let (_, err) = parse_tool_args("{\"enabled\": tru");
        assert!(err.is_some(), "truncated JSON must report parse_error instead of silent {{}}");
    }

    #[test]
    fn gemini_schema_sanitizer_and_thought_signature_roundtrip() {
        // Union type ["array", "null"] must become Gemini OpenAPI 3.0 ARRAY + nullable:true
        let compose_schema = json!({
            "type": "object",
            "properties": {
                "crop": {
                    "type": ["array", "null"],
                    "items": {"type": "number"},
                    "additionalProperties": false
                }
            },
            "additionalProperties": false
        });
        let san = sanitize_schema_for_gemini(&compose_schema);
        assert_eq!(san["type"], "OBJECT");
        assert!(san.get("additionalProperties").is_none());
        assert_eq!(san["properties"]["crop"]["type"], "ARRAY");
        assert_eq!(san["properties"]["crop"]["nullable"], true);
        assert_eq!(san["properties"]["crop"]["items"]["type"], "NUMBER");

        // Gemini history replay preserves thoughtSignature on functionCall parts
        let msgs = vec![
            AgentMsg::User { text: "修图".into(), images_b64: vec![] },
            AgentMsg::Assistant {
                text: "好的".into(),
                tool_calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "adjust".into(),
                    arguments: json!({"region": "global", "exposure": 0.3}),
                    parse_error: None,
                    thought_signature: Some("sig-abc-123".into()),
                }],
            },
        ];
        let gem = build_gemini_contents(&msgs);
        let parts = gem[1]["parts"].as_array().unwrap();
        let fc_part = parts.iter().find(|p| p.get("functionCall").is_some()).unwrap();
        assert_eq!(fc_part["thoughtSignature"], "sig-abc-123");

        // Incomplete OpenAI Responses SSE reports FinishReason::Length
        let mut acc = ResponsesSseAcc::default();
        acc.feed_line(
            r#"data: {"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"}}}"#,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(acc.finish().finish_reason, FinishReason::Length);

        // No text-only DeepSeek chat preset remains in multimodal PRESETS
        assert!(PRESETS.iter().all(|p| p.model != "deepseek-chat"));
    }
}

#[test]
fn partial_streams_and_non_terminal_reasons_cannot_complete() {
    for p in Protocol::ALL {
        assert_eq!(map_stop(*p, ""), FinishReason::Other);
    }
    for (p, token) in [
        (Protocol::OpenAiCompletions, "length"),
        (Protocol::AnthropicMessages, "max_tokens"),
        (Protocol::GoogleGenerativeAi, "CONTINUATION"),
        (Protocol::OpenAiResponses, "max_output_tokens"),
    ] {
        assert_eq!(map_stop(p, token), FinishReason::Length);
    }
    let mut acc = ResponsesSseAcc::default();
    acc.feed_line(
        r#"data: {"type":"response.output_text.delta","delta":"partial"}"#,
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(acc.finish().finish_reason, FinishReason::Other);
}
