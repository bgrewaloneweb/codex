use aws_smithy_eventstream::frame::DecodedFrame;
use aws_smithy_eventstream::frame::MessageFrameDecoder;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::BytesMut;
use codex_client::EncodedJsonBody;
use codex_client::HttpTransport;
use codex_client::RequestTelemetry;
use codex_client::StreamResponse;
use futures::StreamExt;
use http::HeaderValue;
use http::Method;
use serde_json::Value;
use serde_json::json;
use sha2::Digest;
use sha2::Sha256;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;

use codex_protocol::models::ContentItem;
use codex_protocol::models::FunctionCallOutputBody;
use codex_protocol::models::FunctionCallOutputContentItem;
use codex_protocol::models::ImageReference;
use codex_protocol::models::ResponseItem;
use codex_protocol::models::plaintext_agent_message_content;
use codex_protocol::protocol::TokenUsage;

use crate::Provider;
use crate::ResponseEvent;
use crate::ResponseStream;
use crate::ResponsesApiRequest;
use crate::ResponsesOptions;
use crate::SharedAuthProvider;
use crate::endpoint::session::EndpointSession;
use crate::error::ApiError;

const BEDROCK_REASONING_PREFIX: &str = "bedrock-converse-reasoning:";

/// Construct the native Runtime endpoint from its OpenAI-compatible base URL.
pub fn converse_provider(mut provider: Provider) -> Result<Provider, ApiError> {
    let base = provider.base_url.trim_end_matches('/');
    let root = base
        .strip_suffix("/openai/v1")
        .ok_or_else(|| ApiError::InvalidRequest {
            message: "Bedrock Converse requires a Runtime base URL ending in /openai/v1"
                .to_string(),
        })?;
    let url = url::Url::parse(root).map_err(|_| ApiError::InvalidRequest {
        message: "invalid Bedrock Runtime base URL".to_string(),
    })?;
    if !matches!(url.scheme(), "http" | "https")
        || url.host_str().is_none()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(ApiError::InvalidRequest {
            message: "invalid Bedrock Runtime base URL".to_string(),
        });
    }
    provider.base_url = root.to_string();
    Ok(provider)
}

/// Encode the model identifier as one URL path segment, including for ARNs.
pub fn converse_request_path(model: &str) -> Result<String, ApiError> {
    if model.is_empty() {
        return Err(ApiError::InvalidRequest {
            message: "Converse model ID is empty".to_string(),
        });
    }
    let mut url =
        url::Url::parse("http://localhost").map_err(|error| ApiError::Stream(error.to_string()))?;
    url.path_segments_mut()
        .map_err(|_| ApiError::Stream("cannot construct Converse path".to_string()))?
        .clear()
        .push("model")
        .push(model)
        .push("converse-stream");
    Ok(url.path().to_string())
}

/// Sends Bedrock ConverseStream requests using the existing signed HTTP transport.
pub struct ConverseClient<T: HttpTransport> {
    session: EndpointSession<T>,
}

impl<T: HttpTransport> ConverseClient<T> {
    pub fn new(transport: T, provider: Provider, auth: SharedAuthProvider) -> Self {
        Self {
            session: EndpointSession::new(transport, provider, auth),
        }
    }

    pub fn with_telemetry(mut self, telemetry: Option<Arc<dyn RequestTelemetry>>) -> Self {
        self.session = self.session.with_request_telemetry(telemetry);
        self
    }

    pub async fn stream_request_with_observer(
        &self,
        request: ResponsesApiRequest,
        options: ResponsesOptions,
        on_encoded: impl FnOnce(&bytes::Bytes),
    ) -> Result<ResponseStream, ApiError> {
        let mut tools: Vec<Value> = match request.tools.as_ref() {
            Some(tools) => serde_json::from_str(tools.as_raw_value().get()).map_err(|error| {
                ApiError::InvalidRequest {
                    message: format!("invalid tool definitions: {error}"),
                }
            })?,
            None => Vec::new(),
        };
        let mut input = Vec::with_capacity(request.input.len());
        for item in &request.input {
            if let ResponseItem::AdditionalTools {
                role,
                tools: additional,
                ..
            } = item
            {
                if role != "developer" {
                    return Err(ApiError::InvalidRequest {
                        message: "unsupported additional tools role".to_string(),
                    });
                }
                tools.extend(additional.iter().cloned());
            } else {
                input.push(item.clone());
            }
        }
        let tool_map = tool_map(&tools).map_err(|message| ApiError::InvalidRequest { message })?;
        let (mut body, model) = build_request("", &request.model, &input, &tools)
            .map_err(|message| ApiError::InvalidRequest { message })?;
        if let Some(effort) = request
            .reasoning
            .as_ref()
            .and_then(|reasoning| reasoning.effort.as_ref())
        {
            match effort.as_str() {
                // Claude always supports adaptive thinking. A setting carried over
                // from another model can use Claude's default effort.
                "none" => {}
                "low" | "medium" | "high" | "xhigh" | "max" => {
                    body["additionalModelRequestFields"] =
                        json!({"output_config": {"effort": effort.as_str()}});
                }
                _ => {
                    return Err(ApiError::InvalidRequest {
                        message: format!("unsupported Claude reasoning effort: {effort}"),
                    });
                }
            }
        }
        if let Some(format) = request.text.as_ref().and_then(|text| text.format.as_ref()) {
            body["outputConfig"] = json!({"textFormat": {"type": "json_schema", "structure": {"jsonSchema": {
                "name": format.name, "schema": format.schema.to_string()
            }}}});
        }
        if body["messages"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|message| {
                message["content"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|block| block.get("reasoningContent").is_some())
            })
        {
            // The tool list, instructions, and context can change during a thread.
            // Ask Claude to drop reasoning whose signature no longer matches the prefix.
            let fields = &mut body["additionalModelRequestFields"];
            fields["anthropic_beta"] = json!(["thinking-binding-controls-2026-08-01"]);
            fields["thinking"] = json!({"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}});
        }
        let path = converse_request_path(model)?;
        let encoded = EncodedJsonBody::encode(&body).map_err(|error| ApiError::InvalidRequest {
            message: error.to_string(),
        })?;
        on_encoded(encoded.shared_bytes());
        let response = self
            .session
            .stream_encoded_json_with(
                Method::POST,
                &path,
                options.extra_headers,
                Some(encoded),
                |req| {
                    req.headers.insert(
                        http::header::ACCEPT,
                        HeaderValue::from_static("application/vnd.amazon.eventstream"),
                    );
                    req.headers.insert(
                        http::header::CONTENT_TYPE,
                        HeaderValue::from_static("application/json"),
                    );
                },
            )
            .await?;
        Ok(spawn_converse_stream(
            response,
            self.session.provider().stream_idle_timeout,
            tool_map,
        ))
    }
}

enum OutputBlock {
    Text(String),
    Tool {
        name: String,
        call_id: String,
        input: String,
    },
    Reasoning {
        text: String,
        signature: String,
        redacted: Vec<u8>,
    },
}

/// Reassembles Bedrock content blocks while emitting Codex's incremental events.
#[derive(Default)]
pub(super) struct ConverseStreamAssembler {
    lifecycle: ConverseEventConverter,
    active: Option<(u64, OutputBlock)>,
    tools: HashMap<String, ToolIdentity>,
}

#[derive(Clone, Debug)]
pub(super) struct ToolIdentity {
    pub(super) name: String,
    pub(super) namespace: Option<String>,
    pub(super) custom: bool,
}

pub(super) fn tool_wire_name(namespace: Option<&str>, name: &str) -> Result<String, String> {
    let result = match namespace {
        Some(namespace) => format!("{namespace}__{name}"),
        None => name.to_string(),
    };
    if name.is_empty() || namespace == Some("") {
        return Err("tool name or namespace is empty".to_string());
    }
    if result.len() > 64
        || !result
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        let mut hash = Sha256::new();
        hash.update(namespace.unwrap_or("").as_bytes());
        hash.update([0]);
        hash.update(name.as_bytes());
        let digest = hash.finalize();
        return Ok(format!("codex_{:x}", digest)[..54].to_string());
    }
    Ok(result)
}

pub(super) fn tool_map(tools: &[Value]) -> Result<HashMap<String, ToolIdentity>, String> {
    fn add(
        map: &mut HashMap<String, ToolIdentity>,
        tool: &Value,
        namespace: Option<&str>,
    ) -> Result<(), String> {
        let kind = tool["type"].as_str().ok_or("tool type is missing")?;
        if kind != "function" && kind != "custom" {
            return Err(format!("unsupported Converse tool type: {kind}"));
        }
        let name = tool["name"].as_str().ok_or("tool name is missing")?;
        let wire_name = tool_wire_name(namespace, name)?;
        let identity = ToolIdentity {
            name: name.to_string(),
            namespace: namespace.map(str::to_string),
            custom: kind == "custom",
        };
        if map.insert(wire_name, identity).is_some() {
            return Err("tool names collide in Bedrock".to_string());
        }
        Ok(())
    }
    let mut map = HashMap::new();
    for tool in tools {
        if tool["type"] == "namespace" {
            let namespace = tool["name"]
                .as_str()
                .ok_or("tool namespace name is missing")?;
            for member in tool["tools"]
                .as_array()
                .ok_or("namespace tools are missing")?
            {
                add(&mut map, member, Some(namespace))?;
            }
        } else {
            add(&mut map, tool, None)?;
        }
    }
    Ok(map)
}

fn assistant_message(text: &str) -> ResponseItem {
    ResponseItem::Message {
        id: None,
        encrypted_content: None,
        status: None,
        role: "assistant".to_string(),
        content: vec![ContentItem::OutputText {
            text: text.to_string(),
            annotations: None,
            logprobs: None,
        }],
        phase: None,
        internal_chat_message_metadata_passthrough: None,
    }
}

fn assistant_tool(name: &str, call_id: &str, arguments: &str) -> ResponseItem {
    ResponseItem::FunctionCall {
        id: None,
        encrypted_content: None,
        status: None,
        name: name.to_string(),
        namespace: None,
        arguments: arguments.to_string(),
        encrypted_function_args: None,
        call_id: call_id.to_string(),
        internal_chat_message_metadata_passthrough: None,
    }
}

pub(super) fn mapped_tool(
    identity: &ToolIdentity,
    call_id: &str,
    arguments: &str,
    complete: bool,
) -> Result<ResponseItem, String> {
    if identity.custom {
        let input = if complete {
            serde_json::from_str::<Value>(arguments)
                .ok()
                .and_then(|v| v.get("input").and_then(Value::as_str).map(str::to_string))
                .ok_or("custom tool input must contain a string 'input'")?
        } else {
            String::new()
        };
        Ok(ResponseItem::CustomToolCall {
            id: None,
            encrypted_content: None,
            status: None,
            call_id: call_id.to_string(),
            name: identity.name.clone(),
            namespace: identity.namespace.clone(),
            input,
            internal_chat_message_metadata_passthrough: None,
        })
    } else {
        let mut item = assistant_tool(&identity.name, call_id, arguments);
        if let ResponseItem::FunctionCall {
            namespace,
            encrypted_function_args,
            ..
        } = &mut item
        {
            *namespace = identity.namespace.clone();
            // Converse and Anthropic deliver tool arguments as plaintext. Mark
            // collaboration messages accordingly for Codex's agent router.
            if namespace.as_deref() == Some("collaboration")
                && matches!(
                    identity.name.as_str(),
                    "spawn_agent" | "send_message" | "followup_task"
                )
            {
                *encrypted_function_args = Some(Vec::new());
            }
        }
        Ok(item)
    }
}

impl ConverseStreamAssembler {
    pub(super) fn new(tools: HashMap<String, ToolIdentity>) -> Self {
        Self {
            tools,
            ..Default::default()
        }
    }

    pub(super) fn convert(
        &mut self,
        event_type: &str,
        payload: &Value,
    ) -> Result<Vec<ResponseEvent>, String> {
        match event_type {
            "contentBlockStart" => {
                if !self.lifecycle.started
                    || self.lifecycle.stop_reason.is_some()
                    || self.active.is_some()
                {
                    return Err("unexpected Converse content block start".to_string());
                }
                let index = block_index(payload)?;
                let tool = payload
                    .pointer("/start/toolUse")
                    .ok_or("unsupported Converse content block start")?;
                let name = tool["name"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or("tool name is missing")?;
                let call_id = tool["toolUseId"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or("tool use ID is missing")?;
                let identity = self
                    .tools
                    .get(name)
                    .cloned()
                    .unwrap_or_else(|| ToolIdentity {
                        name: name.to_string(),
                        namespace: None,
                        custom: false,
                    });
                let event =
                    ResponseEvent::OutputItemAdded(mapped_tool(&identity, call_id, "", false)?);
                self.active = Some((
                    index,
                    OutputBlock::Tool {
                        name: name.to_string(),
                        call_id: call_id.to_string(),
                        input: String::new(),
                    },
                ));
                Ok(vec![event])
            }
            "contentBlockDelta" => {
                if !self.lifecycle.started || self.lifecycle.stop_reason.is_some() {
                    return Err("Converse content delta outside an active message".to_string());
                }
                let index = block_index(payload)?;
                let delta = payload
                    .get("delta")
                    .and_then(Value::as_object)
                    .ok_or("Converse delta is missing")?;
                let mut events = Vec::new();
                if let Some(text) = delta.get("text") {
                    let text = text.as_str().ok_or("Converse text delta is not a string")?;
                    if self.active.is_none() {
                        self.active = Some((index, OutputBlock::Text(String::new())));
                        events.push(ResponseEvent::OutputItemAdded(assistant_message("")));
                    }
                    match &mut self.active {
                        Some((active_index, OutputBlock::Text(content)))
                            if *active_index == index =>
                        {
                            content.push_str(text)
                        }
                        _ => {
                            return Err(
                                "Converse text delta has the wrong content block".to_string()
                            );
                        }
                    }
                    events.push(ResponseEvent::OutputTextDelta(text.to_string()));
                } else if let Some(tool) = delta.get("toolUse") {
                    let input = tool["input"]
                        .as_str()
                        .ok_or("Converse tool input delta is not a string")?;
                    match &mut self.active {
                        Some((
                            active_index,
                            OutputBlock::Tool {
                                name,
                                call_id,
                                input: content,
                            },
                        )) if *active_index == index => {
                            content.push_str(input);
                            if !self.tools.get(name).is_some_and(|tool| tool.custom) {
                                events.push(ResponseEvent::ToolCallInputDelta {
                                    item_id: call_id.clone(),
                                    call_id: Some(call_id.clone()),
                                    delta: input.to_string(),
                                });
                            }
                        }
                        _ => return Err("Converse tool delta has no matching start".to_string()),
                    }
                } else if let Some(reasoning) = delta.get("reasoningContent") {
                    if self.active.is_none() {
                        self.active = Some((
                            index,
                            OutputBlock::Reasoning {
                                text: String::new(),
                                signature: String::new(),
                                redacted: Vec::new(),
                            },
                        ));
                        events.push(ResponseEvent::OutputItemAdded(ResponseItem::Reasoning {
                            id: None,
                            summary: Vec::new(),
                            content: None,
                            encrypted_content: None,
                            internal_chat_message_metadata_passthrough: None,
                        }));
                    }
                    match &mut self.active {
                        Some((
                            active_index,
                            OutputBlock::Reasoning {
                                text,
                                signature,
                                redacted,
                            },
                        )) if *active_index == index => {
                            if let Some(value) = reasoning.get("text") {
                                let value = value.as_str().ok_or("invalid reasoning text")?;
                                text.push_str(value);
                                events.push(ResponseEvent::ReasoningContentDelta {
                                    delta: value.to_string(),
                                    content_index: 0,
                                });
                            } else if let Some(value) = reasoning.get("signature") {
                                signature
                                    .push_str(value.as_str().ok_or("invalid reasoning signature")?);
                            } else if let Some(value) = reasoning.get("redactedContent") {
                                let value = value.as_str().ok_or("invalid redacted reasoning")?;
                                redacted.extend(
                                    STANDARD
                                        .decode(value)
                                        .map_err(|_| "invalid redacted reasoning encoding")?,
                                );
                            } else {
                                return Err("unsupported reasoning delta".to_string());
                            }
                        }
                        _ => {
                            return Err(
                                "Converse reasoning delta has the wrong content block".to_string()
                            );
                        }
                    }
                } else {
                    return Err("unsupported Converse content delta".to_string());
                }
                Ok(events)
            }
            "contentBlockStop" => {
                let index = block_index(payload)?;
                let (active_index, block) = self
                    .active
                    .take()
                    .ok_or("Converse content block stopped without a start")?;
                if active_index != index {
                    return Err("Converse content block index mismatch".to_string());
                }
                let item = match block {
                    OutputBlock::Text(text) => assistant_message(&text),
                    OutputBlock::Tool {
                        name,
                        call_id,
                        input,
                    } => {
                        let parsed: Value = serde_json::from_str(&input)
                            .map_err(|_| "invalid streamed tool input")?;
                        if !parsed.is_object() {
                            return Err("streamed tool input must be a JSON object".to_string());
                        }
                        let identity = self.tools.get(&name).cloned().unwrap_or(ToolIdentity {
                            name,
                            namespace: None,
                            custom: false,
                        });
                        mapped_tool(&identity, &call_id, &input, true)?
                    }
                    OutputBlock::Reasoning {
                        text,
                        signature,
                        redacted,
                    } => {
                        if !redacted.is_empty() && (!text.is_empty() || !signature.is_empty()) {
                            return Err(
                                "mixed redacted and text reasoning in one block".to_string()
                            );
                        }
                        let reasoning = if redacted.is_empty() {
                            if signature.is_empty() {
                                return Err("Converse reasoning signature is missing".to_string());
                            }
                            json!({"reasoningText": {"text": text, "signature": signature}})
                        } else {
                            json!({"redactedContent": STANDARD.encode(redacted)})
                        };
                        ResponseItem::Reasoning {
                            id: None,
                            summary: Vec::new(),
                            content: None,
                            encrypted_content: Some(format!(
                                "{BEDROCK_REASONING_PREFIX}{reasoning}"
                            )),
                            internal_chat_message_metadata_passthrough: None,
                        }
                    }
                };
                Ok(vec![ResponseEvent::OutputItemDone(item)])
            }
            "messageStop" if self.active.is_some() => {
                Err("Converse message stopped before its content block".to_string())
            }
            _ => Ok(self
                .lifecycle
                .convert(event_type, payload)?
                .into_iter()
                .collect()),
        }
    }
}

fn block_index(payload: &Value) -> Result<u64, String> {
    payload["contentBlockIndex"]
        .as_u64()
        .ok_or_else(|| "Converse content block index is missing or invalid".to_string())
}

/// Decode AWS Event Stream frames and deliver translated events until completion.
fn spawn_converse_stream(
    mut response: StreamResponse,
    idle_timeout: Duration,
    tools: HashMap<String, ToolIdentity>,
) -> ResponseStream {
    let upstream_request_id = response
        .headers
        .get("x-amzn-requestid")
        .or_else(|| response.headers.get("x-amzn-request-id"))
        .and_then(|value| value.to_str().ok())
        .map(str::to_string);
    let (sender, rx_event) = mpsc::channel(1600);
    tokio::spawn(async move {
        let mut decoder = MessageFrameDecoder::new();
        let mut converter = ConverseStreamAssembler {
            tools,
            ..Default::default()
        };
        let mut buffer = BytesMut::new();
        loop {
            let next = tokio::select! {
                _ = sender.closed() => return,
                result = tokio::time::timeout(idle_timeout, response.bytes.next()) => result,
            };
            let chunk = match next {
                Ok(Some(Ok(bytes))) => bytes,
                Ok(Some(Err(error))) => {
                    let _ = sender.send(Err(ApiError::Transport(error))).await;
                    return;
                }
                Ok(None) => {
                    if !buffer.is_empty()
                        || converter.active.is_some()
                        || converter.lifecycle.finish().is_err()
                    {
                        let _ = sender
                            .send(Err(ApiError::Stream(
                                "Converse stream ended before completion".to_string(),
                            )))
                            .await;
                    }
                    return;
                }
                Err(_) => {
                    let _ = sender
                        .send(Err(ApiError::Stream(
                            "Converse stream timed out".to_string(),
                        )))
                        .await;
                    return;
                }
            };
            if buffer.len().saturating_add(chunk.len()) > 32 * 1024 * 1024 {
                let _ = sender
                    .send(Err(ApiError::Stream(
                        "Converse event frame exceeds size limit".to_string(),
                    )))
                    .await;
                return;
            }
            buffer.extend_from_slice(&chunk);
            loop {
                let frame = match decoder.decode_frame(&mut buffer) {
                    Ok(DecodedFrame::Incomplete) => break,
                    Ok(DecodedFrame::Complete(frame)) => frame,
                    Err(error) => {
                        let _ = sender
                            .send(Err(ApiError::Stream(format!(
                                "invalid Converse event frame: {error}"
                            ))))
                            .await;
                        return;
                    }
                };
                let header = |name: &str| {
                    frame
                        .headers()
                        .iter()
                        .find(|h| h.name().as_str() == name)
                        .and_then(|h| h.value().as_string().ok())
                        .map(|s| s.as_str())
                };
                let message_type = header(":message-type");
                if message_type != Some("event") {
                    let kind = header(":exception-type")
                        .or_else(|| header(":error-code"))
                        .unwrap_or("unknown");
                    let detail = serde_json::from_slice::<Value>(frame.payload())
                        .ok()
                        .and_then(|body| {
                            body.get("message")
                                .or_else(|| body.get("Message"))
                                .and_then(Value::as_str)
                                .map(str::to_string)
                        });
                    let message = match detail {
                        Some(detail) => format!("Bedrock Converse {kind}: {detail}"),
                        None => format!("Bedrock Converse stream error: {kind}"),
                    };
                    let error = match kind {
                        "throttlingException" => ApiError::RateLimitExceeded {
                            message,
                            retry_after: None,
                        },
                        "serviceUnavailableException"
                        | "internalServerException"
                        | "modelStreamErrorException" => ApiError::Retryable {
                            message,
                            retry_after: None,
                        },
                        "validationException" => ApiError::InvalidRequest { message },
                        _ => ApiError::Stream(message),
                    };
                    let _ = sender.send(Err(error)).await;
                    return;
                }
                let Some(event_type) = header(":event-type") else {
                    let _ = sender
                        .send(Err(ApiError::Stream(
                            "Converse event type is missing".to_string(),
                        )))
                        .await;
                    return;
                };
                let payload: Value = match serde_json::from_slice(frame.payload()) {
                    Ok(value) => value,
                    Err(error) => {
                        let _ = sender
                            .send(Err(ApiError::Stream(format!(
                                "invalid Converse event payload: {error}"
                            ))))
                            .await;
                        return;
                    }
                };
                if event_type == "messageStop" {
                    let error = match payload["stopReason"].as_str() {
                        Some("max_tokens") => Some(ApiError::ResponseIncomplete(Box::new(
                            codex_protocol::error::ResponseIncompleteError {
                                partial_output: Vec::new(),
                                reason: "max_tokens".to_string(),
                                response_id: None,
                                token_usage: None,
                            },
                        ))),
                        Some("model_context_window_exceeded") => {
                            Some(ApiError::ContextWindowExceeded)
                        }
                        Some("content_filtered") | Some("guardrail_intervened") => {
                            Some(ApiError::ContentFilter)
                        }
                        _ => None,
                    };
                    if let Some(error) = error {
                        let _ = sender.send(Err(error)).await;
                        return;
                    }
                }
                let events = match converter.convert(event_type, &payload) {
                    Ok(events) => events,
                    Err(error) => {
                        let _ = sender.send(Err(ApiError::Stream(error))).await;
                        return;
                    }
                };
                for event in events {
                    let done = matches!(event, ResponseEvent::Completed { .. });
                    if sender.send(Ok(event)).await.is_err() || done {
                        return;
                    }
                }
            }
        }
    });
    ResponseStream {
        routing_affinity: None,
        rx_event,
        upstream_request_id,
        interrupt: None,
    }
}

/// Convert a plain-text conversation message to Bedrock's format.
#[cfg(test)]
pub(crate) fn text_message(role: &str, text: &str) -> Result<Value, String> {
    match role {
        "user" | "assistant" => Ok(json!({
            "role": role,
            "content": [
                { "text": text }
            ]
        })),
        _ => Err(format!("unsupported Converse message role: {role}")),
    }
}

/// Convert a Codex text message into a Converse message.
pub(crate) fn convert_message(item: &ResponseItem) -> Result<Value, String> {
    match item {
        ResponseItem::Message {
            role,
            content,
            encrypted_content,
            ..
        } => {
            if encrypted_content.is_some() {
                return Err(
                    "encrypted message content cannot be translated to Converse".to_string()
                );
            }
            if !matches!(role.as_str(), "user" | "assistant" | "system" | "developer") {
                return Err(format!("unsupported Converse message role: {role}"));
            }
            if content.is_empty() {
                return Err("Converse messages must contain at least one content block".to_string());
            }
            let blocks = content
                .iter()
                .map(|item| match item {
                    ContentItem::InputText { text } | ContentItem::OutputText { text, .. } => {
                        Ok(json!({ "text": text }))
                    }
                    ContentItem::InputImage { image, .. } if role == "user" => image_block(image),
                    _ => Err("unsupported Converse message content".to_string()),
                })
                .collect::<Result<Vec<_>, _>>()?;
            let role = if role == "developer" {
                "system"
            } else {
                role.as_str()
            };
            Ok(json!({ "role": role, "content": blocks }))
        }

        ResponseItem::AgentMessage { author, content, .. } => {
            let text = plaintext_agent_message_content(content)
                .ok_or("Converse requires readable text for inter-agent messages")?;
            Ok(json!({"role": "user", "content": [{"text": format!("Message from agent {author}:\n{text}")}]}))
        }

        ResponseItem::Compaction { .. } | ResponseItem::ContextCompaction { .. } => Err(
            "Claude cannot read this provider-specific compaction checkpoint. Resume with the original provider or start a new session.".to_string(),
        ),

        _ => Err(format!(
            "unsupported Codex conversation item: {}",
            item.item_type()
        )),
    }
}

fn image_block(image: &ImageReference) -> Result<Value, String> {
    let ImageReference::Inline { image_url } = image else {
        return Err("Converse cannot read a Responses API file reference".to_string());
    };
    let (header, data) = image_url
        .split_once(',')
        .ok_or("Converse images must be inline base64 data URLs")?;
    let format = match header {
        "data:image/png;base64" => "png",
        "data:image/jpeg;base64" => "jpeg",
        "data:image/gif;base64" => "gif",
        "data:image/webp;base64" => "webp",
        _ => return Err("unsupported Converse image format or encoding".to_string()),
    };
    STANDARD
        .decode(data)
        .map_err(|_| "invalid base64 image data")?;
    Ok(json!({"image": {"format": format, "source": {"bytes": data}}}))
}

fn convert_text_delta(payload: &Value) -> Result<ResponseEvent, String> {
    let delta = &payload["delta"];
    if delta.is_null() {
        return Err("Bedrock Response event: 'delta' is missing".to_string());
    }

    let text = delta["text"]
        .as_str()
        .ok_or_else(|| "Bedrock Response event: 'text' is missing or not a string".to_string())?;

    Ok(ResponseEvent::OutputTextDelta(text.to_string()))
}

/// Convert a decoded Converse event into the corresponding Codex event.
fn convert_event(event_type: &str, payload: &Value) -> Result<ResponseEvent, String> {
    match event_type {
        "messageStart" => Ok(ResponseEvent::Created {
            response_id: None,
            cyber_access_program: None,
        }),
        "contentBlockDelta" => convert_text_delta(payload),
        _ => Err(format!("unsupported Converse event type: {event_type}")),
    }
}

/// Tracks the stop reason until Bedrock sends the subsequent usage metadata.
#[derive(Default)]
struct ConverseEventConverter {
    started: bool,
    stop_reason: Option<ConverseStopReason>,
    completed: bool,
}

#[derive(Clone, Copy)]
enum ConverseStopReason {
    EndTurn,
    ToolUse,
    StopSequence,
}

impl ConverseEventConverter {
    /// A stop event is buffered; completion is emitted only after usage arrives.
    fn convert(
        &mut self,
        event_type: &str,
        payload: &Value,
    ) -> Result<Option<ResponseEvent>, String> {
        if self.completed {
            return Err("Converse event received after completion".to_string());
        }

        match event_type {
            "messageStart" => {
                if self.started {
                    return Err("duplicate Converse messageStart".to_string());
                }
                self.started = true;
                convert_event(event_type, payload).map(Some)
            }
            "contentBlockDelta" => {
                if !self.started || self.stop_reason.is_some() {
                    return Err("Converse content delta outside an active message".to_string());
                }
                convert_event(event_type, payload).map(Some)
            }
            "messageStop" => {
                if !self.started || self.stop_reason.is_some() {
                    return Err("unexpected Converse messageStop".to_string());
                }
                let reason = payload["stopReason"]
                    .as_str()
                    .ok_or("Converse messageStop is missing a stop reason")?;
                self.stop_reason = Some(match reason {
                    "end_turn" => ConverseStopReason::EndTurn,
                    "tool_use" => ConverseStopReason::ToolUse,
                    "stop_sequence" => ConverseStopReason::StopSequence,
                    _ => return Err(format!("unsupported Converse stop reason: {reason}")),
                });
                Ok(None)
            }
            "metadata" => {
                let reason = self
                    .stop_reason
                    .ok_or("Converse metadata arrived before messageStop")?;
                let usage = parse_converse_usage(payload)?;
                self.completed = true;
                Ok(Some(ResponseEvent::Completed {
                    interrupted: false,
                    cyber_access_program: None,
                    // Converse doesn't return a Responses API response ID. An empty
                    // ID prevents reuse as a previous_response_id in Codex.
                    response_id: String::new(),
                    token_usage: Some(usage),
                    usage_metadata: None,
                    reasoning_removals: None,
                    // Converse does not report OpenAI engine timing.
                    engine_timing: None,
                    end_turn: match reason {
                        ConverseStopReason::EndTurn => Some(true),
                        ConverseStopReason::ToolUse => Some(false),
                        ConverseStopReason::StopSequence => None,
                    },
                }))
            }
            _ => Err(format!("unsupported Converse event type: {event_type}")),
        }
    }

    /// EOF is only successful once the stop and metadata have both arrived.
    fn finish(&self) -> Result<(), String> {
        if self.completed {
            Ok(())
        } else {
            Err("Converse stream ended before completion metadata".to_string())
        }
    }
}

fn parse_converse_usage(payload: &Value) -> Result<TokenUsage, String> {
    let usage = payload
        .get("usage")
        .and_then(Value::as_object)
        .ok_or("Converse metadata is missing usage")?;
    let required = |field: &str| -> Result<i64, String> {
        usage
            .get(field)
            .and_then(Value::as_i64)
            .filter(|value| *value >= 0)
            .ok_or_else(|| format!("Converse usage '{field}' is missing or invalid"))
    };
    let optional = |field: &str| -> Result<i64, String> {
        match usage.get(field) {
            None => Ok(0),
            Some(value) => value
                .as_i64()
                .filter(|value| *value >= 0)
                .ok_or_else(|| format!("Converse usage '{field}' is invalid")),
        }
    };
    Ok(TokenUsage {
        input_tokens: required("inputTokens")?,
        output_tokens: required("outputTokens")?,
        total_tokens: required("totalTokens")?,
        cached_input_tokens: optional("cacheReadInputTokens")?,
        cache_write_input_tokens: optional("cacheWriteInputTokens")?,
        reasoning_output_tokens: 0,
        codex_rollout_budget_units: None,
    })
}

pub(crate) fn convert_messages(items: &[ResponseItem]) -> Result<Vec<Value>, String> {
    let mut response_item_list: Vec<Value> = Vec::new();

    for item in items {
        let val = match item {
            ResponseItem::Reasoning {
                encrypted_content: Some(encoded),
                ..
            } => {
                let encoded = encoded
                    .strip_prefix(BEDROCK_REASONING_PREFIX)
                    .ok_or("reasoning was not generated by Bedrock Converse")?;
                let reasoning: Value = serde_json::from_str(encoded)
                    .map_err(|_| "invalid stored Converse reasoning")?;
                if !reasoning.is_object() {
                    return Err("invalid stored Converse reasoning".to_string());
                }
                json!({"role": "assistant", "content": [{"reasoningContent": reasoning}]})
            }
            ResponseItem::FunctionCall {
                name,
                namespace,
                arguments,
                call_id,
                encrypted_content,
                encrypted_function_args,
                ..
            } => {
                if encrypted_content.is_some()
                    || encrypted_function_args
                        .as_ref()
                        .is_some_and(|fields| !fields.is_empty())
                {
                    return Err(
                        "encrypted function calls are not supported by Converse".to_string()
                    );
                }
                let input: Value = serde_json::from_str(arguments)
                    .map_err(|error| format!("invalid function call arguments: {error}"))?;
                if !input.is_object() {
                    return Err("function call arguments must be a JSON object".to_string());
                }
                json!({"role": "assistant", "content": [{"toolUse": {
                    "toolUseId": call_id, "name": tool_wire_name(namespace.as_deref(), name)?, "input": input
                }}]})
            }
            ResponseItem::CustomToolCall {
                name,
                namespace,
                call_id,
                input,
                encrypted_content,
                ..
            } => {
                if encrypted_content.is_some() {
                    return Err(
                        "encrypted custom tool calls are not supported by Converse".to_string()
                    );
                }
                json!({"role": "assistant", "content": [{"toolUse": {"toolUseId": call_id, "name": tool_wire_name(namespace.as_deref(), name)?, "input": {"input": input}}}]})
            }
            ResponseItem::FunctionCallOutput {
                call_id: Some(call_id),
                output,
                ..
            }
            | ResponseItem::CustomToolCallOutput {
                call_id, output, ..
            } => {
                let mut content = match &output.body {
                    FunctionCallOutputBody::Text(text) if text.is_empty() => Vec::new(),
                    FunctionCallOutputBody::Text(text) => vec![json!({"text": text})],
                    FunctionCallOutputBody::ContentItems(items) => items
                        .iter()
                        .filter(|item| !matches!(item, FunctionCallOutputContentItem::InputText { text } if text.is_empty()))
                        .map(|item| match item {
                            FunctionCallOutputContentItem::InputText { text } => {
                                Ok(json!({"text": text}))
                            }
                            FunctionCallOutputContentItem::InputImage { image, .. } => {
                                image_block(image)
                            }
                            _ => Err("unsupported Converse tool output content".to_string()),
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                };
                if content.is_empty() {
                    content.push(json!({"text": "(no output)"}));
                }
                let mut result = json!({"toolUseId": call_id, "content": content});
                if let Some(success) = output.success {
                    result["status"] = json!(if success { "success" } else { "error" });
                }
                json!({"role": "user", "content": [{"toolResult": result}]})
            }
            _ => convert_message(item)?,
        };
        // Consecutive messages of the same role are one Converse message with
        // multiple content blocks, preserving their original order.
        if let Some(previous) = response_item_list.last_mut()
            && previous["role"] == val["role"]
        {
            let blocks = val["content"].as_array().ok_or("invalid message content")?;
            previous["content"]
                .as_array_mut()
                .ok_or("invalid message content")?
                .extend(blocks.iter().cloned());
        } else {
            response_item_list.push(val);
        }
    }

    Ok(response_item_list)
}

pub(crate) fn build_request<'a>(
    system_prompt: &str,
    model_id: &'a str,
    items: &[ResponseItem],
    tools: &[Value],
) -> Result<(Value, &'a str), String> {
    let mut system = Vec::new();
    if !system_prompt.is_empty() {
        system.push(json!({"text": system_prompt}));
    }
    let mut message_start = 0;
    for item in items {
        match item {
            ResponseItem::Message {
                role,
                content,
                encrypted_content,
                ..
            } if matches!(role.as_str(), "system" | "developer") => {
                if encrypted_content.is_some() {
                    return Err(
                        "encrypted system instructions cannot be translated to Converse"
                            .to_string(),
                    );
                }
                for block in content {
                    match block {
                        ContentItem::InputText { text } | ContentItem::OutputText { text, .. } => {
                            system.push(json!({"text": text}));
                        }
                        _ => {
                            return Err(
                                "unsupported Converse system instruction content".to_string()
                            );
                        }
                    }
                }
                message_start += 1;
            }
            _ => break,
        }
    }
    let mut messages = Vec::new();
    let mut pending_system = Vec::new();
    for mut message in convert_messages(&items[message_start..])? {
        if message["role"] == "system" {
            if let Some(blocks) = message["content"].as_array_mut() {
                pending_system.append(blocks);
            }
            continue;
        }
        if message["role"] == "assistant" && !pending_system.is_empty() {
            flush_system_messages(&mut messages, &mut pending_system, &mut system)?;
        }
        // Developer updates before a user message apply to the next assistant turn.
        // Converse places those updates after the corresponding user message.
        if let Some(previous) = messages.last_mut()
            && previous["role"] == message["role"]
            && message["role"] == "user"
        {
            let blocks = message["content"]
                .as_array_mut()
                .ok_or("invalid message content")?;
            previous["content"]
                .as_array_mut()
                .ok_or("invalid message content")?
                .append(blocks);
        } else {
            messages.push(message);
        }
    }
    flush_system_messages(&mut messages, &mut pending_system, &mut system)?;
    let tools = convert_tools(tools)?;
    preserve_historical_tool_results(&mut messages, &tools);
    let mut body = json!({
        "messages": messages
    });
    if !system.is_empty() {
        body["system"] = json!(system);
    }
    if !tools.is_empty() {
        body["toolConfig"] = json!({"tools": tools});
    }

    Ok((body, model_id))
}

// A tool may disappear after a model or configuration change. Keep its completed
// call and result readable in history without advertising it as an available tool.
fn preserve_historical_tool_results(messages: &mut [Value], tools: &[Value]) {
    let names: std::collections::HashSet<_> = tools
        .iter()
        .filter_map(|tool| tool["toolSpec"]["name"].as_str())
        .collect();
    let mut pending_calls = std::collections::HashSet::new();
    for index in 0..messages.len() {
        let (through_current, remaining) = messages.split_at_mut(index + 1);
        let message = &mut through_current[index];
        let assistant = message["role"] == "assistant";
        if !assistant && message["role"] != "user" {
            continue;
        }
        let Some(blocks) = message["content"].as_array_mut() else {
            continue;
        };
        if assistant {
            pending_calls.clear();
            let results: std::collections::HashSet<_> = remaining
                .first()
                .filter(|next| next["role"] == "user")
                .and_then(|next| next["content"].as_array())
                .into_iter()
                .flatten()
                .filter_map(|block| {
                    block
                        .pointer("/toolResult/toolUseId")
                        .and_then(Value::as_str)
                })
                .collect();
            for block in blocks {
                let Some(call) = block.get("toolUse") else {
                    continue;
                };
                if let Some(id) = call["toolUseId"].as_str()
                    && results.contains(id)
                    && call["name"]
                        .as_str()
                        .is_some_and(|name| names.contains(name))
                {
                    pending_calls.insert(id.to_owned());
                } else {
                    *block = json!({"text": format!("Previous tool call: {call}")});
                }
            }
        } else {
            for mut block in std::mem::take(blocks) {
                if let Some(result) = block.get_mut("toolResult")
                    && !result["toolUseId"]
                        .as_str()
                        .is_some_and(|id| pending_calls.remove(id))
                {
                    blocks.push(json!({"text": format!("Previous tool result for {}", result["toolUseId"])}));
                    if let Some(content) = result["content"].as_array_mut() {
                        blocks.append(content);
                    }
                } else {
                    blocks.push(block);
                }
            }
            // Claude requires structured results before other user content.
            blocks.sort_by_key(|block| block.get("toolResult").is_none());
        }
    }
}

fn flush_system_messages(
    messages: &mut Vec<Value>,
    pending: &mut Vec<Value>,
    system: &mut Vec<Value>,
) -> Result<(), String> {
    if pending.is_empty() {
        return Ok(());
    }
    match messages.last() {
        None => system.append(pending),
        Some(previous) if previous["role"] == "user" => {
            messages.push(json!({"role": "system", "content": std::mem::take(pending)}));
        }
        Some(_) => {
            return Err(
                "Converse needs a user message before applying later system instructions"
                    .to_string(),
            );
        }
    }
    Ok(())
}

/// Translate Responses-style function definitions into Converse tool specs.
fn convert_tools(tools: &[Value]) -> Result<Vec<Value>, String> {
    fn one(tool: &Value, namespace: Option<&str>) -> Result<Value, String> {
        let name = tool["name"].as_str().ok_or("tool name is missing")?;
        let wire_name = tool_wire_name(namespace, name)?;
        let schema = match tool["type"].as_str() {
            Some("function") => tool
                .get("parameters")
                .filter(|schema| schema.is_object())
                .cloned()
                .ok_or("function tool is missing its JSON input schema")?,
            Some("custom") => {
                json!({"type": "object", "properties": {"input": {"type": "string", "description": "The complete input for this tool."}}, "required": ["input"], "additionalProperties": false})
            }
            _ => return Err("unsupported Converse tool type".to_string()),
        };
        let mut spec = json!({"name": wire_name, "inputSchema": {"json": schema}});
        if let Some(description) = tool.get("description").and_then(Value::as_str) {
            spec["description"] = json!(description);
        }
        Ok(json!({"toolSpec": spec}))
    }
    tool_map(tools)?;
    let mut result = Vec::new();
    for tool in tools {
        if tool["type"] == "namespace" {
            let namespace = tool["name"]
                .as_str()
                .ok_or("tool namespace name is missing")?;
            for member in tool["tools"]
                .as_array()
                .ok_or("namespace tools are missing")?
            {
                result.push(one(member, Some(namespace))?);
            }
        } else {
            result.push(one(tool, None)?);
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_user_message() {
        let msg = text_message("user", "Hello").unwrap();
        assert_eq!(msg["role"], "user");
        assert_eq!(msg["content"][0]["text"], "Hello");
    }

    #[test]
    fn reject_unsupported_role() {
        let err = text_message("system", "Hello").unwrap_err();
        assert_eq!(err, "unsupported Converse message role: system");
    }

    #[test]
    fn preserves_multiple_blocks_and_adjacent_messages() {
        let items: Vec<ResponseItem> = serde_json::from_value(json!([
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "first"},
                {"type": "input_text", "text": "second"}
            ]},
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "third"}
            ]}
        ]))
        .unwrap();
        assert_eq!(
            convert_messages(&items).unwrap(),
            vec![json!({
                "role": "user", "content": [
                    {"text": "first"}, {"text": "second"}, {"text": "third"}
                ]
            })]
        );
    }

    #[test]
    fn converts_function_call_and_result_without_losing_id() {
        let items: Vec<ResponseItem> = serde_json::from_value(json!([
            {"type": "function_call", "name": "read_file", "arguments": "{\"path\":\"x\"}", "call_id": "call-1"},
            {"type": "function_call_output", "call_id": "call-1", "output": "file contents"}
        ])).unwrap();
        assert_eq!(
            convert_messages(&items).unwrap(),
            vec![
                json!({"role": "assistant", "content": [{"toolUse": {
                    "toolUseId": "call-1", "name": "read_file", "input": {"path": "x"}
                }}]}),
                json!({"role": "user", "content": [{"toolResult": {
                    "toolUseId": "call-1", "content": [{"text": "file contents"}]
                }}]})
            ]
        );
    }

    #[test]
    fn preserves_tool_history_after_the_tool_is_removed() {
        let items: Vec<ResponseItem> = serde_json::from_value(json!([
            {"type":"message", "role":"user", "content":[{"type":"input_text", "text":"Read the file"}]},
            {"type":"function_call", "name":"read_file", "arguments":"{\"path\":\"x\"}", "call_id":"call-1"},
            {"type":"function_call_output", "call_id":"call-1", "output":"file contents"}
        ])).unwrap();
        let current_tools =
            [json!({"type":"function", "name":"read_file", "parameters":{"type":"object"}})];
        let (active, _) = build_request("", "test-model", &items, &current_tools).unwrap();
        assert_eq!(
            active["messages"][1]["content"][0]["toolUse"]["toolUseId"],
            "call-1"
        );
        assert_eq!(
            active["messages"][2]["content"][0]["toolResult"]["toolUseId"],
            "call-1"
        );
        let (removed, _) = build_request("", "test-model", &items, &[]).unwrap();
        assert!(removed.get("toolConfig").is_none());
        assert!(
            removed["messages"][1]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("read_file")
        );
        assert_eq!(
            removed["messages"][2]["content"][1]["text"],
            "file contents"
        );
    }

    #[test]
    fn rejects_unsupported_items_instead_of_dropping_them() {
        let item: ResponseItem = serde_json::from_value(json!({
            "type": "message", "role": "user", "content": [
                {"type": "input_image", "image_url": "https://example.com/image.png"}
            ]
        }))
        .unwrap();
        assert!(convert_messages(&[item]).is_err());
    }

    #[test]
    fn converts_inline_image_without_fetching_urls() {
        let item: ResponseItem = serde_json::from_value(json!({
            "type": "message", "role": "user", "content": [
                {"type": "input_image", "image_url": "data:image/png;base64,aGk="}
            ]
        }))
        .unwrap();
        assert_eq!(
            convert_messages(&[item]).unwrap(),
            vec![json!({
                "role": "user", "content": [{"image": {
                    "format": "png", "source": {"bytes": "aGk="}
                }}]
            })]
        );
    }

    #[test]
    fn builds_request_with_system_and_function_tools() {
        let items: Vec<ResponseItem> = serde_json::from_value(json!([
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "Read the file"}
            ]}
        ]))
        .unwrap();
        let tools = [json!({
            "type": "function", "name": "read_file", "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
        })];
        let (body, model) =
            build_request("Follow instructions", "eu.example", &items, &tools).unwrap();
        assert_eq!(model, "eu.example");
        assert_eq!(body["system"], json!([{"text": "Follow instructions"}]));
        assert_eq!(
            body["toolConfig"]["tools"][0]["toolSpec"]["name"],
            "read_file"
        );
        assert_eq!(
            body["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"],
            tools[0]["parameters"]
        );
    }

    #[test]
    fn rejects_unsupported_tool_definitions() {
        assert!(convert_tools(&[json!({"type": "web_search"})]).is_err());
    }

    #[test]
    fn request_places_leading_system_and_developer_messages_in_system_blocks() {
        let items: Vec<ResponseItem> = serde_json::from_value(json!([
            {"type": "message", "role": "system", "content": [{"type": "input_text", "text": "System"}]},
            {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Developer"}]},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hello"}]}
        ])).unwrap();
        let (body, _) = build_request("Base", "test-model", &items, &[]).unwrap();
        assert_eq!(
            body["system"],
            json!([{"text": "Base"}, {"text": "System"}, {"text": "Developer"}])
        );
        assert_eq!(
            body["messages"],
            json!([{"role": "user", "content": [{"text": "Hello"}]}])
        );
    }

    #[test]
    fn convert_text_delta_is_missing() {
        let payload = json!({});
        let err = convert_text_delta(&payload).unwrap_err();
        assert_eq!(err, "Bedrock Response event: 'delta' is missing");
        let payload = json!({"delta": {}});
        let err = convert_text_delta(&payload).unwrap_err();
        assert_eq!(
            err,
            "Bedrock Response event: 'text' is missing or not a string"
        );
    }

    #[test]
    fn convert_text_delta_preserves_text() {
        let payload = json!({ "delta": { "text": "Hello" } });
        let event = convert_text_delta(&payload).unwrap();

        match event {
            ResponseEvent::OutputTextDelta(text) => assert_eq!(text, "Hello"),
            _ => panic!("expected a text delta"),
        }
    }

    #[test]
    fn convert_text_delta_rejects_non_string() {
        let payload = json!({ "delta": { "text": 42 } });
        let err = convert_text_delta(&payload).unwrap_err();

        assert_eq!(
            err,
            "Bedrock Response event: 'text' is missing or not a string"
        );
    }

    #[test]
    fn convert_event_handles_message_start() {
        let event = convert_event("messageStart", &json!({ "role": "assistant" })).unwrap();
        assert!(matches!(
            event,
            ResponseEvent::Created {
                response_id: None,
                cyber_access_program: None,
            }
        ));
    }

    #[test]
    fn convert_event_handles_text_delta() {
        let payload = json!({ "contentBlockIndex": 0, "delta": { "text": "Hello" } });
        let event = convert_event("contentBlockDelta", &payload).unwrap();
        match event {
            ResponseEvent::OutputTextDelta(text) => assert_eq!(text, "Hello"),
            _ => panic!("expected a text delta"),
        }
    }

    #[test]
    fn convert_event_rejects_unsupported_type() {
        let err = convert_event("unknownEvent", &json!({})).unwrap_err();
        assert_eq!(err, "unsupported Converse event type: unknownEvent");
    }

    #[test]
    fn completion_waits_for_metadata_and_preserves_usage() {
        let mut converter = ConverseEventConverter::default();
        assert!(matches!(
            converter
                .convert("messageStart", &json!({"role": "assistant"}))
                .unwrap(),
            Some(ResponseEvent::Created {
                response_id: None,
                cyber_access_program: None,
            })
        ));
        assert!(
            converter
                .convert("messageStop", &json!({"stopReason": "end_turn"}))
                .unwrap()
                .is_none()
        );
        assert!(converter.finish().is_err());

        let event = converter
            .convert(
                "metadata",
                &json!({"usage": {
                    "inputTokens": 47, "outputTokens": 20, "totalTokens": 67,
                    "cacheReadInputTokens": 10, "cacheWriteInputTokens": 4
                }}),
            )
            .unwrap();
        match event {
            Some(ResponseEvent::Completed {
                interrupted: false,
                cyber_access_program: None,
                response_id,
                token_usage: Some(usage),
                end_turn,
                ..
            }) => {
                assert!(response_id.is_empty());
                assert_eq!(end_turn, Some(true));
                assert_eq!(usage.input_tokens, 47);
                assert_eq!(usage.output_tokens, 20);
                assert_eq!(usage.total_tokens, 67);
                assert_eq!(usage.cached_input_tokens, 10);
                assert_eq!(usage.cache_write_input_tokens, 4);
            }
            _ => panic!("expected a completed response with usage"),
        }
        assert!(converter.finish().is_ok());
        assert!(converter.convert("metadata", &json!({})).is_err());
    }

    #[test]
    fn tool_stop_does_not_end_the_agent_turn() {
        let mut converter = ConverseEventConverter::default();
        converter.convert("messageStart", &json!({})).unwrap();
        converter
            .convert("messageStop", &json!({"stopReason": "tool_use"}))
            .unwrap();
        let event = converter
            .convert(
                "metadata",
                &json!({"usage": {
                    "inputTokens": 1, "outputTokens": 2, "totalTokens": 3
                }}),
            )
            .unwrap();
        assert!(matches!(
            event,
            Some(ResponseEvent::Completed {
                end_turn: Some(false),
                ..
            })
        ));
    }

    #[test]
    fn rejects_incomplete_out_of_order_and_invalid_completion() {
        let mut converter = ConverseEventConverter::default();
        assert!(converter.convert("metadata", &json!({})).is_err());
        converter.convert("messageStart", &json!({})).unwrap();
        assert!(converter.convert("messageStart", &json!({})).is_err());
        assert!(
            converter
                .convert("messageStop", &json!({"stopReason": "max_tokens"}))
                .is_err()
        );
        converter
            .convert("messageStop", &json!({"stopReason": "end_turn"}))
            .unwrap();
        assert!(
            converter
                .convert(
                    "metadata",
                    &json!({"usage": {
                        "inputTokens": -1, "outputTokens": 2, "totalTokens": 3
                    }})
                )
                .is_err()
        );
        assert!(converter.finish().is_err());
    }

    #[test]
    fn assembles_streamed_text_and_tool_call() {
        let mut converter = ConverseStreamAssembler::default();
        converter
            .convert("messageStart", &json!({"role": "assistant"}))
            .unwrap();
        let events = converter
            .convert(
                "contentBlockDelta",
                &json!({"contentBlockIndex": 0, "delta": {"text": "Hello"}}),
            )
            .unwrap();
        assert!(
            matches!(&events[..], [ResponseEvent::OutputItemAdded(ResponseItem::Message { .. }), ResponseEvent::OutputTextDelta(text)] if text == "Hello")
        );
        let events = converter
            .convert("contentBlockStop", &json!({"contentBlockIndex": 0}))
            .unwrap();
        assert!(
            matches!(&events[..], [ResponseEvent::OutputItemDone(ResponseItem::Message { content, .. })] if matches!(&content[..], [ContentItem::OutputText { text, .. }] if text == "Hello"))
        );
        converter.convert("contentBlockStart", &json!({"contentBlockIndex": 1, "start": {"toolUse": {"toolUseId": "tool-1", "name": "read_file"}}})).unwrap();
        converter
            .convert(
                "contentBlockDelta",
                &json!({"contentBlockIndex": 1, "delta": {"toolUse": {"input": "{\"path\":"}}}),
            )
            .unwrap();
        converter
            .convert(
                "contentBlockDelta",
                &json!({"contentBlockIndex": 1, "delta": {"toolUse": {"input": "\"x\"}"}}}),
            )
            .unwrap();
        let events = converter
            .convert("contentBlockStop", &json!({"contentBlockIndex": 1}))
            .unwrap();
        assert!(
            matches!(&events[..], [ResponseEvent::OutputItemDone(ResponseItem::FunctionCall { name, call_id, arguments, .. })] if name == "read_file" && call_id == "tool-1" && arguments == "{\"path\":\"x\"}")
        );
    }

    #[test]
    fn replays_signed_reasoning_without_modification() {
        let mut converter = ConverseStreamAssembler::default();
        converter.convert("messageStart", &json!({})).unwrap();
        converter.convert("contentBlockDelta", &json!({"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "thinking"}}})).unwrap();
        converter.convert("contentBlockDelta", &json!({"contentBlockIndex": 0, "delta": {"reasoningContent": {"signature": "signed"}}})).unwrap();
        let mut events = converter
            .convert("contentBlockStop", &json!({"contentBlockIndex": 0}))
            .unwrap();
        let Some(ResponseEvent::OutputItemDone(item)) = events.pop() else {
            panic!("missing reasoning item")
        };
        assert_eq!(
            convert_messages(&[item]).unwrap(),
            vec![
                json!({"role": "assistant", "content": [{"reasoningContent": {"reasoningText": {"text": "thinking", "signature": "signed"}}}]})
            ]
        );
    }
    fn frame(kind: &str, payload: Value) -> bytes::Bytes {
        use aws_smithy_eventstream::frame::write_message_to;
        use aws_smithy_types::event_stream::{Header, HeaderValue, Message};
        let message = Message::new(payload.to_string())
            .add_header(Header::new(
                ":message-type",
                HeaderValue::String("event".into()),
            ))
            .add_header(Header::new(
                ":event-type",
                HeaderValue::String(kind.to_owned().into()),
            ));
        let mut encoded = BytesMut::new();
        write_message_to(&message, &mut encoded).unwrap();
        encoded.freeze()
    }

    #[tokio::test]
    async fn decodes_fragmented_binary_stream_and_rejects_truncation() {
        use futures::stream;
        let mut all = Vec::new();
        for (kind, value) in [
            ("messageStart", json!({"role":"assistant"})),
            (
                "contentBlockDelta",
                json!({"contentBlockIndex":0,"delta":{"text":"Hello"}}),
            ),
            ("contentBlockStop", json!({"contentBlockIndex":0})),
            ("messageStop", json!({"stopReason":"end_turn"})),
            (
                "metadata",
                json!({"usage":{"inputTokens":1,"outputTokens":1,"totalTokens":2}}),
            ),
        ] {
            all.extend_from_slice(&frame(kind, value));
        }
        let chunks: Vec<_> = all
            .chunks(7)
            .map(|chunk| Ok(bytes::Bytes::copy_from_slice(chunk)))
            .collect();
        let response = StreamResponse {
            status: http::StatusCode::OK,
            headers: http::HeaderMap::new(),
            bytes: Box::pin(stream::iter(chunks)),
        };
        let events: Vec<_> =
            spawn_converse_stream(response, Duration::from_secs(1), HashMap::new())
                .collect()
                .await;
        assert!(
            events
                .iter()
                .any(|e| matches!(e, Ok(ResponseEvent::OutputTextDelta(text)) if text == "Hello"))
        );
        assert!(matches!(
            events.last(),
            Some(Ok(ResponseEvent::Completed { .. }))
        ));
        let response = StreamResponse {
            status: http::StatusCode::OK,
            headers: http::HeaderMap::new(),
            bytes: Box::pin(stream::iter(vec![Ok(bytes::Bytes::copy_from_slice(
                &all[..all.len() - 3],
            ))])),
        };
        let events: Vec<_> =
            spawn_converse_stream(response, Duration::from_secs(1), HashMap::new())
                .collect()
                .await;
        assert!(matches!(events.last(), Some(Err(ApiError::Stream(_)))));
    }

    #[test]
    fn translates_namespaced_custom_tools_and_their_calls() {
        let tools = vec![
            json!({"type":"namespace", "name":"editor", "tools":[{"type":"custom", "name":"patch", "description":"Apply patch"}]}),
        ];
        assert_eq!(
            convert_tools(&tools).unwrap()[0]["toolSpec"]["name"],
            "editor__patch"
        );
        let mut converter = ConverseStreamAssembler {
            tools: tool_map(&tools).unwrap(),
            ..Default::default()
        };
        converter.convert("messageStart", &json!({})).unwrap();
        converter.convert("contentBlockStart", &json!({"contentBlockIndex":0,"start":{"toolUse":{"toolUseId":"1","name":"editor__patch"}}})).unwrap();
        converter.convert("contentBlockDelta", &json!({"contentBlockIndex":0,"delta":{"toolUse":{"input":"{\"input\":\"patch text\"}"}}})).unwrap();
        let mut result = converter
            .convert("contentBlockStop", &json!({"contentBlockIndex":0}))
            .unwrap();
        let Some(ResponseEvent::OutputItemDone(call)) = result.pop() else {
            panic!("missing tool call")
        };
        assert!(
            matches!(&call, ResponseItem::CustomToolCall { name, namespace: Some(namespace), input, .. } if name == "patch" && namespace == "editor" && input == "patch text")
        );
        assert_eq!(
            convert_messages(&[call]).unwrap()[0]["content"][0]["toolUse"]["name"],
            "editor__patch"
        );
    }

    #[test]
    fn long_tool_names_are_stable_and_collisions_are_rejected() {
        let long_name = "example".repeat(20);
        let wire = tool_wire_name(Some("namespace"), &long_name).unwrap();
        assert!(wire.len() <= 64);
        assert_eq!(wire, tool_wire_name(Some("namespace"), &long_name).unwrap());
        assert_ne!(wire, tool_wire_name(Some("other"), &long_name).unwrap());
        let tools = vec![
            json!({"type": "function", "name": "a__b", "parameters": {"type":"object"}}),
            json!({"type":"namespace", "name":"a", "tools":[{"type":"function", "name":"b", "parameters":{"type":"object"}}]}),
        ];
        assert!(tool_map(&tools).is_err());
    }

    #[tokio::test]
    async fn rejects_corrupt_frames_and_reports_token_limit() {
        use futures::stream;
        let mut corrupt = frame("messageStart", json!({"role":"assistant"})).to_vec();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 1;
        let response = StreamResponse {
            status: http::StatusCode::OK,
            headers: http::HeaderMap::new(),
            bytes: Box::pin(stream::iter(vec![Ok(bytes::Bytes::from(corrupt))])),
        };
        let events: Vec<_> =
            spawn_converse_stream(response, Duration::from_secs(1), HashMap::new())
                .collect()
                .await;
        assert!(matches!(events.as_slice(), [Err(ApiError::Stream(_))]));
        let frames = vec![
            Ok(frame("messageStart", json!({"role":"assistant"}))),
            Ok(frame("messageStop", json!({"stopReason":"max_tokens"}))),
        ];
        let response = StreamResponse {
            status: http::StatusCode::OK,
            headers: http::HeaderMap::new(),
            bytes: Box::pin(stream::iter(frames)),
        };
        let events: Vec<_> =
            spawn_converse_stream(response, Duration::from_secs(1), HashMap::new())
                .collect()
                .await;
        assert!(matches!(
            events.last(),
            Some(Err(ApiError::ResponseIncomplete(_)))
        ));
    }
}
