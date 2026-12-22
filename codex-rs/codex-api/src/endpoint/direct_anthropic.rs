//! Translate Codex requests and streamed events to the direct Claude Messages API.
use super::converse::{ConverseStreamAssembler, ToolIdentity, build_request, tool_map};
use crate::error::ApiError;
use crate::{ResponseEvent, ResponseStream, ResponsesApiRequest};
use codex_client::StreamResponse;
use codex_protocol::models::{ContentItem, ResponseItem};
use eventsource_stream::Eventsource;
use futures::StreamExt;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::time::Duration;

const DIRECT_REASONING: &str = "anthropic-messages-reasoning:";
const BEDROCK_REASONING: &str = "bedrock-converse-reasoning:";
const DIRECT_SEARCH: &str = "anthropic-messages-web-search:";
const DIRECT_CITATION: &str = "anthropic-messages-citation";
const DIRECT_CITATION_TEXT: &str = "anthropic-messages-citation-text";
/// Beta that accepts `thinking.block_binding`.
pub(super) const THINKING_BINDING_BETA: &str = "thinking-binding-controls-2026-08-01";

pub(super) fn prepare(
    request: &ResponsesApiRequest,
) -> Result<(Value, HashMap<String, ToolIdentity>), ApiError> {
    let mut tools: Vec<Value> = match request.tools.as_ref() {
        Some(t) => {
            serde_json::from_str(t.as_raw_value().get()).map_err(|e| invalid(e.to_string()))?
        }
        None => Vec::new(),
    };
    let mut input = Vec::new();
    let mut replay_blocks = HashMap::new();
    for item in &request.input {
        match item {
            ResponseItem::AdditionalTools {
                role, tools: extra, ..
            } if role == "developer" => tools.extend(extra.iter().cloned()),
            ResponseItem::Reasoning {
                encrypted_content, ..
            } => {
                if let Some(s) = encrypted_content
                    .as_ref()
                    .and_then(|s| s.strip_prefix(DIRECT_REASONING))
                {
                    let mut item = item.clone();
                    if let ResponseItem::Reasoning {
                        encrypted_content, ..
                    } = &mut item
                    {
                        *encrypted_content = Some(format!("{BEDROCK_REASONING}{s}"));
                    }
                    input.push(item);
                }
            }
            ResponseItem::WebSearchCall {
                encrypted_content: Some(encoded),
                ..
            } if encoded.starts_with(DIRECT_SEARCH) => {
                let block: Value =
                    serde_json::from_str(&encoded[DIRECT_SEARCH.len()..]).map_err(|error| {
                        invalid(format!("invalid stored Anthropic search block: {error}"))
                    })?;
                let marker = format!("\0anthropic-search-{}", replay_blocks.len());
                replay_blocks.insert(marker.clone(), block);
                input.push(serde_json::from_value(json!({"type":"message", "role":"assistant", "content":[{"type":"output_text", "text":marker}]})).map_err(|error| invalid(error.to_string()))?);
            }
            // Other providers' search blocks cannot be replayed as Anthropic
            // server tools, but their visible action can remain in the context.
            ResponseItem::WebSearchCall {
                action: Some(action),
                ..
            } => {
                let action =
                    serde_json::to_string(action).map_err(|error| invalid(error.to_string()))?;
                input.push(serde_json::from_value(json!({"type":"message", "role":"assistant", "content":[{"type":"output_text", "text":format!("Previous web search action: {action}")}]})).map_err(|error| invalid(error.to_string()))?);
            }
            ResponseItem::WebSearchCall { .. } => {}
            ResponseItem::Message { role, .. } if role == "assistant" => {
                let mut item = item.clone();
                if let ResponseItem::Message { content, .. } = &mut item {
                    for block in content {
                        if let ContentItem::OutputText {
                            text,
                            annotations: Some(annotations),
                            ..
                        } = block
                        {
                            let citations: Vec<Value> = annotations
                                .iter()
                                .filter_map(|annotation| {
                                    (annotation["type"] == DIRECT_CITATION)
                                        .then(|| annotation["citation"].clone())
                                })
                                .collect();
                            if !citations.is_empty() {
                                let marker = format!("\0anthropic-search-{}", replay_blocks.len());
                                let original = annotations
                                    .iter()
                                    .find_map(|annotation| {
                                        (annotation["type"] == DIRECT_CITATION_TEXT)
                                            .then(|| annotation["text"].as_str())
                                            .flatten()
                                    })
                                    .unwrap_or(text.as_str());
                                replay_blocks.insert(
                                    marker.clone(),
                                    json!({"type":"text", "text":original, "citations":citations}),
                                );
                                *text = marker;
                            }
                        }
                    }
                }
                input.push(item);
            }
            _ => input.push(item.clone()),
        }
    }
    let mut search_tool = None;
    tools.retain(|tool| {
        if tool["type"] != "web_search" {
            return true;
        }
        if tool["external_web_access"] == false || tool["indexed_web_access"] == true {
            tracing::warn!(
                "Anthropic does not support the configured cached or indexed web search mode"
            );
        } else {
            let mut search = json!({"type":"web_search_20250305", "name":"web_search"});
            if let Some(domains) = tool
                .pointer("/filters/allowed_domains")
                .filter(|value| !value.is_null())
            {
                search["allowed_domains"] = domains.clone();
            }
            if let Some(location) = tool.get("user_location").filter(|value| !value.is_null()) {
                search["user_location"] = location.clone();
            }
            search_tool = Some(search);
        }
        false
    });
    let map = tool_map(&tools).map_err(invalid)?;
    let (bedrock, _) = build_request("", &request.model, &input, &tools).map_err(invalid)?;
    let mut messages = Vec::<Value>::new();
    for message in bedrock["messages"]
        .as_array()
        .ok_or_else(|| invalid("missing messages".into()))?
    {
        let role = if message["role"] == "system" {
            "user"
        } else {
            message["role"].as_str().unwrap_or("user")
        };
        let blocks = message["content"]
            .as_array()
            .ok_or_else(|| invalid("missing content".into()))?
            .iter()
            .map(|block| {
                if role == "assistant"
                    && let Some(raw) = block["text"]
                        .as_str()
                        .and_then(|text| replay_blocks.get(text))
                {
                    Ok(raw.clone())
                } else {
                    convert_block(block)
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(previous) = messages.last_mut().filter(|m| m["role"] == role) {
            previous["content"].as_array_mut().unwrap().extend(blocks);
        } else {
            messages.push(json!({"role": role, "content": blocks}));
        }
    }
    let model = match request.model.as_str() {
        "claude-sonnet-5.6" => "claude-sonnet-5-6",
        "claude-opus-5.6" => "claude-opus-5-6",
        // Saved threads and configs can still name the previous models.
        "claude-sonnet-5.5" => "claude-sonnet-5-5",
        "claude-opus-5.5" => "claude-opus-5-5",
        other => other,
    };
    let mut body = json!({"model":model, "max_tokens":8192, "stream":true, "messages":messages});
    if let Some(effort) = request
        .reasoning
        .as_ref()
        .and_then(|reasoning| reasoning.effort.as_ref())
    {
        if effort.as_str() != "none" {
            body["thinking"] = json!({"type":"adaptive"});
            body["output_config"] = json!({"effort":effort.as_str()});
        }
    }
    let replays_thinking = body["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|message| message["content"].as_array())
        .flatten()
        .any(|block| block["type"] == "thinking" || block["type"] == "redacted_thinking");
    if replays_thinking {
        // The tool list, instructions, and context can change during a thread, and Claude
        // rejects reasoning whose signature no longer matches the prefix. Ask it to drop
        // that reasoning instead. This needs the `THINKING_BINDING_BETA` header.
        body["thinking"] =
            json!({"type":"adaptive", "block_binding":{"prefix_mismatch_behavior":"drop_block"}});
    }
    if let Some(format) = request.text.as_ref().and_then(|text| text.format.as_ref()) {
        body["output_config"]["format"] = json!({"type": "json_schema", "schema": format.schema});
    }
    if !request.parallel_tool_calls && (!tools.is_empty() || search_tool.is_some()) {
        body["tool_choice"] = json!({"type":"auto", "disable_parallel_tool_use":true});
    }
    if let Some(system) = bedrock["system"].as_array() {
        body["system"] = json!(
            system
                .iter()
                .map(convert_block)
                .collect::<Result<Vec<_>, _>>()?
        );
    }
    if let Some(tools) = bedrock
        .pointer("/toolConfig/tools")
        .and_then(Value::as_array)
    {
        body["tools"] =
            json!(tools.iter().map(|t| {
            let spec = &t["toolSpec"];
            let mut tool = json!({"name":spec["name"], "input_schema":spec["inputSchema"]["json"]});
            if !spec["description"].is_null() { tool["description"] = spec["description"].clone(); }
            tool
        }).collect::<Vec<_>>());
    }
    if let Some(search) = search_tool {
        if body.get("tools").is_none() {
            body["tools"] = json!([]);
        }
        body["tools"].as_array_mut().unwrap().push(search);
    }
    Ok((body, map))
}

fn invalid(message: String) -> ApiError {
    ApiError::InvalidRequest { message }
}

fn convert_block(block: &Value) -> Result<Value, ApiError> {
    if let Some(text) = block.get("text") {
        return Ok(json!({"type":"text", "text":text}));
    }
    if let Some(image) = block.get("image") {
        let format = image["format"]
            .as_str()
            .ok_or_else(|| invalid("missing image format".into()))?;
        return Ok(
            json!({"type":"image", "source":{"type":"base64", "media_type": format!("image/{format}"), "data":image["source"]["bytes"]}}),
        );
    }
    if let Some(tool) = block.get("toolUse") {
        return Ok(
            json!({"type":"tool_use", "id":tool["toolUseId"], "name":tool["name"], "input":tool["input"]}),
        );
    }
    if let Some(result) = block.get("toolResult") {
        let content = result["content"]
            .as_array()
            .ok_or_else(|| invalid("missing tool result".into()))?
            .iter()
            .map(convert_block)
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(
            json!({"type":"tool_result", "tool_use_id":result["toolUseId"], "content":content, "is_error":result["status"] == "error"}),
        );
    }
    if let Some(reasoning) = block.get("reasoningContent") {
        if let Some(text) = reasoning.get("reasoningText") {
            return Ok(
                json!({"type":"thinking", "thinking":text["text"], "signature":text["signature"]}),
            );
        }
        if let Some(data) = reasoning.get("redactedContent") {
            return Ok(json!({"type":"redacted_thinking", "data":data}));
        }
    }
    Err(invalid("unsupported Claude content block".into()))
}

fn search_event(block: &Value, index: u64) -> Result<ResponseItem, ApiError> {
    let is_call = block["type"] == "server_tool_use";
    let id = if is_call {
        block["id"].as_str()
    } else {
        block["tool_use_id"].as_str()
    }
    .ok_or_else(|| invalid("Anthropic search block has no tool ID".into()))?;
    let item_id = if is_call {
        id.to_owned()
    } else {
        format!("{id}-result-{index}")
    };
    let action = if is_call {
        json!({"type":"search", "query":block["input"]["query"]})
    } else {
        Value::Null
    };
    serde_json::from_value(json!({
        "type":"web_search_call", "id":item_id, "status":"completed", "action":action,
        "encrypted_content":format!("{DIRECT_SEARCH}{block}")
    }))
    .map_err(|error| invalid(format!("invalid Anthropic search event: {error}")))
}

fn text_message(content: Vec<ContentItem>) -> ResponseItem {
    ResponseItem::Message {
        id: None,
        encrypted_content: None,
        status: None,
        role: "assistant".into(),
        content,
        phase: None,
        internal_chat_message_metadata_passthrough: None,
    }
}

pub(super) fn stream(
    response: StreamResponse,
    timeout: Duration,
    tools: HashMap<String, ToolIdentity>,
) -> ResponseStream {
    let request_id = response
        .headers
        .get("request-id")
        .and_then(|h| h.to_str().ok())
        .map(str::to_string);
    let (tx, rx_event) = tokio::sync::mpsc::channel(1600);
    tokio::spawn(async move {
        let mut events = response.bytes.eventsource();
        let mut assembler = ConverseStreamAssembler::new(tools);
        let mut empty_tool_inputs = std::collections::HashSet::new();
        let mut search_blocks: HashMap<u64, (Value, String)> = HashMap::new();
        let mut citations: HashMap<u64, Vec<Value>> = HashMap::new();
        let mut text_blocks: Vec<ContentItem> = Vec::new();
        let mut text_block_index: Option<u64> = None;
        let mut input_tokens = 0i64;
        let mut cached_input_tokens = 0i64;
        let mut cache_write_tokens = 0i64;
        let mut output_tokens = 0i64;
        let mut completed = false;
        while let Ok(Some(event)) = tokio::time::timeout(timeout, events.next()).await {
            let event = match event {
                Ok(e) => e,
                Err(e) => {
                    let _ = tx.send(Err(ApiError::Stream(e.to_string()))).await;
                    return;
                }
            };
            let v: Value = match serde_json::from_str(&event.data) {
                Ok(v) => v,
                Err(e) => {
                    let _ = tx
                        .send(Err(ApiError::Stream(format!(
                            "invalid Anthropic event: {e}"
                        ))))
                        .await;
                    return;
                }
            };
            let kind = v["type"].as_str().unwrap_or("");
            let index = &v["index"];
            let starts_non_text =
                kind == "content_block_start" && v["content_block"]["type"] != "text";
            if (starts_non_text || kind == "message_delta") && !text_blocks.is_empty() {
                if text_block_index.is_some() {
                    let _ = tx
                        .send(Err(ApiError::Stream(
                            "Anthropic text block ended without a stop event".into(),
                        )))
                        .await;
                    return;
                }
                if tx
                    .send(Ok(ResponseEvent::OutputItemDone(text_message(
                        std::mem::take(&mut text_blocks),
                    ))))
                    .await
                    .is_err()
                {
                    return;
                }
            }
            if kind == "content_block_start" && v["content_block"]["type"] == "text" {
                let Some(index) = index.as_u64() else {
                    let _ = tx
                        .send(Err(ApiError::Stream(
                            "Anthropic text block has no index".into(),
                        )))
                        .await;
                    return;
                };
                if text_block_index.replace(index).is_some() {
                    let _ = tx
                        .send(Err(ApiError::Stream(
                            "overlapping Anthropic text blocks".into(),
                        )))
                        .await;
                    return;
                }
                if text_blocks.is_empty() {
                    let empty = ContentItem::OutputText {
                        text: String::new(),
                        annotations: None,
                        logprobs: None,
                    };
                    if tx
                        .send(Ok(ResponseEvent::OutputItemAdded(text_message(vec![
                            empty,
                        ]))))
                        .await
                        .is_err()
                    {
                        return;
                    }
                }
                let text = v["content_block"]["text"]
                    .as_str()
                    .unwrap_or("")
                    .to_string();
                if !text.is_empty()
                    && tx
                        .send(Ok(ResponseEvent::OutputTextDelta(text.clone())))
                        .await
                        .is_err()
                {
                    return;
                }
                text_blocks.push(ContentItem::OutputText {
                    text,
                    annotations: None,
                    logprobs: None,
                });
                continue;
            }
            if kind == "content_block_delta"
                && index.as_u64() == text_block_index
                && text_block_index.is_some()
            {
                let delta = &v["delta"];
                match delta["type"].as_str() {
                    Some("text_delta") => {
                        let Some(value) = delta["text"].as_str() else {
                            let _ = tx
                                .send(Err(ApiError::Stream("invalid Anthropic text delta".into())))
                                .await;
                            return;
                        };
                        if let Some(ContentItem::OutputText { text, .. }) = text_blocks.last_mut() {
                            text.push_str(value);
                        }
                        if tx
                            .send(Ok(ResponseEvent::OutputTextDelta(value.to_owned())))
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                    Some("citations_delta") => {
                        citations
                            .entry(text_block_index.unwrap())
                            .or_default()
                            .push(delta["citation"].clone());
                    }
                    _ => {
                        let _ = tx
                            .send(Err(ApiError::Stream(
                                "unsupported Anthropic text delta".into(),
                            )))
                            .await;
                        return;
                    }
                }
                continue;
            }
            if kind == "content_block_stop"
                && index.as_u64() == text_block_index
                && text_block_index.is_some()
            {
                if let Some(saved) = citations.remove(&text_block_index.unwrap())
                    && let Some(ContentItem::OutputText {
                        text, annotations, ..
                    }) = text_blocks.last_mut()
                {
                    let mut metadata = vec![json!({"type":DIRECT_CITATION_TEXT, "text":text})];
                    let mut links = String::new();
                    for citation in saved {
                        if let Some(url) = citation["url"].as_str()
                            && let Ok(parsed) = url::Url::parse(url)
                            && matches!(parsed.scheme(), "https" | "http")
                        {
                            links.push_str(&format!(
                                " [source]({})",
                                parsed.as_str().replace(')', "%29")
                            ));
                        }
                        metadata.push(json!({"type":DIRECT_CITATION, "citation":citation}));
                    }
                    if !links.is_empty() {
                        text.push_str(&links);
                        if tx
                            .send(Ok(ResponseEvent::OutputTextDelta(links)))
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                    *annotations = Some(metadata);
                }
                text_block_index = None;
                continue;
            }
            let mut translated = Vec::<(&str, Value)>::new();
            match kind {
                "message_start" => {
                    let usage = &v["message"]["usage"];
                    cached_input_tokens = usage["cache_read_input_tokens"].as_i64().unwrap_or(0);
                    cache_write_tokens = usage["cache_creation_input_tokens"].as_i64().unwrap_or(0);
                    input_tokens = usage["input_tokens"].as_i64().unwrap_or(0) + cached_input_tokens + cache_write_tokens;
                    translated.push(("messageStart",json!({})));
                }
                "content_block_start" => match v["content_block"]["type"].as_str().unwrap_or("") {
                    "tool_use" => {
                        if let Some(index) = index.as_u64() { empty_tool_inputs.insert(index); }
                        translated.push(("contentBlockStart",json!({"contentBlockIndex":index,"start":{"toolUse":{"name":v["content_block"]["name"],"toolUseId":v["content_block"]["id"]}}})));
                    }
                    "redacted_thinking" => translated.push(("contentBlockDelta",json!({"contentBlockIndex":index,"delta":{"reasoningContent":{"redactedContent":v["content_block"]["data"]}}}))),
                    "server_tool_use" | "web_search_tool_result" => {
                        let Some(index) = index.as_u64() else { let _ = tx.send(Err(ApiError::Stream("Anthropic search block has no index".into()))).await; return; };
                        search_blocks.insert(index, (v["content_block"].clone(), String::new()));
                    }
                    "thinking" => translated.push(("contentBlockDelta",json!({"contentBlockIndex":index,"delta":{"reasoningContent":{"text":v["content_block"]["thinking"].as_str().unwrap_or("")}}}))),
                    other => { let _ = tx.send(Err(ApiError::Stream(format!("unsupported Anthropic block: {other}")))).await; return; }
                },
                "content_block_delta" => {
                    let d=&v["delta"];
                    if let Some((_, input)) = index.as_u64().and_then(|index| search_blocks.get_mut(&index)) {
                        if d["type"] != "input_json_delta" { let _ = tx.send(Err(ApiError::Stream("unsupported Anthropic search delta".into()))).await; return; }
                        if let Some(fragment) = d["partial_json"].as_str() { input.push_str(fragment); }
                        continue;
                    }
                    let delta = match d["type"].as_str().unwrap_or("") {
                        "text_delta" => json!({"text":d["text"]}),
                        "input_json_delta" => {
                            if let Some(index) = index.as_u64() { empty_tool_inputs.remove(&index); }
                            json!({"toolUse":{"input":d["partial_json"]}})
                        },
                        "thinking_delta" => json!({"reasoningContent":{"text":d["thinking"]}}),
                        "signature_delta" => json!({"reasoningContent":{"signature":d["signature"]}}),
                        other => { let _ = tx.send(Err(ApiError::Stream(format!("unsupported Anthropic delta: {other}")))).await; return; }
                    };
                    translated.push(("contentBlockDelta",json!({"contentBlockIndex":index,"delta":delta})));
                }
                "content_block_stop" => {
                    if let Some((mut block, input)) = index.as_u64().and_then(|index| search_blocks.remove(&index)) {
                        if block["type"] == "server_tool_use" && !input.is_empty() {
                            match serde_json::from_str::<Value>(&input) {
                                Ok(value) if value.is_object() => block["input"] = value,
                                _ => { let _ = tx.send(Err(ApiError::Stream("invalid Anthropic search input".into()))).await; return; }
                            }
                        }
                        match search_event(&block, index.as_u64().unwrap()) {
                            Ok(item) => {
                                if tx.send(Ok(ResponseEvent::OutputItemAdded(item.clone()))).await.is_err() { return; }
                                if tx.send(Ok(ResponseEvent::OutputItemDone(item))).await.is_err() { return; }
                            }
                            Err(error) => { let _ = tx.send(Err(error)).await; return; }
                        }
                        continue;
                    }
                    if index.as_u64().is_some_and(|index| empty_tool_inputs.remove(&index)) {
                        translated.push(("contentBlockDelta",json!({"contentBlockIndex":index,"delta":{"toolUse":{"input":"{}"}}})));
                    }
                    translated.push(("contentBlockStop",json!({"contentBlockIndex":index})));
                }
                "message_delta" => {
                    output_tokens = v["usage"]["output_tokens"].as_i64().unwrap_or(output_tokens);
                    if let Some(reason) = v["delta"]["stop_reason"].as_str() {
                        match reason {
                            "max_tokens" => {
                                let error = codex_protocol::error::ResponseIncompleteError {
                                    partial_output: Vec::new(),
                                    reason: "max_tokens".into(),
                                    response_id: None,
                                    token_usage: None,
                                };
                                let _ = tx.send(Err(ApiError::ResponseIncomplete(Box::new(error)))).await;
                                return;
                            }
                            "model_context_window_exceeded" => {
                                let _ = tx.send(Err(ApiError::ContextWindowExceeded)).await;
                                return;
                            }
                            _ => translated.push(("messageStop",json!({"stopReason":if reason == "refusal" { "end_turn" } else { reason }}))),
                        }
                    }
                }
                "message_stop" => { translated.push(("metadata",json!({"usage":{"inputTokens":input_tokens,"outputTokens":output_tokens,"totalTokens":input_tokens+output_tokens,"cacheReadInputTokens":cached_input_tokens,"cacheWriteInputTokens":cache_write_tokens}}))); completed = true; }
                "ping" => {},
                "error" => { let _ = tx.send(Err(ApiError::Stream(format!("Anthropic stream error: {}",v["error"])))).await; return; }
                _ => {},
            }
            for (kind, payload) in translated {
                match assembler.convert(kind, &payload) {
                    Ok(events) => {
                        for mut event in events {
                            if let ResponseEvent::OutputItemDone(ResponseItem::Reasoning {
                                encrypted_content: Some(s),
                                ..
                            }) = &mut event
                            {
                                if let Some(rest) = s.strip_prefix(BEDROCK_REASONING) {
                                    *s = format!("{DIRECT_REASONING}{rest}");
                                }
                            }
                            if tx.send(Ok(event)).await.is_err() {
                                return;
                            }
                        }
                    }
                    Err(e) => {
                        let _ = tx
                            .send(Err(ApiError::Stream(format!(
                                "invalid Anthropic stream: {e}"
                            ))))
                            .await;
                        return;
                    }
                }
            }
            if completed {
                return;
            }
        }
        let _ = tx
            .send(Err(ApiError::Stream(
                "Anthropic stream ended or timed out before completion".into(),
            )))
            .await;
    });
    ResponseStream {
        routing_affinity: None,
        rx_event,
        upstream_request_id: request_id,
        interrupt: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn collect_sse(frames: &[Value]) -> Vec<Result<ResponseEvent, ApiError>> {
        let data: String = frames
            .iter()
            .map(|frame| format!("data: {frame}\n\n"))
            .collect();
        let chunks: Vec<_> = data
            .as_bytes()
            .chunks(7)
            .map(|chunk| Ok(bytes::Bytes::copy_from_slice(chunk)))
            .collect();
        let response = StreamResponse {
            status: http::StatusCode::OK,
            headers: http::HeaderMap::new(),
            bytes: Box::pin(futures::stream::iter(chunks)),
        };
        stream(response, Duration::from_secs(1), HashMap::new())
            .collect()
            .await
    }

    #[test]
    fn translates_tool_results_and_reasoning() {
        let block = json!({"toolResult": {"toolUseId": "call-1", "status": "error", "content": [{"text":"failed"}]}});
        assert_eq!(
            convert_block(&block).unwrap(),
            json!({"type":"tool_result", "tool_use_id":"call-1", "is_error":true, "content":[{"type":"text", "text":"failed"}]})
        );
        let block =
            json!({"reasoningContent":{"reasoningText":{"text":"thinking", "signature":"signed"}}});
        assert_eq!(
            convert_block(&block).unwrap(),
            json!({"type":"thinking", "thinking":"thinking", "signature":"signed"})
        );
    }

    #[tokio::test]
    async fn streamed_empty_blocks_and_tool_input_complete_with_usage() {
        let events = collect_sse(&[
            json!({"type":"message_start", "message":{"usage":{"input_tokens":3,"cache_read_input_tokens":2,"cache_creation_input_tokens":1}}}),
            json!({"type":"content_block_start", "index":0,"content_block":{"type":"text", "text":""}}),
            json!({"type":"content_block_stop", "index":0}),
            json!({"type":"content_block_start", "index":1,"content_block":{"type":"tool_use", "id":"call-1", "name":"test", "input":{}}}),
            json!({"type":"content_block_stop", "index":1}),
            json!({"type":"message_delta", "delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":4}}),
            json!({"type":"message_stop"}),
        ]).await;
        assert!(events.iter().all(Result::is_ok), "{events:?}");
        assert!(events.iter().any(|event| matches!(event, Ok(ResponseEvent::OutputItemDone(ResponseItem::FunctionCall { call_id, arguments, .. })) if call_id == "call-1" && arguments == "{}")));
        assert!(events.iter().any(|event| matches!(event, Ok(ResponseEvent::Completed { token_usage: Some(usage), end_turn: Some(false), .. }) if usage.input_tokens == 6 && usage.cached_input_tokens == 2 && usage.cache_write_input_tokens == 1 && usage.output_tokens == 4 && usage.total_tokens == 10)));
    }

    #[tokio::test]
    async fn streamed_signed_reasoning_is_stored_for_replay() {
        let events = collect_sse(&[
            json!({"type":"message_start", "message":{"usage":{"input_tokens":1}}}),
            json!({"type":"content_block_start", "index":0,"content_block":{"type":"thinking", "thinking":""}}),
            json!({"type":"content_block_delta", "index":0,"delta":{"type":"thinking_delta", "thinking":"considering"}}),
            json!({"type":"content_block_delta", "index":0,"delta":{"type":"signature_delta", "signature":"signed"}}),
            json!({"type":"content_block_stop", "index":0}),
            json!({"type":"message_delta", "delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}),
            json!({"type":"message_stop"}),
        ]).await;
        assert!(events.iter().all(Result::is_ok), "{events:?}");
        assert!(events.iter().any(|event| matches!(event, Ok(ResponseEvent::OutputItemDone(ResponseItem::Reasoning { encrypted_content: Some(encoded), .. })) if encoded.starts_with(DIRECT_REASONING) && encoded.contains("signed"))));
    }

    #[tokio::test]
    async fn truncated_stream_reports_error() {
        let events =
            collect_sse(&[json!({"type":"message_start", "message":{"usage":{"input_tokens":1}}})])
                .await;
        assert!(matches!(events.last(), Some(Err(ApiError::Stream(_)))));
    }

    #[tokio::test]
    async fn token_limit_is_reported_as_incomplete() {
        let events = collect_sse(&[
            json!({"type":"message_start", "message":{"usage":{"input_tokens":1}}}),
            json!({"type":"message_delta", "delta":{"stop_reason":"max_tokens"}, "usage":{"output_tokens":10}}),
        ]).await;
        assert!(matches!(
            events.last(),
            Some(Err(ApiError::ResponseIncomplete(_)))
        ));
    }

    #[tokio::test]
    async fn adjacent_text_blocks_form_one_complete_answer() {
        let events = collect_sse(&[
            json!({"type":"message_start", "message":{"usage":{"input_tokens":1}}}),
            json!({"type":"content_block_start", "index":0,"content_block":{"type":"text", "text":""}}),
            json!({"type":"content_block_delta", "index":0,"delta":{"type":"text_delta", "text":"Hello "}}),
            json!({"type":"content_block_stop", "index":0}),
            json!({"type":"content_block_start", "index":1,"content_block":{"type":"text", "text":""}}),
            json!({"type":"content_block_delta", "index":1,"delta":{"type":"text_delta", "text":"world"}}),
            json!({"type":"content_block_stop", "index":1}),
            json!({"type":"message_delta", "delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}),
            json!({"type":"message_stop"}),
        ]).await;
        assert!(events.iter().all(Result::is_ok), "{events:?}");
        let messages: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                Ok(ResponseEvent::OutputItemDone(ResponseItem::Message { content, .. })) => {
                    Some(content)
                }
                _ => None,
            })
            .collect();
        assert_eq!(messages.len(), 1);
        let text: String = messages[0]
            .iter()
            .filter_map(|block| match block {
                ContentItem::OutputText { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "Hello world");
    }

    #[tokio::test]
    async fn web_search_blocks_and_citations_are_replayed() {
        let events = collect_sse(&[
            json!({"type":"message_start", "message":{"usage":{"input_tokens":1}}}),
            json!({"type":"content_block_start", "index":0,"content_block":{"type":"server_tool_use", "id":"srvtoolu_1", "name":"web_search", "input":{}}}),
            json!({"type":"content_block_delta", "index":0,"delta":{"type":"input_json_delta", "partial_json":"{\"query\":\"example\"}"}}),
            json!({"type":"content_block_stop", "index":0}),
            json!({"type":"content_block_start", "index":1,"content_block":{"type":"web_search_tool_result", "tool_use_id":"srvtoolu_1", "content":[{"type":"web_search_result", "url":"https://example.com", "title":"Example", "encrypted_content":"opaque"}]}}),
            json!({"type":"content_block_stop", "index":1}),
            json!({"type":"content_block_start", "index":2,"content_block":{"type":"text", "text":""}}),
            json!({"type":"content_block_delta", "index":2,"delta":{"type":"citations_delta", "citation":{"type":"web_search_result_location", "url":"https://example.com", "title":"Example", "cited_text":"example", "encrypted_index":"signed"}}}),
            json!({"type":"content_block_delta", "index":2,"delta":{"type":"text_delta", "text":"Example"}}),
            json!({"type":"content_block_stop", "index":2}),
            json!({"type":"message_delta", "delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}),
            json!({"type":"message_stop"}),
        ]).await;
        assert!(events.iter().all(Result::is_ok), "{events:?}");
        assert!(events.iter().any(|event| matches!(event, Ok(ResponseEvent::OutputTextDelta(text)) if text.contains("[source](https://example.com/)"))));
        let mut input: Vec<ResponseItem> = vec![serde_json::from_value(json!({"type":"message", "role":"user", "content":[{"type":"input_text", "text":"search"}]})).unwrap()];
        input.extend(events.into_iter().filter_map(|event| match event {
            Ok(ResponseEvent::OutputItemDone(item)) => Some(item),
            _ => None,
        }));
        let request = ResponsesApiRequest {
            model: "claude-sonnet-5.6".into(),
            stream: true,
            service_tier: None,
            input,
            tools: None,
            tool_choice: "auto".into(),
            parallel_tool_calls: true,
            reasoning: None,
            store: false,
            stream_options: None,
            include: vec![],
            prompt_cache_key: None,
            prompt_cache_options: None,
            text: None,
            client_metadata: None,
            access_programs: None,
            request_country: Default::default(),
        };
        let (body, _) = prepare(&request).unwrap();
        let content = body["messages"][1]["content"].as_array().unwrap();
        assert_eq!(content[0]["type"], "server_tool_use");
        assert_eq!(content[0]["input"]["query"], "example");
        assert_eq!(content[1]["content"][0]["encrypted_content"], "opaque");
        assert_eq!(content[2]["citations"][0]["encrypted_index"], "signed");
        assert_eq!(content[2]["text"], "Example");

        let mut request = request;
        request.input.push(
            serde_json::from_value(json!({
                "type":"web_search_call", "action":{"type":"search", "query":"example.com title"}
            }))
            .unwrap(),
        );
        let (body, _) = prepare(&request).unwrap();
        let content = body["messages"][1]["content"].as_array().unwrap();
        assert!(content.iter().any(|block| {
            block["text"].as_str().is_some_and(|text| {
                text.contains("Previous web search action") && text.contains("example.com title")
            })
        }));
    }
}
