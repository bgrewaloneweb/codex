//! Adapt Codex tool names and custom tools to xAI's function calling format.

use std::collections::HashMap;

use codex_protocol::models::{ContentItem, ResponseItem};
use futures::StreamExt;
use serde_json::Value;
use serde_json::json;

use super::converse::ToolIdentity;
use super::converse::mapped_tool;
use super::converse::tool_map;
use super::converse::tool_wire_name;
use crate::ResponseEvent;
use crate::ResponseStream;
use crate::error::ApiError;

pub(super) type ToolMap = HashMap<String, ToolIdentity>;

pub(super) fn map_stream(mut stream: ResponseStream, map: ToolMap) -> ResponseStream {
    let (sender, rx_event) = tokio::sync::mpsc::channel(1600);
    let routing_affinity = stream.routing_affinity.take();
    let upstream_request_id = stream.upstream_request_id.take();
    let interrupt = stream.interrupt.take();
    tokio::spawn(async move {
        let mut custom_calls = std::collections::HashSet::new();
        let mut active_item = false;
        let mut active_message = false;
        let mut synthetic_message: Option<String> = None;
        let mut pending_searches = Vec::new();
        let mut deferred = std::collections::VecDeque::new();
        let mut ready = std::collections::VecDeque::new();
        loop {
            let event = if let Some(event) = ready.pop_front() {
                event
            } else if let Some(event) = stream.next().await {
                event.and_then(|mut event| {
                    map_event(&mut event, &map)?;
                    Ok(event)
                })
            } else {
                break;
            };
            if matches!(&event, Ok(ResponseEvent::OutputTextDelta(_))) && !active_message {
                let item = ResponseItem::Message {
                    id: None,
                    encrypted_content: None,
                    status: None,
                    role: "assistant".into(),
                    content: vec![ContentItem::OutputText {
                        text: String::new(),
                        annotations: None,
                        logprobs: None,
                    }],
                    phase: None,
                    internal_chat_message_metadata_passthrough: None,
                };
                if sender
                    .send(Ok(ResponseEvent::OutputItemAdded(item)))
                    .await
                    .is_err()
                {
                    return;
                }
                active_item = true;
                active_message = true;
                synthetic_message = Some(String::new());
            }
            if let (Some(text), Ok(ResponseEvent::OutputTextDelta(delta))) =
                (&mut synthetic_message, &event)
            {
                text.push_str(delta);
            }
            if synthetic_message.is_some()
                && matches!(
                    &event,
                    Ok(ResponseEvent::OutputItemAdded(ResponseItem::Message { .. }))
                )
            {
                continue;
            }
            if synthetic_message.is_some() && matches!(&event, Ok(ResponseEvent::Completed { .. }))
            {
                let item = ResponseItem::Message {
                    id: None,
                    encrypted_content: None,
                    status: None,
                    role: "assistant".into(),
                    content: vec![ContentItem::OutputText {
                        text: synthetic_message.take().unwrap(),
                        annotations: None,
                        logprobs: None,
                    }],
                    phase: None,
                    internal_chat_message_metadata_passthrough: None,
                };
                if sender
                    .send(Ok(ResponseEvent::OutputItemDone(item)))
                    .await
                    .is_err()
                {
                    return;
                }
                active_item = false;
                active_message = false;
                deferred.push_back(event);
                deferred.append(&mut ready);
                std::mem::swap(&mut deferred, &mut ready);
                continue;
            }
            if active_message
                && matches!(&event,
                    Ok(ResponseEvent::OutputItemAdded(item) | ResponseEvent::OutputItemDone(item))
                        if !matches!(item, ResponseItem::Message { .. })
                )
            {
                deferred.push_back(event);
                continue;
            }
            if active_message
                && matches!(
                    &event,
                    Ok(ResponseEvent::ReasoningSummaryDelta { .. }
                        | ResponseEvent::ReasoningSummaryDone { .. }
                        | ResponseEvent::ReasoningSummaryPartAdded { .. }
                        | ResponseEvent::ReasoningContentDelta { .. }
                        | ResponseEvent::ToolCallInputDelta { .. })
                )
            {
                deferred.push_back(event);
                continue;
            }
            match &event {
                // xAI may interleave several hosted searches with other output.
                // Codex consumes one active item at a time, so emit each search
                // atomically once its final version arrives.
                Ok(ResponseEvent::OutputItemAdded(ResponseItem::WebSearchCall { .. })) => continue,
                Ok(ResponseEvent::OutputItemDone(item @ ResponseItem::WebSearchCall { .. })) => {
                    pending_searches.push(item.clone());
                    if !active_item {
                        for item in pending_searches.drain(..) {
                            if sender
                                .send(Ok(ResponseEvent::OutputItemAdded(item.clone())))
                                .await
                                .is_err()
                            {
                                return;
                            }
                            if sender
                                .send(Ok(ResponseEvent::OutputItemDone(item)))
                                .await
                                .is_err()
                            {
                                return;
                            }
                        }
                    }
                    continue;
                }
                Ok(ResponseEvent::OutputItemAdded(ResponseItem::CustomToolCall {
                    call_id,
                    ..
                })) => {
                    custom_calls.insert(call_id.clone());
                }
                Ok(ResponseEvent::ToolCallInputDelta {
                    call_id: Some(call_id),
                    ..
                }) if custom_calls.contains(call_id) => continue,
                Ok(ResponseEvent::OutputItemDone(ResponseItem::CustomToolCall {
                    call_id, ..
                })) => {
                    custom_calls.remove(call_id);
                }
                _ => {}
            }
            match &event {
                Ok(ResponseEvent::OutputItemAdded(ResponseItem::Message { .. })) => {
                    active_item = true;
                    active_message = true;
                }
                Ok(ResponseEvent::OutputItemDone(ResponseItem::Message { .. })) => {
                    active_item = false;
                    active_message = false;
                    synthetic_message = None;
                }
                Ok(ResponseEvent::OutputItemAdded(_)) => active_item = true,
                Ok(ResponseEvent::OutputItemDone(_)) => active_item = false,
                _ => {}
            }
            if sender.send(event).await.is_err() {
                break;
            }
            if !active_message && !deferred.is_empty() {
                deferred.append(&mut ready);
                std::mem::swap(&mut deferred, &mut ready);
            }
            if !active_item {
                for item in pending_searches.drain(..) {
                    if sender
                        .send(Ok(ResponseEvent::OutputItemAdded(item.clone())))
                        .await
                        .is_err()
                    {
                        return;
                    }
                    if sender
                        .send(Ok(ResponseEvent::OutputItemDone(item)))
                        .await
                        .is_err()
                    {
                        return;
                    }
                }
            }
        }
    });
    ResponseStream {
        routing_affinity,
        upstream_request_id,
        interrupt,
        rx_event,
    }
}

pub(super) fn prepare_request(body: &mut Value) -> Result<ToolMap, ApiError> {
    let mut tools = body["tools"].as_array().cloned().unwrap_or_default();
    if let Some(input) = body["input"].as_array_mut() {
        for item in input.iter_mut() {
            if item["type"] == "agent_message" {
                let author = item["author"].as_str().unwrap_or("agent");
                let content =
                    item["content"]
                        .as_array()
                        .ok_or_else(|| ApiError::InvalidRequest {
                            message: "invalid inter-agent message content".into(),
                        })?;
                let text = content
                    .iter()
                    .map(|part| {
                        if part["type"] != "input_text" {
                            return None;
                        }
                        part["text"].as_str()
                    })
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| ApiError::InvalidRequest {
                        message: "xAI cannot read encrypted inter-agent messages".into(),
                    })?
                    .join("\n");
                *item = json!({"type":"message", "role":"user", "content":[{"type":"input_text", "text":format!("Message from agent {author}:\n{text}")}]});
            }
            if item["type"] == "web_search_call"
                && let Some(encoded) = item["encrypted_content"]
                    .as_str()
                    .and_then(|value| value.strip_prefix("anthropic-messages-web-search:"))
            {
                let block: Value =
                    serde_json::from_str(encoded).map_err(|_| ApiError::InvalidRequest {
                        message: "invalid stored Anthropic search block".into(),
                    })?;
                let text = match block["type"].as_str() {
                    Some("server_tool_use") => format!(
                        "Previous web search query: {}",
                        block["input"]["query"].as_str().unwrap_or("(unspecified)")
                    ),
                    Some("web_search_tool_result") => {
                        let results = block["content"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .take(10)
                            .filter_map(|result| {
                                result["url"].as_str().map(|url| {
                                    format!(
                                        "{}: {url}",
                                        result["title"].as_str().unwrap_or("Search result")
                                    )
                                })
                            })
                            .collect::<Vec<_>>();
                        if results.is_empty() {
                            "Previous web search returned no readable results.".into()
                        } else {
                            format!("Previous web search results:\n{}", results.join("\n"))
                        }
                    }
                    _ => {
                        return Err(ApiError::InvalidRequest {
                            message: "unsupported stored Anthropic search block".into(),
                        });
                    }
                };
                *item = json!({"type":"message", "role":"assistant", "content":[{"type":"output_text", "text":text}]});
            }
        }
        input.retain(|item| {
            // xAI rejects replayed encrypted reasoning as an invalid compaction
            // blob. The visible conversation and tool results remain available.
            if item["type"] == "reasoning" {
                return false;
            }
            if item["type"] == "additional_tools" {
                if let Some(additional) = item["tools"].as_array() {
                    tools.extend(additional.iter().cloned());
                }
                false
            } else {
                true
            }
        });
    }
    let callable: Vec<_> = tools
        .iter()
        .filter(|tool| tool["type"] != "web_search")
        .cloned()
        .collect();
    let map = tool_map(&callable).map_err(|message| ApiError::InvalidRequest { message })?;
    let mut flattened = Vec::new();
    for tool in &tools {
        if tool["type"] == "web_search" {
            if tool["external_web_access"] == false || tool["indexed_web_access"] == true {
                tracing::warn!(
                    "xAI does not support the configured cached or indexed web search mode"
                );
                continue;
            }
            let mut search = json!({"type": "web_search"});
            if let Some(filters) = tool.get("filters").filter(|value| !value.is_null()) {
                search["filters"] = filters.clone();
            }
            if let Some(location) = tool.get("user_location").filter(|value| !value.is_null()) {
                search["user_location"] = location.clone();
            }
            flattened.push(search);
        } else if tool["type"] == "namespace" {
            let namespace = tool["name"]
                .as_str()
                .ok_or_else(|| ApiError::InvalidRequest {
                    message: "missing tool namespace".into(),
                })?;
            for member in tool["tools"]
                .as_array()
                .ok_or_else(|| ApiError::InvalidRequest {
                    message: "missing namespace tools".into(),
                })?
            {
                flattened.push(function_tool(member, Some(namespace))?);
            }
        } else {
            flattened.push(function_tool(tool, None)?);
        }
    }
    body["tools"] = json!(flattened);
    if let Some(input) = body["input"].as_array_mut() {
        for item in input {
            if let Some(content) = item["content"].as_array_mut() {
                for block in content {
                    if let Some(annotations) = block["annotations"].as_array_mut() {
                        annotations.retain(|annotation| {
                            !annotation["type"]
                                .as_str()
                                .is_some_and(|kind| kind.starts_with("anthropic-messages-citation"))
                        });
                    }
                }
            }
            let kind = item["type"].as_str().unwrap_or_default();
            if kind == "function_call" || kind == "custom_tool_call" {
                let name = item["name"]
                    .as_str()
                    .ok_or_else(|| ApiError::InvalidRequest {
                        message: "missing tool name".into(),
                    })?;
                let wire = tool_wire_name(item["namespace"].as_str(), name)
                    .map_err(|message| ApiError::InvalidRequest { message })?;
                if kind == "custom_tool_call" {
                    item["arguments"] = json!(json!({"input": item["input"]}).to_string());
                    item["type"] = json!("function_call");
                    item.as_object_mut().unwrap().remove("input");
                }
                item["name"] = json!(wire);
                item.as_object_mut().unwrap().remove("namespace");
                item.as_object_mut()
                    .unwrap()
                    .remove("encrypted_function_args");
            } else if kind == "custom_tool_call_output" {
                item["type"] = json!("function_call_output");
            }
        }
    }
    Ok(map)
}

fn function_tool(tool: &Value, namespace: Option<&str>) -> Result<Value, ApiError> {
    let name = tool["name"]
        .as_str()
        .ok_or_else(|| ApiError::InvalidRequest {
            message: "missing tool name".into(),
        })?;
    let wire =
        tool_wire_name(namespace, name).map_err(|message| ApiError::InvalidRequest { message })?;
    let mut result = tool.clone();
    result["name"] = json!(wire);
    if result["type"] == "custom" {
        result["type"] = json!("function");
        result["parameters"] = json!({"type":"object", "properties":{"input":{"type":"string"}}, "required":["input"], "additionalProperties":false});
        result.as_object_mut().unwrap().remove("format");
    }
    result.as_object_mut().unwrap().remove("defer_loading");
    Ok(result)
}

pub(super) fn map_event(event: &mut ResponseEvent, map: &ToolMap) -> Result<(), ApiError> {
    let (item, complete) = match event {
        ResponseEvent::OutputItemAdded(item) => (item, false),
        ResponseEvent::OutputItemDone(item) => (item, true),
        _ => return Ok(()),
    };
    if let ResponseItem::FunctionCall {
        name,
        call_id,
        arguments,
        id,
        status,
        ..
    } = item
        && let Some(identity) = map.get(name)
    {
        let saved_id = id.clone();
        let saved_status = status.clone();
        let mut mapped = mapped_tool(identity, call_id, arguments, complete)
            .map_err(|message| ApiError::Stream(message))?;
        if complete {
            mark_plaintext_collaboration(&mut mapped);
            normalize_terminal_integer_arguments(&mut mapped);
        }
        match &mut mapped {
            ResponseItem::FunctionCall { id, status, .. }
            | ResponseItem::CustomToolCall { id, status, .. } => {
                *id = saved_id;
                *status = saved_status;
            }
            _ => unreachable!(),
        }
        *item = mapped;
    }
    Ok(())
}

// Direct xAI tool arguments are plaintext, including messages to child agents.
fn mark_plaintext_collaboration(item: &mut ResponseItem) {
    if let ResponseItem::FunctionCall {
        name,
        namespace,
        encrypted_function_args,
        ..
    } = item
        && namespace.as_deref() == Some("collaboration")
        && matches!(
            name.as_str(),
            "spawn_agent" | "send_message" | "followup_task"
        )
    {
        *encrypted_function_args = Some(Vec::new());
    }
}

// xAI can encode schema `number` values such as 15000 as 15000.0. The
// terminal tools deserialize their integral fields as Rust integers.
fn normalize_terminal_integer_arguments(item: &mut ResponseItem) {
    let ResponseItem::FunctionCall {
        name, arguments, ..
    } = item
    else {
        return;
    };
    let fields: &[&str] = match name.as_str() {
        "exec_command" => &["yield_time_ms", "timeout_ms", "max_output_tokens"],
        "write_stdin" => &["session_id", "yield_time_ms", "max_output_tokens"],
        "wait_agent" => &["timeout_ms"],
        "sleep" => &["duration_ms"],
        _ => return,
    };
    let Ok(mut value) = serde_json::from_str::<Value>(arguments) else {
        return;
    };
    let Some(object) = value.as_object_mut() else {
        return;
    };
    for field in fields {
        let Some(number) = object.get_mut(*field) else {
            continue;
        };
        if number.is_i64() || number.is_u64() {
            continue;
        }
        if let Some(value) = number.as_f64().filter(|value| {
            value.is_finite() && value.fract() == 0.0 && value.abs() <= 9_007_199_254_740_991.0
        }) {
            *number = json!(value as i64);
        }
    }
    if let Ok(normalized) = serde_json::to_string(&value) {
        *arguments = normalized;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_integral_xai_terminal_arguments_only() {
        let mut terminal: ResponseItem = serde_json::from_value(json!({"type":"function_call", "name":"exec_command", "call_id":"call-1", "arguments":"{\"cmd\":\"true\",\"yield_time_ms\":15000.0,\"timeout_ms\":1.5,\"max_output_tokens\":4000.0}"})).unwrap();
        normalize_terminal_integer_arguments(&mut terminal);
        let ResponseItem::FunctionCall { arguments, .. } = terminal else {
            panic!("expected function call")
        };
        let values: Value = serde_json::from_str(&arguments).unwrap();
        assert_eq!(values["yield_time_ms"].as_u64(), Some(15000));
        assert_eq!(values["max_output_tokens"].as_u64(), Some(4000));
        assert_eq!(values["timeout_ms"].as_f64(), Some(1.5));

        let original = "{\"yield_time_ms\":15000.0}";
        let mut other: ResponseItem = serde_json::from_value(json!({"type":"function_call", "name":"custom_tool", "call_id":"call-2", "arguments":original})).unwrap();
        normalize_terminal_integer_arguments(&mut other);
        assert!(
            matches!(other, ResponseItem::FunctionCall { arguments, .. } if arguments == original)
        );
    }

    #[test]
    fn preserves_plaintext_collaboration_messages_for_xai() {
        let mut item: ResponseItem = serde_json::from_value(json!({"type":"function_call", "namespace":"collaboration", "name":"spawn_agent", "call_id":"call-1", "arguments":"{\"message\":\"hello\"}"})).unwrap();
        mark_plaintext_collaboration(&mut item);
        assert!(
            matches!(item, ResponseItem::FunctionCall { encrypted_function_args: Some(args), .. } if args.is_empty())
        );
        let mut request = json!({"tools": [], "input": [{"type":"agent_message", "author":"helper", "recipient":"root", "content":[{"type":"input_text", "text":"The answer is 42."}]}]});
        prepare_request(&mut request).unwrap();
        assert_eq!(request["input"][0]["type"], "message");
        assert_eq!(
            request["input"][0]["content"][0]["text"],
            "Message from agent helper:\nThe answer is 42."
        );
        let mut encrypted = json!({"tools": [], "input": [{"type":"agent_message", "author":"helper", "content":[{"type":"encrypted_content", "encrypted_content":"opaque"}]}]});
        assert!(prepare_request(&mut encrypted).is_err());
    }

    #[test]
    fn translates_namespaced_custom_tool_round_trip() {
        let mut request = json!({"tools":[{"type":"namespace", "name":"editor", "tools":[
            {"type":"custom", "name":"patch", "description":"Apply a patch", "format":{"type":"text"}}
        ]}], "input":[{"type":"custom_tool_call", "name":"patch", "namespace":"editor", "call_id":"call-1", "input":"patch text"},
            {"type":"custom_tool_call_output", "call_id":"call-1", "output":"done"}]});
        let map = prepare_request(&mut request).unwrap();
        assert_eq!(request["tools"][0]["type"], "function");
        assert_eq!(request["tools"][0]["name"], "editor__patch");
        assert_eq!(request["input"][0]["type"], "function_call");
        assert_eq!(request["input"][1]["type"], "function_call_output");
        let item: ResponseItem = serde_json::from_value(json!({"type":"function_call", "name":"editor__patch", "call_id":"call-2", "arguments":"{\"input\":\"new patch\"}"})).unwrap();
        let mut event = ResponseEvent::OutputItemDone(item);
        map_event(&mut event, &map).unwrap();
        assert!(
            matches!(event, ResponseEvent::OutputItemDone(ResponseItem::CustomToolCall { name, namespace: Some(namespace), input, .. }) if name == "patch" && namespace == "editor" && input == "new patch")
        );
    }

    #[test]
    fn removes_unreplayable_reasoning_but_preserves_tool_history() {
        let mut request = json!({"tools": [], "input": [
            {"type":"reasoning", "encrypted_content":"opaque"},
            {"type":"function_call_output", "call_id":"call-1", "output":"done"}
        ]});
        prepare_request(&mut request).unwrap();
        assert_eq!(request["input"].as_array().unwrap().len(), 1);
        assert_eq!(request["input"][0]["type"], "function_call_output");
    }

    #[test]
    fn anthropic_search_becomes_readable_history_without_opaque_data() {
        let block = json!({"type":"web_search_tool_result", "content":[{"title":"Example", "url":"https://example.com", "encrypted_content":"opaque-secret"}]});
        let mut request = json!({"tools": [], "input": [{"type":"web_search_call", "encrypted_content":format!("anthropic-messages-web-search:{block}")}]});
        prepare_request(&mut request).unwrap();
        let output = request.to_string();
        assert!(output.contains("https://example.com"));
        assert!(output.contains("Previous web search results"));
        assert!(!output.contains("opaque-secret"));
    }

    #[test]
    fn web_search_preserves_restrictions_and_never_upgrades_cached_access() {
        let mut live = json!({"input":[], "tools":[{"type":"web_search", "external_web_access":true,
            "filters":{"allowed_domains":["example.com"]}, "user_location":{"type":"approximate", "country":"GB"}}]});
        prepare_request(&mut live).unwrap();
        assert_eq!(
            live["tools"][0]["filters"]["allowed_domains"],
            json!(["example.com"])
        );
        assert_eq!(live["tools"][0]["user_location"]["country"], "GB");

        for options in [
            json!({"external_web_access":false}),
            json!({"indexed_web_access":true}),
        ] {
            let mut tool = json!({"type":"web_search"});
            tool.as_object_mut()
                .unwrap()
                .extend(options.as_object().unwrap().clone());
            let mut request = json!({"input":[], "tools":[tool]});
            prepare_request(&mut request).unwrap();
            assert_eq!(request["tools"], json!([]));
        }
    }

    #[tokio::test]
    async fn interleaved_search_does_not_interrupt_streamed_text() {
        let message: ResponseItem = serde_json::from_value(json!({"type":"message", "role":"assistant", "content":[{"type":"output_text", "text":"hello world"}]})).unwrap();
        let search: ResponseItem = serde_json::from_value(
            json!({"type":"web_search_call", "id":"ws_1", "status":"completed"}),
        )
        .unwrap();
        let reasoning: ResponseItem =
            serde_json::from_value(json!({"type":"reasoning", "id":"rs_1", "summary":[]})).unwrap();
        let (tx, rx_event) = tokio::sync::mpsc::channel(10);
        for event in [
            ResponseEvent::OutputItemAdded(message.clone()),
            ResponseEvent::OutputTextDelta("hello ".into()),
            ResponseEvent::OutputItemAdded(search.clone()),
            ResponseEvent::OutputItemDone(search.clone()),
            ResponseEvent::OutputItemAdded(reasoning.clone()),
            ResponseEvent::OutputItemDone(reasoning),
            ResponseEvent::OutputTextDelta("world".into()),
            ResponseEvent::OutputItemDone(message),
        ] {
            tx.send(Ok(event)).await.unwrap();
        }
        drop(tx);
        let stream = ResponseStream {
            routing_affinity: None,
            rx_event,
            upstream_request_id: None,
            interrupt: None,
        };
        let events: Vec<_> = map_stream(stream, HashMap::new()).collect().await;
        assert!(matches!(
            &events[0],
            Ok(ResponseEvent::OutputItemAdded(ResponseItem::Message { .. }))
        ));
        assert!(matches!(&events[1], Ok(ResponseEvent::OutputTextDelta(text)) if text == "hello "));
        assert!(matches!(&events[2], Ok(ResponseEvent::OutputTextDelta(text)) if text == "world"));
        assert!(matches!(
            &events[3],
            Ok(ResponseEvent::OutputItemDone(ResponseItem::Message { .. }))
        ));
        assert!(matches!(
            &events[4],
            Ok(ResponseEvent::OutputItemAdded(
                ResponseItem::WebSearchCall { .. }
            ))
        ));
        assert!(matches!(
            &events[5],
            Ok(ResponseEvent::OutputItemDone(
                ResponseItem::WebSearchCall { .. }
            ))
        ));
        assert!(matches!(
            &events[6],
            Ok(ResponseEvent::OutputItemAdded(
                ResponseItem::Reasoning { .. }
            ))
        ));
        assert!(matches!(
            &events[7],
            Ok(ResponseEvent::OutputItemDone(
                ResponseItem::Reasoning { .. }
            ))
        ));
    }

    #[tokio::test]
    async fn orphaned_text_delta_gets_a_complete_message() {
        let (tx, rx_event) = tokio::sync::mpsc::channel(4);
        tx.send(Ok(ResponseEvent::OutputTextDelta("hello".into())))
            .await
            .unwrap();
        tx.send(Ok(ResponseEvent::Completed {
            interrupted: false,
            cyber_access_program: None,
            response_id: String::new(),
            token_usage: None,
            usage_metadata: None,
            reasoning_removals: None,
            engine_timing: None,
            end_turn: Some(true),
        }))
        .await
        .unwrap();
        drop(tx);
        let stream = ResponseStream {
            routing_affinity: None,
            rx_event,
            upstream_request_id: None,
            interrupt: None,
        };
        let events: Vec<_> = map_stream(stream, HashMap::new()).collect().await;
        assert!(matches!(
            &events[0],
            Ok(ResponseEvent::OutputItemAdded(ResponseItem::Message { .. }))
        ));
        assert!(matches!(&events[1], Ok(ResponseEvent::OutputTextDelta(text)) if text == "hello"));
        assert!(
            matches!(&events[2], Ok(ResponseEvent::OutputItemDone(ResponseItem::Message { content, .. })) if matches!(&content[0], ContentItem::OutputText { text, .. } if text == "hello"))
        );
        assert!(matches!(&events[3], Ok(ResponseEvent::Completed { .. })));
    }
}
