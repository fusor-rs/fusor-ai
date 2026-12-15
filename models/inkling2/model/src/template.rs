//! Inkling 2 chat template renderer matching Inkling 2's prompt grammar:
//! `<|message_system|>`, `<|message_user|>`, `<|message_model|>`, `<|message_tool|>`,
//! `tool_declare<|content_xml|>`, `Thinking effort level`, and `<|content_model_end_sampling|>`.

use serde::Deserialize;
use serde_json::{Map, Value, json};

#[derive(Clone, Debug, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: MessageContent,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<IncomingToolCall>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    #[default]
    Empty,
    Text(String),
    Parts(Vec<ContentPart>),
}

impl MessageContent {
    pub fn as_text(&self) -> String {
        match self {
            Self::Empty => String::new(),
            Self::Text(text) => text.clone(),
            Self::Parts(parts) => parts
                .iter()
                .filter_map(|part| part.text.as_deref())
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct ContentPart {
    #[serde(default)]
    pub text: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct IncomingToolCall {
    #[serde(default)]
    pub id: String,
    pub function: IncomingFunctionCall,
}

#[derive(Clone, Debug, Deserialize)]
pub struct IncomingFunctionCall {
    pub name: String,
    #[serde(default)]
    pub arguments: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ToolSpec {
    pub function: ToolFunctionSpec,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ToolFunctionSpec {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub parameters: Value,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PromptOptions<'opt> {
    pub reasoning_effort: Option<&'opt str>,
    pub force_text_channel: bool,
}

/// Renders an OpenAI-style chat request into Inkling 2's exact token grammar.
pub fn render_inkling_prompt(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    reasoning_effort: Option<&str>,
) -> String {
    render_inkling_prompt_with_options(
        messages,
        tools,
        PromptOptions {
            reasoning_effort,
            force_text_channel: false,
        },
    )
}

/// Renders an OpenAI-style chat request with explicit thinking-channel control.
pub fn render_inkling_prompt_with_options(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    options: PromptOptions<'_>,
) -> String {
    let effort = format_effort(options.reasoning_effort);
    let mut out = String::new();
    if !tools.is_empty() {
        append_tool_declarations(&mut out, tools);
    }
    let mut effort_emitted = false;
    for msg in messages {
        if !effort_emitted && msg.role != "system" {
            append_effort_message(&mut out, effort);
            effort_emitted = true;
        }
        append_chat_turn(&mut out, msg, messages);
    }
    if !effort_emitted {
        append_effort_message(&mut out, effort);
    }
    if options.force_text_channel {
        out.push_str("<|message_model|><|content_text|>");
    }
    out
}

fn format_effort(raw: Option<&str>) -> &'static str {
    match raw.map(|val| val.trim().to_ascii_lowercase()).as_deref() {
        Some("none" | "0" | "0.0") => "0",
        Some("minimal") => "0.1",
        Some("low") => "0.2",
        Some("medium") => "0.7",
        Some("xhigh" | "max") => "0.99",
        _ => "0.9",
    }
}

fn append_effort_message(out: &mut String, effort: &str) {
    out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
    out.push_str(effort);
    out.push_str("<|end_message|>");
}

fn append_tool_declarations(out: &mut String, tools: &[ToolSpec]) {
    let specs: Vec<Value> = tools
        .iter()
        .map(|tool| {
            let mut obj = Map::new();
            obj.insert(
                "description".to_owned(),
                Value::String(tool.function.description.clone()),
            );
            obj.insert("name".to_owned(), Value::String(tool.function.name.clone()));
            obj.insert("parameters".to_owned(), tool.function.parameters.clone());
            obj.insert("type".to_owned(), Value::String("function".to_owned()));
            Value::Object(obj)
        })
        .collect();
    out.push_str("<|message_system|>tool_declare<|content_xml|>");
    out.push_str(&Value::Array(specs).to_string());
    out.push_str("<|end_message|>");
}

fn append_chat_turn(out: &mut String, msg: &ChatMessage, all_messages: &[ChatMessage]) {
    let header = role_header(msg, all_messages);
    match msg.role.as_str() {
        "system" | "user" | "tool" => {
            out.push_str(&header);
            out.push_str("<|content_text|>");
            out.push_str(&msg.content.as_text());
            out.push_str("<|end_message|>");
        }
        "assistant" | "model" => {
            if let Some(reason) = msg
                .reasoning_content
                .as_deref()
                .filter(|text| !text.is_empty())
            {
                out.push_str(&header);
                out.push_str("<|content_thinking|>");
                out.push_str(reason);
                out.push_str("<|end_message|>");
            }
            let text = msg.content.as_text();
            if !text.is_empty() || (msg.tool_calls.is_empty() && msg.reasoning_content.is_none()) {
                out.push_str(&header);
                out.push_str("<|content_text|>");
                out.push_str(&text);
                out.push_str("<|end_message|>");
            }
            for call in &msg.tool_calls {
                let args: Value =
                    serde_json::from_str(&call.function.arguments).unwrap_or_else(|_| json!({}));
                out.push_str("<|message_model|>");
                out.push_str(&call.function.name);
                out.push_str("<|content_invoke_tool_json|>");
                out.push_str(&json!({"name": call.function.name, "args": args}).to_string());
                out.push_str("<|end_message|>");
            }
            out.push_str("<|content_model_end_sampling|>");
        }
        _ => {}
    }
}

fn role_header(msg: &ChatMessage, all_messages: &[ChatMessage]) -> String {
    let base = match msg.role.as_str() {
        "system" => "<|message_system|>",
        "user" => "<|message_user|>",
        "tool" => "<|message_tool|>",
        _ => "<|message_model|>",
    };
    if msg.role == "tool" {
        if let Some(name) = msg.name.as_deref().filter(|val| !val.is_empty()) {
            return format!("{base}{name}");
        }
        if let Some(call_id) = msg.tool_call_id.as_deref()
            && let Some(found) = find_tool_name(all_messages, call_id)
        {
            return format!("{base}{found}");
        }
    }
    base.to_owned()
}

fn find_tool_name<'a>(messages: &'a [ChatMessage], call_id: &str) -> Option<&'a str> {
    for prev in messages {
        if prev.role != "assistant" {
            continue;
        }
        for call in &prev.tool_calls {
            if call.id == call_id {
                return Some(call.function.name.as_str());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{
        ChatMessage, MessageContent, PromptOptions, ToolFunctionSpec, ToolSpec,
        render_inkling_prompt, render_inkling_prompt_with_options,
    };
    use serde_json::json;

    #[test]
    fn renders_system_tools_and_user_turn() {
        let messages = vec![
            ChatMessage {
                role: "system".to_owned(),
                content: MessageContent::Text("You are Hughie.".to_owned()),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "user".to_owned(),
                content: MessageContent::Text("What time is it?".to_owned()),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
            },
        ];
        let tools = vec![ToolSpec {
            function: ToolFunctionSpec {
                name: "clock".to_owned(),
                description: "Current time".to_owned(),
                parameters: json!({"type": "object"}),
            },
        }];
        let rendered = render_inkling_prompt(&messages, &tools, Some("none"));
        assert!(rendered.starts_with("<|message_system|>tool_declare<|content_xml|>"));
        assert!(rendered.contains("\"name\":\"clock\""));
        assert!(rendered.contains("Thinking effort level: 0<|end_message|>"));
        assert!(
            rendered.ends_with("<|message_user|><|content_text|>What time is it?<|end_message|>")
        );

        let forced = render_inkling_prompt_with_options(
            &messages,
            &[],
            PromptOptions {
                reasoning_effort: Some("none"),
                force_text_channel: true,
            },
        );
        assert!(forced.contains("Thinking effort level: 0<|end_message|>"));
        assert!(forced.ends_with("<|end_message|><|message_model|><|content_text|>"));
    }
}
