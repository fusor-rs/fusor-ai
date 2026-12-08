//! Streaming Inkling 2 token parser converting special channel tokens into
//! typed reasoning, content, and tool-call deltas.

use crate::tokenizer::{
    TOK_CONTENT_TEXT, TOK_CONTENT_THINKING, TOK_END_MESSAGE, TOK_EOS, TOK_INVOKE_TOOL_JSON,
    TOK_MODEL, Tokenizer,
};
use serde_json::Value;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamDelta {
    Reasoning(String),
    Content(String),
    ToolCall {
        index: usize,
        id: String,
        name: String,
        arguments: String,
    },
    End,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Channel {
    Header,
    Text,
    Thinking,
    ToolJson,
}

pub struct ResponseParser {
    channel: Channel,
    tool_buf: String,
    tool_count: usize,
    tok_model: u32,
    tok_text: u32,
    tok_thinking: u32,
    tok_tool_json: u32,
    tok_end_msg: u32,
    tok_eos: u32,
}

impl ResponseParser {
    pub fn new(tokenizer: &Tokenizer, starts_in_text: bool) -> Self {
        Self {
            channel: if starts_in_text {
                Channel::Text
            } else {
                Channel::Header
            },
            tool_buf: String::new(),
            tool_count: 0,
            tok_model: tokenizer
                .special_id("<|message_model|>")
                .unwrap_or(TOK_MODEL),
            tok_text: tokenizer
                .special_id("<|content_text|>")
                .unwrap_or(TOK_CONTENT_TEXT),
            tok_thinking: tokenizer
                .special_id("<|content_thinking|>")
                .unwrap_or(TOK_CONTENT_THINKING),
            tok_tool_json: tokenizer
                .special_id("<|content_invoke_tool_json|>")
                .unwrap_or(TOK_INVOKE_TOOL_JSON),
            tok_end_msg: tokenizer
                .special_id("<|end_message|>")
                .unwrap_or(TOK_END_MESSAGE),
            tok_eos: tokenizer
                .special_id("<|content_model_end_sampling|>")
                .unwrap_or(TOK_EOS),
        }
    }

    pub fn push_token(&mut self, token: u32, tokenizer: &Tokenizer) -> Vec<StreamDelta> {
        let mut events = Vec::new();
        if token == self.tok_eos {
            self.flush_tool(&mut events);
            events.push(StreamDelta::End);
            return events;
        }
        if token == self.tok_end_msg || token == self.tok_model {
            self.flush_tool(&mut events);
            self.channel = Channel::Header;
            return events;
        }
        if token == self.tok_text {
            self.flush_tool(&mut events);
            self.channel = Channel::Text;
            return events;
        }
        if token == self.tok_thinking {
            self.flush_tool(&mut events);
            self.channel = Channel::Thinking;
            return events;
        }
        if token == self.tok_tool_json {
            self.flush_tool(&mut events);
            self.channel = Channel::ToolJson;
            return events;
        }

        let piece = tokenizer.decode_token(token);
        if piece.is_empty() {
            return events;
        }
        match self.channel {
            Channel::Header => {}
            Channel::Text => events.push(StreamDelta::Content(piece)),
            Channel::Thinking => events.push(StreamDelta::Reasoning(piece)),
            Channel::ToolJson => self.tool_buf.push_str(&piece),
        }
        events
    }

    pub fn finish(&mut self) -> Vec<StreamDelta> {
        let mut events = Vec::new();
        self.flush_tool(&mut events);
        events
    }

    pub fn had_tool_calls(&self) -> bool {
        self.tool_count > 0
    }

    fn flush_tool(&mut self, out: &mut Vec<StreamDelta>) {
        if self.channel != Channel::ToolJson || self.tool_buf.trim().is_empty() {
            self.tool_buf.clear();
            return;
        }
        let raw = std::mem::take(&mut self.tool_buf);
        let Ok(parsed) = serde_json::from_str::<Value>(raw.trim()) else {
            return;
        };
        let Some(name) = parsed.get("name").and_then(Value::as_str) else {
            return;
        };
        let args = parsed
            .get("args")
            .or_else(|| parsed.get("arguments"))
            .map(|val| {
                if let Some(text) = val.as_str() {
                    text.to_owned()
                } else {
                    val.to_string()
                }
            })
            .unwrap_or_else(|| "{}".to_owned());
        let index = self.tool_count;
        self.tool_count += 1;
        out.push(StreamDelta::ToolCall {
            index,
            id: format!("call_{index}"),
            name: name.to_owned(),
            arguments: args,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::{ResponseParser, StreamDelta};
    use crate::tokenizer::Tokenizer;

    #[test]
    fn parses_reasoning_text_and_tool_call_channels() {
        let tok = Tokenizer::synthetic(201_024);
        let stream = tok.encode(
            "<|message_model|><|content_thinking|>plan<|end_message|><|message_model|><|content_text|>hi<|end_message|><|message_model|>clock<|content_invoke_tool_json|>{\"name\":\"clock\",\"args\":{\"city\":\"Lisbon\"}}<|end_message|><|content_model_end_sampling|>",
        );
        let mut parser = ResponseParser::new(&tok, false);
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        let mut ended = false;
        for token in stream {
            for ev in parser.push_token(token, &tok) {
                match ev {
                    StreamDelta::Reasoning(text) => reasoning.push_str(&text),
                    StreamDelta::Content(text) => content.push_str(&text),
                    StreamDelta::ToolCall {
                        name, arguments, ..
                    } => calls.push((name, arguments)),
                    StreamDelta::End => ended = true,
                }
            }
        }
        assert_eq!(reasoning, "plan");
        assert_eq!(content, "hi");
        assert_eq!(
            calls,
            vec![("clock".to_owned(), "{\"city\":\"Lisbon\"}".to_owned())]
        );
        assert!(ended);
        assert!(parser.had_tool_calls());
    }
}
