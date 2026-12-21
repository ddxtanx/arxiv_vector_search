//! Minimal OpenAI-compatible chat client (llama-swap / llama-server),
//! used for query expansion (paraphrase variants / HyDE passages) and
//! optional per-chunk contextual one-liners. One module, lenient parsing,
//! clear errors naming the model — same philosophy as embedder.rs.

use serde_json::json;
use std::time::Duration;

pub struct ChatClient {
    pub model: String,
    pub base_url: String, // no /v1 suffix
    api_key: Option<String>,
    client: reqwest::blocking::Client,
}

impl ChatClient {
    /// Resolution order: explicit args -> env CHAT_BASE_URL / CHAT_MODEL ->
    /// fall back to the embedding base_url with the chat model name.
    /// Returns None when no model name is configured (feature stays off).
    pub fn from_opts(
        base_url: Option<&str>,
        model: Option<&str>,
        api_key: Option<String>,
        fallback_base: &str,
    ) -> Option<ChatClient> {
        let model = model
            .map(|s| s.to_string())
            .or_else(|| std::env::var("CHAT_MODEL").ok())?;
        let base = base_url
            .map(|s| s.to_string())
            .or_else(|| std::env::var("CHAT_BASE_URL").ok())
            .unwrap_or_else(|| fallback_base.to_string());
        let base = base.trim_end_matches('/').to_string();
        let base = base.strip_suffix("/v1").unwrap_or(&base).to_string();
        Some(ChatClient {
            model,
            base_url: base,
            api_key: api_key.or_else(|| std::env::var("EMBEDDING_API_KEY").ok()),
            client: reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(180))
                .build()
                .expect("reqwest client"),
        })
    }

    pub fn complete(&self, prompt: &str, max_tokens: u32) -> Result<String, String> {
        let body = json!({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.7,
            "max_tokens": max_tokens,
        });
        let mut req = self
            .client
            .post(format!("{}/v1/chat/completions", self.base_url))
            .json(&body);
        if let Some(k) = &self.api_key {
            req = req.header("Authorization", format!("Bearer {k}"));
        }
        let resp = req
            .send()
            .map_err(|e| format!("chat transport error: {e}"))?;
        let status = resp.status().as_u16();
        let text = resp.text().unwrap_or_default();
        if status != 200 {
            return Err(format!(
                "chat model '{}' status {status}: {}",
                self.model,
                &text[..text.len().min(200)]
            ));
        }
        let v: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("chat json: {e}"))?;
        v["choices"][0]["message"]["content"]
            .as_str()
            .map(|s| s.to_string())
            .ok_or_else(|| "chat response missing choices[0].message.content".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::mock;

    #[test]
    fn chat_happy_path_and_env_resolution() {
        let srv = mock::spawn(|_m, path, body, _n| {
            assert_eq!(path, "/v1/chat/completions");
            assert!(body.contains("\"model\":\"ChatBot\""));
            (
                200,
                r#"{"choices":[{"message":{"content":"line one\nline two"}}]}"#.to_string(),
            )
        });
        std::env::set_var("CHAT_MODEL", "ChatBot");
        std::env::set_var("CHAT_BASE_URL", format!("http://127.0.0.1:{}", srv.port));
        let c = ChatClient::from_opts(None, None, None, "http://unused").unwrap();
        let out = c.complete("hi", 100).unwrap();
        assert_eq!(out, "line one\nline two");
        std::env::remove_var("CHAT_MODEL");
        std::env::remove_var("CHAT_BASE_URL");
    }

    #[test]
    fn no_model_configured_means_off() {
        std::env::remove_var("CHAT_MODEL");
        assert!(ChatClient::from_opts(None, None, None, "http://x").is_none());
    }
}
