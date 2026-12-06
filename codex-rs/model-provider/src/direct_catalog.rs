//! Bundled model metadata for the native xAI and Anthropic endpoints.

use codex_protocol::openai_models::{ModelVisibility, ModelsResponse, WireApi};

pub(crate) fn preferred_model(base_url: &str) -> Option<&'static str> {
    let url = url::Url::parse(base_url).ok()?;
    let host = url.host_str()?;
    if host == "api.anthropic.com" {
        Some("claude-sonnet-5.5")
    } else if host == "api.x.ai" || host.ends_with(".api.x.ai") {
        Some("grok-4.7")
    } else {
        None
    }
}

pub(crate) fn catalog(base_url: &str) -> Option<ModelsResponse> {
    let url = url::Url::parse(base_url).ok()?;
    let host = url.host_str()?;
    let slugs: &[&str] = if host == "api.anthropic.com" {
        &["claude-sonnet-5.5", "claude-opus-5.5"]
    } else if host == "api.x.ai" || host.ends_with(".api.x.ai") {
        &["grok-4.7"]
    } else {
        return None;
    };
    let bundled = codex_models_manager::bundled_models_response()
        .expect("bundled model catalog must be valid");
    let models = slugs
        .iter()
        .enumerate()
        .map(|(priority, slug)| {
            let mut model = bundled
                .models
                .iter()
                .find(|model| model.slug == *slug)
                .unwrap_or_else(|| panic!("bundled model catalog must contain {slug}"))
                .clone();
            model.visibility = ModelVisibility::List;
            model.priority = priority as i32;
            model.wire_api = Some(WireApi::Responses);
            // This capability refers to Codex's deferred tool discovery, not web search.
            model.supports_search_tool = false;
            model.description = Some(if host == "api.anthropic.com" {
                format!("{} via the Anthropic API", model.display_name)
            } else {
                format!("{} via the xAI API", model.display_name)
            });
            model
        })
        .collect();
    Some(ModelsResponse { models })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_catalogs_use_direct_model_metadata() {
        let claude = catalog("https://api.anthropic.com/v1").unwrap();
        assert_eq!(
            claude
                .models
                .iter()
                .map(|model| model.slug.as_str())
                .collect::<Vec<_>>(),
            ["claude-sonnet-5.5", "claude-opus-5.5"]
        );
        let grok = catalog("https://api.x.ai/v1").unwrap();
        assert_eq!(grok.models[0].slug, "grok-4.7");
        for model in claude.models.iter().chain(grok.models.iter()) {
            assert_eq!(model.visibility, ModelVisibility::List);
            assert_eq!(model.wire_api, Some(WireApi::Responses));
            assert!(!model.supports_search_tool);
            assert!(!model.description.as_deref().unwrap().contains("Bedrock"));
        }
        assert!(catalog("https://api.anthropic.com.attacker.invalid/v1").is_none());
        assert!(catalog("https://api.x.ai.attacker.invalid/v1").is_none());
    }
}
