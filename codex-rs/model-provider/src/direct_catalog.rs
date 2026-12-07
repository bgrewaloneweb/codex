//! Bundled model metadata for the native xAI and Anthropic endpoints.

use std::collections::HashMap;

use codex_model_provider_info::ModelProviderInfo;
use codex_protocol::openai_models::{ModelVisibility, ModelsResponse, WireApi};

/// A configured native xAI or Anthropic provider whose models a session may switch to,
/// even though the session started with a different provider.
#[derive(Debug, Clone)]
pub struct SwitchableProvider {
    pub id: String,
    pub info: ModelProviderInfo,
    pub catalog: ModelsResponse,
}

/// The bundled catalog of a native xAI or Anthropic provider, unless the provider
/// configures its own catalog.
pub fn direct_provider_catalog(info: &ModelProviderInfo) -> Option<ModelsResponse> {
    if info.model_catalog_url.is_some() {
        return None;
    }
    info.base_url.as_deref().and_then(catalog)
}

/// Configured native providers, other than `active_provider_id`, that can serve requests now.
/// A provider is listed only when its credential is available, so the picker never offers a
/// model that would fail authentication. Results are ordered by provider id.
pub fn switchable_providers(
    providers: &HashMap<String, ModelProviderInfo>,
    active_provider_id: &str,
) -> Vec<SwitchableProvider> {
    let mut switchable: Vec<_> = providers
        .iter()
        .filter(|(id, _)| id.as_str() != active_provider_id)
        .filter(|(_, info)| {
            info.experimental_bearer_token.is_some() || matches!(info.api_key(), Ok(Some(_)))
        })
        .filter_map(|(id, info)| {
            direct_provider_catalog(info).map(|catalog| SwitchableProvider {
                id: id.clone(),
                info: info.clone(),
                catalog,
            })
        })
        .collect();
    switchable.sort_by(|left, right| left.id.cmp(&right.id));
    switchable
}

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
