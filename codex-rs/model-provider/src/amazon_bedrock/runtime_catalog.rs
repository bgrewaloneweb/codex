use codex_model_provider_info::AMAZON_BEDROCK_GPT_5_6_LUNA_MODEL_ID;
use codex_model_provider_info::AMAZON_BEDROCK_GPT_5_6_SOL_MODEL_ID;
use codex_model_provider_info::AMAZON_BEDROCK_GPT_5_6_TERRA_MODEL_ID;
use codex_model_provider_info::AMAZON_BEDROCK_GPT_6_1_SOL_MODEL_ID;
use codex_model_provider_info::AMAZON_BEDROCK_GPT_6_1_TERRA_MODEL_ID;
use codex_model_provider_info::AMAZON_BEDROCK_GPT_6_2_ASTRA_MODEL_ID;
use codex_model_provider_info::AMAZON_BEDROCK_GPT_6_2_SOL_MODEL_ID;
use codex_model_provider_info::AMAZON_BEDROCK_GPT_6_3_ASTRA_MODEL_ID;
use codex_model_provider_info::AMAZON_BEDROCK_GPT_6_ASTRA_MODEL_ID;
use codex_model_provider_info::AMAZON_BEDROCK_GPT_6_LUNA_MODEL_ID;
use codex_model_provider_info::AMAZON_BEDROCK_GPT_6_SOL_MODEL_ID;
use codex_model_provider_info::XAI_GROK_4_7_MODEL_ID;
use codex_protocol::openai_models::ModelVisibility;
use codex_protocol::openai_models::ModelsResponse;
use codex_protocol::openai_models::WireApi;

use super::BedrockEndpoint;
use super::catalog::bundled_model;
use super::catalog::normalize_bundled_bedrock_catalog;
use super::catalog::static_model_catalog;

const ROUTING_VARIANTS: [(&str, &str, i32); 2] =
    [("global.", "Global", 0), ("us.", "US cross-region", 1)];

pub(super) fn static_runtime_model_catalog() -> ModelsResponse {
    let base_models = static_model_catalog()
        .models
        .into_iter()
        .filter(|model| {
            matches!(
                model.slug.as_str(),
                AMAZON_BEDROCK_GPT_5_6_SOL_MODEL_ID
                    | AMAZON_BEDROCK_GPT_5_6_TERRA_MODEL_ID
                    | AMAZON_BEDROCK_GPT_5_6_LUNA_MODEL_ID
                    | AMAZON_BEDROCK_GPT_6_1_SOL_MODEL_ID
                    | AMAZON_BEDROCK_GPT_6_1_TERRA_MODEL_ID
                    | AMAZON_BEDROCK_GPT_6_2_ASTRA_MODEL_ID
                    | AMAZON_BEDROCK_GPT_6_2_SOL_MODEL_ID
                    | AMAZON_BEDROCK_GPT_6_3_ASTRA_MODEL_ID
                    | AMAZON_BEDROCK_GPT_6_ASTRA_MODEL_ID
                    | AMAZON_BEDROCK_GPT_6_SOL_MODEL_ID
                    | AMAZON_BEDROCK_GPT_6_LUNA_MODEL_ID
            )
        })
        .collect::<Vec<_>>();
    let mut models = Vec::with_capacity(ROUTING_VARIANTS.len() * base_models.len());
    for (prefix, routing_label, routing_priority) in ROUTING_VARIANTS {
        for model in &base_models {
            let mut variant = model.clone();
            variant.slug = format!("{prefix}{}", model.slug);
            variant.display_name = format!("{} ({routing_label})", model.display_name);
            variant.priority = routing_priority * base_models.len() as i32 + model.priority;
            variant.use_responses_lite = true;
            models.push(variant);
        }
    }

    let mut grok = bundled_model("grok-4.7");
    grok.slug = XAI_GROK_4_7_MODEL_ID.to_string();
    grok.display_name = "Grok 4.7 (Global)".to_string();
    grok.visibility = ModelVisibility::List;
    grok.priority = models.len() as i32;
    models.push(grok);

    // Claude 5.6 has no EU inference profile, so the 5.5 models stay available for
    // requests that must be processed in the EU.
    for (bundled_slug, slug, display_name) in [
        (
            "claude-sonnet-5.6",
            "global.anthropic.claude-sonnet-5-6",
            "Claude Sonnet 5.6 (Global)",
        ),
        (
            "claude-opus-5.6",
            "global.anthropic.claude-opus-5-6",
            "Claude Opus 5.6 (Global)",
        ),
        (
            "claude-sonnet-5.5",
            "eu.anthropic.claude-sonnet-5-5",
            "Claude Sonnet 5.5 (EU)",
        ),
        (
            "claude-opus-5.5",
            "eu.anthropic.claude-opus-5-5",
            "Claude Opus 5.5 (EU)",
        ),
    ] {
        let mut claude = bundled_model(bundled_slug);
        claude.slug = slug.to_string();
        claude.display_name = display_name.to_string();
        claude.visibility = ModelVisibility::List;
        claude.wire_api = Some(WireApi::Converse);
        claude.priority = models.len() as i32;
        models.push(claude);
    }

    normalize_bundled_bedrock_catalog(ModelsResponse { models }, BedrockEndpoint::Runtime)
}

#[cfg(test)]
#[path = "runtime_catalog_tests.rs"]
mod tests;
