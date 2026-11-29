use codex_protocol::openai_models::ModelVisibility;
use codex_protocol::protocol::MultiAgentVersion;
use pretty_assertions::assert_eq;

use super::static_runtime_model_catalog;

#[test]
fn runtime_catalog_includes_supported_cross_region_models_in_priority_order() {
    let catalog = static_runtime_model_catalog();

    assert_eq!(
        catalog
            .models
            .iter()
            .map(|model| (
                model.slug.as_str(),
                model.display_name.as_str(),
                model.priority,
            ))
            .collect::<Vec<_>>(),
        vec![
            ("global.openai.gpt-6.2-sol", "GPT-6.2 Sol (Global)", 0),
            ("global.openai.gpt-6.2-astra", "GPT-6.2 Astra (Global)", 1),
            ("global.openai.gpt-6.1-terra", "GPT-6.1 Terra (Global)", 2),
            ("global.openai.gpt-6.1-sol", "GPT-6.1 Sol (Global)", 3),
            ("global.openai.gpt-6-astra", "GPT-6-Astra (Global)", 4),
            ("global.openai.gpt-6-sol", "GPT-6 Sol (Global)", 5),
            ("global.openai.gpt-6-luna", "GPT-6 Luna (Global)", 6),
            ("global.openai.gpt-5.6-sol", "GPT-5.6 Sol (Global)", 7),
            ("global.openai.gpt-5.6-terra", "GPT-5.6 Terra (Global)", 8),
            ("global.openai.gpt-5.6-luna", "GPT-5.6 Luna (Global)", 9),
            ("us.openai.gpt-6.2-sol", "GPT-6.2 Sol (US cross-region)", 10),
            (
                "us.openai.gpt-6.2-astra",
                "GPT-6.2 Astra (US cross-region)",
                11
            ),
            (
                "us.openai.gpt-6.1-terra",
                "GPT-6.1 Terra (US cross-region)",
                12
            ),
            ("us.openai.gpt-6.1-sol", "GPT-6.1 Sol (US cross-region)", 13),
            ("us.openai.gpt-6-astra", "GPT-6-Astra (US cross-region)", 14),
            ("us.openai.gpt-6-sol", "GPT-6 Sol (US cross-region)", 15),
            ("us.openai.gpt-6-luna", "GPT-6 Luna (US cross-region)", 16),
            ("us.openai.gpt-5.6-sol", "GPT-5.6 Sol (US cross-region)", 17),
            (
                "us.openai.gpt-5.6-terra",
                "GPT-5.6 Terra (US cross-region)",
                18
            ),
            (
                "us.openai.gpt-5.6-luna",
                "GPT-5.6 Luna (US cross-region)",
                19
            ),
            ("global.xai.grok-4.7", "Grok 4.7 (Global)", 20,),
            (
                "eu.anthropic.claude-sonnet-5-5",
                "Claude Sonnet 5.5 (EU)",
                21
            ),
            ("eu.anthropic.claude-opus-5-5", "Claude Opus 5.5 (EU)", 22),
        ]
    );
}

#[test]
fn runtime_catalog_disables_web_search_without_overriding_review_models() {
    let catalog = static_runtime_model_catalog();

    assert_eq!(
        catalog
            .models
            .iter()
            .map(|model| (
                model.slug.as_str(),
                model.auto_review_model_override.as_deref(),
                model.supports_search_tool,
                model.multi_agent_version,
            ))
            .collect::<Vec<_>>(),
        vec![
            (
                "global.openai.gpt-6.2-sol",
                None,
                false,
                Some(MultiAgentVersion::V2),
            ),
            (
                "global.openai.gpt-6.2-astra",
                None,
                false,
                Some(MultiAgentVersion::V2),
            ),
            (
                "global.openai.gpt-6.1-terra",
                None,
                false,
                Some(MultiAgentVersion::V2),
            ),
            (
                "global.openai.gpt-6.1-sol",
                None,
                false,
                Some(MultiAgentVersion::V2),
            ),
            (
                "global.openai.gpt-6-astra",
                None,
                false,
                Some(MultiAgentVersion::V2),
            ),
            (
                "global.openai.gpt-6-sol",
                None,
                false,
                Some(MultiAgentVersion::V2),
            ),
            (
                "global.openai.gpt-6-luna",
                None,
                false,
                Some(MultiAgentVersion::V2),
            ),
            (
                "global.openai.gpt-5.6-sol",
                None,
                false,
                Some(MultiAgentVersion::V2),
            ),
            (
                "global.openai.gpt-5.6-terra",
                None,
                false,
                Some(MultiAgentVersion::V2),
            ),
            (
                "global.openai.gpt-5.6-luna",
                None,
                false,
                Some(MultiAgentVersion::V1),
            ),
            (
                "us.openai.gpt-6.2-sol",
                None,
                false,
                Some(MultiAgentVersion::V2),
            ),
            (
                "us.openai.gpt-6.2-astra",
                None,
                false,
                Some(MultiAgentVersion::V2),
            ),
            (
                "us.openai.gpt-6.1-terra",
                None,
                false,
                Some(MultiAgentVersion::V2),
            ),
            (
                "us.openai.gpt-6.1-sol",
                None,
                false,
                Some(MultiAgentVersion::V2),
            ),
            (
                "us.openai.gpt-6-astra",
                None,
                false,
                Some(MultiAgentVersion::V2),
            ),
            (
                "us.openai.gpt-6-sol",
                None,
                false,
                Some(MultiAgentVersion::V2),
            ),
            (
                "us.openai.gpt-6-luna",
                None,
                false,
                Some(MultiAgentVersion::V2),
            ),
            (
                "us.openai.gpt-5.6-sol",
                None,
                false,
                Some(MultiAgentVersion::V2),
            ),
            (
                "us.openai.gpt-5.6-terra",
                None,
                false,
                Some(MultiAgentVersion::V2),
            ),
            (
                "us.openai.gpt-5.6-luna",
                None,
                false,
                Some(MultiAgentVersion::V1),
            ),
            ("global.xai.grok-4.7", None, false, None,),
            ("eu.anthropic.claude-sonnet-5-5", None, false, None),
            ("eu.anthropic.claude-opus-5-5", None, false, None),
        ]
    );
}

#[test]
fn runtime_catalog_includes_grok_4_7() {
    let catalog = static_runtime_model_catalog();

    let grok = catalog
        .models
        .iter()
        .find(|model| model.slug == "global.xai.grok-4.7")
        .expect("Grok 4.7 should appear in the runtime catalog");

    assert_eq!(grok.display_name, "Grok 4.7 (Global)");
    assert_eq!(grok.context_window, Some(524_288));
    assert!(!grok.supports_search_tool);
    assert_eq!(grok.visibility, ModelVisibility::List);
    assert_eq!(grok.supported_reasoning_levels.len(), 4);
    assert_eq!(
        super::bundled_model("grok-4.7").visibility,
        ModelVisibility::Hide
    );
    assert!(
        super::static_model_catalog()
            .models
            .iter()
            .all(|model| !model.slug.contains("grok"))
    );
}

#[test]
fn claude_models_use_converse() {
    let catalog = static_runtime_model_catalog();

    let sonnet: &codex_protocol::openai_models::ModelInfo = catalog
        .models
        .iter()
        .find(|model| model.slug == "eu.anthropic.claude-sonnet-5-5")
        .expect("Claude Sonnet should appear in the runtime catalog");

    assert_eq!(
        sonnet.wire_api,
        Some(codex_protocol::openai_models::WireApi::Converse)
    );
    let opus = catalog
        .models
        .iter()
        .find(|model| model.slug == "eu.anthropic.claude-opus-5-5")
        .expect("Claude Opus should appear in the runtime catalog");
    assert_eq!(
        opus.wire_api,
        Some(codex_protocol::openai_models::WireApi::Converse)
    );
}
