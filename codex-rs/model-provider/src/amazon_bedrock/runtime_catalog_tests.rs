use codex_protocol::openai_models::ModelVisibility;
use pretty_assertions::assert_eq;

use super::static_model_catalog;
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
            ("global.openai.gpt-6.3-astra", "GPT-6.3 Astra (Global)", 0),
            ("global.openai.gpt-6.2-sol", "GPT-6.2 Sol (Global)", 1),
            ("global.openai.gpt-6.2-astra", "GPT-6.2 Astra (Global)", 2),
            ("global.openai.gpt-6.1-terra", "GPT-6.1 Terra (Global)", 3),
            ("global.openai.gpt-6.1-sol", "GPT-6.1 Sol (Global)", 4),
            ("global.openai.gpt-6-astra", "GPT-6-Astra (Global)", 5),
            ("global.openai.gpt-6-sol", "GPT-6 Sol (Global)", 6),
            ("global.openai.gpt-6-luna", "GPT-6 Luna (Global)", 7),
            ("global.openai.gpt-5.6-sol", "GPT-5.6 Sol (Global)", 8),
            ("global.openai.gpt-5.6-terra", "GPT-5.6 Terra (Global)", 9),
            ("global.openai.gpt-5.6-luna", "GPT-5.6 Luna (Global)", 10),
            (
                "us.openai.gpt-6.3-astra",
                "GPT-6.3 Astra (US cross-region)",
                11
            ),
            ("us.openai.gpt-6.2-sol", "GPT-6.2 Sol (US cross-region)", 12),
            (
                "us.openai.gpt-6.2-astra",
                "GPT-6.2 Astra (US cross-region)",
                13
            ),
            (
                "us.openai.gpt-6.1-terra",
                "GPT-6.1 Terra (US cross-region)",
                14
            ),
            ("us.openai.gpt-6.1-sol", "GPT-6.1 Sol (US cross-region)", 15),
            ("us.openai.gpt-6-astra", "GPT-6-Astra (US cross-region)", 16),
            ("us.openai.gpt-6-sol", "GPT-6 Sol (US cross-region)", 17),
            ("us.openai.gpt-6-luna", "GPT-6 Luna (US cross-region)", 18),
            ("us.openai.gpt-5.6-sol", "GPT-5.6 Sol (US cross-region)", 19),
            (
                "us.openai.gpt-5.6-terra",
                "GPT-5.6 Terra (US cross-region)",
                20
            ),
            (
                "us.openai.gpt-5.6-luna",
                "GPT-5.6 Luna (US cross-region)",
                21
            ),
            ("global.xai.grok-4.7", "Grok 4.7 (Global)", 22),
            (
                "global.anthropic.claude-sonnet-5-6",
                "Claude Sonnet 5.6 (Global)",
                23
            ),
            (
                "global.anthropic.claude-opus-5-6",
                "Claude Opus 5.6 (Global)",
                24
            ),
            (
                "eu.anthropic.claude-sonnet-5-5",
                "Claude Sonnet 5.5 (EU)",
                25
            ),
            ("eu.anthropic.claude-opus-5-5", "Claude Opus 5.5 (EU)", 26),
        ]
    );
}

#[test]
fn runtime_profiles_inherit_model_capabilities_and_enable_lite() {
    let base = static_model_catalog();
    for profile in static_runtime_model_catalog().models {
        // Grok and Claude are not derived from a base OpenAI model.
        if !profile.slug.contains(".openai.") {
            assert_eq!(
                (
                    profile.supports_search_tool,
                    profile.auto_review_model_override.as_deref()
                ),
                (false, None),
                "{}",
                profile.slug
            );
            continue;
        }
        let (_, slug) = profile.slug.split_once('.').expect("routing prefix");
        let model = base
            .models
            .iter()
            .find(|model| model.slug == slug)
            .expect("base model");
        assert_eq!(
            (
                profile.supports_search_tool,
                &profile.input_modalities,
                &profile.supported_reasoning_levels,
                profile.multi_agent_version,
                profile.auto_review_model_override,
                profile.tool_mode,
                profile.use_responses_lite,
            ),
            (
                model.supports_search_tool,
                &model.input_modalities,
                &model.supported_reasoning_levels,
                model.multi_agent_version,
                None,
                model.tool_mode,
                true,
            ),
            "{}",
            profile.slug
        );
    }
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
    assert_eq!(
        static_runtime_model_catalog()
            .models
            .iter()
            .filter(|model| model.slug.contains(".anthropic."))
            .map(|model| (model.slug.as_str(), model.wire_api))
            .collect::<Vec<_>>(),
        [
            "global.anthropic.claude-sonnet-5-6",
            "global.anthropic.claude-opus-5-6",
            "eu.anthropic.claude-sonnet-5-5",
            "eu.anthropic.claude-opus-5-5",
        ]
        .map(|slug| (slug, Some(codex_protocol::openai_models::WireApi::Converse)))
    );
}
