use std::sync::Arc;

use codex_login::AuthManager;
use codex_login::CodexAuth;
use codex_model_provider_info::ModelProviderInfo;
use codex_model_provider_info::WireApi;
use codex_model_provider_info::create_oss_provider_with_base_url;
use codex_models_manager::manager::SharedModelsManager;
use pretty_assertions::assert_eq;

use super::ProviderRoutes;
use crate::config::Config;
use crate::session::tests::make_session_configuration_for_tests;

const XAI: &str = "direct-xai";
const ANTHROPIC: &str = "direct-anthropic";

fn direct_provider(base_url: &str, credential: bool) -> ModelProviderInfo {
    let mut info = create_oss_provider_with_base_url(base_url, WireApi::Responses);
    info.name = base_url.to_string();
    info.env_key = Some("CODEX_PROVIDER_ROUTES_TEST_UNSET_KEY".to_string());
    if credential {
        info.env_key = None;
        info.experimental_bearer_token = Some("test-key".into());
    }
    info
}

/// A session started on xAI, with Anthropic also configured.
fn xai_session_config(mut config: Config, anthropic_credential: bool) -> Config {
    let xai = direct_provider("https://api.x.ai/v1", true);
    config.model_providers.insert(XAI.to_string(), xai.clone());
    config.model_providers.insert(
        ANTHROPIC.to_string(),
        direct_provider("https://api.anthropic.com/v1", anthropic_credential),
    );
    config.model_provider_id = XAI.to_string();
    config.model_provider = xai;
    config
}

fn routes_for(config: &Config) -> Arc<ProviderRoutes> {
    let auth_manager = AuthManager::from_auth_for_testing(CodexAuth::from_api_key("test"));
    let home = codex_model_provider::create_model_provider(
        config.model_provider.clone(),
        Some(Arc::clone(&auth_manager)),
    );
    Arc::new(ProviderRoutes::new(config, home, auth_manager))
}

#[tokio::test]
async fn models_route_to_the_provider_that_serves_them() {
    let config = xai_session_config(crate::config::test_config().await, true);
    let routes = routes_for(&config);

    let provider_id = |model: &str| routes.resolve(model).map(|route| route.id.to_string());
    assert_eq!(provider_id("grok-4.7").as_deref(), Some(XAI));
    assert_eq!(provider_id("claude-sonnet-5.5").as_deref(), Some(ANTHROPIC));
    assert_eq!(provider_id("claude-opus-5.5").as_deref(), Some(ANTHROPIC));
    // Unknown models stay with the session's own provider.
    assert_eq!(provider_id("some-other-model").as_deref(), Some(XAI));

    assert!(routes.provider_changes("grok-4.7", "claude-sonnet-5.5"));
    assert!(routes.provider_changes("claude-opus-5.5", "grok-4.7"));
    assert!(!routes.provider_changes("claude-sonnet-5.5", "claude-opus-5.5"));
}

#[tokio::test]
async fn providers_without_a_credential_are_not_offered() {
    let config = xai_session_config(crate::config::test_config().await, false);
    let routes = routes_for(&config);

    assert_eq!(
        routes.resolve("claude-sonnet-5.5").map(|route| route.id),
        Some(XAI)
    );
    assert!(!routes.provider_changes("grok-4.7", "claude-sonnet-5.5"));
}

#[tokio::test]
async fn selecting_a_model_moves_the_session_to_its_provider_and_back() {
    let mut configuration = make_session_configuration_for_tests().await;
    let config = xai_session_config((*configuration.original_config_do_not_use).clone(), true);
    let routes = routes_for(&config);
    let home = Arc::clone(routes.resolve("grok-4.7").unwrap().provider);
    configuration.original_config_do_not_use = Arc::new(config);
    configuration.provider = Arc::clone(&home);

    let select = |configuration: &mut super::SessionConfiguration, model: &str| {
        let step_settings = Arc::make_mut(&mut configuration.step_settings);
        step_settings.collaboration_mode = step_settings.collaboration_mode.with_updates(
            Some(model.to_string()),
            /*effort*/ None,
            /*developer_instructions*/ None,
        );
        routes.apply(configuration);
    };

    select(&mut configuration, "claude-sonnet-5.5");
    assert_eq!(
        configuration.provider.info().base_url.as_deref(),
        Some("https://api.anthropic.com/v1")
    );
    assert_eq!(
        configuration.original_config_do_not_use.model_provider_id,
        ANTHROPIC
    );
    assert_eq!(
        configuration.original_config_do_not_use.model_provider,
        *configuration.provider.info()
    );

    select(&mut configuration, "grok-4.7");
    assert!(super::same_provider(&configuration.provider, &home));
    assert_eq!(
        configuration.original_config_do_not_use.model_provider_id,
        XAI
    );
}

#[tokio::test]
async fn session_catalog_describes_models_of_every_route() {
    let config = xai_session_config(crate::config::test_config().await, true);
    let routes = routes_for(&config);
    let home = routes.resolve("grok-4.7").unwrap().provider;
    let manager: SharedModelsManager =
        routes.models_manager(home.models_manager_without_cache(/*config_model_catalog*/ None));

    let listed: Vec<_> = manager
        .try_list_models()
        .unwrap()
        .into_iter()
        .map(|preset| (preset.model, preset.is_default))
        .collect();
    assert_eq!(
        listed,
        [
            ("grok-4.7".to_string(), true),
            ("claude-sonnet-5.5".to_string(), false),
            ("claude-opus-5.5".to_string(), false),
        ]
    );

    let claude = manager
        .get_model_info("claude-sonnet-5.5", &config.to_models_manager_config())
        .await;
    assert_eq!(
        claude.model.description.as_deref(),
        Some("Claude Sonnet 5.5 via the Anthropic API")
    );
}
