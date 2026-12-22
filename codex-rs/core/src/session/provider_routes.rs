//! Route each model to the configured provider that serves it, so one session can switch
//! between models of different providers, such as Grok through xAI and Claude through
//! Anthropic.
//!
//! The session's own provider is the home route. Other routes are configured native xAI and
//! Anthropic providers that have a credential available. Their model slugs do not overlap with
//! the home provider's, so choosing a model is enough to choose its provider.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::OnceLock;

use codex_http_client::HttpClientFactory;
use codex_login::AuthManager;
use codex_model_provider::SharedModelProvider;
use codex_models_manager::CatalogModel;
use codex_models_manager::EtagHint;
use codex_models_manager::ModelsManagerConfig;
use codex_models_manager::manager::ModelsManager;
use codex_models_manager::manager::ModelsManagerFuture;
use codex_models_manager::manager::RefreshStrategy;
use codex_models_manager::manager::RefreshedModelCatalog;
use codex_models_manager::manager::SharedModelsManager;
use codex_protocol::config_types::CollaborationModeMask;
use codex_protocol::openai_models::ModelInfo;
use codex_protocol::openai_models::ModelPreset;
use tokio::sync::TryLockError;
use tokio::sync::watch;

use super::session::SessionConfiguration;
use crate::client::ModelClient;
use crate::config::Config;

/// A configured provider other than the session's own, with the models it serves.
#[derive(Debug)]
pub(crate) struct ProviderRoute {
    id: String,
    provider: SharedModelProvider,
    models: SharedModelsManager,
    slugs: HashSet<String>,
    /// Created on first use from the session client, so requests share its settings.
    client: OnceLock<ModelClient>,
}

#[derive(Debug, Default)]
pub(crate) struct ProviderRoutes {
    home: Option<(String, SharedModelProvider)>,
    /// Models of the home provider's bundled native catalog. These stay on the home provider
    /// even when another configured provider lists the same slug.
    home_slugs: HashSet<String>,
    others: Vec<ProviderRoute>,
}

/// Which provider serves a model.
pub(crate) struct ResolvedRoute<'a> {
    pub(crate) id: &'a str,
    pub(crate) provider: &'a SharedModelProvider,
}

impl ProviderRoutes {
    pub(crate) fn new(
        config: &Config,
        home: SharedModelProvider,
        auth_manager: Arc<AuthManager>,
    ) -> Self {
        let home_slugs: HashSet<String> =
            codex_model_provider::direct_provider_catalog(home.info())
                .map(|catalog| catalog.models.into_iter().map(|model| model.slug).collect())
                .unwrap_or_default();
        let mut claimed: HashSet<String> = HashSet::new();
        let others = codex_model_provider::switchable_providers(
            &config.model_providers,
            &config.model_provider_id,
        )
        .into_iter()
        .filter_map(|switchable| {
            let slugs: HashSet<String> = switchable
                .catalog
                .models
                .iter()
                .map(|model| model.slug.clone())
                .filter(|slug| !home_slugs.contains(slug) && !claimed.contains(slug))
                .collect();
            if slugs.is_empty() {
                return None;
            }
            claimed.extend(slugs.iter().cloned());
            let provider = codex_model_provider::create_model_provider(
                switchable.info,
                Some(Arc::clone(&auth_manager)),
            );
            let models = provider.models_manager_without_cache(Some(switchable.catalog));
            Some(ProviderRoute {
                id: switchable.id,
                provider,
                models,
                slugs,
                client: OnceLock::new(),
            })
        })
        .collect();
        Self {
            home: Some((config.model_provider_id.clone(), home)),
            home_slugs,
            others,
        }
    }

    fn other_route(&self, model: &str) -> Option<&ProviderRoute> {
        if self.home_slugs.contains(model) {
            return None;
        }
        self.others.iter().find(|route| route.slugs.contains(model))
    }

    /// The provider that serves `model`. Unknown models stay with the home provider.
    pub(crate) fn resolve(&self, model: &str) -> Option<ResolvedRoute<'_>> {
        if let Some(route) = self.other_route(model) {
            return Some(ResolvedRoute {
                id: &route.id,
                provider: &route.provider,
            });
        }
        self.home
            .as_ref()
            .map(|(id, provider)| ResolvedRoute { id, provider })
    }

    /// Whether two models are served by different providers.
    pub(crate) fn provider_changes(&self, previous_model: &str, model: &str) -> bool {
        match (self.resolve(previous_model), self.resolve(model)) {
            (Some(previous), Some(next)) => previous.id != next.id,
            _ => false,
        }
    }

    /// Point the configuration at the provider that serves its selected model.
    pub(crate) fn apply(&self, configuration: &mut SessionConfiguration) {
        if self.others.is_empty() {
            return;
        }
        let Some(route) = self.resolve(configuration.step_settings.collaboration_mode.model())
        else {
            return;
        };
        if configuration.original_config_do_not_use.model_provider_id == route.id
            && same_provider(&configuration.provider, route.provider)
        {
            return;
        }
        configuration.provider = Arc::clone(route.provider);
        let config = Arc::make_mut(&mut configuration.original_config_do_not_use);
        config.model_provider_id = route.id.to_string();
        config.model_provider = route.provider.info().clone();
    }

    /// The client for `provider`, derived from the session client on first use.
    pub(crate) fn model_client_for(
        &self,
        session_client: &ModelClient,
        provider: &SharedModelProvider,
    ) -> ModelClient {
        self.others
            .iter()
            .find(|route| same_provider(&route.provider, provider))
            .map(|route| {
                route
                    .client
                    .get_or_init(|| session_client.with_provider(Arc::clone(&route.provider)))
                    .clone()
            })
            .unwrap_or_else(|| session_client.clone())
    }

    /// Wrap the session catalog so model metadata and listings cover every route.
    pub(crate) fn models_manager(
        self: &Arc<Self>,
        home: SharedModelsManager,
    ) -> SharedModelsManager {
        if self.others.is_empty() {
            return home;
        }
        Arc::new(RoutedModelsManager {
            home,
            routes: Arc::clone(self),
        })
    }
}

impl super::session::Session {
    /// The model client that sends requests to `provider`.
    pub(crate) fn model_client_for(&self, provider: &SharedModelProvider) -> ModelClient {
        self.services
            .provider_routes
            .model_client_for(&self.services.model_client, provider)
    }
}

fn same_provider(left: &SharedModelProvider, right: &SharedModelProvider) -> bool {
    std::ptr::addr_eq(Arc::as_ptr(left), Arc::as_ptr(right))
}

/// The session catalog plus the catalogs of other routed providers.
#[derive(Debug)]
struct RoutedModelsManager {
    home: SharedModelsManager,
    routes: Arc<ProviderRoutes>,
}

impl RoutedModelsManager {
    fn append_routed_presets(&self, mut presets: Vec<ModelPreset>) -> Vec<ModelPreset> {
        for route in &self.routes.others {
            let Ok(models) = route.models.try_list_models() else {
                continue;
            };
            presets.extend(
                models
                    .into_iter()
                    .filter(|preset| route.slugs.contains(&preset.model))
                    .map(|mut preset| {
                        preset.is_default = false;
                        preset
                    }),
            );
        }
        presets
    }
}

impl ModelsManager for RoutedModelsManager {
    fn needs_initialization(&self) -> bool {
        self.home.needs_initialization()
    }

    fn ensure_initialized(
        &self,
        http_client_factory: HttpClientFactory,
    ) -> ModelsManagerFuture<'_, ()> {
        self.home.ensure_initialized(http_client_factory)
    }

    fn model_catalog_updates(&self) -> Option<watch::Receiver<Option<Arc<RefreshedModelCatalog>>>> {
        self.home.model_catalog_updates()
    }

    fn refreshed_model_catalog(&self) -> Option<Arc<[ModelInfo]>> {
        self.home.refreshed_model_catalog()
    }

    fn confirms_access_programs(&self, model: &ModelInfo) -> bool {
        self.home.confirms_access_programs(model)
    }

    fn fresh_provider_models(&self) -> Option<Vec<ModelInfo>> {
        self.home.fresh_provider_models()
    }

    fn refresh_originator_catalogs(
        &self,
        http_client_factory: HttpClientFactory,
    ) -> ModelsManagerFuture<'_, ()> {
        self.home.refresh_originator_catalogs(http_client_factory)
    }

    fn for_originator(&self, originator: &str) -> Option<SharedModelsManager> {
        self.home.for_originator(originator).map(|home| {
            Arc::new(RoutedModelsManager {
                home,
                routes: Arc::clone(&self.routes),
            }) as SharedModelsManager
        })
    }

    fn set_api_key_model_discovery_enabled(&self, enabled: bool) {
        self.home.set_api_key_model_discovery_enabled(enabled);
    }

    fn list_models(
        &self,
        refresh_strategy: RefreshStrategy,
        http_client_factory: HttpClientFactory,
    ) -> ModelsManagerFuture<'_, Vec<ModelPreset>> {
        Box::pin(async move {
            let presets = self
                .home
                .list_models(refresh_strategy, http_client_factory)
                .await;
            self.append_routed_presets(presets)
        })
    }

    fn try_list_models(&self) -> Result<Vec<ModelPreset>, TryLockError> {
        Ok(self.append_routed_presets(self.home.try_list_models()?))
    }

    fn model_catalog_with_origins(
        &self,
        refresh_strategy: RefreshStrategy,
        http_client_factory: HttpClientFactory,
    ) -> ModelsManagerFuture<'_, Vec<CatalogModel>> {
        self.home
            .model_catalog_with_origins(refresh_strategy, http_client_factory)
    }

    fn refresh_after_auth_change(
        &self,
        http_client_factory: HttpClientFactory,
    ) -> ModelsManagerFuture<'_, ()> {
        self.home.refresh_after_auth_change(http_client_factory)
    }

    fn get_remote_models(&self) -> ModelsManagerFuture<'_, Vec<ModelInfo>> {
        self.home.get_remote_models()
    }

    fn try_get_remote_models(&self) -> Result<Vec<ModelInfo>, TryLockError> {
        self.home.try_get_remote_models()
    }

    fn auth_manager(&self) -> Option<&AuthManager> {
        self.home.auth_manager()
    }

    fn list_collaboration_modes(&self) -> Vec<CollaborationModeMask> {
        self.home.list_collaboration_modes()
    }

    fn get_default_model<'a>(
        &'a self,
        model: &'a Option<String>,
        allow_provider_model_fallback: bool,
        refresh_strategy: RefreshStrategy,
        http_client_factory: HttpClientFactory,
    ) -> ModelsManagerFuture<'a, String> {
        self.home.get_default_model(
            model,
            allow_provider_model_fallback,
            refresh_strategy,
            http_client_factory,
        )
    }

    fn get_model_info<'a>(
        &'a self,
        model: &'a str,
        config: &'a ModelsManagerConfig,
    ) -> ModelsManagerFuture<'a, CatalogModel> {
        match self.routes.other_route(model) {
            Some(route) => route.models.get_model_info(model, config),
            None => self.home.get_model_info(model, config),
        }
    }

    fn refresh_if_new_etag(
        &self,
        hint: EtagHint,
        http_client_factory: HttpClientFactory,
    ) -> ModelsManagerFuture<'_, ()> {
        self.home.refresh_if_new_etag(hint, http_client_factory)
    }
}

#[cfg(test)]
#[path = "provider_routes_tests.rs"]
mod tests;
