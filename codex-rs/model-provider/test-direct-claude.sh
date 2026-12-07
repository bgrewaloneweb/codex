#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
# Read only the provider key assignments. An env file can also contain shell commands,
# which should not run when starting a model test. Both keys are read so that `/model`
# can switch between Grok and Claude in one session; the other key is optional.
while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in
        XAI_API_KEY=*|"export XAI_API_KEY="*|ANTHROPIC_API_KEY=*|"export ANTHROPIC_API_KEY="*)
            assignment=${line#export }
            name=${assignment%%=*}
            value=${assignment#*=}
            case "$value" in
                \"*\") value=${value#\"}; value=${value%\"} ;;
                \'*\') value=${value#\'}; value=${value%\'} ;;
            esac
            case "$name" in
                XAI_API_KEY) XAI_API_KEY=$value; export XAI_API_KEY ;;
                ANTHROPIC_API_KEY) ANTHROPIC_API_KEY=$value; export ANTHROPIC_API_KEY ;;
            esac
            ;;
    esac
done < "$script_dir/.local.env"

: "${ANTHROPIC_API_KEY:?Set ANTHROPIC_API_KEY in model-provider/.local.env}"

case "${1-}" in
    --interactive) shift; set -- --model "${CLAUDE_MODEL:-claude-sonnet-5.5}" "$@" ;;
    --resume)
        shift
        session_id=${1:?Provide a thread ID or --last after --resume}
        shift
        set -- resume --model "${CLAUDE_MODEL:-claude-sonnet-5.5}" "$session_id" "$@"
        ;;
    *) set -- exec --ignore-user-config --ephemeral --model "${CLAUDE_MODEL:-claude-sonnet-5.5}" \
        "${1:-Reply with exactly: Claude connection successful}" ;;
esac

exec cargo run --manifest-path "$script_dir/../Cargo.toml" -p codex-cli --bin codex -- \
    -c 'model_provider="direct-anthropic"' \
    -c 'model_providers.direct-anthropic.name="Anthropic"' \
    -c 'model_providers.direct-anthropic.base_url="https://api.anthropic.com/v1"' \
    -c 'model_providers.direct-anthropic.env_key="ANTHROPIC_API_KEY"' \
    -c 'model_providers.direct-anthropic.wire_api="responses"' \
    -c 'model_providers.direct-xai.name="xAI"' \
    -c 'model_providers.direct-xai.base_url="https://api.x.ai/v1"' \
    -c 'model_providers.direct-xai.env_key="XAI_API_KEY"' \
    -c 'model_providers.direct-xai.wire_api="responses"' \
    "$@"
