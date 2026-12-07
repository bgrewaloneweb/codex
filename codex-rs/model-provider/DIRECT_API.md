# Testing direct xAI and Anthropic APIs

Put `XAI_API_KEY` and `ANTHROPIC_API_KEY` assignments in `model-provider/.local.env`.
The file is ignored by Git. The test scripts read only these two assignments;
they do not execute the file.

From `codex-rs`:

```sh
sh model-provider/test-direct-grok.sh
sh model-provider/test-direct-claude.sh
CLAUDE_MODEL=claude-opus-5.5 sh model-provider/test-direct-claude.sh
```

You can pass a prompt as the first argument. By default, the scripts start separate,
ephemeral sessions. For an interactive session, run either script with
`--interactive`, for example `sh model-provider/test-direct-grok.sh --interactive`.
The scripts keep your current working directory as the workspace. They use xAI's
Responses API and Anthropic's Messages API, respectively, without AWS credentials.
An explicitly configured model catalog takes precedence over the bundled direct catalogs.

## Switching between Grok and Claude in one session

When both keys are in `.local.env`, `/model` lists Grok 4.7 and Claude Sonnet and Opus 5.5
together, whichever launcher you start with. Picking a model from the other provider
switches the session to that provider from the next turn on; the conversation history
carries over. The thread records the new provider, so resuming it later uses the provider
of the model it last used.

This works for any configured native xAI or Anthropic provider (`base_url` of
`https://api.x.ai/v1` or `https://api.anthropic.com/v1`) whose key is available, alongside
the provider the session started with (for example Bedrock or OpenAI). Providers without a
key are not offered. A default model saved from the picker starts new chats on its provider.

You can also stop the session and resume the thread with the other launcher:

```sh
sh model-provider/test-direct-claude.sh --resume THREAD_ID
sh model-provider/test-direct-grok.sh --resume --last
```

Both direct adapters support live web search when `web_search = "live"` is
configured. Cached and indexed-only search modes are not supported and are not
silently upgraded to live search. Private connector results are not yet
supported by the direct adapters.

Some providers, such as OpenAI, compact long histories into an opaque checkpoint that
only they can read. When you switch away from such a provider, the previous model first
rewrites the history as a plain-text summary on its own provider, so the next model can
read it.
