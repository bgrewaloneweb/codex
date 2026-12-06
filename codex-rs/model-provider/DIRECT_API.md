# Testing direct xAI and Anthropic APIs

Put `XAI_API_KEY` and `ANTHROPIC_API_KEY` assignments in `model-provider/.local.env`.
The file is ignored by Git. The test scripts read only the relevant assignment;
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
The direct model picker lists Grok 4.7 for xAI and Claude Sonnet and Opus 5.5
for Anthropic. An explicitly configured model catalog takes precedence.

To continue a saved thread with the other provider, stop the current session and
pass its thread ID (or `--last`) to the other launcher:

```sh
sh model-provider/test-direct-claude.sh --resume THREAD_ID
sh model-provider/test-direct-grok.sh --resume --last
```

Both direct adapters support live web search when `web_search = "live"` is
configured. Cached and indexed-only search modes are not supported and are not
silently upgraded to live search. Private connector results are not yet
supported by the direct adapters. Switching providers while a session remains
open is not yet supported. Claude cannot read another provider's opaque
compaction checkpoint, so a thread containing one must be resumed with its
original provider or continued in a new session.
