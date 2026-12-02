# Runtime configuration

Store human-edited runtime settings as TOML here when experiments are implemented.
Keep one component's options at the root. Use named tables such as `[dataset]`,
`[training]`, and `[evaluation]` for configurations composing several components.

Use `backend`, `model`, and `model_id` consistently with `AGENTS.md`. Omit optional
settings to use documented defaults. Keep secrets in environment variables or
`.env`, loaded through `decouple`. No experiment configuration exists yet.
