# Changelog

All notable changes to Krill are recorded here. Entries are in
reverse chronological order. Versioning follows
[SemVer](https://semver.org/).

## [Unreleased]

> Merged and awaiting a release. See [`docs/RELEASING.md`](docs/RELEASING.md)
> for the pending-work ledger and the release procedure.

## [0.30.0] - 2026-12-22

### Added

- Fine-tune installed reader decision models on choice, abstention, and yes/no
  examples with `krill tune` or `POST /v1/tune`. Accepted tunes install as new
  local models and include a before-and-after evaluation report.
- Run LiquidAI's LFM3 models natively, starting with `lfm3-1.7b` (about 945 MB
  at 4-bit), including its reasoning template and XML tool calls in `krill code`
  and the server.
- Run GLM-4.7-Flash natively with `glm-4.7-flash` (about 16 GB at 4-bit),
  including its thinking template and XML tool calls in `krill code` and the
  server.
- Run Qwen3.5 MoE models natively, starting with `ornith-1.5-35b` (about
  19.5 GB at 4-bit), with thinking control and XML tool calls in `krill code`
  and the server.
- Run Poolside's Laguna-XS.2 natively with `laguna-xs.2` (about 19 GB at
  4-bit), with its reasoning switch and native tool calls in `krill code` and
  the server.
- Run JetBrains Mellum2.1 Thinking natively from a local MLX checkpoint (for
  example the 6-bit `mlx-community/Mellum2.1-12B-A2.5B-Thinking-6bit`), with its
  thinking template and JSON tool calls in `krill code` and the server.
- Fast post-edit static syntax checks (JSON, Python, Swift, JS/MJS, standalone
  Rust) in `krill code` file-editing tools (`write_file`, `edit_file`,
  `multi_edit`), plus automatic single-turn thinking escalation in `AgentLoop`
  after any tool call fails.

### Changed

- Krill now builds on mlx-swift 0.33.0 (MLX 0.32.4). Building from source
  needs Swift 6.3 (Xcode 26.4 or later).

## [0.29.0] - 2026-11-26

### Added

- Native Espresso 380M text decisions. Install with `krill pull diakrisis/espresso-380m` and score up to
  255 choices with `krill decide`, `POST /v1/decide`, or `POST /v1/systemone`.
- Native support for DM-JEPA 1.1. Install it with `krill pull DangerLabs/DM-JEPA`
  and score choices with `krill decide`, `POST /v1/decide`, or `POST /v1/systemone`.
- Native GLiDE 0.4B text decisions. Install with `krill pull fastino/GLiDE-0.4B` and score up to
  255 choices with `krill decide`, `POST /v1/decide`, or `POST /v1/systemone`.
- Native support for Amber 0.4B v2. Install it with `krill pull MLukauskas/amber-0.4b-v2`
  and score choices or yes/no questions with `krill decide`, `POST /v1/decide`, or `POST /v1/systemone`.
- `POST /v1/systemone`, an Ollama-compatible endpoint for scoring choice,
  yes/no, and ordinal questions with installed Krill decision bundles.

### Changed

- `keep_alive` parsing is stricter: booleans, malformed durations such as
  `5mx` or `1h30`, and values that overflow now fall back to the default
  keep-alive instead of being read as a partial duration.

## [0.28.1] - 2026-11-24

### Fixed

- `krill pull` of a decision model now finishes with a `krill decide` example
  instead of a `krill run` hint, reports the model's real precision from its
  `config.json` (fp16, bf16 or fp32) instead of a quantization guess, and
  downloads `calibration.json` with the rest of the bundle. Loading a decision
  model through the chat path now points to `krill decide` or
  `POST /v1/decide`.

## [0.28.0] - 2026-11-16

### Added

- **Decision models.** A new model type that picks one option (or "none of
  these") or answers yes / no instead of generating text. `krill decide` runs a
  bundle from the command line and `POST /v1/decide` serves it, with its own
  model family, keep-alive and idle unload. Experimental: no model alias or
  `krill pull` entry yet. See `docs/DECISION_MODELS.md`.

### Changed

- The ModernBERT encoder behind the embedder now uses a fused layer norm, a
  finite mask fill (so fp16 padding cannot produce NaN) and reads the RoPE
  thetas from `rope_parameters` when the flat keys are missing. Embeddings from
  `gte-modernbert-base` are unchanged beyond float noise.

## [0.27.6] - 2026-11-15

### Added

- **Set the reasoning depth once, in config or in chat.** `krill config set
  reasoning_effort medium` (`xhigh`, `medium` or `low`; empty for the model's
  own default) now applies to `krill serve`, `krill run` and `krill code` for
  models that support it (Qwen3.8-class). In the full-screen chat, `/effort
  xhigh|medium|low|default` changes it for the session and tells you when the
  loaded model ignores it. A per-request value and `KRILL_REASONING_EFFORT`
  still win over the config.

### Changed

- **Agent turns honour `/think` and `/effort`.** Agent mode, `/research` and
  `/bg` now follow a session `/think` or Ctrl-T toggle and the `/effort` level.
  Thinking stays off for agents unless toggled or `KRILL_ENABLE_THINKING` is set.

## [0.27.5] - 2026-11-12

### Changed

- **Plan mode can run read-only shell commands.** `find . -name '*.swift' | wc -l`,
  `git log --oneline -5` and similar are now allowed in plan and adaptive mode;
  anything that could write, run another program or expand (`>`, `;`, `$(...)`,
  `sed`, `find -exec`) is still denied, and the denial says why. Ask and
  accept modes are unchanged.

### Fixed

- **Ctrl-C in `krill code <task>` now works the same locally and with hosted
  providers.** The first press cancels the run and records it as cancelled; a second
  press, or two arriving together, exits at once and still closes the session record.
  Local runs previously died with no "(cancelled)" and no session outcome. A running
  `bash` tool command is now stopped on cancel instead of finishing first.
- **Output order when piping `krill code`.** With output redirected to a file, the
  `Error:` line no longer appears above the banner.
- **A cancelled turn leaves no unanswered tool calls.** Calls that did not run get a
  short "not run" result, so the next turn sees a consistent history.
- **`web_fetch` keeps the page title on pages without `<head>` tags.**
- **The Codex backend ignores your global Codex instructions.** `krill code --provider
  codex` still let Codex load the AGENTS.md in your Codex home, which could steer
  Krill's replies. Each call now runs Codex in a throwaway home that only links your
  login files, so your sign-in and token refreshes keep working.
- **A running server survives `brew upgrade krill`.** Homebrew deletes the old
  version's folder, including MLX's Metal library, as soon as the new version is
  installed. A server that had not used MLX yet then crashed on its next
  `/v1/status` call, and one that had used it returned 503 on its next model load, until
  the upgrade watcher restarted it. `krill serve` now loads the Metal library at
  startup, so both keep working until the restart.

## [0.27.4] - 2026-11-11

### Fixed

- **Agents remember their own answers.** The agent loop never kept a turn's final
  answer in the history the next turn sees, so a plan written in plan mode was
  gone when the user then asked the agent to carry it out. This affected
  `krill code`, background agents and the server's agent sessions.
- **Switching `/agent` on or off no longer loses the conversation.** In the
  full-screen TUI, agent mode and plain chat kept separate histories: a plan made
  in agent mode was invisible after `/agent` turned it off, and chat or
  `/research` turns made after the agent's first turn never reached the agent.
  Every finished turn now reaches both, so `/history` and `/save` also include
  agent turns. The "Agent mode OFF" note says chat has no tools, and that
  Shift+Tab in agent mode is how to allow edits.

## [0.27.3] - 2026-10-28

### Fixed

- `krill code` shows a skipped repeat tool call as a plain note instead of a
  red error, and skipped repeats no longer use up the task's tool-call budget.
- `krill code --provider codex`: Ctrl-C now stops the `codex exec` child
  instead of leaving it running. A provider failure ends the run with an error
  on stderr and exit 1 instead of printing as the answer; a cancelled run exits
  130 and a run stopped at the iteration limit exits 1 (local classic
  `krill code` follows the same exit codes). A second Ctrl-C exits at once.
  The `codex login` hint appears only for sign-in failures, and a missing
  `codex` executable says to install Codex.
- Codex no longer loads the user's Codex config, skills or hooks into Krill's
  backend calls. The user's global `AGENTS.md` still loads; Codex has no flag
  to turn it off.
- `read_file` no longer shows an extra empty line at the end of a file that
  ends in a newline, which made the next edit's match fail.
- Line output is flushed as it is written, so a redirected or piped run shows
  progress instead of nothing for minutes.
- Ask mode without a terminal says edits and commands will be declined, and
  the denial says no terminal was available to ask, not that the user declined.
- Tool arguments show paths with plain slashes instead of `\/`.
- `web_fetch` keeps the page title.
- Krill builds with Xcode 27: every target declares the Krill modules it
  imports (the new default Swift build system requires it).
- The MLX shader library is built for macOS 14 and later
  (`-mmacosx-version-min=14.0`). The v0.27.2 library was built with Xcode
  26.4 defaults and targets macOS 26.4, so GPU shaders could fail to load on
  macOS 14 and 15.

## [0.27.2] - 2026-10-27

### Fixed

- `krill code` no longer ends a task silently when the model re-runs a command
  after changing files (run the test, fix, run the test again), even within
  one turn. The runaway guard skips a repeat only when nothing has changed
  since, tells the model it skipped it, and says why when it stops a run.
- `krill code --plan` without a terminal no longer tells the model to call
  `request_execute` or `ask_user`, which that surface does not offer. It now
  asks for the plan as the final answer.

### Changed

- The optional self-hosted search index backend (compiled only into local
  `make dev` builds) now uses `selfhosted` naming throughout:
  `search_backend = "selfhosted"`, the `selfhosted_url` config key, the
  `KRILL_SELFHOSTED_URL` and `KRILL_SEARCH_BACKEND=selfhosted` environment
  overrides, and the `KRILL_SELFHOSTED_INDEX=1` build switch. Earlier key
  names for this dev-only backend are no longer read. Public release builds
  are unaffected.

### Docs

- **Self-restart docs describe what the code does.** `docs/SELF_RESTART_ON_UPGRADE.md` said the server runs
  `launchctl kickstart -k` and exits 75 only when that fails; it always spawns a detached `launchctl kickstart`
  helper and exits 75, so `last exit code = 75: EX_TEMPFAIL` after an upgrade is the normal restart.
  `docs/ANE_EMBEDDER.md` gains the missing `embeddinggemma-2` row in the supported-models table.

## [0.27.1] - 2026-10-22

### Added

- **`krill pull` now downloads prebuilt Neural Engine packages.** Every model marked supported in
  [`docs/ANE_EMBEDDER.md`](docs/ANE_EMBEDDER.md) is published as a public repo under `srv-sngh` and has an alias:
  `krill pull bge-base-en-ane-fp16` (also `all-minilm-l6-v2`, `bge-small-en`, `all-mpnet-base-v2`,
  `gte-base-en-v1.5`, `jina-embeddings-v2-base-en`, `nomic-embed-text`, `nomic-embed-text-v1` and `nomic-embed-text-v2-moe`
  with `-ane-fp16`; `bge-reranker-base-ane-lin8`; `embeddinggemma-2-ane-lin8`). `make ane-package` stays as the build-it-yourself
  path. The pull allowlist now accepts a package's `krill_ane.json`, `embed_tokens.f16` and every file inside its `.mlmodelc` bundles. (#352)

## [0.27.0] - 2026-10-22

### Added

- **Neural Engine packages for every embedder and reranker it serves well, behind the same `embed_device` toggle.** Any
  registry embedder or reranker `<model>` may have a sibling package `<model>-ane-lin8` (or `-fp16`), built from the weights you
  already pulled with `make ane-package MODEL=<model>` (`ANE_VARIANT=auto` tries int8 then fp16). With `embed_device = ane|auto` (config,
  `KRILL_EMBED_DEVICE`, or a per-request `device` on `/v1/embeddings`, `/api/embed` and `/v1/rerank`) a request for `<model>` runs on
  its package; a model without one stays on the GPU and the log carries one warning per model, never a failed request. The
  builder gates every package before it installs it: embedders need cosine >= 0.999 (minimum over 200 queries and 200 passages)
  against the GPU build through `krill serve`, rerankers Spearman >= 0.999, and a model that fails writes nothing. Supported and
  measured on an M4 Pro: all-minilm-l6-v2, bge-small-en, bge-base-en, all-mpnet-base-v2, gte-base-en-v1.5, jina-embeddings-v2-base-en,
  nomic-embed-text (v1 and v1.5), nomic-embed-text-v2-moe and bge-reranker-base: 1.7x to 4.4x faster at p50, process peak 8x to
  32x lower (for example bge-base-en 8.9 to 2.6 ms and 1,044 to 34 MB), 100% of ops on the ANE. gte-large-en-v1.5 (ANE slower),
  gte-modernbert-base (fails parity), the 7B decoders and, for now, gte-qwen2-1.5b and the larger rerankers stay GPU-only. The package
  manifest is now format 2 (`kind`, `pooling`, `tokenizer`, `context_tokens`, `append_eos`, `mrl_dims`, ...); format-1 EmbeddingGemma 2
  packages still load, and the full-precision `embeddinggemma-2` guard is unchanged. `/v1/status` lists `ane_packages`. See
  [`docs/ANE_EMBEDDER.md`](docs/ANE_EMBEDDER.md). (#349)
- **`krill serve` restarts itself onto a newly installed version, so `brew upgrade krill` is the only command.**
  Under launchd, the server polls (every 60 s, one `stat`) the binary it was launched as; when a different,
  usable version appears (stable for a second look, `codesign --verify` clean, `krill version` reports a new
  version) and the server is idle (no queued/in-flight generation, embed or rerank request and 10 s since the
  last request), it drains gracefully and relaunches through launchd (a detached `launchctl kickstart`
  helper plus exit 75, so `last exit code = 75` is the normal restart), which works under any
  `KeepAlive`. Handles Homebrew's repointed Cellar symlink and `install.sh`'s rm + cp. A terminal-run server
  never restarts; it prints "Krill X is installed; restart to use it" once. Turn off with
  `auto_restart_on_upgrade = false` or `KRILL_AUTO_RESTART_ON_UPGRADE=0`. Also covers the `krill ui --install`
  login item. See [`docs/SELF_RESTART_ON_UPGRADE.md`](docs/SELF_RESTART_ON_UPGRADE.md). (#347)
- **Local-only observability.** No telemetry and no remote reporting; everything stays in `~/.krill`
  ([`docs/OBSERVABILITY.md`](docs/OBSERVABILITY.md)).
  - **Event log:** `krill serve` writes `~/.krill/logs/serve-YYYY-MM-DD.jsonl` (default on): one line per
    request (endpoint, model, status, error, time to first token, total, tokens, tokens/s, queue wait,
    embed device, `X-Krill-Session`) and every model load, unload, evict, keep-alive unload, shutdown signal
    and error, at full detail whatever `KRILL_LOG_LEVEL` is. No prompt or completion text. Async, bounded, never blocks a
    request; rotated at 16 MB; responses carry `X-Krill-Request-Id`.
  - **Agent session transcripts:** `krill run`, `krill code`, hosted `/ui` sessions and `krill launch` write
    `~/.krill/sessions/YYYY/MM/DD/<time>-<id>.jsonl` plus an index (turns, tool calls and results, permission
    decisions, retries, errors, stop reason). `session_log = full|meta|off` / `KRILL_SESSION_LOG`.
  - **`krill logs`** (`--today --since --errors --session --project --json -f`), **`krill doctor`** (installs,
    launchd jobs, codesign, ports, disk, last crash; read-only) and **`krill bug-report`** (redacted zip, manifest
    and a prefilled GitHub issue URL; sends nothing).
  - **Crash breadcrumbs:** a run marker is cleared on clean exit; a surviving marker becomes an `unclean_exit`
    event with the last events and any matching macOS crash report.
  - **Retention:** `log_retention_days` (30) and `log_max_mb` (1024), checked at start and daily.
  - The README gained a Privacy section. (#348)

### Fixed

- **`/metrics` and `/v1/status` reported wrong numbers.** `krill_uptime_seconds` was the machine's uptime and
  `/v1/status` `uptime_seconds` was always 0; both now use the server process's age. Memory was the resident set,
  which excludes MLX/Metal weights (15 MB with a model loaded); it is now the physical footprint, with
  `krill_mlx_active_memory_mb` / `krill_mlx_peak_memory_mb`. `/metrics` also gained request and error counters,
  a latency histogram and token counters. (#348)

### Changed

- **Release docs.** `docs/RELEASING.md` gained step 12 (syncing the site) and the release procedure was tightened. (#350)

## [0.26.1] - 2026-10-22

### Changed

- **Krill now introduces itself as both an LLM engine and a coding agent.** The `krill --help` overview, the
  startup banner tagline, the Homebrew formula description and post-install caveats, the installer's closing
  line and the architecture and guide docs now say what the README already did: "the model and the agent, in one
  Mac-native binary", with the four ways in (`krill run`, `krill code`, `krill serve`, `krill launch`). Messaging
  only; no behaviour change.

## [0.26.0] - 2026-10-22

### Added

- **EmbeddingGemma 2 on the Neural Engine, chosen by `embed_device`.** `embed_device = "gpu" | "ane" | "auto"`
  in `config.toml` (also `KRILL_EMBED_DEVICE`, `/config embed_device=...`, and a per-request `device` field) picks where
  the EG2 text embedder runs; `gpu` stays the default. `ane` serves text up to 512 tokens from a Core ML package
  (`embeddinggemma-2-ane-lin8`, built offline with `make ane-package`) and sends longer text and every image, audio or
  video input to the MLX build automatically. Query vectors match bf16 (cosine min 0.9993) with no significant change in
  web-index retrieval; 3.7 ms per query instead of 13.6 ms, about 6 mJ instead of 80 mJ, and the server process stays
  small. Responses carry `x-krill-embed-device`; `/v1/status` and the `krill serve` banner show the active device. If `ane`
  is set without the package the server warns loudly and serves on the GPU. Idle buckets unload through the existing
  keep-alive. The full-precision `embeddinggemma-2` build (the corpus/reference embedder) is never moved by the setting; only a request that sends `"device": "ane"` routes it. See
  [`docs/ANE_EMBEDDER.md`](docs/ANE_EMBEDDER.md). (#343)

### Fixed

- **`krill serve` ignored SIGTERM and SIGINT.** The server relied on the default signal dispositions, which a launcher
  can leave ignored or blocked across `exec` (a backgrounded shell job ignores SIGINT; supervisors and agent runners hand
  down an ignored SIGTERM), so only SIGKILL stopped it. It now owns both signals from its first line: it stops accepting,
  lets in-flight requests finish for up to `KRILL_SHUTDOWN_GRACE_SECONDS` (default 3), unloads and exits 0 in under 5 s.
  A second signal exits immediately. (#343)

## [0.25.2] - 2026-10-21

### Fixed

- **Embedding and rerank models now unload when idle.** They honoured neither
  `KRILL_KEEP_ALIVE` nor the per-request `keep_alive`, so a resting embedding server held
  its full weights (384 MB 4-bit, 1.38 GB bf16) forever. They now use the chat path's
  keep-alive semantics, env vars and default (`5m`): past the TTL the weights and MLX's
  buffer cache are freed and the footprint drops to the bare-process baseline; the next
  request reloads transparently. `keep_alive: 0` unloads right after the request. (#340)
- **Embedding batches are bounded by a padded-token budget.** A request is split into
  sub-batches of at most `KRILL_EMBED_MAX_BATCH_TOKENS` (default 512) sequences x padded
  length, so peak memory no longer scales with the request size (batch-8 work peaked at
  1.5-2.4 GB, batch 32 at 3.8 GB). Per-item vectors do not depend on the split. `/v1/rerank`
  is sub-batched the same way. The embed/rerank path also caps MLX's buffer cache at 64 MB
  by default (`KRILL_MLX_CACHE_LIMIT_MB` still overrides). (#340)
- **Image embeddings no longer spike MLX memory by ~1.2 GB.** The vision tower's attention
  materialised a full `heads x patches x patches` score matrix for a 2,520-patch image; it
  now runs the query rows in blocks of `KRILL_VISION_ATTN_CHUNK` (default 1024, `0` = off) for
  sequences of 2,048+ patches. Softmax is per row, so the result is identical (cosine 1.0
  against 0.25.1); an image request peaks ~1.0 GB instead of ~2.0 GB on 4-bit. Image, video
  and audio tower outputs are also evaluated as they are produced instead of piling up in
  one lazy graph. (#340)
- **Long embedding inputs no longer spike MLX memory.** EmbeddingGemma 2's attention
  materialised `heads x L x L` scores plus a dense `L x L` window mask (and a 400 MB
  per-layer-input tensor): a single 8,192-token input peaked at 5.1 GB on 4-bit and 6.0 GB
  on bf16, 2,048 tokens at 1.5 GB. Inputs of 1,024+ tokens now run attention in blocks of
  `KRILL_EMBED_ATTN_BLOCK` query rows (default 512; sliding layers read only their
  +-512-key window) and compute the per-layer inputs one layer at a time. Same vectors
  (cosine 1.000000 against the previous build): 8,192 tokens peak 1.2 GB (4-bit) / 2.0 GB
  (bf16) and run 30% faster, 2,048 tokens 0.63 GB (4-bit). (#341)
- **An embed/rerank request could lose its model to the idle unloader.** The server
  checked "is it due?" and then unloaded in two steps, so a request that began in between
  passed `load()` (already resident, a no-op) and then failed with "No embedding model
  loaded". The check and the unload are now one step inside the keep-alive actor, so a
  request that has begun always vetoes the unload. (#341)
- **The image/audio towers now unload on their own.** EmbeddingGemma 2's vision and audio
  towers were loaded lazily but never released while the text model stayed warm. Each now
  has its own idle clock (same `keep_alive` / `KRILL_KEEP_ALIVE` semantics), armed only by
  requests that carry that modality: a text-only server that once served an image drops
  from 561 MB back to 334 MB after the TTL (4-bit), and to ~55 MB once the text model
  expires too. (#341)

### Changed

- **The full-precision EmbeddingGemma 2 build batches 2,048 padded tokens per forward**
  (quantized builds keep 512). Bulk indexing runs at 29 passages/s against 26 on 0.25.1
  (22 on the 512 budget) at a 2.0 GB peak instead of 3.8 GB; `KRILL_EMBED_MAX_BATCH_TOKENS` still overrides. Quantized
  builds were measured flat across 512-2,048 and stay under 1 GB (770 MB lifetime peak on
  the 5,000-passage worst-case bulk set; ~55 MB resting after the idle unload).
  bf16 *compute* for the quantized builds was measured and left off (cosine 0.998-0.9995
  against fp32 compute, below the 0.9999 bar; one 8-bit MRR@10 delta significant); it stays
  an opt-in via `KRILL_EMBED_DTYPE=bfloat16` (+20% speed, -100 MB). (#341)

### Added

- **Per-request and server-wide embedding input length.** `max_length` (or Ollama's
  `options.num_ctx`) on `/v1/embeddings`, `/api/embed` and `/api/embeddings`, and the
  `KRILL_EMBED_MAX_TOKENS` env var, cap the tokens per input (the smallest of the model
  limit, the env cap and the request cap wins). Unset, the truncation length is unchanged. (#340)

## [0.25.1] - 2026-10-20

### Fixed

- **Embedding server memory no longer grows with every new input shape.** The embed and
  rerank load paths never applied `MLXMemoryConfig`, so MLX's buffer-recycling pool kept
  its default (device-sized) limit and ballooned to 17 GB in 21 requests (MLX `active`
  memory stayed at 0.2 GB; `phys_footprint` is what filled swap). The cap
  (`KRILL_MLX_CACHE_LIMIT_MB`, default 256) now applies when an embedding or reranker
  model loads. Vectors are unchanged (cosine 1.0000 against 0.25.0). (#338)
- **Video embeddings no longer 400 on non-square-pixel clips.** The prompt was sized from
  the track's display size (`naturalSize`, scaled by the pixel aspect ratio) while the
  decoder returns coded-size frames, so the reserved soft-token count could differ from
  what the vision tower produced ("video features have 130 soft tokens but the prompt
  reserved 126"). It is now sized from the coded size, and any frame that still differs
  is resampled to it. (#338)

## [0.25.0] - 2026-10-08

### Added

- **EmbeddingGemma 2 quantization ladder, with a measured quality gate** — seven new
  builds next to `embeddinggemma-2-mxfp8` / `-nvfp4`: `-8bit` (0.81 GB), `-6bit` (0.62),
  `-6bit-dyn`, `-5bit` (0.53), `-4bit-g32` (0.49), `-4bit-dyn` (0.47) and `-4bit-dyn-text`
  (0.51), against 1.49 GB bf16. Each was measured for cosine to the Google fp32
  reference (text, image, mixed, audio, video), ranking agreement, SciFact, Hindi and Kannada
  retrieval, Flickr image-text and Clotho audio-text Recall, then speed and memory on a
  protocol with 3 repetitions. A proposed publish gate (8-bit class: at most 1.0 nDCG point lost;
  4/5-bit class: at most 3.0 and text cosine mean >= 0.97) passes nine builds and fails plain
  `4bit` (g64), `mxfp4` and `3bit`, which are not published. "Dynamic" builds keep the
  sensitivity-chosen text tensors (projection, attention, per-layer input, last layers) at
  8-bit: `4bit-dyn` loses 0.6 SciFact points where plain 4-bit loses 3.9, for +31 MB. The same
  tests were run on Google sentence-transformers (MPS), Ollama's own `embeddinggemma-2` and
  Unsloth's text GGUFs (via llama.cpp, since Ollama 0.40.0 cannot import them), at matched
  sizes. `krill quantize` now accepts 2/3/4/5/6/8-bit affine (unsupported widths are refused)
  and `re:` regex patterns for `--skip` / `--protect`. Numbers, tables and commands:
  [`docs/bench/embeddinggemma2-2026-10-08.md`](docs/bench/embeddinggemma2-2026-10-08.md) and
  [`docs/EMBEDDINGGEMMA2.md`](docs/EMBEDDINGGEMMA2.md). The old single-run timings are superseded.
- **EmbeddingGemma 2 quantized builds** — `embeddinggemma-2-mxfp8` (1.01 GB vs
  1.49 GB bf16; cosine to the sentence-transformers fp32 reference mean >= 0.996
  and min >= 0.992 on text, image, mixed, audio and video; text layers, vision
  attention and audio attention stay dense) and `embeddinggemma-2-nvfp4` (0.44 GB,
  every linear quantized; mean >= 0.98, min >= 0.95, text neighbour agreement
  18-20 of 21), with peak MLX memory 2.1 GB / 1.5 GB vs 2.8 GB. The text, vision
  and audio loaders now read per-module quantization from the checkpoint
  (`.scales`) and `config.json`, cross-checked so a mismatched config fails the
  load. `krill quantize` accepts `embedding_gemma2`, gained `--skip` (keep
  modules at full precision; refuses a skip that splits a layer array) and
  `--output-dir` (write a release folder without registering it), and copies the
  sentence-transformers files. Recipes, the variant table and the commands are in
  [`docs/EMBEDDINGGEMMA2.md`](docs/EMBEDDINGGEMMA2.md#quantized-builds-mxfp8-nvfp4).
  The HF repos `srv-sngh/embeddinggemma-2-mlx-mixed-mxfp8` / `-nvfp4` must exist before
  the release.
- **EmbeddingGemma 2 audio + video embeddings** — `input_audio` (OpenAI shape,
  base64; wav / mp3 / m4a / flac / aiff / caf / ogg-Opus via AVFoundation, resampled
  to 16 kHz mono, up to 30 s) and `video_url` / `input_video` (base64 mp4 / mov /
  m4v; 1 fps, at most 32 frames, the reference's frame-index rule, 140 soft tokens
  per frame, audio track ignored) content parts on `/v1/embeddings` and
  `/api/embed`, alone or interleaved with text and images. Strict-bound audio tower
  (752 tensors; the HF checkpoint's PyTorch conv layout is converted, shape-checked)
  on Krill's existing USM `AudioEncoder`, loaded lazily and separately from the
  shared vision tower, so text-only use is unchanged (peak 1551 MB fp32). The 280
  audio-token cap in the old design note does not exist on the model path (25 tokens
  per second, no cap). Decoder parity work: video frames are converted from
  AVFoundation's 4:2:0 planes the swscale way (AVFoundation's BGRA cost ~0.005
  cosine), MP3 encoder delay / padding trimmed like ffmpeg. fp32 cosine >= 0.9995
  to sentence-transformers on 10 audio / mixed and 6 video / mixed inputs (bf16
  >= 0.9994); an item over the 8,192-token context, audio over 30 s, or a body over
  10 MB is refused (`400` / `413`), never truncated. See
  [`docs/EMBEDDINGGEMMA2.md`](docs/EMBEDDINGGEMMA2.md).
- **EmbeddingGemma 2 image embeddings + multimodal request plumbing** —
  `/v1/embeddings` and `/api/embed` accept content-part items
  (`{"content":[{"type":"text",...},{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}]}`;
  `input_image` also accepted; data URLs / base64 only, no fetching) so an image,
  or an image interleaved with text, becomes one vector. Strict-bound vision
  tower (`vision_tower.*` + `embed_vision.*`, loaded lazily on the first image so
  text-only use is unchanged), HF-exact image preprocessing (aspect-preserving
  patch budget, antialiased bicubic, 1/255, no normalisation), a sequence builder
  that scatters soft tokens into the real `<boi><image>xN<eoi>` layout, and a
  `forward(inputsEmbeds:)` backbone entry. fp32 cosine >= 0.9994 to
  sentence-transformers on 8 images + 6 mixed inputs (PNG >= 0.99998; JPEG is
  limited by Apple-vs-libjpeg chroma upsampling). Media to a text-only model is
  `400`; plain-string requests are unchanged. See
  [`docs/EMBEDDINGGEMMA2.md`](docs/EMBEDDINGGEMMA2.md).
- **EmbeddingGemma 2 (`embeddinggemma-2`) native text embeddings** — Swift +
  MLX loader/forward for `google/embeddinggemma-2` (`embedding_gemma2`; its own
  bidirectional encoder, not Gemma 4 run non-causally), strict weight binding
  (every text tensor must bind; vision/audio tensors are skipped and counted),
  mean pool + 512->768 projection + L2, float32 default / bfloat16, float16
  refused, NaN guard. Adds a code-point BPE tokenizer (swift-transformers'
  grapheme-cluster seeding broke Hindi/Kannada/Sanskrit), and optional
  `task` / `dimensions` request fields on `/v1/embeddings`, `/api/embed` and
  `/api/embeddings`. fp32 cosine >= 0.9999998 to sentence-transformers on 21
  strings x 9 prompt modes (bf16 >= 0.99986). Image/audio/video are a later
  milestone; design in [`docs/EMBEDDINGGEMMA2.md`](docs/EMBEDDINGGEMMA2.md).
- **Per-request thinking switch (`chat_template_kwargs.enable_thinking` /
  Ollama `think`)** — thinking could previously only be turned on/off for
  the whole server at start time (`KRILL_ENABLE_THINKING`). A single request
  can now override that default either way: the OpenAI/vLLM/SGLang
  convention `chat_template_kwargs: {"enable_thinking": bool}` on
  `/v1/chat/completions`, and Ollama's own top-level `think: bool` on
  `/api/chat` + `/api/generate` (confirmed against `docs.ollama.com/api/chat`
  — Ollama's schema also allows a model-defined STRING level; Krill has no
  such per-model mapping to invent, so a string `think` value is rejected
  with `invalidType` rather than guessed at). An explicit `null` means "use
  the server default," matching every optional field's convention since
  #321. Threaded through `BatchScheduler.submit` (new `enableThinking`/
  `reasoningEffort` parameters): a request that sets either is declined by
  the batched/continuous pool (which has no per-row notion of either — it
  always renders the prompt with the template's own default) and runs the
  serial path instead, which threads both into
  `InferenceEngine.generate(messages:)`'s existing `enableThinking`
  parameter (already used by the CLI) correctly. `reasoning_effort`
  (OpenAI's top-level field) is also accepted, but ONLY intersected against
  the three levels Krill already maps from `KRILL_REASONING_EFFORT`
  (`xhigh`/`medium`/`low`) — an unrecognized value (including OpenAI's own
  `"high"`/`"minimal"`, which Krill has no mapping for) is silently ignored,
  identically to an unrecognized env value today, never erroring. Verified
  on `qwen3.5-4b`: the same prompt with `enable_thinking: false` (or no
  override) answers immediately (2 completion tokens); `enable_thinking:
  true` spends a genuine reasoning pass before answering (162 completion
  tokens) — checked on both dialects, streaming and non-streaming. Krill
  does not surface the raw `<think>` trace in any response today (the
  reasoning filter strips it from every request, always), so `think: true`
  does not add an Ollama `message.thinking` field — documented as
  intentional, matching existing behavior rather than inventing new
  plumbing for it.
- **`echo` on legacy `/v1/completions` (Phase 3, `docs/LOGPROBS_PLAN.md`)** —
  `echo: true` now returns the prompt text in front of the completion, and
  combined with `logprobs` also scores every PROMPT token (not just
  generated ones), matching the OpenAI SDK's documented `echo`/`logprobs`
  contract (`completion_create_params.py`). A dedicated ECHO-ONLY engine
  path (`InferenceEngine.echoPromptLogprobs`) tokenizes the raw prompt
  string the client sent (no chat template — Krill's `/v1/completions`
  already always wraps the prompt into one chat-template turn for the
  actual completion, a pre-existing, unrelated behavior this feature does
  not touch) and forwards it chunk-by-chunk through a fresh, request-scoped
  KVCache that never touches the shared prefix cache (§5.4's bypass option),
  computing each chunk's raw log-softmax + top-N without ever materializing
  a full `[promptLen, vocab]` matrix. `max_tokens: 0` (`echo: true` or not)
  returns just the scored prompt with no completion — no engine call at all
  — matching the OpenAI SDK's documented behavior; the legacy `/v1/
  completions` `max_tokens`/`max_completion_tokens` fields now accept an
  explicit `0` (previously rejected everywhere as "must be greater than 0").
  A leading BOS token (needed to feed the model correctly, but not literal
  text the client sent) is stripped from the reported `tokens`/
  `token_logprobs`/`top_logprobs`/`text_offset` arrays so `tokens` joined
  always reproduces the returned `text` exactly; the new first reported
  token still gets a REAL logprob (scored against the hidden BOS context),
  not a forced null — only a prompt with no preceding context at all gets a
  null first entry, matching OpenAI's documented convention for that case.
  Verified via numeric parity against `mlx_lm` (a full-sequence forward over
  the same raw token ids) on `llama-3.2-1b` (4-bit) and `Qwen3-0.6B-bf16`;
  see `docs/LOGPROBS_PLAN.md`'s Phase 3 section for the numbers. The prefill
  path for every OTHER request (no `echo`) is untouched by this feature —
  it lives entirely behind the `echo` flag in a new function, never inside
  `generate(messages:)`'s own prefill.
- **`logprobs` / `top_logprobs` on the speculative and batched/continuous
  decode paths (Phase 2)** — previously a `logprobs` request silently
  disabled draft-model AND n-gram speculative decode and dropped out of the
  batched/continuous pool onto the plain serial path (`docs/LOGPROBS_PLAN.md`
  §7 Phase 2). Both paths now compute logprobs natively, at no cost to a
  request/row that doesn't ask for them: `SpeculativeDecoder.step`/
  `.ngramStep` derive per-token logprobs from the verify step's own
  `targetLogits` (no extra forward pass; draft-model logits are never
  reported); `ContinuousBatcher`'s all-greedy pipeline fast path, per-row
  `Sampler` path, and n-gram-spec verify round, plus Stage-B's fixed-cohort
  `runBatchedDecode`, gather logprobs only for the SUBSET of rows that set
  `wantLogprobs` on `BatchGenRequest` (new field) — no log-softmax is ever
  computed for a row that didn't ask. A shared `Sampler.rawLogSoftmaxAndTopN`/
  `gatherChosenLogprob`/`logprobInfos` primitive (factored out of
  `sampleWithLogprobs`) gives every argMax-only decode path the identical
  log-softmax + `argPartition` top-N math the plain path already used, so
  numbers agree across paths by construction. Verified against real
  `llama-3.2-1b` and `qwen3-0.6b`: batched/n-gram-spec tokens match the plain
  path exactly (llama-3.2-1b) with logprobs within the bf16/4-bit noise floor
  already documented in `docs/LOGPROBS_PLAN.md`'s Phase-1 resolutions; a
  mixed-row batch (some rows want logprobs, some don't) returns real entries
  for the former and `logprobs: null` for the latter with byte-identical
  text. No regression measured on the logprobs-off decode path for either
  the n-gram-spec or batched paths (A/B against a `be00f91` baseline build).
  `InferenceEngine.generateBatched`/`runBatchedDecode` (Stage B, the static
  cohort — not reachable from the server today, only from tests) also gained
  `wantLogprobs` support. See `docs/LOGPROBS_PLAN.md`'s new "Phase 2" section
  for the full per-path table, numbers, and limits (draft-model spec has
  synthetic-model unit coverage but no real-checkpoint run — no draft+target
  pair is on disk in this environment).
- **Qwen3.5-4B** (registered as `qwen3.5-4b`), joining Ornith-9B, Qwythos-9B,
  and Qwen3.8-27B on the native `.qwen35` hybrid GatedDeltaNet/full-attention
  runtime. Points straight at `mlx-community/Qwen3.5-4B-MLX-4bit` (no
  Krill-specific repackaging required; the checkpoint already ships MTP-free,
  mlx_vlm-format weights). ~2.8 GiB on disk.
- **Tied-embedding support for the native `.qwen35` runtime.** Unlike
  Ornith/Qwythos/Qwen3.8-27B (all untied), Qwen3.5-4B ships
  `tie_word_embeddings: true` with no separate `lm_head.*` weight.
  `Qwen35Config` already decoded that flag correctly, but
  `Qwen35ForCausalLM` never consulted it and always built an independent
  `lm_head`, so a tied checkpoint silently loaded it randomly-initialized
  (the VL loader's lax verify never caught it) and generated fluent-looking
  garbage with no load error. `lmHead` is now `Optional`, and `project(_:)`
  falls back to the input embedding matrix (`Embedding.asLinear`) when nil —
  the same pattern already used by QwenModel/Qwen25VLModel/Qwen3MoEModel.
- **`logprobs` / `top_logprobs` on `POST /v1/chat/completions`** (Phase 1,
  see `docs/LOGPROBS_PLAN.md`). A request with `logprobs: true` gets a raw,
  pre-sampling log-probability for each generated token, plus its true
  top-N alternates (`top_logprobs`, 0-20) — matching the OpenAI wire shape,
  non-streaming and streaming (SSE). Previously these fields 400'd every
  request that sent them, including any client (the OpenAI SDK, eval
  harnesses) that sets them by default. Zero cost when not requested: the
  extra log-softmax only runs on the `if wantLogprobs` path, verified by a
  direct decode-throughput A/B against `main` with logprobs never
  requested. This phase's `logprobs` request disabled speculative decode and
  opted out of the batched/continuous decode pool (fell back to the plain
  decode path) — both paths gained native logprobs support in the Phase 2
  entry below, with no fallback. A `tool_calls` reply's `logprobs` behavior
  is covered by the "Tool-call logprobs" entry further below. (Legacy
  `/v1/completions` and the Ollama `/api/chat`/`/api/generate` dialects
  gained `logprobs` in the entry below.)
- **`logprobs` / `top_logprobs` on Ollama `/api/chat` + `/api/generate`, and
  legacy `logprobs` on `POST /v1/completions`** (2026-09-30 follow-up,
  closing the Phase 1 gap above — see `docs/LOGPROBS_PLAN.md`'s new
  "Ollama + legacy completions" section). Wire shapes are dialect-exact, not
  a copy of the chat endpoint's: Ollama's top-level `logprobs: [{token,
  logprob, bytes, top_logprobs}]` array (per `docs.ollama.com` + the
  `ollama` Go source, `top_logprobs` and the whole array omitted — not
  null — when empty, matching Go's `omitempty`), and the legacy completions
  endpoint's older flat `{tokens, token_logprobs, top_logprobs, text_offset}`
  shape (`top_logprobs` as `token -> logprob` dicts, per the OpenAI Python
  SDK's `completion_choice.py`) with its own, smaller `logprobs` range
  (0-5, not chat's 0-20 — confirmed against the SDK's
  `completion_create_params.py`). Both reuse the same `LogprobsAggregator`
  as chat, so reasoning-block/suppressed-token exclusion and byte-fallback
  handling are identical everywhere. A request that never sets `logprobs`
  gets byte-for-byte the same response as before this change (Ollama: no
  key at all; legacy completions: no key at all — unlike chat's
  always-present `logprobs: null`, since neither dialect's own convention
  nor the "no regression" requirement here calls for one). Tool-call
  replies: Ollama omits `logprobs` entirely on a `tool_calls` turn (same
  rule as chat's `null`). Verified against a real `krill serve` (both
  `llama-3.2-1b` and `qwen3.5-4b`) with the OpenAI Python SDK
  (`client.completions.create(logprobs=5)`) and the real `ollama` Python
  package (`ollama.Client(...).chat(logprobs=True)` /
  `.generate(logprobs=True)`), including an exact (0.0 nats) cross-endpoint
  parity check: the same prompt's first-token logprob agrees identically
  across `/v1/completions`, `/api/chat`, `/api/generate`, and
  `/v1/chat/completions` (same engine, same plain decode path). Legacy
  `/v1/completions` streaming remains out of scope — the endpoint has no
  streaming support at all in Krill today (pre-existing, unrelated to
  logprobs). `echo` (prompt logprobs) was out of scope for this entry;
  it shipped in the `echo` entry above.

### Fixed

- **`KRILL_MODELS_DIR` and the `models_dir` config setting now apply to every
  command** (#335). Before, only `krill serve` honoured them; `pull`, `run`,
  `list`, `rm`, `show`, `cp`, `create`, `quantize`, `bench`, `code`, `launch`,
  `catalog` and `perplexity` always used `~/.krill/models`, so pointing Krill
  at another drive pulled models to one place and served from another. Every
  command now resolves the models directory the same way `serve` does.
- **A raw HF/torch-format snapshot of a qwen3_5-VL-config'd checkpoint
  (e.g. `huggingface-cli download Qwen/Qwen3.5-4B`, no `mlx_vlm.convert`
  step) loaded via `krill serve`/`krill debug` without error and then
  produced confident garbage** — incoherent text, wrong top-5 logits.
  `Qwen/Qwen3.5-4B`'s config carries a `vision_config`, so
  `ArchitectureDetection` routes it through `loadQwen35VL`
  (`Sources/KrillCore/ModelLoader.swift`), which was built and verified
  only against the already-`mlx_vlm.convert`-ed layout (e.g.
  `mlx-community/Qwen3.5-4B-MLX-4bit`: `language_model.model.*`,
  `vision_tower.*`, `language_model.lm_head.*`). A raw snapshot keys the
  same tensors `model.language_model.*` and `model.visual.*` (HF's own
  `Qwen3_5ForConditionalGeneration` state-dict layout) with a bare
  top-level `lm_head.*` — none of which matched the module tree — and the
  loader's lax `model.update(parameters:verify: [])` silently tolerated
  every key failing to bind, leaving the whole model at its random Swift
  initialization. Fixed by adding `qwen35VLKeyRewrite`, which renames the
  raw prefixes to the mlx_vlm layout before the existing conv1d/RMSNorm
  sanitize runs — mirrors mlx_vlm's own `sanitize_key`
  (`mlx_vlm/models/qwen3_5/qwen3_5.py`) exactly, and is a no-op on an
  already-mlx_vlm-format checkpoint (verified: the `qwen3.5-4b` 4-bit
  alias's real output and `logprobs` are unchanged by this change).
  Verified on the real raw `Qwen/Qwen3.5-4B` bf16 snapshot: coherent
  multi-sentence output, and `tools/logprobs_parity.py` numeric parity
  against `mlx_lm` (sampled-token max/median abs diff 7.49e-02/1.16e-03,
  at 0.76x its own intrinsic noise floor — excellent agreement, same
  pattern as the already-verified 4-bit alias). Also confirmed: the
  prefix cache does not (and by design cannot) engage for this or any
  other `.ssm`-cache-spec family (`InferenceEngine.swift`'s
  `effectiveUsePrefixCache = usePrefixCache && !hasSSMCacheSpec`) — a
  GatedDeltaNet layer's recurrent state is not a position-addressable KV
  cache, so a partial-prefix hit would desync it from a restored
  full-attention KV and produce garbage; this was already deliberate and
  documented, re-verified for real by sending an identical long prompt
  twice (no prefix-cache log line either way — Krill emits none for any
  family — and the repeat-request speedup pattern was consistent with
  ordinary warm-cache/kernel-reuse effects, not a KV-prefix hit, unlike a
  prefix-cache-eligible dense model's repeat-request speedup measured for
  comparison). See `docs/ADDING_MODELS.md`'s new "raw HF snapshot" gotcha
  section and `docs/LOGPROBS_PLAN.md`'s "Real-model runtime checks
  (2026-09-30)" for the full numbers.
- **`logprobs.content` was always `[]` for every qwen3_5-family model**
  (`qwen3.5-4b`, Ornith-9B, Qwythos-9B, Qwen3.8-27B). Their config.json
  carries `vision_config`/`image_token_id` even for a purely-text
  checkpoint, so `ArchitectureDetection` routes every request through the
  native `Qwen35VLForConditionalGeneration` decode runtime
  (`generateQwen35VL`/`Qwen35VLRuntime`) instead of the generic dense path
  Phase 1's `logprobs` plumbing was wired into — that runtime never threaded
  `wantLogprobs`/`topLogprobs` at all. Fixed by threading both through
  `Qwen35VLRuntime.generate`, which now calls the same `Sampler.
  sampleWithLogprobs` Phase 1 added. See `docs/LOGPROBS_PLAN.md`'s
  "Verification results (2026-09-29)" for the full root cause, the other
  native VL/multimodal runtimes audited (Qwen 2.5-VL, Llama-3.2-Vision,
  LocateAnything-3B, Muse Glimmer image requests — same class of gap, not
  fixed in this change), and numeric-parity / no-slowdown re-verification.
- **`logprobs.content` was always `[]` for Qwen 2.5-VL, Llama-3.2-Vision,
  LocateAnything-3B, and Muse Glimmer image requests** — the same class of
  gap as the qwen3_5 fix above, for the four other native VL/multimodal
  runtimes flagged there as "not fixed in this change." Each of
  `generateQwen25VL`/`Qwen25VLRuntime`, `generateLlamaVision`/
  `MllamaRuntime`, `generateLocateAnything`/`LocateAnythingRuntime`, and
  `generateMuseGlimmer`/`MuseGlimmerRuntime` never threaded `wantLogprobs`/
  `topLogprobs` at all. Fixed the same way: thread both through, call
  `Sampler.sampleWithLogprobs` at sample time, attach the resulting
  `TokenLogprobInfo` one step later at yield time. Gemma 4 was audited too
  and needed no fix — its image/audio forward has no dedicated runtime and
  already goes through the generic decode loop Phase 1 wired up; verified
  for real against `gemma-4-e2b` with a generated PNG and a generated WAV.
  See `docs/LOGPROBS_PLAN.md`'s "Engine follow-ups (2026-09-30)" for the
  full runtime-by-runtime verification status, the remaining `generate...`
  paths still audited-but-not-fixed (batched cohort decode and the
  continuous batcher — `BatchGenRequest` carries no logprobs fields at
  all), and the sampler speed fix below.
- **`Sampler.sampleWithLogprobs`'s top-N selection was a full `argSort` over
  the entire vocabulary every decode step** (O(V log V), V = 128k-262k for
  these models) even though only the top 0-20 entries are ever reported.
  Replaced with `argPartition` to select the top N in O(V), followed by a
  real sort of just those N candidates (O(N log N)) — same reported values,
  same descending order, verified against a full-sort reference on random
  logits (including the N == vocab-size boundary). On this shared,
  contended dev machine, `top_logprobs: 20` against llama-3.2-1b (vocab
  128,256) never exceeded ~53 tok/s across 8 trials before this fix; after,
  it reached the same ~204-216 tok/s the logprobs-OFF path reaches, in 3 of
  8 trials — see `docs/LOGPROBS_PLAN.md`'s "Engine follow-ups (2026-09-30)"
  for the full numbers and the machine-noise caveat.
- A genuinely-bf16 checkpoint (as opposed to an int4-quantized one that
  dequantizes to float16) crashed the dense `LlamaModel` decode path with
  `Fatal error: [scaled_dot_product_attention] Mask type must promote to
  output type bfloat16` on every request — the causal mask was hardcoded to
  `.float16` instead of matching the model's actual compute dtype. Found
  serving `mlx-community/Llama-3.2-1B-Instruct-bf16` for this same fix's
  numeric-parity check; unrelated to logprobs.
- **`RemoteAgentSession`'s `question_answered`/`approval_resolved` events
  could be recorded before their own `question_request`/`approval_request`**
  — a genuine race, not a test artifact. `RemoteQuestionAsker.ask()` (and
  `RemoteApprover.register(...)`) published `request`/`continuation` under
  `lock` and released the lock BEFORE calling the `onRequest` notifier that
  appends the event, so a caller polling `pending()` (the `/agent` summary
  endpoint, or a test) could observe the question/approval as pending and
  resolve it before the request's own event had actually been appended —
  landing the answer ahead of the request in the append-only event log any
  client tails. `resolve(...)` had the mirror bug: it resumed the parked
  continuation (letting the run loop immediately ask its *next* question)
  before calling the `onResolve` notifier for the current one, so two
  back-to-back questions could interleave their events too. Fixed by
  announcing before publishing (`onRequest` now runs before `request`/
  `continuation` are stored) and resolving before resuming (`onResolve` now
  runs before `cont.resume`), in both gates. Root-caused and fixed after
  `Tests/KrillServerTests/AgentSessionTests.swift`'s
  `testSummaryReportsOriginEffectivePosturePhaseAndPendingQuestion` failed
  intermittently on CI for PR #319; reproduced locally at 2/60 runs
  (targeted) and 13/30 runs (whole `AgentSessionTests` suite, run alongside
  its siblings) before the fix, 0/60 and 0/30 after.
- **Tool-call logprobs**: a `tool_calls` reply on `POST /v1/chat/completions`
  sent a bare `"logprobs": null` when `logprobs: true` was requested -
  Krill's own invention, not what real OpenAI does. Confirmed against the
  OpenAI Python SDK's generated types (`ChoiceLogprobs.content` is
  documented as covering `message.content` specifically, typed
  `Optional[List[...]] = None` - nullable, not "the whole object goes
  away" - with no field anywhere for tool-call argument tokens) and a live
  user report on the OpenAI developer forum showing the real shape for a
  function-call turn: `logprobs=ChoiceLogprobs(content=None)`, i.e. a
  present object with null `content`. Fixed via a new
  `toolChatLogprobsJSON` (`Sources/KrillServer/LogprobsFormatting.swift`),
  used by `handleToolChat` (the single handler shared by `/v1/chat/
  completions` and Ollama's `/api/chat`, both streaming and non-streaming):
  a pure tool_calls turn now gets `{"content": null, "refusal": null}` on
  the OpenAI dialect. Krill's own `message.content` is always null for a
  tool_calls reply regardless of logprobs (any leftover pre-call text is
  discarded, matching that same OpenAI content/tool_calls mutual-exclusion
  behavior), so there is no "mixed" turn today to populate entries for; a
  plain-content reply (tools offered, not used) is unaffected and still
  gets real entries. The Ollama dialect is unaffected - it already omits
  the `logprobs` key entirely for a tool_calls reply (Go `omitempty`),
  which is Ollama's own idiomatic "nothing to report" and needs no change
  to match. See docs/LOGPROBS_PLAN.md's "Tool-call logprobs (2026-09-30)"
  section for the full sourcing and real-server verification.
- **Streaming vs non-streaming whitespace mismatch**: the same greedy
  request produced different `content` on the streaming and non-streaming
  paths whenever the model's raw output carried leading or trailing
  whitespace (almost always - a trailing newline is extremely common, and
  a `<think>...</think>` block is typically followed by a `\n\n` artifact
  before the real answer). `ReasoningParser.strip(_:)` (non-streaming)
  trims the final visible string's outer edges once, after every reasoning
  span is removed; `StreamingReasoningFilter` (streaming) had no equivalent
  - it only ate whitespace immediately after a stripped block, not at the
  true start or end of the overall stream. Real providers do not trim
  model output at all; Krill's own trim exists specifically to hide that
  `\n\n` artifact, so the fix keeps `ReasoningParser.strip(_:)`'s existing
  behavior (unchanged, all its tests still pass unmodified) and makes
  `StreamingReasoningFilter` reproduce it exactly instead: a new leading-
  whitespace-eat (active once, until the very first non-whitespace byte of
  the overall stream) and a trailing-whitespace holdback (always active -
  buffers a trailing run, releases it once real content follows, drops it
  for good at `finish()`) wrap the existing tag-stripping state machine,
  which is otherwise untouched. `StreamingReasoningFilter.pendingUTF8Length`
  now folds the held-back bytes into its count, so `LogprobsAggregator`
  (which depends on that count to attribute per-token `logprobs.content[]`
  entries) needed no changes to its core accounting - a held-back byte just
  looks like one more byte still sitting in the filter's own buffer. One
  real gap this surfaced: a token whose trailing whitespace gets dropped
  at end-of-stream while the rest of the SAME token already reached the
  client as visible content used to still get a full-token entry (the
  aggregator's existing "attribute the whole token as visible if it
  overlaps the emit side at all" rule, previously only exercised by a
  vanishingly-rare reasoning-tag-boundary split) - which broke the `bytes-
  concat == content` invariant. Fixed by tracking each pending token's
  `visibleRange` (the contiguous byte span of its own text confirmed
  visible) and giving a straddling token a partial entry trimmed to that
  range instead of its full raw bytes, keeping the invariant exact in both
  the new whitespace case and the pre-existing reasoning-boundary case
  (`Tests/KrillServerTests/LogprobsAggregatorTests.swift`'s
  `testCodeWithAngleBrackets` covers this: a code token ending in `\n`).

## [0.24.0] - 2026-09-20

### Added

- **Native runtime for Prism ML's Ternary-Bonsai-2-27B** (registered as
  `bonsai-2-27b`). Reuses the existing `Qwen35ForCausalLM` hybrid decoder
  unchanged; the checkpoint's only delta is that 402 weight matrices are
  stored affine 2-bit/group-128 with a blockwise Hadamard rotation folded
  in, so `PrismPackedLinear`/`PrismPackedEmbedding` apply the matching
  transform to activations at inference instead of loading the weights as
  an ordinary (and silently wrong) affine quant. 27B-class quality at
  2-bit, 8.6 GB on disk (Prism's idealized ternary representation is
  ~1.72 bits/weight; MLX's per-group scale + bias container is what
  actually ships, at ~2.25 bits/weight nominal). A new
  `ModelFamily.prismHadamardQwen35` case, threaded through every
  family-keyed switch in the registry. Text-only: the pack ships a vision
  tower, but it is not wired to any Krill runtime, so vision is not
  advertised.

## [0.23.0] - 2026-08-29

### Added

- **Shell escapes at the chat prompt.** A line starting with `!` runs as a shell
  command instead of being sent as a message, in the full-screen TUI and the
  classic line REPL. `!<command>` shows the output as a `bash` step and banks it
  to ride along with your next message, so the model sees what happened without
  it becoming a turn of its own — your message bubble still shows only what you
  typed. `!!<command>` runs it with the output kept local, which the model never
  sees. The new `shell_output_to_model` config key (default `true`,
  `KRILL_SHELL_OUTPUT_TO_MODEL`) governs the single bang and can be retargeted
  live with `/config shell_output_to_model=false`; the double bang ignores it
  and is always private. Escapes reuse the agent's `bash` tool, so they inherit
  its shell, working directory and output cap (5 minutes, last 32 KB here), and
  they are not gated by the agent permission level — `plan` restrains the model,
  not the human at the keyboard. `\!` escapes a message that really starts with
  an exclamation mark, `/clear` drops anything still banked, and the classic
  REPL honours escapes only on a real terminal, so piping a file into
  `krill run` never executes a `!` line in its content.

### Fixed

- The `bash` tool no longer lets a command inherit Krill's stdin. A `git commit`,
  `ssh` or bare `read` — issued by the model or typed as a `!` escape — used to
  race the TUI's render loop for the user's keystrokes; the child now gets
  `/dev/null` and an immediate EOF instead.

## [0.22.0] - 2026-08-24

### Added

- **Interactive agent questions and adaptive execution.** Agents can use
  `ask_user` to clarify work in every permission posture and `request_execute`
  to ask before leaving read-only plan mode. The new `adaptive` posture starts
  read-only and may self-promote to automatic file edits, while shell commands
  still require approval; the agent can never promote itself to `accept-all`.
  Questions and permission changes are supported in the full-screen TUI,
  classic `krill code`, remote sessions, and the phone/web UI.
- **Live agent UI improvements.** Agent sessions expose per-session task
  progress and measured context usage, and file-edit tools provide rich unified
  diffs to UI surfaces without adding the full patch to model context.
- Configuration remains fail-closed across versions: an older Krill reading
  `default_agent_permissions = "adaptive"` cannot parse it and therefore falls
  back to `plan`; existing `auto` values continue to mean `accept-all`.
- **`krill ui`** — the one-command path to the phone app. Starts `krill serve`
  in the background bound on `0.0.0.0` (detached under `nohup`, so it outlives
  the terminal), generates an API key on first run and saves it to
  `~/.krill/config.toml` as `server_api_key`, pre-loads the default model,
  prints the LAN and Tailscale links plus a **phone link** that carries the key
  in the URL fragment (the web app adopts it and scrubs the address bar, so
  the phone never types the key), and opens the UI in the Mac's browser. A
  server already running on the port is reused (with a warning if it is
  loopback-only). `--install` / `--uninstall` register or remove a launchd
  login item (starts at login, restarts on exit, logs in `~/.krill/ui/`);
  `--stop` ends the detached server; `--status` reprints the links;
  `--foreground` runs it in the terminal instead.

### Fixed

- **Context usage is measured again.** The dense text path published
  `GenerationStats` *after* the terminal stream event, so a consumer that stops
  on it — the agent loop — always read an empty holder. Agent turns therefore
  recorded no stats: the footer showed only the context window (`ctx 128K`) with
  no tok/s, and `/context` silently presented a characters-per-token *estimate*
  as if it were measured. Stats are now published before the terminal event, in
  line with the ordering the vision drivers already documented.
- **The tool-name grammar mask now actually runs.** Constrained tool-name
  generation lived only in a protocol extension, so calls through the existential
  dispatched to the no-op default and the primary defence against a model naming
  an unoffered tool never executed in production.
- **Planning runs no longer stop without doing the work.** The anti-over-calling
  directive told the model to stop once tool results arrived, which is wrong
  while planning — there the turn's correct final action is a `request_execute`
  call. Agents investigated, announced they were about to ask for permission,
  and ended the turn having changed nothing. The directive is now posture-aware,
  and a granted promotion instructs the model to execute the plan rather than
  merely permitting it.
- **A denied call no longer blocks its own retry.** The runaway guard recorded a
  tool signature before the permission check, so a call denied while planning
  poisoned the cache and the identical call — retried after promotion — was
  dropped as a repeat. Signatures are now scoped to the permission posture.
- **`krill code` keeps an approver for any posture a run can reach.** The gate
  was wired only for `ask` and `accept-edits`, so after a promotion every shell
  command was denied silently, with no prompt printed.
- Remote approvals no longer park forever when no client is attached; they time
  out and deny, leaving the workspace untouched.

## [0.21.0] - 2026-08-22

### Added

- **`krill serve` hosts agent sessions, and ships a phone/web UI at `/ui`.**
  The same `krill code` loop — tools, file edits, permission postures — now
  runs inside the server, so any HTTP client can create a session rooted in a
  chosen repo, send tasks, tail a seq-numbered SSE event stream (replayable
  via `?since=` / `Last-Event-ID` across reconnects), and answer tool
  approvals over HTTP. A self-contained web app is embedded in the binary at
  `/ui`: sessions list, workspace browser, live transcript with tool cards, a
  tap-to-approve sheet, and a PWA manifest + icon so it installs to an iPhone
  home screen. Reach it over the LAN or a VPN such as Tailscale (the startup
  banner prints the tailnet URL); `GET /` redirects there. Routes live under
  `/v1/agent/*` and are documented in `docs/AGENT_UI.md` and
  `docs/SERVER_API.md`.
- `AgentWorkspace` — a task-local workspace root in `KrillHarness` that the
  file tools, `bash`, and the project brief resolve against, so many sessions
  in one server process each act in their own repo. CLI surfaces are
  unchanged (unbound = process cwd).
- A `RemoteApprover` permission gate that parks an `.ask` decision on a
  continuation until a client answers, with per-session "always allow"; and a
  per-completion generation-queue slot so agent turns interleave with API chat
  requests on the single GPU instead of stalling them.

### Fixed

- The agent SSE heartbeat is written on the connection's event loop rather
  than from the ping task's thread (NIO channel writes are not thread-safe).
- **`glob` and `grep` made the model count.** Both returned a bare list of
  matches with no total, so answering "how many files match X" meant tallying
  lines by eye — the one thing a language model is reliably bad at. A real
  agent run over 67 files answered 64. Both tools now lead with the count
  (`grep` also reports distinct files, since "how many files contain X" is a
  different question from "how many occurrences"). The model was never the
  problem: the same model, same prompt, same read-only mode answered correctly
  once the tool stated the number. This is harness-level, so every model gets
  it — verified on Gemma 4 as well as Qwen3.8.

## [0.20.0] - 2026-08-16

### Added

- **Qwen3.8-27B** — Alibaba's dense 27B vision-language model, running on
  Krill's existing native `qwen3_5` runtime. Qwen3.8 is built on the Qwen3.5
  architecture and ships as `model_type: "qwen3_5"`, so the hybrid decoder
  Krill already implements — 64 layers as 16 × (3 × GatedDeltaNet linear
  attention → 1 × gated full attention) — runs it with no new architecture
  code: same Swift decoder, same native vision tower, same 3D interleaved
  mRoPE. `krill pull qwen3.8-27b`. Text and image, 262,144-token context,
  ~16.1 GiB resident at int4. Verified end to end on a 24 GB box at 9.3 tok/s
  decode.
- `KRILL_REASONING_EFFORT` (`xhigh` | `medium` | `low`) exposes Qwen3.8's
  reasoning-depth control. The qwen3_5 prompt is assembled as ChatML rather
  than rendered through Jinja, so the template's `reasoning_instructions`
  system-message injection is mirrored in Swift, gated on the checkpoint's
  template actually carrying the branch. An unrecognized level falls back to
  the model's own default instead of failing the request.

### Fixed

- **`rope_theta` was being read correctly only by coincidence for qwen3_5
  checkpoints.** transformers 5.x moved the rope knobs into a nested
  `rope_parameters` object, and Qwen3.8 ships `rope_theta` *only* there — the
  top-level decode fell through to a `10_000_000` default that happens to
  equal the real value. Any qwen3_5 checkpoint with a different theta would
  have loaded silently wrong, with no error and plausible-looking output.
  `rope_theta`, `partial_rotary_factor` and `mrope_section` now resolve from
  the nested object when absent at the top level.
- `mrope_section` is read from the config instead of being hardcoded to
  `[11, 11, 10]` at the model's construction site.
- The `/model` deep-dive showed an **ORNITH** wordmark for any model on the
  `qwen3_5` runtime. That runtime now serves three checkpoints from three
  vendors, so profiles can be overridden per model; Qwen3.8 gets its own.

### Changed

- The live qwen3_5 smoke gate is checkpoint-agnostic: `KRILL_QWEN35_MODEL_PATH`
  points it at any of the three checkpoints (the Ornith-specific
  `KRILL_ORNITH_MODEL_PATH` still works).

## [0.19.0] - 2026-08-12

### Fixed

- **Images were upside down.** Every image Krill decoded was flipped
  vertically, across four families: Gemma 4 (including the encoder-free
  unified path), LLaVA/CLIP, Qwen 2.5-VL and Llama 3.2 Vision. Each read
  pixels back from a `CGBitmapContext` bottom-row-first, on the belief that
  "CGContext stores rows bottom-to-top" — which describes the drawing
  coordinate system, not memory layout. A vertical flip preserves shape,
  colour and histogram, so it never looked like a bug; it looked like models
  being bad at "above" and "below". `ImageDecodeOrientationTests` now pins all
  seven decoders against a fixture authored outside CoreGraphics.
- **`krill bench` measured a path the server never runs.** It prefilled through
  the full forward (materializing ~414 MB of throwaway logits at 512 tokens),
  allocated KV caches without the family's `cacheSpec` (wrong for every model
  with windowed layers, including Gemma 4), and read peak memory from
  `resident_size`, which does not count MLX's unified-memory buffers — an
  18 GB model reported 28 MB. Together these reported 0.1 tok/s for a model
  that decodes at 7.2.
- Reasoning models whose templates fence chain-of-thought by RECIPIENT rather
  than by tag are now detected for the token-headroom rule, so they no longer
  spend a 512-token budget thinking and return an empty answer.

### Added

- **Native Muse Glimmer 30B** (`muse-glimmer-30b`): a Swift+MLX text decoder
  and ViT-G/14 perception encoder, with no Python in the inference path. Text
  and images both serve natively. Logit-parity gated against the transformers
  reference at four geometries and cross-verified on the real 4-bit checkpoint
  against mlx-vlm (argmax match, cosine > 0.9999). Marked `experimental`:
  18.1 GiB of weights pages on a 24 GB machine (7.2 tok/s at 512 tokens), and
  its `<atem:function_calls>` tool dialect is not parsed yet.
- **`krill perplexity`** — measure what a quantization actually costs.
  Reports perplexity (comparable across builds sharing a tokenizer) and bits
  per byte (comparable across tokenizers). Neither `krill bench` nor the parity
  oracles could answer this: the oracles compare against the same quantized
  reference, so a quantization that degrades the model equally passes them.
- `KRILL_DEBUG_PROMPT` and `KRILL_DEBUG_FIRST_TOKEN` dump the prompt ids a
  request actually feeds the model, and the engine's first-token logits beside
  the parity-gate path's, on the same weights in the same process.

### Changed

- The local-envelope benchmark sweep is rebuilt on `krill bench` instead of
  scraping `krill run`, whose stats line only prints when generation is cut off
  by `--max-tokens` — so concise models previously came back as "no data".
  Published results now span 0.6B to 30B.


## [0.18.0] - 2026-08-05

### Added

- **Agent-first Krill.** Bare `krill` (and `krill code` with no task) opens the
  full-screen agent TUI idle, with tools on and read-only `plan` permissions.
  `/chat` or `default_mode = "chat"` opts back into pure chat.
- **New agent tools.** `now` (current instant), `todo` (a session checklist the
  agent maintains, available even in plan mode), and `repo_map` — a native,
  deterministic repository mapper (tree + top-level symbols per file, per-
  language regexes, build/dependency dirs skipped) so even small models get an
  accurate picture of a codebase from one tool call.
- **The Krill.md loop.** Every agent session loads `Krill.md` from the repo
  root into its context; `/init` generates it (using `repo_map`) with build
  commands, conventions, and a repo map.
- **Ambient environment context.** Chat and agent sessions carry a session-
  pinned line with the date (month spelled out), working directory, platform,
  and model — so "what day is it" no longer answers from training data. The
  agent directive also warns that training data has a cutoff and directs
  time-sensitive questions to `web_search`.
- **Agent mode reads images** on vision models (attachments ride every tool
  round); text-only models say so immediately instead of letting the model
  improvise excuses.
- **Bearer authentication and safe remote serving** (from the hardening line):
  `KRILL_API_KEY` / `--api-key` guard every HTTP route (`/healthz` stays open
  for liveness probes); unauthenticated non-loopback binds are refused without
  `--allow-remote-unauthenticated`. `krill launch` forwards the credential to
  each external agent's native key surface.
- **Transactional model pulls.** A forced re-download stages into a temp
  directory and commits atomically with rollback — a failed pull can no longer
  destroy an installed model. Repository filenames are validated against path
  traversal.
- **Verified installs and updates.** `install.sh` verifies the GitHub-published
  SHA-256 digest before extracting; `krill update` fetches the installer from
  the exact release tag and refuses unverifiable releases.

### Changed

- **Permission "posture" is now "permissions"** everywhere — footer chip
  `agent: plan (shift+tab to cycle)`, config key `default_agent_permissions`
  (`default_agent_posture` still accepted).
- **web_search degrades instead of failing.** An unconfigured or failing
  selected backend falls back to keyless DuckDuckGo with an explanatory note in
  the result; `/research` follows the same resolution.
- **TUI polish.** Live working status (ember-spectrum spinner) sits above the
  input box; the footer keeps live tok/s and a context bar during agent runs;
  tool output collapses behind its chip (`ctrl+o` expands, errors always
  visible); user/tool/reply columns align; key hints spell full key names; the
  masthead shows `repo:branch` with the model beneath; sessions end with a
  receipt (duration, turns, tokens, average speed); model loads are branded
  with an ember-animated spinner.
- `/model` switches now refresh the environment line, re-seed the agent thread
  in the new model family's tool format, and clear stale stats.

### Fixed

- All compiler warnings (never-mutated bindings, deprecated `quantizedMatmul`,
  documented `@unchecked Sendable` on prefix-cache entry types).

## [0.17.0] - 2026-07-28

### Fixed

- **Every model produced garbage at any temperature above zero.**
  `MLXRandom.categorical` interprets its input as LOGITS and softmaxes
  internally, but the sampler handed it `softmax(scaled)`. Probabilities live in
  `[0, 1]`, so every token collapsed into `exp([0, 1]) = [1, e]` and the draw
  went nearly UNIFORM over the vocabulary. The filters made it worse rather than
  better: top-k / top-p / min-p set rejected logits to `-1e9`, which softmaxes
  to exactly 0 and then re-weights to `exp(0) = 1` — the same weight as a token
  the model gave 0.9 probability (`exp(0.9)` = 2.46). Greedy decoding never
  reaches this path, which is why `--temp 0` always looked correct and the bug
  survived a release. Mirostat had the same defect and now passes `log(p)`.
- **Per-token decode dropped spaces and newlines on SentencePiece models.**
  Krill streams one token at a time, which exposes two decoder-chain bugs that
  whole-string decode hides. A trailing `Strip(" ", start: 1)` — meant to run
  once over the fused string — ran per token and ate every leading space, so
  "The capital of France is Paris." arrived as `ThecapitalofFranceisParis.`.
  And swift-transformers' `ByteFallbackDecoder` never flushes a trailing
  `<0xHH>` run, so every newline and tab was silently dropped, flattening
  markdown lists and code blocks onto one line. Affected Mistral as well.
- **Reasoning models returned an EMPTY single-shot reply.** `krill run <model>
  "hello"` spent all 512 default tokens inside a `<think>` block the reasoning
  filter hides, and printed nothing. The multi-turn surfaces already carried
  4096-token headroom for exactly this; single-shot now follows the model too —
  a checkpoint whose chat template opens a reasoning block gets the headroom,
  everything else keeps the lean default, and `--max-tokens` always wins.
- **`krill quantize` registered every model with `context: 4096`.** Now read
  from the emitted config (Nanbeige 4.2 advertises 262144). `krill pull` was
  already correct, so only locally quantized models were affected.

### Added

- **Native Swift + MLX runtime for Nanbeige 4.2 3B** (`nanbeige-4.2-3b`), a
  LOOPED transformer: the 22-block stack executes twice over the same weights
  for 44 effective layers, each pass keeping its own KV cache slot (44 caches,
  not 22), with `model.norm` applied at the end of every loop and `head_dim`
  (128) decoupled from `hidden_size` (3072). Logit-parity gated against
  upstream's own `modeling_nanbeige.py` on both a synthetic fixture and the real
  weights, plus a live smoke gate over the serving path. Ships as
  `srv-sngh/Nanbeige4.2-3B-mlx-nvfp4` (2.26 GB from 8.3 GB bf16).
- `tools/verify_nanbeige_parity.py`, including a `--real` mode that documents a
  trap: `inv_freq` is registered `persistent=False`, so transformers 5.x leaves
  it zero on every layer after `from_pretrained` and the reference applies no
  rotary embedding at all.
- `docs/workstreams/WS8_DIFFUSION_IMAGE_RUNTIME.md` scoping an image-generation
  runtime (Mage-Flow), which cannot be expressed as a `LoadedModel`.

## [0.16.3] - 2026-07-26

### Fixed

- **`gemma-4-e2b` crashed on its first generation.** The loader skipped
  quantizing `per_layer_model_projection`, but 4-bit checkpoints such as
  `mlx-community/gemma-4-e2b-it-4bit` ship that tensor already packed
  (`uint32 [8960, 192]` with `.scales`/`.biases`). A dense `Linear` then held a
  packed tensor and the first matmul trapped. Both Gemma 4 loader paths now read
  the checkpoint before quantizing and quantize the projection exactly when the
  checkpoint did. This was the model the install caveats recommend, so it hit
  every new user on the golden path.
- **Diagnostics no longer corrupt stdout.** With no `LoggingSystem.bootstrap`,
  swift-log defaulted to `StreamLogHandler.standardOutput`, so lines like
  `info krill.registry: [KrillRegistry] Saved manifest for …` landed in the
  middle of `krill pull` and `krill list` output - noise for a human and
  corruption for `krill list | …`. Logging is now bootstrapped to stderr at
  `.notice`; raise it with `KRILL_LOG_LEVEL` or `KRILL_DEBUG`.
- **The installer asked for a password it did not need.** `install.sh` tested
  `-w` on `$KRILL_PREFIX` itself, which is false for a directory that does not
  exist yet, so a fresh prefix under a writable `$HOME` escalated to sudo - and
  then left the tree root-owned, so every later `krill update` asked again.
  Writability is now judged on the nearest existing ancestor.
- **The pull progress bar stopped at 99%.** The last callback landed partway
  through whichever file finished last, so a completed download read as stalled.
  It now paints a finished bar.

### Added

- **Tool names are constrained at sampling time.** `OutputFormat.toolNames`
  installs a trigger-activated grammar that idles until a family's tool-call
  sentinel appears, restricts the name value to the offered tools, then disarms
  so arguments and prose decode freely. A model trained on another harness's
  vocabulary (`Read` for `read_file`) can no longer emit a name this harness
  does not offer. Covers hermes, qwen, gemma4, mistral, phi, and llama's tagged
  form; `.pythonic` and bare-JSON llama have no unambiguous marker and keep the
  recovery layers instead. Measured at no detectable decode cost.
- **[`docs/TOOL_NAME_RESOLUTION.md`](docs/TOOL_NAME_RESOLUTION.md)** - the three
  resolution layers, per-family coverage, and how to add a family or a tool.

### Changed

- `--constrain-args` now covers the whole tool call: schema-constrained argument
  repair, plus a constrained re-pick when a name is still unknown. `--no-constrain-args`
  opts out of all of it, including the sampling-time mask.
- Speculative-decode and MoE routing counters (`spec:` / `moe:`) moved behind
  `KRILL_DEBUG`. The throughput line still prints.

## [0.16.2] - 2026-07-13

### Added

- **Native NVIDIA LocateAnything-3B visual grounding.** A MoonViT
  native-resolution vision tower, two-layer connector, and Qwen2.5-3B decoder
  locate objects as normalized bounding-box tokens. The native Swift+MLX vision
  path is parity-verified against the NVIDIA reference and ships as the
  `locateanything-3b` mixed-precision nvfp4 alias.

## [0.16.1] - 2026-07-01

### Added

- **Qwythos-9B model (`qwythos-9b-nvfp4`).** The `empero-ai/Qwythos-9B-Claude-Mythos-5-1M`
  fine-tune (Qwen3.5-class hybrid: GatedDeltaNet linear-attention + full
  attention, same arch as Ornith-9B) in Krill's mixed-precision nvfp4 format —
  g16 base, `down_proj`/`o_proj` at 8-bit affine, vision tower preserved.
  Runs natively on the `.qwen35` text decoder; vision deferred to mlx_vlm.
  Published at `srv-sngh/Qwythos-9B-Claude-Mythos-5-1M-mlx-nvfp4`.
  `krill run qwythos-9b-nvfp4`.

## [0.16.0] - 2026-06-30

### Added

- **Native Unlimited-OCR (DeepSeek-OCR) runtime.** `krill run unlimited-ocr
  --image <page> "document parsing."` parses documents/images to grounded text
  natively on Apple Silicon (no Python, no `trust_remote_code`). A DeepSeek-MoE
  language backbone (`use_mla:false` standard attention) + the native
  **DeepEncoder** vision tower (SAM-ViT-B + CLIP-L + linear projector), with
  base-view vision features spliced at the `<image>` block before the LM.
  Published as a 2.2 GB mixed-precision Krill blob
  (`srv-sngh/Unlimited-OCR-mixed-nvfp4`): experts nvfp4, everything else 8-bit
  affine. New `.unlimitedOcr` family + capabilities, `loadUnlimitedOCR`,
  `UnlimitedOCRImagePreprocessor` (pad-to-1024 / `[-1,1]` / channels-last), and
  the `<image>document parsing.` prompt builder. Serves the parity-validated
  base view; gundam tiling is a tracked follow-up.
  Conversion: `tools/unlimited_ocr_make_ship_checkpoint.py`.

### Changed

- **MoE switched-expert runtime gains an additive `mode`.**
  `MoEQuantizedSwitchedLinear` / `MoESwitchGLU` now accept a `QuantizationMode`
  (default `.affine`, optional biases, uint8 nvfp4 scales) so a checkpoint can
  run its experts at nvfp4 while the rest stays 8-bit. Every existing MoE family
  (Qwen3-MoE, Mixtral, Qwen2-MoE, OLMoE, DeepSeek-V2/V3) is byte-for-byte
  unchanged (they pass no `mode`).

## [0.15.0] - 2026-06-28

### Added

- **Web search works out of the box.** `web_search` (and `DeepResearch` /
  `POST /research`) now ships a keyless **DuckDuckGo** backend as the default
  (`search_backend = auto`), so a fresh install can search the web with no setup.
  For reliable, rate-limit-free results, opt into a **BYOK** backend: **Brave**
  (`/config search_backend=brave` + `brave_api_key` or `KRILL_BRAVE_API_KEY`) or
  **Tavily** (`search_backend=tavily` + `tavily_api_key` / `KRILL_TAVILY_API_KEY`);
  both have free tiers. Self-hosted SearXNG is still supported. API keys are
  redacted in `/config` output. See `docs/decisions/0002-web-search-backends.md`.

### Fixed

- **Ornith-9B (qwen3_5) no longer runs on / loops on multi-turn and agentic
  turns.** Its `chat_template.jinja` captures a macro's return value via
  `{% set x = render_content(...) %}`, which the Swift Jinja port cannot render,
  so prompt building fell through to a family-blind manual **Llama-3** fallback.
  The Llama `<|eot_id|>` turn terminator is not Ornith's EOS (`<|im_end|>`), so
  the model echoed it as text and never stopped — fabricating fake turns until
  the token cap (and timing out `krill code`). `applyChatTemplate` now detects a
  ChatML template (`usesChatMLTemplate`) and renders a correct manual ChatML
  prompt (`chatmlPrompt`) before the Gemma/Llama fallbacks, so any ChatML model
  whose template the port can't render degrades to ChatML — not Llama. The
  checkpoint template (shared with the mlx_vlm vision path) is untouched.

## [0.14.2] - 2026-06-27

### Added

- **Universal tool calling: every model family can go agentic.** A `.pythonic`
  parser plus tool-name recovery (casing, namespaced/arg-baked names like
  `tools__get_weather__city__Paris` -> `get_weather`) and a `parameters`/
  `arguments` alias, all gated on the offered tool names, so Mistral, Phi, Llama
  and Gemma fine-tunes now emit usable tool calls instead of mangled or text-only
  output. Shared by the inference server and the `krill code` harness. See
  `docs/decisions/0001-tool-calling-and-parser.md`.

### Fixed

- `krill code` no longer loops to the iteration cap when a model emits a
  mis-cased or wrapped tool call: the harness applies the same name recovery as
  the server, appends a "call only when needed, then answer and stop" directive
  when the caller has no system prompt, and a runaway guard drops exact repeat
  calls and caps total tool executions.
- Parse the wrapped Llama call shape `{"function":{"name",...,"parameters"}}`
  while still rejecting echoed tool schemas.

## [0.14.1] - 2026-06-27

### Added

- **Ornith-9B nvfp4 build.** Mixed-precision nvfp4 quant of Ornith-1.0-9B
  (group 16 base, `down_proj`/`o_proj` at 8-bit, vision tower preserved),
  registered as `ornith-9b-nvfp4` and pulling from
  `srv-sngh/Ornith-9B-mlx-nvfp4`. `krill pull ornith-9b-nvfp4`.

### Fixed

- Point the `ornith-9b` alias at the published int4 repo
  `srv-sngh/Ornith-1.0-9B-MLX-4bit` (was a non-existent repo name).
- nvfp4 weight loader resolves per-module precision overrides under the
  `language_model.` key prefix, so Ornith's protected `down_proj`/`o_proj`
  8-bit tensors load instead of crashing on `biases` mismatch.

## [0.13.0] - 2026-06-25

### Added

- **`gemma-4-12b-agentic` model.** The Gemma-4-12B *agentic* fine-tune
  (`yuxinlu1/gemma-4-12B-agentic-fable5-composer2.5-v2-3.5x-tau2`) in Krill's
  mixed-NVFP4 format, served natively on the `gemma4_unified` runtime —
  `krill pull gemma-4-12b-agentic`. Uniquely Krill-loadable (not GGUF, not
  transformers). Weights, card, and benchmarks on Hugging Face:
  `srv-sngh/gemma-4-12B-agentic-fable5-composer2.5-v2-nvfp4`. See
  `docs/GEMMA4_12B_AGENTIC_FINETUNE.md`.

## [0.12.0] - 2026-06-25

### Changed

- **Rename to Krill complete across every public surface.** The project's old
  `KrillLM` / `krillm` identity is fully retired: the Homebrew tap is now
  `srvsngh99/krill` (install with `brew tap srvsngh99/krill && brew install
  krill`), the release artifacts are named `krill-<version>-arm64-apple-macos`,
  and the remaining old-name references in docs, model cards, and benchmark
  writeups now say Krill. The one-time `~/.krillm` -> `~/.krill` home migration
  is kept so existing users carry their state over.

### Added

- **One-line `curl | sh` installer.** Install without Homebrew:
  `curl -fsSL https://raw.githubusercontent.com/srvsngh99/Krill/main/install.sh
  | sh`. The script downloads the latest signed release tarball, lays the
  `krill` binary down next to its `mlx.metallib` and Metal bundle, strips the
  Gatekeeper quarantine, and links `krill` onto your PATH (Apple Silicon only).
- **Unified chat + agent TUI.** `krill run` and `krill code` are now one
  full-screen surface: `/agent` toggles agent mode (tools + file edits) in the
  chat, and `Shift+Tab` cycles the permission posture `plan -> ask ->
  accept-edits -> auto` (shown as a footer chip). `accept-edits` auto-applies
  file edits while still gating shell commands. `ask` / `accept-edits` prompt for
  approval inline (`y`/`n`/`a`) inside the full-screen TUI. Config keys
  `default_mode` and `default_agent_posture` seed the launch state; `krill code`
  is an alias that opens in agent mode. (#252)
- **Local slash commands** in the TUI: `/config` (show or set a config key,
  persisted to `~/.krill/config.toml`), `/diff`, `/status`, `/context`, `/copy`,
  `/cd`, `/add-dir`, and `/init` (generate a `CLAUDE.md`). (#252)
- **Live agent-at-work display:** an elapsed timer and `Esc` to interrupt a run,
  action-style tool-call chips, and a `+N -M` diffstat on edits. (#252)
- **Switchable background agents.** `/bg <task>` (and the model's `dispatch_agent`
  tool) spawn agents that run independently; `/agents` (plus `/switch <n>` /
  `/main`) attach to one to watch it live, answer its approval prompts, or
  continue it. Generations are serialized across agents on the single shared
  model. (#252)
- **`web_fetch` tool.** The agent can fetch an http(s) URL and read it as text
  (HTML stripped). Read-only, with SSRF guards (the host is canonicalized to its
  IP bytes, so obfuscated literals cannot reach private/loopback/cloud-metadata
  addresses, checked up front and on every redirect hop), a streamed body cap,
  and untrusted-content framing to resist prompt injection. (#253)
- **`web_search` tool.** The agent can search the web for a ranked list of
  titles, URLs, and snippets, then read the promising pages with `web_fetch`.
  Read-only and untrusted-framed. The backend is pluggable (`search_backend`,
  default `searxng`) and local-first: point Krill at a self-hosted SearXNG
  instance via `searxng_url` (or `KRILL_SEARXNG_URL`); off until configured, with
  a clear note on how to enable it.
- **`/research <question>` deep research.** A multi-step research pass that
  writes a cited answer into the conversation: the model plans search queries,
  the queries run through the search backend, the top de-duplicated sources are
  fetched and each summarized on its own (so a long page never blows the context
  window), and the model synthesizes the answer with inline `[n]` citations and a
  Sources list. Search and fetch are driven deterministically (not by the model
  agentically) for reliability on a small local model; runs in the foreground
  with a live progress trail and `Esc` to stop. Needs `searxng_url` set.

## [0.10.0] - 2026-06-19

### Added

- **Native Swift+MLX GLM-4-0414 / GLM-Z1 runtime.** `Glm4ForCausalLM`
  (model_type `glm4`) runs natively with no Python, gated argmax-exact against
  an mlx-lm logit oracle. New aliases `glm-4-9b-0414`, `glm-z1-9b`,
  `glm-4-32b-0414` resolve to the mlx-community 4-bit builds.
- **`krill quantize` is now 100% Swift+MLX - the python3/mlx_lm.convert
  shell-out is gone**, so the shipped binary has no Python anywhere. The dense
  pass quantizes every 2-D group-divisible weight (Llama/Qwen/Mistral/Phi/GLM)
  byte-identical to the canonical MLX op (1007/1007 vs mlx-community affine,
  765/765 vs `mx.quantize` nvfp4). `--mode affine|nvfp4|mxfp4|mxfp8` (the float
  formats auto-pick their required group size); `--dtype` default fp16.
- **`krill quantize --reference <a 4-bit build>` extends the native quantizer
  to MoE / vision / Gemma.** It learns the exact quantized-module set from the
  reference checkpoint's `.scales` tensors, so it reproduces the proven coverage
  for any family with no per-family code: MoE (stacked experts quantized affine
  at the top-level group, the float router gate left float), vision/multimodal
  (the float vision tower preserved, e.g. Qwen2.5-VL), and Gemma (PLE / tied-head
  specifics) all fall out automatically. `--protect <substr>` raises chosen 2-D
  modules to a higher precision - the Gemma vision/audio projectors auto-protect
  at 8-bit affine (the red-channel color-fidelity fix) - recorded as per-module
  config overrides. gemma-4-12b nvfp4 + 8-bit projectors verifies 1012/1012
  byte-identical. (An nvfp4 MoE is rejected up front: experts must be affine and
  affine cannot use group 16 - use `--mode affine` or `mxfp4`/`mxfp8` for MoE.)

### Changed

- **Single-stream decode overlaps CPU graph-build with GPU compute (+13-23% tok/s
  across dense families, byte-exact).** Default on; disable with
  `KRILL_DECODE_PIPELINE=0` or `decode_pipeline = false`.
- **The concurrent batcher overlaps CPU/GPU the same way (+9-11% throughput at
  N=8, byte-exact).**
- **Adaptive n-gram (prompt-lookup) speculative decode is now on by default**, on
  both the single stream and the concurrent batcher. A stall monitor hands off to
  the byte-exact overlap path when the lookup stops paying off, so non-echo
  workloads are not penalized. Disable with `KRILL_NGRAM_SPEC=0` or
  `ngram_spec = false`.

### Fixed

- **Gemma-4 media markers no longer leak into visible output.** The encoder-free
  Gemma-4 SKUs wrap a media run in structural special tokens
  (`<start_of_image>` ... `<end_of_image>`, likewise audio); the model
  occasionally emitted one (most visibly the literal `<image|>`), which is now
  suppressed in the detokenized text on every server and CLI path.

## [0.9.1] - 2026-06-17

### Added

- **Thinking on by default in interactive chat, with a toggle and a config
  default.** A new session of `krill run` (full-screen TUI or classic REPL)
  now turns the reasoning channel ON by default for models that have one (a
  no-op for models without one). Toggle it per session with `/think on|off` or
  **Ctrl-T**; a `think` indicator shows in the TUI footer when on. Set the
  default with `thinking = true|false` in `~/.krill/config.toml` (or
  `KRILL_ENABLE_THINKING`). The **server/API and single-shot generation are
  unchanged** (they make no explicit decision, so the template default is kept),
  so no API behavior changes silently. Resolution order: per-call/toggle >
  `KRILL_ENABLE_THINKING` > template default.
- **Toggle works both ways across every thinking family.** When thinking is
  explicitly decided (toggle/flag/env), the engine pins the template's
  `enable_thinking` to that value, so a model whose template defaults thinking ON
  (e.g. Qwen 3) can genuinely be turned OFF, not just on. Verified across the
  families we ship: Qwen 3 (`enable_thinking`, both directions), the Gemma-4
  channel templates incl. stock Gemma-4 and the coder fine-tune (both
  directions), and DeepSeek-R1 distills (always reason - their template has no
  off switch, so the toggle is a no-op there). Non-reasoning models (Llama,
  Mistral, Phi, Qwen2.5, Gemma 2, etc.) are unaffected.

## [0.9.0] - 2026-06-17

### Added

- **`enable_thinking` for every reasoning model, not just the Gemma-4 coder.**
  `KRILL_ENABLE_THINKING=1` (or the per-call flag) now turns on the reasoning
  channel for any model whose chat template supports it - Qwen 3, the Gemma-4
  channel fine-tunes, and any template that branches on `enable_thinking`. The
  engine renders the model's own template with `enable_thinking` set (via the
  same Jinja engine, then re-encodes so special tokens stay intact); the
  Gemma-4 channel template, which the Swift Jinja port cannot parse, keeps its
  direct string builder. The flag is a no-op for models with no thinking
  channel, and behavior with thinking off is unchanged.

## [0.8.0] - 2026-06-17

### Added

- **Native MLX support for the Gemma-4-12B coder fine-tune** (`gemma-4-12b-coder`).
  Runs `gemma-4-12B-coder-fable5-composer2.5` natively on the existing
  `gemma4_unified` runtime, ingested GGUF-free from the upstream NVFP4
  safetensors (GGUF k-quants are lossy). New `tools/convert_gemma4_compressed_nvfp4_to_bf16.py`
  decompresses compressed-tensors NVFP4 to bf16 (pure numpy: byte-level
  safetensors reader, FP4-E2M1 + FP8-E4M3 + global-scale dequant, HF-to-MLX key
  remap, `--self-check`), then `tools/requant_gemma4_nvfp4.py --src-bf16-dir`
  applies the proven mixed-nvfp4 recipe. See `docs/GEMMA4_12B_CODER_FINETUNE.md`.
- **`enable_thinking` for Gemma-4 channel reasoning models.** These fine-tunes
  gate chain-of-thought on their chat template; with it off they answer without
  reasoning. The engine now renders the `<|turn>` / `<|channel>thought` channel
  prompt faithfully for both modes and exposes a `KRILL_ENABLE_THINKING` toggle
  (and a per-call flag) so `krill run gemma-4-12b-coder` can reason. Stock
  Gemma-4 prompting is unchanged.
- **Standalone capability-eval harnesses** (no Ollama): `tools/coding_eval_standalone.py`
  (HumanEval pass@1, optional `--think`) and `tools/agentic_eval_standalone.py`
  (multi-step tool use).

## [0.7.1] - 2026-06-17

### Added

- **Spoken replies (text-to-speech) in the chat TUI.** Opt-in `/speak` toggle
  (off by default) reads each model reply aloud via Apple's on-device
  `AVSpeechSynthesizer` (local system voices, no download, no cloud),
  completing the hands-free loop with v0.7.0's dictation. Replies are cleaned
  of markdown that reads badly aloud (fenced code, inline backticks, asterisk
  emphasis, headings, list markers, link URLs) by a pure, unit-tested
  `SpokenText.clean`; underscore-delimited text is left intact so code
  identifiers and Python dunders (`__init__`) are never corrupted. A new reply
  interrupts any in-flight utterance, and speech is silenced on cancel, new
  turn, and quit.

## [0.7.0] - 2026-06-17

### Added

- **Full-screen chat TUI (default for `krill run`).** An opencode-style
  alternate-screen interface in the Sourav AI Labs monochrome identity: branded
  masthead, scrollable conversation pane, bottom input box, status footer. Type
  `/` for a slash-command autosuggest popup you cycle with Up/Down and run with
  Enter (Tab to fill and add arguments). Streaming markdown, PgUp/PgDn scroll,
  Ctrl-C cancel, Ctrl-D quit, resize-aware. Built raw (termios + ANSI, no TUI
  dependency). `--classic` selects the libedit line REPL, and Krill
  auto-falls-back to it when stdout is not a TTY. Pure logic (key decoding, text
  wrap, slash menu) lives in a new unit-tested `KrillTUI` library.

- **Polished interactive chat REPL.** `krill run <model>` (no prompt) is now a
  real multi-turn conversation (it previously discarded history between turns).
  Backed by macOS libedit (no third-party dependency): Up/Down history, in-line
  editing, and Tab completion of slash commands and file paths. Streamed output
  gets a thinking spinner, light markdown styling (bold, `code`, fenced blocks,
  headings), and a per-turn status line (`model | tokens | tok/s | ctx`); Ctrl-C
  cancels a reply without exiting. Color auto-disables off-TTY or under
  `NO_COLOR`. New session commands: `/system`, `/model` (switch in place),
  `/history`, `/save`, `/reset`, plus `/attach` previews (kind, name, image
  dimensions, size) and `/remove <n>`.

- **Interactive multimodal chat input.** The `krill run <model>` REPL now
  accepts images and audio mid-conversation, three ways: a `/image` / `/audio`
  command, a path dragged into the terminal (escaped spaces, quotes and `~`
  handled), or an inline `@path` inside the message. Attachments apply to the
  next turn then clear; `/attach`, `/clear`, and `/help` manage them. `--image`
  / `--audio` flags pre-attach to the first turn.
- **Live microphone voice input.** `/mic` records from the default input device
  (Enter to stop) and attaches the clip to the next message, on audio-capable
  Gemma 4 models. Capture is native AVAudioEngine -> WAV, reusing the existing
  16 kHz resample pipeline.
- **On-device dictation (speech-to-text).** Talk to the model instead of typing:
  push-to-dictate transcribes your speech locally via Apple's Speech framework,
  with a native MLX Whisper runtime as the on-device fallback. No audio leaves
  the machine.
- **Multilingual Whisper with automatic language detection.** The native MLX
  Whisper path detects the spoken language automatically and transcribes a wide
  range of languages, not just English.
- **Model deep-dive screen.** A dedicated TUI screen for a model with family
  wordmarks and details, reachable from the model picker.
- **Voice-UX and TUI polish.** Opt-in voice postures, modal screens, a bigger
  brand splash wordmark, lighter masthead, and a richer status footer
  (model, tok/s, context use, cwd:branch, version).
- **Branded onboarding.** First-run welcome, pull, caveats, and help screens,
  plus a default-model fallback so `krill run` with no argument is friendly.
- **`make app-bundle` / `make dist-app`.** Builds a code-signed `krill.app`
  with `NSMicrophoneUsageDescription` so macOS attributes `/mic` permission to
  Krill rather than the parent terminal. The metallib ships as a signed
  nested resource bundle.

### Changed

- **`--image` works for every vision-capable family** (Gemma 4, Qwen2.5-VL,
  LLaVA, mllama), gated on the loaded model's real capability instead of a
  Gemma-4-only name check; text-only models reject it loudly.

## [0.6.0] - 2026-06-10

The long-context release. Gemma 4 12B now decodes near-flat (~17-23 tok/s)
from 0 to ~99k tokens of context on a 24GB machine, and long prompts no
longer crash the server. Previously decode fell to 5.4 tok/s by 18k context,
prompts past ~21k tokens aborted the process, and contexts past ~32k
swap-killed the box.

### Fixed

- **Long prompts no longer OOM: chunked prefill.** MLX has no flash-attention
  prefill kernel, so a single prefill forward materializes the full
  `[heads, L, L]` bf16 score matrix - a 35k-token prompt asks for a 39.86GB
  buffer and aborts the process around 21k tokens. Prefill now runs in query
  chunks (`KRILL_PREFILL_CHUNK`, default 2048, `0` disables) on both the
  serial engine and the concurrent batcher; short prompts are untouched. (#192)

### Performance

- **O(1) in-place KV append.** Every decode step appended to the KV cache by
  full-tensor concat - an O(context) copy per layer per step, across all 48
  layers. Caches now grow preallocated buffers in steps and append in place:
  1.78x decode at 20k context from this change alone. Also adds the
  context-sweep decode benchmark harness. (#193)
- **Rotating sliding-window KV cache.** Gemma 4's 40 sliding-window layers
  retained full-context KV that their mask immediately discarded.
  `RotatingKVCache` keeps only the window for those layers (decode then needs
  no sliding mask at all), on the serial path (#194) and the concurrent
  batcher, where per-row trimmed widths drive the batched sliding mask after
  partial prefix-cache restores (#195). Combined with the above: near-flat
  decode to ~99k context, needle retrieval verified at ~89k, peak 16.4GB.
  `KRILL_ROTATING_KV=0` reverts to the previous behavior on both paths. (#194, #195)
- **Negative results documented so they are not re-chased.** int8 KV as a
  default (#191) and int8 on the full-attention layers (#196) both lose on
  speed without a memory payoff (the dequant transient doubles the working
  set); the practical long-context ceiling on a 24GB box is ~100k of the 128k
  window. See `docs/CEILINGS_AND_REATTEMPTS.md` entries 5-7. (#191, #196)

## [0.5.1] - 2026-06-09

Patch release: agent-serving robustness. Fixes a fatal bf16 kernel crash, makes
streaming token-usage visible to coding agents, and lets a single server keep an
embedding model and a generation model resident at once.

### Fixed

- **Fatal MLX Metal JIT crash in the fused SwiGLU kernel under bf16 models.** The
  kernel stored its fp32 result into the output via Metal's implicit conversion
  (`out[elem] = g * sig * u`), which Metal accepts for `half`/`float` but REJECTS
  for `bfloat` ("assigning to 'bfloat16_t' from incompatible type 'float'"). The
  first dispatch with a bf16 output failed to JIT-compile and aborted the whole
  server process - reachable by any bf16 model routed through the fused FFN (Gemma
  4 12B, Qwen, DeepSeek). Now the output dtype is bound to a template type and the
  store uses an explicit `static_cast`, valid for fp16/bf16/fp32. Gated by a kernel
  test that runs all three dtypes. (#188)

### Added

- **`stream_options.include_usage` is honored on streaming chat.** When a client
  requests it, the server emits a final `chat.completion.chunk` with `choices:[]`
  carrying token `usage` before `[DONE]`, on both the tool-aware and plain
  streaming paths. Coding agents (opencode, the OpenAI SDK) now show real
  context/token counts instead of zero. The Ollama and Responses surfaces already
  reported usage, so accounting is now consistent across all three. (#187)
- **`config.toml` reads the serving knobs** `max_loaded_models`, `num_parallel`,
  `keep_alive`, and `max_queue` (previously env-only). Setting
  `max_loaded_models = 2` keeps two models resident on one port (routed by the
  request's `model` field) - so a local deployment can call an embedding model and
  then a generation model with neither evicted. (#189)

## [0.5.0] - 2026-06-09

Headline: **Gemma 4 12B, natively.** Krill gains a native, encoder-free Gemma 4
12B "unified" multimodal runtime (text + vision + audio) running in 4-bit-float
nvfp4, plus one-command coding-agent launch (`krill launch`) wiring Claude Code,
Codex, OpenCode, Copilot, Droid, Hermes, and Pi to your local server. The wins
over Ollama on Mac are now primarily on **capability** - constrained tool calls,
structured output, native multimodal, and native voice that Ollama's MLX Gemma
tag does not do - and on **concurrency** (~2x via the continuous batcher), **cold
start**, and **agentic/RAG latency** (shared-prefix KV reuse). Single-stream text
decode is at parity with Ollama's MLX backend by the MLX bandwidth roof on a 24GB
box; raw-throughput chasing is explicitly closed (see
`docs/CEILINGS_AND_REATTEMPTS.md`). The released server runs on the default port
`57455` and coexists with Ollama on `11434`.

### Added

- **Native encoder-free Gemma 4 12B "unified" multimodal runtime.** Text, vision,
  and audio on one dense Gemma 4 backbone (reused 100%) with new linear
  vision/audio projectors - no separate vision encoder. Soft-token media runs are
  wrapped in `<start_of_image>`...`<end_of_image>` markers so the model reads
  media correctly. Registered as `gemma-4-12b`. (#171)
- **Native nvfp4 / mxfp4 (4-bit-float) quantization.** A config `mode` is parsed
  and threaded to MLX's `QuantizationMode` at every quantized-load site (affine
  stays a byte-identical no-op). The shipped `gemma-4-12b` is an nvfp4 checkpoint
  requantized from the original bf16 weights with the attention `o_proj` kept at
  8-bit (mixed precision): MMLU-500 **77.6% at ~27.7 tok/s** single-stream -
  Ollama-parity quality at nvfp4 speed, a both-axes result. Reproduce with
  `tools/requant_gemma4_nvfp4.py`; details in `docs/GEMMA4_12B_NVFP4.md`. (#173, #176)
- **`krill launch <agent>` - boot a coding agent wired to Krill.** One command
  resolves the agent profile, ensures the server is up with the chosen model
  loaded and **pinned for the session**, writes/merges the agent's config + env,
  and execs it. Supports Claude Code, Codex, OpenCode, GitHub Copilot, Droid,
  Hermes, and Pi across three wire protocols, including a **native OpenAI
  Responses API** (`/v1/responses`) for Codex and spec-correct Anthropic streaming
  `tool_use` on `/v1/messages`. See `docs/CONNECT_CODING_AGENTS.md`. (#161, #162,
  #163, #164, #185)
- **Tool-calling depth.** `tool_choice` is honored (`none` / `required` / a named
  function), with forced calls decoded under a JSON schema built from the tool so
  the output is a valid schema-matched `{"name","arguments"}` object. Auto tool
  calls get a two-pass argument constraint: if a model emits empty/invalid args
  for a required-field tool, a short second pass re-generates the args constrained
  to the tool's schema (fails open). Native per-family tool adapters added for
  Mistral and Phi. (#179, #184, #124)
- **More native vision runtimes.** LLaVA-1.5 (CLIP + projector + Llama) end-to-end
  image serving, Llama-3.2-Vision (mllama) multi-image serving, and Qwen2.5-VL
  ragged-grid batched window attention. (#129, #130, #133, #143, #132)
- **DeepSeek-V3 absorbed-MLA runtime** and a **shared SwitchGLU / quantized
  switched-linear module** that all MoE families reuse. (#127, #125)
- **N-gram (prompt-lookup) speculative decode wired into the continuous batcher.**
  No draft model needed; wins on repetitive workloads (RAG, code, structured
  output). (#136-#142)
- **Shared-prefix (partial) KV reuse for the agentic/RAG workload** on the serial,
  concurrent-batched, and Gemma 4 paths, cutting repeat-prefix latency
  dramatically (e.g. gemma-4-e2b 1001ms -> 158ms). (#148, #151, #156-#159)
- **On-disk prefix-cache LRU eviction** bounded by `KRILL_PREFIX_CACHE_GB`
  (O(1) per-write accounting). (#181)

### Fixed

- **Gemma 4 long-context correctness.** Sliding-window attention is now applied on
  both the solo and batched-decode paths (fixes empty/looping output past ~2x the
  sliding window), and KV-shared layers rotate the decode query at the donor's
  true position. (#166, #167, #168)
- **Grammar / structured-output decoding on padded-vocab models (Gemma 4)** - the
  logit mask now emits at the model's logits width, re-enabling
  JSON/schema/regex/CFG constrained decoding. (#175)
- **nvfp4 vision color degradation** (red-channel shift) - vision/audio projectors
  are auto-protected at 8-bit in the requant tool. (#182)
- **Thinking-channel marker leak** - Gemma `<|channel>thought` markers are stripped
  from all responses on every server + CLI path. (#183)
- **`krill launch` keep-alive and `stream_options`.** The launched server now pins
  the model so a slow agent init can't trip the idle evictor, and the OpenAI chat
  path accepts `stream_options` (additive telemetry) instead of rejecting it -
  which had broken OpenCode and the OpenAI SDK before their first turn. (#185)
- **Phi-4-mini runtime** (partial RoPE, tied embeds, fused QKV, LongRoPE, stop
  token) plus the o200k tokenization path. (#124)

### Changed

- **Default serve port is `57455`** ("KRILL" on a phone keypad) so Krill coexists
  with Ollama instead of colliding on `11434`. `--port` / `KRILL_PORT` override;
  run `--port 11434` for a drop-in Ollama replacement. (#147)

## [0.4.0] - 2026-06-01

Headline: Krill is now a fully native Swift+MLX inference stack with no
Python dependency. Every mixture-of-experts family (Mixtral, Qwen2-MoE,
OLMoE, DeepSeek-V2, alongside the already-native Qwen3 and Gemma 4
26B-A4B) runs natively; grammar-constrained decoding (JSON, JSON-schema,
regex, and full CFG) and continuous batched serving land; the embedding
stack grows to ~15 encoder families; and the default port flips to
`11434` for a zero-config Ollama drop-in. Krill beats Ollama on every
published Gemma 4 SKU (decode, prefill, and total wall time).

### Added

- **Native MoE runtimes for the remaining mixture-of-experts families.**
  Mixtral (`MixtralForCausalLM`), Qwen2-MoE (`Qwen2MoeForCausalLM`), OLMoE
  (`OlmoeForCausalLM`), and DeepSeek-V2 / V2-Lite (`DeepseekV2ForCausalLM`, MLA
  attention + YaRN RoPE) now run on the native Swift+MLX engine, joining the
  already-native Qwen 3 MoE. Each uses the `gatherQuantizedMM` SwitchGLU expert
  dispatch and the shared prefill sort path; each is verified for logit parity
  against mlx-lm on a tiny quantized checkpoint (argmax + cosine > 0.9999).
  Qwen2-MoE adds a sigmoid-gated shared expert; OLMoE adds whole-projection
  q/k-norm attention; DeepSeek adds MLA, YaRN, an always-on shared expert, the
  `first_k_dense_replace` dense prefix, and V2/V3 group gating. DeepSeek-V3's
  absorbed-MLA checkpoint layout (and the RAM-blocked 671B model) is deferred
  with a clear load-time message (see `docs/BACKLOG.md`).

- **CFG-constrained decoding (Stage D)** (follow-up #9): a request can now
  constrain the output to a full parse of a context-free grammar, for shapes
  with unbounded balanced nesting that regex cannot express (recursive
  expression languages, nested blocks, custom DSLs). Supplied via an OpenAI
  `response_format: {type:"lark", grammar:"<grammar>"}` (or `type:"cfg"`)
  extension, or an Ollama `format: {"lark":"<grammar>"}` / `{"cfg":"<grammar>"}`
  object. The grammar dialect is regex-flavored with named rules: rules
  `name: body`, alternation `|`, groups `()`, quantifiers `? * +`, string
  literals `"..."`, single-character classes `[...]`, and bare identifiers as
  nonterminal references (which is what enables recursion); the start symbol is
  the rule named `start` if present, else the first rule. A new `CFGGrammar`
  compiles this to pure BNF (string literals, groups, and quantifiers desugar
  to anonymous nonterminals over single-character terminals reused from
  `RegexGrammar`) and drives the shared `GrammarTokenMask` with a
  character-level Earley recognizer, which correctly handles left-recursion,
  ambiguity, and nullable rules. The grammar is matched as a full parse: EOS is
  allowed only when the start symbol spans the whole output. An uncompilable
  grammar (syntax error, undefined nonterminal, oversized) disables the mask and
  the request decodes unconstrained with the system-prompt guidance; CFG output
  is not JSON, so `coerce` returns it verbatim. **Opt-in / slower:** an Earley
  chart is near-unique per prefix, so the per-state mask cache mostly misses and
  each decoded token pays a full-vocab rescan - suited to short, structurally
  constrained outputs. This completes the grammar follow-up (Stages A-D).

- **Regex-constrained decoding (Stage C)** (follow-up #9): a request can
  now constrain the output to a full match of a regular expression, for
  non-JSON shapes like enums, dates, IDs, and phone numbers. Supplied via
  an OpenAI `response_format: {type:"regex", regex:"<pattern>"}` (or
  `type:"grammar"`) extension, or an Ollama `format: {"regex":"<pattern>"}`
  object. A new `RegexGrammar` parses a bounded regex dialect (literals,
  `.`, character classes incl. ranges and negation, the `\d \w \s` family
  and escaped metacharacters, groups, alternation, and the `* + ? {n} {n,}
  {n,m}` quantifiers) into a Thompson NFA and drives the shared
  `GrammarTokenMask` by subset construction, so a `State` is a compact set
  of NFA nodes that recurs across generations and caches well (no
  per-prefix blow-up). The pattern is matched as a full match: EOS is
  allowed only at an accepting state. An uncompilable or unsupported
  pattern (backreferences, lookaround, counted repetition on a group)
  disables the mask and the request decodes unconstrained with the
  system-prompt guidance. Regex output is not JSON, so `coerce` returns it
  verbatim rather than JSON-extracting. A full Lark-style CFG runtime
  (arbitrary nesting via an Earley parser) remains a possible follow-up;
  regex covers the common flat-pattern cases, and JSON/JSON-schema (Stages
  A/B) already cover the common nested cases.
- **Grammar-constrained JSON decoding (Stage A)** (follow-up #9):
  `format:"json"` / OpenAI `response_format` now drive a real token-level
  logit mask, not just guided prompting. A new `KrillGrammar` module runs an
  incremental JSON-value automaton (`JSONGrammar`) plus a tokenizer-vocab
  mask (`JSONTokenMask`) so the sampler can only pick tokens that keep the
  output a valid JSON prefix; EOS is forbidden until the value is complete.
  This turns JSON output from "usually valid" into "always valid",
  including under adversarial prompts. The mask is built once per model and
  cached per grammar state. `Sampler` gains an optional `mask:` parameter
  applied before greedy/temperature/top-p/top-k/min-p, so the decode path
  is byte-for-byte unchanged when no format is requested. The existing
  system-prompt injection + post-extraction `coerce` are kept as a fallback
  (and remain the schema-shape enforcement for `.schema` requests until the
  Stage B schema→grammar compiler lands). Constrained requests take the
  serial decode path — the mask advances a per-sequence automaton, which
  the batched/speculative loops cannot interleave.
- **JSON-schema constrained decoding (Stage B)** (follow-up #9): a
  `format` carrying a JSON Schema (OpenAI `response_format: json_schema`
  / Ollama object `format`) now constrains decoding to the schema's
  structure, not just JSON well-formedness. A new `SchemaGrammar`
  automaton plus a total `SchemaGrammar.compile(_:)` turn a bounded
  schema subset into a pushdown grammar: object `properties` / `required`
  / `additionalProperties` (bool or sub-schema), array `items`, scalar
  `type` (string, number, integer-distinct-from-number, boolean, null),
  and `enum` / `const`. The Stage A mask layer was generalized to a
  `GrammarAutomaton` protocol + `GrammarTokenMask<A>`, so JSON and schema
  masks share all caching, fail-open, and per-generation session logic
  (`JSONTokenMask` is now a typealias). Unsupported keywords (`anyOf`,
  `oneOf`, `allOf`, `not`, `$ref`, `patternProperties`, `pattern`,
  `format`, numeric / item bounds, union `type` arrays) relax to an
  unconstrained value (still valid JSON) with a one-time note; an
  uncompilable schema falls back to the Stage A JSON-validity mask, and
  the system-prompt guidance + post-extraction `coerce` remain the
  backstop. Stage C (general Lark-style grammars) is the remaining
  follow-up.
- **Continuous batched decode** (follow-up #8, Stage C1): batching is now
  *continuous* rather than a static cohort. A persistent per-model
  `ContinuousBatcher` runs one decode loop that admits a newly-arrived request
  into the *running* batch at the next step boundary and drops finished or
  cancelled rows mid-flight (shrink), instead of waiting for a fixed cohort to
  complete. Each row keeps its own authoritative `[KVCache]`; the active set is
  re-stacked left-padded only when it changes (an "epoch"), so within an epoch
  the per-step cost matches the verified Stage B core and every active row is
  always decoded exactly as if it ran alone. Driven via a new
  `InferenceEngine.submitBatched(_:maxRows:windowMs:)`; the `BatchScheduler` now
  forwards eligible requests to it (rolling admission) and the static
  `generateBatched` cohort entry is retained for direct/test use. Scope is
  unchanged from Stage B: text-only Llama 3.x / Qwen 2.5-3 dense, fp16 KV, no
  prefix cache, no speculative decode (Gemma 4 / MoE / VL and
  prefix/int8/spec reconciliation are later Stage C sub-stages). The batcher is
  torn down on `unload()`, finishing every in-flight and waiting stream so a
  model swap never strands a request.
- **Live batched serving (`BatchScheduler`)** (follow-up #8, Stage B —
  wiring): concurrent same-model requests are now coalesced into ONE batched
  forward, turning the verified Stage B engine into a live throughput feature.
  A per-model `BatchScheduler` gathers eligible requests into a static cohort
  (up to `KRILL_NUM_PARALLEL`, within a small `KRILL_BATCH_WINDOW_MS` window,
  default 8 ms) and drives a new streaming `InferenceEngine.generateBatched`
  entry that demuxes each row to its own token stream — with per-row sampling
  (temperature / top-p / top-k / penalties), per-row stop/maxTokens, and
  ragged prefill. `KRILL_NUM_PARALLEL < 2`, ineligible families, multimodal
  requests, seeded non-greedy sampling, and explicit speculative opt-ins fall
  through to today's serial path **byte-identically**. fp16 KV only; the
  prefix cache and speculative decode stay bypassed on the batched path;
  finished rows remain in the batch until the cohort completes (mid-flight
  shrinking and continuous admission are Stage C).
- **Batched concurrent decode engine** (follow-up #8, Stage B - core): the
  inference engine can now decode several ragged-length prompts in ONE
  batched forward for plain-causal families (Llama 3.x, Qwen 2.5/3 dense).
  Each row carries its own RoPE position (threaded into the attention
  forward) and an additive mask hides its left-padded prefix in the stacked
  KV cache, so a batched row reproduces that prompt's solo decode. Verified
  on real checkpoints: batched per-row logits match the single-prompt logits
  within fp16 rounding (~1 ULP), with no cross-row attention bleed. fp16 KV
  only; greedy/per-row sampling; speculative decode and the prefix cache are
  bypassed on the batched path. This lands the verified engine; wiring it to
  concurrent server requests (`KRILL_NUM_PARALLEL >= 2`) is the next PR.
- **Multi-model resident pool (`MAX_LOADED_MODELS > 1`)** (follow-up #8,
  Stage A — routing first): a new `EngineRegistry` keeps more than one
  model resident at once (`KRILL_MAX_LOADED_MODELS` /
  `OLLAMA_MAX_LOADED_MODELS`, default 1). Generate requests are now
  **routed-or-loaded** by model name: a request for an installed model
  loads it on demand and routes to it, keeping previously-loaded models
  resident up to the cap instead of discarding the prior model on every
  swap. Eviction is **in-flight-aware**: the least-recently-used resident
  that is NOT currently generating is evicted, and when the pool is full
  and every model is busy a new-model request gets a meaningful 503
  (naming `KRILL_MAX_LOADED_MODELS`) rather than tearing a model down
  mid-stream. All resident engines share one prefix cache (keys already
  namespace by model). At the default `MAX_LOADED_MODELS=1` behavior is
  unchanged. (Batched concurrent decode is Stage B.)
- **Per-model keep-alive** (follow-up #8, Stage A-2): each resident model
  carries its own idle deadline, so a request's `keep_alive` (default /
  `-1` to pin / `0` to evict-after-drain) applies to that model alone. The
  background evictor now unloads each model independently when its own
  deadline passes and it is idle, leaving other resident models loaded
  (previously a single global deadline unloaded the whole pool).
  `GET /api/ps` lists every resident model with its own `expires_at`,
  not just the active one. At `MAX_LOADED_MODELS=1` this matches the prior
  single-model behavior.


- **Gemma 4 26B-A4B native text MoE** (#81): first native inference of
  the sparse 26B-A4B variant on Apple Silicon. Router + top-K expert
  dispatch in Swift+MLX. Closes #80.
- **KrillAgent skeleton** (#65): `OperatorLoop`, `OperatorTool`,
  `OperatorEvent`, `HardwareInfo`, and `Recommender` land the structural
  foundation for agent mode (slice 3 sub-PR A). Tool wiring + CLI follow
  in later sub-PRs.
- **Daemon-mode CLI routing for `krill run`** (#63): when a `krill
  serve` daemon is already running, `krill run` detects it (probes
  `/v1/status`), routes the request through `/v1/chat/completions`, and
  skips the per-call model load. TTFT drops from seconds to tens of
  milliseconds (~5x warm-daemon speedup). Text-only single-shot
  requests are routed; multimodal, draft-model, Modelfile-override, and
  REPL paths stay in-process. `KRILL_NO_AUTO_DAEMON=1` forces
  in-process.
- **Modelfile `TEMPLATE` override applied at decode**: created models
  carrying a `TEMPLATE` directive now render their prompt with it
  instead of the model's built-in chat template. Ollama `TEMPLATE`s are
  Go `text/template`, so this ships a from-scratch Go-template engine
  (`GoTemplate`: actions, pipelines, `if`/`range`/`with`, `{{- -}}`
  trimming, and the `eq`/`and`/`len`/`index`/`slice`/`printf`/... builtin
  set) plus the `OllamaTemplateContext` bridge from chat messages to the
  `.System`/`.Messages`/`.Prompt` render context. The override was
  already parsed and round-tripped through `/api/show`; the renderer was
  the missing piece. A template that fails to parse/evaluate falls back
  to the built-in chat template rather than failing the request.
- **SDK usage docs** (#64): verified end-to-end snippets for the OpenAI
  Python SDK, LangChain, LlamaIndex, and the Anthropic SDK pointing at
  the local server.

### Removed

- **The Python MoE sidecar bridge.** With every mixture-of-experts family now
  native, the mlx-lm sidecar (`tools/moe_bridge.py`, `MoEEngine`, the
  `PythonSidecar` plumbing, the `handleMoEChat` server path, and the SIGINT
  teardown handler) is deleted, along with the `KRILL_NATIVE_MOE=0` opt-out it
  backed. Inference is now fully Swift+MLX-native with no Python dependency. MoE
  manifests route through the dense engine like any other native causal LM
  (`ModelAdapter.chatRouting` no longer has a `mixtureOfExperts` case), and the
  `.moe` family reports `productionNative`.

### Changed

- **SwitchGLU MoE dispatch replaces scatter** (#82): the per-layer
  scatter dispatch (a Swift loop driven by a host read of per-expert
  token counts) is gone. A new `Gemma4SwitchGLU` /
  `Gemma4QuantizedSwitchedLinear` runs one `gatherQuantizedMM` kernel
  per (gate, up, down) projection across all top-K experts with zero
  host syncs in the layer loop. Decode (N=1) pays no Swift loop. This
  flipped 26B-A4B from 9% behind Ollama to 43% ahead on total wall time.
- **Gemma 4 vision encoder reads `vision_config` from the checkpoint**
  (#79): the SigLIP2 tower shapes are parsed from the model's own
  config instead of hardcoded, so checkpoints with different vision
  dimensions load correctly.
- **Default server port flipped `11435` -> `11434`** (#83): Krill now
  listens on the same port stock Ollama uses, so existing Ollama
  clients connect with no configuration. The previous default `11435`
  still works for one release when set explicitly (`--port 11435` or
  `KRILL_PORT=11435`). This activates the T0-1 flip that
  `docs/OLLAMA_MAC_PARITY_PLAN.md` deferred until the `mac_parity` gate
  went green (18/18, 2026-05-28).
- **Quantization config requires explicit `group_size` and `bits`**
  (#74): the decode path no longer falls back to silent defaults when a
  checkpoint omits quant metadata; it now requires the values be
  present, surfacing malformed quant configs instead of guessing.
- **Qwen3-MoE SwitchGLU dispatch** (opt-in via `KRILL_NATIVE_MOE=1`):
  the native Qwen3-MoE runtime now dispatches the top-K experts with a
  single `gatherQuantizedMM` per projection (`Qwen3SwitchGLU`), the same
  pattern PR #82 applied to Gemma 4. The stacked
  `mlp.switch_mlp.{proj}.*` checkpoint tensors bind directly (no
  per-expert unpacking), and the per-layer host sync that drove the old
  scatter dispatch is gone. Decode on Qwen3-Coder-30B-A3B benches **2.7x
  faster (24 -> 66 tok/s)**. (At the time this landed the unsorted gather
  still regressed long-prompt prefill, so the path was opt-in; the #87
  sort path fixed prefill and #88 then made native the default - see
  those entries below.)
- **SwitchGLU sort path recovers prefill parity** (#87): the unsorted
  `gatherQuantizedMM` dispatch (#82, #85) does an `M=1` matmul per
  `(token, expert)` with experts gathered in router-score order, which
  regresses long-prompt prefill. Mirroring mlx-lm's `switch_layers` sort
  step, the SwitchGLU now sorts the flattened `(token, slot)`
  assignments by expert id once `indices.size >= 64` (prefill) so each
  expert's gather slice is contiguous and `gather_qmm`'s sorted-indices
  fast path applies, then unsorts the output back to `(token, slot)`
  order. Decode (`N=1`, below the threshold) stays on the unsorted fast
  path, so the #85 decode win is untouched. Measured on a 256-token
  prompt: Qwen3-Coder-30B-A3B prefill **229 -> 536 tok/s (+134%)** with
  decode held (65 tok/s); gemma-4-26b-a4b prefill **~230 -> 494 tok/s**
  with decode held (~59 tok/s). Applied to both `Gemma4SwitchGLU` and
  `Qwen3SwitchGLU`; shared helpers in `MoESortPath.swift`. This unblocks
  promoting native Qwen3-MoE to the default.
- **Native Qwen3-MoE runtime is now the DEFAULT** (#88): with #85
  decode (2.7x) and #87 prefill parity both landed, the native Swift+MLX
  Qwen3-MoE runtime no longer waits behind the `KRILL_NATIVE_MOE=1`
  opt-in. Qwen3-MoE checkpoints now load, serve, and tool-call on the
  native path with no env var; `KRILL_NATIVE_MOE=0` is the opt-out that
  forces the legacy mlx-lm bridge for one release. The model loader,
  `nativeMoEDispatchSupported`, and the server MoE routing all default to
  native; the still-unmigrated MoE families (Mixtral / Qwen2-MoE / OLMoE
  / DeepSeek-V3) continue to route to the bridge. `/api/show` reports a
  checkpoint-aware `support_tier`: a served Qwen3-MoE checkpoint is now
  `production_native` (the new `supportTier(for:at:)` resolves it from the
  installed config), while the bridge-only members and the family-level
  floor stay `compatible_fallback`. Verified end-to-end on
  Qwen3-Coder-30B-A3B: coherent generation and OpenAI tool calling
  (`finish_reason: tool_calls`) on the native default.

### Fixed

- **Qwen3-MoE coherence** (#78): mlx-community ships stacked
  `switch_mlp` expert weights; Krill now unpacks them into per-expert
  keys, so Qwen3-Coder-30B-A3B serves coherent text and tool calls
  instead of garbage.
- **Gemma 4 e4b / 26B-A4B crash on load** (#72): `layer_types` is now
  parsed from the checkpoint config; the previous hardcoded assumption
  crashed these variants.
- **Mixed-precision quant support** (#73): per-module `bits` /
  `group_size` overrides let checkpoints that quantize different modules
  at different precisions load correctly.
- **External `chat_template.jinja` loading** (#77): the tokenizer loads
  an external chat template file when present and bypasses a lossy
  round-trip that corrupted some templates.
- **Model puller HF file allowlist** (#71): extended to cover newer
  tokenizer file conventions so recent HF repos pull completely.
- **Removed fake `gemma-4-12b` / `gemma-4-27b` aliases** (#70): these
  SKUs do not exist; the aliases pointed at nothing and are gone.

### Performance vs Ollama

Median across 5 runs, warmed servers, 128-token generation, on the M4
target (full report + raw JSONs archived with the release). Krill
wins decode, prefill, and total wall time on every published Gemma 4
SKU:

| Variant | Krill decode | Ollama decode | Krill total | Ollama total | Total delta |
|---|---:|---:|---:|---:|---:|
| e2b (dense, ~2B, 4-bit) | 110.1 tok/s | 88.4 tok/s | 1.18s | 1.65s | +40% |
| e4b (dense, ~4B, 4-bit) | 62.6 tok/s | 55.2 tok/s | 2.07s | 2.53s | +22% |
| 26B-A4B (sparse MoE, 4-bit) | 61.6 tok/s | 49.0 tok/s | 2.11s | 3.02s | +43% |

The 26B-A4B SwitchGLU rewrite (#82) drove the headline gain: decode
41.2 -> 61.6 tok/s (+50%), prefill 3516 -> 5193 tok/s (+48%), total
3.17s -> 2.11s, flipping it from 9% behind Ollama to 43% ahead.

## [0.3.1] - 2026-05-24

Headline: cold-path multimodal prefill on Gemma 4 drops the per-position
vocab matmul over a 262144-vocab head to a single position, and a
family-aware engine warmup pass eliminates the first-request MLX
compile / Metal JIT spike. Plus a Homebrew install fix that was
already broken on v0.2.0 (binary alone, no metallib), and the
project's first Swift CI workflow.

### Added

- **`LoadedModel.multimodalPrefillForward`** (#53): an optional
  last-token-only variant of `multimodalForward`. Gemma 4 wires it.
  The engine prefers it on multimodal prefill and falls back when
  the family does not. Bit exact for the sampled token. Closes the
  cold-path gap on Gemma 4's `262144 x L -> 262144 x 1` matmul that
  PR #50 had only addressed for the text path.
- **Family-aware engine warmup** (#54): `InferenceEngine.warmup()`
  runs a tiny dry forward after `load()` and `swap()`. Vision-capable
  models include a 224x224 synthetic gray PNG so the 32 vision-block
  MLX.compile slots (from PR #48) get populated. Behind
  `KRILL_SKIP_WARMUP=1` for CI / cold-start-sensitive use. Best
  effort: warmup errors never block accepting real requests.
- **Swift CI workflow** (#60): `.github/workflows/swift-tests.yml`
  builds the Swift package and runs `swift test` on every PR and on
  `main`. Single `macos-15` job, SwiftPM cache keyed on
  `Package.resolved`, metallib step gated by `REQUIRE_METALLIB=1`.
  The repo previously only ran the Python tools-tests workflow; the
  entire Swift core had no automated coverage.
- **`KrillVersion` constant** in `Sources/KrillRegistry/KrillVersion.swift`
  (#56) replaces four hardcoded "0.3.0" string literals across CLI,
  server, and Ollama-compat. `KrillVersionMatchesVersionFile` test
  asserts agreement with the repo-root `VERSION` file at build time.
- **Per-family `lastTokenOnly` slice-equivalence tests** (#57): pin
  the bit-exact property of PRs #50 and #53 against a future
  refactor that moves a non-elementwise op after the slice.
- **Both-paths vision-stage profile** (#59): the Qwen 2.5-VL profile
  test now times the pre-PR-58 additive-mask windowed-attention
  path and the batched-per-window path side by side, keeping the
  delta auditable in CI.

### Changed

- **Qwen 2.5-VL vision tower** (#58): replaces the additive `-1e4`
  inter-window mask with per-window batched SDPA for the 28
  windowed vision blocks. SDPA cost drops from `O(L^2)` to
  `O(L * windowSize)` per block (16x on the canonical
  224x224 / 8x8 LLM grid). Wall-time impact is small (~1 percent)
  because MLP + Linears dominate the vision-block cost; the SDPA
  reduction is the right code shape regardless.
- **Homebrew formula** (#55): bumped to v0.3.0 (URL + sha256) and
  fixed the install layout to put `mlx.metallib` and the
  mlx-swift `Cmlx` bundle next to the binary via libexec/+symlink.

### Fixed

- **Homebrew install was broken on v0.2.0** (#55): the formula
  installed only the bare `krill` binary, but the MLX runtime
  needs `mlx.metallib` adjacent to the executable to initialize
  Metal. No user hit it because source builds dominate on a small
  project; now correct from v0.3.0 onward.

### Performance vs Ollama

- **First request after engine load** is ~20 ms faster on
  Qwen 2.5-VL 3B (317 ms -> 287 ms median across 5 cold-cold-cold
  back-to-back distinct-image requests) thanks to the warmup pass
  populating MLX.compile slots and the Metal kernel JIT before the
  first user request lands (#54).
- **Cold-path Gemma 4 image prefill** drops the `262144 x L`
  vocab matmul to `262144 x 1`. Wall-time delta scales with the
  number of prompt tokens; bit exact for the sampled token (#53).

## [0.3.0] - 2026-05-23

Headline: native Qwen 2.5-VL beats Ollama on warm-run image prompts
(28 ms vs 77 ms wall, 2.75x faster), and the same prefill optimization
generalizes across every dense family the project ships so Llama 3.2
3B and Qwen 2.5 3B beat Ollama on text-only too (12 to 15 percent
faster wall-time).

### Added

- Native Swift+MLX runtimes for three model families, replacing the
  prior Python sidecars:
  - **Qwen 2.5-VL** (PRs #32, #35, #37, #46): config + 3D mRoPE
    + vision tower + image preprocessing, then a grid-aware /
    decode-offset-correct `Qwen25VLRuntime` driver. Python bridge
    retired; tier promoted to `production_native`.
  - **Qwen 3 MoE** (PRs #33, #34, #36): router + experts in
    Swift+MLX, with scatter dispatch for the expert forward and
    expert-utilization telemetry (#45).
  - **Gemma 4 native audio** (#22): default-on, mlx-vlm bridge
    removed.
- **Remote model catalog** (#39): pull new models by name without a
  rebuild. CLI `catalog` command + `/v1/catalog` endpoint +
  `AliasMap` fallback for renames.
- **Native tool calling at Ollama parity** for Gemma 4, Llama 3.x,
  and Qwen 2.5 (#23) via per-family adapters.
- **WS3 ModelAdapter** (#38): server-side chat routing + template
  policy.
- **Vision-encoder cache** keyed by SHA-256 of image bytes on
  `Qwen25VLForConditionalGeneration` and the existing Gemma 4 path,
  so same-image follow-ups skip the vision tower entirely (#49).
- **Prefix KV cache** for the Qwen 2.5-VL runtime (#49): a full
  prompt hit restores per-layer K/V, truncates to L-1, and forwards
  only the last token. Guards: `mediaHash` makes the key
  image-aware so a different image misses safely; `<|image_pad|>`
  and `<|video_pad|>` last tokens fall through to a full prefill;
  layer-count mismatch rejects partial entries.
- **`LoadedModel.prefillForward`** (#50): an optional closure each
  family's loader sets to call the model with `lastTokenOnly: true`.
  The engine prefers it on prefill across every dense family
  (Llama, Qwen, Qwen 3 MoE, Mistral, Phi, Gemma, Gemma 4, GLM); the
  speculative-decoding draft prefill also uses it (#51).

### Changed

- **WS5 perf Phase 1 + Phase 2** (#48): five accuracy-preserving
  optimizations in the Qwen 2.5-VL forward (last-token-only LM
  head, host-token-ids skip of the mid-forward GPU->host sync,
  Conv3d->matmul patch embed, `fusedSwiGLU` in the VL MLPs, mRoPE
  constant precompute), plus `MLX.compile` of the 32 vision blocks,
  a 2-deep `asyncEval` decode pipeline mirroring
  `InferenceEngine.swift:769-781`, and an mRoPE cos/sin hoist that
  removes 35 redundant per-layer rebuilds.
- **`KrillKernels.fusedSwiGLU`** kernel: dropped the hardcoded
  `half(...)` cast on the output (#48); Metal's implicit conversion
  now handles fp16, bf16, and fp32 buffers correctly.
- **Speculative decoding verification batched** into one argmax
  (#41); strict 1.5x decode gate honestly demoted to advisory under
  strict on M-series (#42, #43) since it is empirically /
  structurally unreachable, not a code fix.
- **WS7 cross-encoder reranker** forward batched (#44).

### Fixed

- **VL `/api/chat` telemetry** (#47): `eval_count` /
  `prompt_eval_count` no longer report 0 due to a stats-publish /
  terminal-yield race. Streaming and non-streaming paths now agree
  on the token count.
- **WS7 specialized model rejection** (#40): ASR / TTS / diffusion /
  video / OCR are detected and explicitly rejected (with a clear
  error message) rather than silently failing.

### Performance vs Ollama (median of 5 warm runs)

| family | Krill | Ollama | ratio |
| --- | ---: | ---: | --- |
| Qwen 2.5-VL 3B (224x224 image) | 28 ms | 77 ms | 0.36x (2.75x faster) |
| Llama 3.2 3B (text) | 343 ms | 399 ms | 0.86x (14 percent faster) |
| Qwen 2.5 3B (text) | 177 ms | 202 ms | 0.88x (12 percent faster) |

Cold-path Qwen 2.5-VL (first request on a distinct image) is still
~265 ms - the warm-bench Ollama spec is what the WS5 handoff
specified, and llama.cpp also caches KV state across same-prompt
requests by default. The cold-path lever (custom Metal kernels for
Q4_K matmul, windowed-attention compute reduction) is follow-up
work tracked against the WS5 plan's "next hotspots" list.

## [0.2.0] - 2026 (prior release)

Initial public release with Apple branding (Sourav Singh /
Sourav AI Labs). Established Llama / Qwen / Mistral / Phi / Gemma
families on a Swift+MLX backend with an Ollama-compatible API
surface; Homebrew formula at `srvsngh99/Krill`. See the v0.2.0
tag for details.
