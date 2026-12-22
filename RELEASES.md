# Krill Releases

A short, human-readable note on **what each release ships** — one blurb per
version. This is the quick "what's new" view; the granular, categorized history
lives in [`CHANGELOG.md`](CHANGELOG.md), and install/usage lives in the
[`README`](README.md). New releases get a brief entry here first.

---

## v0.30.0 - 2026-12-22
**Five new model families, `krill tune`, post-edit syntax checks, and MLX 0.32.4.**
Krill now runs LFM3 (`lfm3-1.7b`), GLM-4.7-Flash (`glm-4.7-flash`), Qwen3.5 MoE (`ornith-1.5-35b`), Laguna-XS.2 (`laguna-xs.2`), and JetBrains Mellum2.1 Thinking (from a local MLX checkpoint) natively, with reasoning controls and tool calling in `krill code` and the server. Reader decision models can now be fine-tuned locally with `krill tune` or `POST /v1/tune`, installing each accepted tune with a before-and-after evaluation report. In `krill code`, file-editing tools now run fast post-edit static syntax checks (JSON, Python, Swift, JS/MJS, standalone Rust) and the agent loop automatically escalates to a single thinking turn after a tool failure. Krill also moves to mlx-swift 0.33.0 (MLX 0.32.4); building from source now requires Swift 6.3 (Xcode 26.4 or later).

## v0.29.0 - 2026-11-26
**Four more decision models, and Ollama's System One API.**
Krill now runs Amber 0.4B v2, GLiDE 0.4B, DM-JEPA 1.1 and Espresso 380M natively, alongside its own decision model. Install one with `krill pull` (for example `krill pull MLukauskas/amber-0.4b-v2`) and use it with `krill decide`, `POST /v1/decide` or `POST /v1/systemone`. `POST /v1/systemone` answers choice, yes / no and score questions with an installed Krill decision model, in the same request and response shape as Ollama's endpoint, so clients built for it work against Krill unchanged. Malformed `keep_alive` values now fall back to the default instead of being half-read.

## v0.28.1 - 2026-11-24
**Pulling a decision model now shows the right next step.**
`krill pull` of a decision model from Hugging Face now ends with a ready-to-run `krill decide` example, shows the model's real precision, and also downloads its `calibration.json`.

## v0.28.0 - 2026-11-16
**Krill can now run decision models.**
A decision model picks one option (or "none of these") or answers yes / no instead of
generating text. `krill decide` runs a model bundle from the command line and `POST /v1/decide`
serves it, with its own keep-alive and idle unload. This is Experimental: there is no model
alias or `krill pull` entry yet. The embedder's ModernBERT encoder also got a fused layer norm
and a finite mask fill, so fp16 padding cannot produce NaN.

## v0.27.6 - 2026-11-15
**Set the reasoning depth once, and agents follow your thinking toggle.**
`krill config set reasoning_effort medium` (`xhigh`, `medium` or `low`) now sets how hard
Qwen3.8-class models think, for `krill serve`, `krill run` and `krill code`. In the
full-screen chat, `/effort` changes it for the session and tells you when the loaded model
ignores it. A per-request value or `KRILL_REASONING_EFFORT` still wins. Agent mode,
`/research` and `/bg` now follow a `/think` or Ctrl-T toggle and the `/effort` level made
in the session; without a toggle they keep answering without a reasoning pass, as before.

## v0.27.5 - 2026-11-12
**Plan mode can read with the shell, and Ctrl-C works the same everywhere.**
Plan and adaptive mode now run shell commands that only read, such as
`find . -name '*.swift' | wc -l` or `git log --oneline -5`. Anything that could write,
run another program or expand (`>`, `;`, `$(...)`, `sed`, `find -exec`) is still denied,
and the denial says why. In `krill code <task>`, Ctrl-C now cancels a local run the same
way it does with a hosted provider, a second press exits at once, and a running `bash`
command is stopped instead of finishing first. With `--provider codex`, your global Codex
AGENTS.md no longer reaches Krill's calls, and your sign-in keeps working. A running
server now survives `brew upgrade krill` until its automatic restart; the upgrade after
this one is the first to benefit, because the server being upgraded must already have
the fix.

## v0.27.4 - 2026-11-11
**Agents remember their plans.**
An agent's final answer was never kept in the history its next turn sees, so a plan made
in plan mode was gone by the time you asked the agent to carry it out. That affected
`krill code`, background agents and the server's agent sessions. In the full-screen TUI,
agent mode and plain chat now share one history, so switching `/agent` off or on no longer
loses the conversation, and the "Agent mode OFF" note says chat has no tools and that
Shift+Tab in agent mode is how to allow edits.

## v0.27.3 - 2026-10-28
**GPU shaders are built for macOS 14 and later, and `krill code --provider codex` is sturdier.**
The shader library is now built for macOS 14 and later; the v0.27.2 library targeted
macOS 26.4, so GPU inference could fail on older macOS. With Codex as the provider, Ctrl-C
stops the Codex process instead of leaving it running, a Codex failure ends the run with
an error and a non-zero exit instead of printing as the answer, and your own Codex config,
skills and hooks stay out of Krill's calls. `read_file` no longer adds a phantom last line
that broke the next edit, piped output shows progress as it happens, skipped repeat calls
show as notes and no longer use up the tool budget, and `web_fetch` keeps the page title.
Krill also builds with Xcode 27.

## v0.27.2 - 2026-10-27
**`krill code` finishes the fix-and-retest loop.** When the agent fixes a bug and re-runs
the test, the re-run now goes through, even in the same turn as the edit; before, the
session could stop silently right after the fix. A model that really loops is still
stopped, with a note that says why. `krill code --plan` without a terminal now returns a
plan instead of an unknown-tool error. Both fixes apply to local models and to
`--provider codex`.

---

## v0.27.1 - 2026-10-22
**Neural Engine packages you can just download.** The faster Neural Engine versions of
the embedders and bge-reranker-base are now published, so `krill pull bge-base-en-ane-fp16`
replaces building them yourself (EmbeddingGemma 2 is `embeddinggemma-2-ane-lin8`). Pull the
normal model too, set `embed_device = "ane"`, and queries run on the Neural Engine. Building
a package with `make ane-package` still works.

---

## v0.27.0 - 2026-10-22
**Faster embeddings, local logs, and upgrades that apply themselves.** Most embedders
and the bge-reranker-base reranker can now run on the Neural Engine with the same
`embed_device` setting. For bge-base a query drops from 8.9 to 2.6 ms and the server's
peak memory from about 1 GB to 34 MB. Krill now keeps logs on your Mac and nowhere else:
`krill logs`, `krill doctor` and `krill bug-report` read them, and nothing is ever sent
anywhere. After `brew upgrade`, a running service switches to the new version by itself
once it is idle. Upgrading from 0.26.x to 0.27.0 needs one manual service restart,
because the old version has no watcher.

---

## v0.26.1 - 2026-10-22
**Krill says what it is.** It is a local LLM engine and a coding agent in one
Mac-native binary, and now `krill --help`, the startup banner, the Homebrew
description and caveats, and the installer all say so, with the four ways in:
run a model, give it work (`krill code`), serve it, or lend it to Claude Code or
Codex (`krill launch`). Messaging only; nothing about how Krill runs changed.

---

## v0.26.0 - 2026-10-22
**Embeddings on the Neural Engine, one setting away.** New `embed_device = "gpu" |
"ane" | "auto"` (also `KRILL_EMBED_DEVICE` and a per-request `device` field) picks
where EmbeddingGemma 2 text embeddings run. On the Neural Engine a query takes about
4 ms instead of 14 ms, uses about 6 mJ instead of 80 mJ, and the server peaks at
about 160 MB and rests near 50 MB, with vectors matching full precision (cosine
0.9993). Long inputs, images, audio and video go to the GPU automatically, and the
full-precision `embeddinggemma-2` build is never moved by the setting. Build the
package once with `make ane-package` (see docs/ANE_EMBEDDER.md); the default stays
`gpu`. Also fixed: `krill serve` now stops cleanly on SIGTERM/SIGINT (in-flight
requests get up to 3 s) instead of ignoring them.

---

## v0.25.2 - 2026-10-21
**Embedding servers rest light and stay under 1 GB.** Embedding and reranker
models now unload after the idle keep-alive (default 5 minutes, same
`keep_alive` / `KRILL_KEEP_ALIVE` as chat), so a resting server drops to about
55 MB; the next request reloads in under a second. Requests are split into
bounded sub-batches, long inputs run attention in blocks, and the image and
audio towers unload on their own: the quantized EmbeddingGemma 2 builds now
peak under 800 MB for bulk indexing (was 1.5-3 GB) and an 8,192-token input
peaks at 1.2 GB instead of 5 GB. New `max_length` (or `options.num_ctx`) and
`KRILL_EMBED_MAX_TOKENS` cap input length. The full-precision build indexes
faster (29 passages/s, was 26) at half the memory. Vectors are unchanged.

---

## v0.25.1 - 2026-10-20
**Embedding servers stay small.** Embedding and reranker servers no longer grow
memory with every new input shape (17 GB down to under 1 GB in testing), and
EmbeddingGemma 2 video no longer returns HTTP 400 on non-square-pixel clips.

---

## v0.25.0 - 2026-10-08
**Embeddings that see, hear and fit.** EmbeddingGemma 2 now runs natively in
Krill for text, images, audio and video, and comes in nine ready-made
quantized builds from 1.0 GB down to 0.44 GB (`krill pull embeddinggemma-2-8bit`,
`-6bit`, `-5bit`, `-4bit-dyn`, `-nvfp4` and more), each measured against
Google's reference so you can pick the size you can afford. Chat gains
`logprobs` and `top_logprobs` on the OpenAI and Ollama endpoints (including
streaming, tool calls and legacy `/v1/completions` with `echo`), a per-request
switch to turn a model's thinking on or off, and a new `qwen3.5-4b` shortcut.
Also fixed: `KRILL_MODELS_DIR` (or `models_dir` in config) is now honoured by
every command, not just `krill serve`, so `pull`, `run`, `list` and `rm` all
use the same folder.

---

## v0.24.0 - 2026-09-20
**Ternary-Bonsai-2-27B runs natively now.** Prism ML's from-scratch ternary
requant of Qwen3.8-27B needed no new architecture: it's the same GatedDeltaNet
hybrid decoder Krill already runs for Ornith, Qwythos and Qwen3.8-27B, just
with 402 weight matrices carrying a blockwise Hadamard rotation folded into
the 2-bit quantization. Krill undoes that rotation on activations at inference
time, so the checkpoint loads correctly instead of silently wrong. `krill pull
bonsai-2-27b` and you have 27B-class reasoning quality at 8.6 GB on disk.
Text-only for now: the pack ships a vision tower, but nothing in Krill drives
it yet.

---

## v0.23.0 — 2026-08-29
**A shell, in the chat.** Type `!git status` at the prompt and it runs — right
there, in the session's working directory. The output lands in the transcript
and rides along with your next message, so you can show the model what happened
instead of describing it. No more switching windows and pasting.

`!!` is the private form: same run, same output on screen, but the model never
sees it. Handy when the command's output is noisy, irrelevant, or yours alone.
Which behaviour the single bang gets is up to you — `shell_output_to_model` in
`~/.krill/config.toml`, and `/config shell_output_to_model=false` retargets the
running session, not just the next one.

The output is banked rather than posted as a turn of its own: your message
bubble still shows only what you typed, and Krill tells you when something is
waiting to ride along. Stack up several runs before you write the message if
you like. `\!` sends a message that really starts with an exclamation mark.

Shell escapes are a human action, so they are not leashed by the agent's
permission level — `plan` mode restrains the model, not you. In the classic
line REPL they only work on a real terminal, so piping a file into `krill run`
can never execute a line inside it.

One fix worth calling out: the agent's `bash` tool used to hand its child
Krill's own stdin. An `ssh`, a `git commit` with no `-m`, or a bare `read`
would quietly compete with the TUI for your keystrokes. Commands now get
`/dev/null` and an immediate end-of-input instead.

---

## v0.22.0 — 2026-08-24
**The agent can ask you things now.** Give it an ambiguous task and instead of
guessing it asks — one question, a few concrete options, answered with a
keypress in the TUI, a tap on your phone, or a number on the CLI. It works in
every permission posture, because building the right thing matters more than
never being interrupted.

Plan mode also gained an exit. When the plan is ready the agent asks to start
implementing, and you choose how much leash to hand over: apply edits
automatically, confirm each one, or keep planning. It can never grant itself
unattended shell access — that stays a deliberate Shift+Tab.

New **`adaptive`** posture for when you don't want to be asked at all: the agent
starts read-only, writes its plan, then switches itself to editing when it is
ready. Shell commands still prompt, so the dangerous half stays leashed. The
footer tells you which phase it is in.

The TUI caught up too — a sidebar with live task progress, real context usage,
and session totals; and file edits now render as proper unified diffs with line
numbers instead of an escaped one-line blob. Plus a fix worth calling out: the
footer's context meter was showing only the window size, never what you had
actually used. `brew upgrade krill`.

---

## v0.21.0 — 2026-08-22
**Krill code, from your phone.** `krill serve` now hosts the agent — the same
loop, tools and permission postures as `krill code` — and serves a web app at
**`/ui`** that ships inside the binary. Open it from any browser on the LAN or
over Tailscale, add it to your iPhone home screen, pick a repo, and drive a
coding session: live transcript, collapsible tool calls, and approval prompts
you answer with a tap. Sessions survive the phone disconnecting (the event
stream replays on reconnect), each session works inside its own workspace, and
agent turns share the GPU queue with ordinary API requests instead of blocking
them. `brew upgrade krill`, then `KRILL_API_KEY=… krill serve --host 0.0.0.0`.
Also in this release: `glob` and `grep` results lead with a match count, so
"how many files match" is read off the tool instead of tallied by the model.

---

## v0.20.0 — 2026-08-16
**Qwen3.8-27B, for free.** Qwen's new 27B vision-language flagship is built on
the Qwen3.5 architecture and ships as `model_type: "qwen3_5"` — the same hybrid
decoder Krill already runs natively for Ornith and Qwythos, just scaled to 64
layers. So it needed no new architecture code: `krill pull qwen3.8-27b` and the
existing Swift runtime serves it, text and images, at 9.3 tok/s on a 24 GB Mac.
Along the way this release fixes a config-reading bug that had been correct only
by luck — transformers 5.x moved `rope_theta` into a nested object, and Krill's
fallback default happened to match it, so a future checkpoint with a different
value would have loaded silently wrong. Also new: `KRILL_REASONING_EFFORT` to
dial Qwen3.8's thinking depth between `low`, `medium` and `xhigh`.

---

## v0.19.0 — 2026-08-12
**Your images were upside down.** Krill flipped every image it decoded, in
Gemma 4, LLaVA, Qwen 2.5-VL and Llama 3.2 Vision — a `CGBitmapContext` stores
its buffer top-row-first, but four decoders read it back bottom-first. Because
a flip preserves shape and colour, it never looked like a bug; it looked like
models being bad at "above" and "below". Fixed, and pinned by a gate over all
seven decoders. This release also lands **native Muse Glimmer 30B** (text and
vision, no Python in the inference path), a new **`krill perplexity`** command
that measures what a quantization costs you in quality, and a repaired
`krill bench` — it had been benchmarking a code path the server never runs.

## v0.18.0 — 2026-08-05
**Krill opens as an agent now.** Bare `krill` lands in the full-screen agent
TUI — tools on, read-only `plan` permissions until you raise them — with a new
toolset (`now`, `todo`, and a native `repo_map` that hands even small models an
accurate map of your codebase), the Krill.md loop (`/init` writes it, every
session reads it), and ambient context so the model knows the date, directory,
and machine without burning a turn. `web_search` now degrades to keyless
DuckDuckGo instead of failing when a backend is missing. The TUI got a full
polish pass: live status above the input box, collapsible tool output
(`ctrl+o`), live tok/s in the footer, aligned columns, branded ember loading,
and a session receipt on exit. Under the hood, the server hardening line
shipped: bearer auth for remote serving, transactional model pulls with
rollback, and digest-verified installs and self-updates.

## v0.17.0 — 2026-07-28
**Sampling was broken for every model at any temperature above zero.** The
sampler handed `MLXRandom.categorical` probabilities where it expects logits, so
it softmaxed an already-softmaxed distribution — flattening it toward uniform and
giving tokens the filters had *rejected* the same weight as the model's top
choice. Greedy decoding never touches that path, which is why `--temp 0` always
looked right and the bug shipped. If you ever set a temperature and got fluent
nonsense, this was why.

Two more things that only show up when you stream one token at a time: a
trailing `Strip` decoder ate the leading space of every token on SentencePiece
models (`ThecapitalofFranceisParis.`), and byte-fallback newlines were dropped
entirely, flattening markdown lists onto one line. Mistral was affected too.

Also adds native support for **Nanbeige 4.2 3B** — a *looped* transformer that
runs its 22 blocks twice over the same weights, giving 44 effective layers from
3B parameters' worth of memory. It holds 44 KV caches rather than 22, applies its
final norm at the end of every loop, and decouples `head_dim` from `hidden_size`.
llama.cpp cannot load the architecture at all and mlx-lm has no port, so Krill's
runtime is gated against the authors' own PyTorch code — and beats it 3.9x on
decode at a fifth of the memory. Ships as nvfp4 (2.26 GB from 8.3 GB):
`krill pull nanbeige-4.2-3b`. Apache 2.0, built on `Nanbeige/Nanbeige4.2-3B` —
credit to the Nanbeige team at BOSS Zhipin.

One usability note that came with it: a reasoning model can spend an entire
512-token budget inside a hidden `<think>` block and return *nothing*. Single-shot
`krill run` now gives thinking models the same headroom interactive chat already
had.

## v0.16.3 — 2026-07-26
A correctness release, found by installing Krill from scratch and following our
own instructions. **`gemma-4-e2b` — the model the install caveats tell you to
pull first — crashed on its first generation.** 4-bit checkpoints ship the
per-layer projection already quantized; the loader was skipping it, so a dense
layer held a packed tensor and the first matmul trapped. Fixed, and the golden
path (`brew install` → `krill pull gemma-4-e2b` → `krill run gemma-4-e2b`) works
end to end again.

Also: **tool names are now constrained while the model samples them.** A model
trained on another harness's vocabulary used to ask for `Read` where Krill
offers `read_file` and die on its first tool call. A trigger-activated grammar
now makes an unknown tool name unrepresentable rather than something to detect
and repair — at no measurable decode cost. See
[`docs/TOOL_NAME_RESOLUTION.md`](docs/TOOL_NAME_RESOLUTION.md).

Plus a quieter CLI: diagnostics go to stderr instead of corrupting `krill list |
…`, the one-line installer no longer asks for a password it does not need, and
the pull progress bar reaches 100%.

## v0.16.2 — 2026-07-13
Adds native support for **NVIDIA LocateAnything-3B**, a visual-grounding VLM that
locates anything in an image as bounding boxes (`<box><x1><y1><x2><y2></box>`,
coords 0–1000). It's a new native Swift+MLX runtime: the **MoonViT** (Kimi-VL)
native-resolution vision tower + a 2-layer connector + a **Qwen2.5-3B** text
decoder, with the vision path logit-parity-verified against the NVIDIA reference.
Ships as a mixed-precision **nvfp4** build (~3.1 GB, grounding-parity with bf16,
~50 tok/s) at `srv-sngh/LocateAnything-3B-mlx-nvfp4` under the NVIDIA License
(non-commercial). `krill pull locateanything-3b`, then
`krill run locateanything-3b "Locate the red car." --image street.jpg`.
Built on `nvidia/LocateAnything-3B` — credit to the original authors.

## v0.16.1 — 2026-07-01
Adds the **`qwythos-9b-nvfp4`** model — the `empero-ai/Qwythos-9B-Claude-Mythos-5-1M`
fine-tune in Krill's mixed-precision **nvfp4** format. It's a Qwen3.5-class hybrid
(GatedDeltaNet linear-attention + full attention), the same architecture as
Ornith-9B, so it runs on Krill's existing **native `.qwen35` text decoder** (vision
deferred to mlx_vlm) — no new runtime. The build is g16 nvfp4 with `down_proj`/`o_proj`
protected at 8-bit affine and the vision tower preserved (~6.4 GB), published at
`srv-sngh/Qwythos-9B-Claude-Mythos-5-1M-mlx-nvfp4`. `krill pull qwythos-9b-nvfp4`.
Built on `empero-ai/Qwythos-9B-Claude-Mythos-5-1M` (Apache-2.0) — credit to the original authors.

## v0.16.0 — 2026-06-30
Adds a **native Swift + MLX runtime for Unlimited-OCR (DeepSeek-OCR)** —
`krill run unlimited-ocr --image <page> "document parsing."` parses documents and
images to grounded text **natively on Apple Silicon**: no Python, no
`trust_remote_code`. It's a DeepSeek-MoE language backbone + the native
**DeepEncoder** vision tower (SAM-ViT-B + CLIP-L + projector), with the vision
features spliced at the `<image>` block before the LM. Every stage is
parity-validated against the HF reference, and it reads real multi-line invoices
(titles, line-item tables, totals) correctly.

Ships as a **2.2 GB mixed-precision Krill blob** (`srv-sngh/Unlimited-OCR-mixed-nvfp4`,
from the 6.67 GB bf16 source): MoE experts at **nvfp4**, attention / FFN / embed /
lm_head / vision tower at 8-bit affine. nvfp4 expert support is an *additive*
mode on the shared switched-expert runtime, so every other MoE family is
unchanged. Serves the parity-validated **base view** (full pages, including wide
layouts); gundam tiling for very dense scans is a tracked follow-up. Built on
`baidu/Unlimited-OCR` (MIT) — credit to the original authors.

## v0.15.0 — 2026-06-28
**Web search works out of the box.** `web_search` (and `DeepResearch` /
`POST /research`) now ships a keyless **DuckDuckGo** backend as the default
(`search_backend = auto`) — a fresh install can search the web with no setup.
For reliable, rate-limit-free results, opt into a **BYOK** backend: **Brave** or
**Tavily** (both free tiers), or self-hosted **SearXNG**. API keys are redacted
in `/config`. Also surfaces DuckDuckGo rate-limiting instead of returning silent
empty results, and fixes Ornith-9B (qwen3_5) looping on multi-turn/agentic turns
by degrading an unrenderable chat template to ChatML rather than Llama-3.

## v0.14.0 — 2026-06-27
Adds a **native Swift + MLX runtime for Ornith-1.0-9B** (`krill run ornith-9b`) —
a Qwen3.5-class hybrid (GatedDeltaNet linear-attention/SSM layers interleaved
with full softmax-attention), ported from scratch and verified to match mlx_vlm
token-for-token. Text is served natively; the vision tower runs via mlx_vlm for
now. Quant published at `srv-sngh/Ornith-1.0-9B-4bit` (int4; nvfp4 to follow in
v0.14.1). Credit to the original creators, `deepreinforce-ai/Ornith-1.0-9B`.

Also ships **`krill update`** — a self-update command that checks the latest
release, semver-compares the running `KrillVersion`, and re-runs the installer
(Homebrew installs are redirected to `brew upgrade`).

## v0.13.0 — 2026-06-25
Adds the **`gemma-4-12b-agentic`** model — the Gemma-4-12B *agentic* fine-tune in
Krill's mixed-NVFP4 format, runnable with `krill pull gemma-4-12b-agentic`. It's
uniquely Krill-loadable (gemma4_unified + mixed-NVFP4; not GGUF/transformers).
Benchmarks and card on Hugging Face (`srv-sngh/…-agentic-…-v2-nvfp4`).

## v0.12.0 — 2026-06-25
Completed the **KrillLM → Krill** rename across every surface (tap is now
`srvsngh99/krill`, artifacts `krill-<version>`, `~/.krillm` → `~/.krill`
migration kept). Added a one-line `curl | sh` installer and a unified
chat + agent TUI (`/agent` toggles tools, `Shift+Tab` cycles permission posture).

## v0.10.0 — 2026-06-19
Native Swift+MLX **GLM-4-0414 / GLM-Z1** runtime.

## v0.9.0 — 2026-06-17
Earlier 0.9.x line. See `CHANGELOG.md` for details.

## v0.8.0 — 2026-06-17
Earlier 0.8.x line. See `CHANGELOG.md` for details.
