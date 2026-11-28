# Liquid AI LFM3

Krill runs the official `LiquidAI/LFM3-1.7B-MLX-4bit` text checkpoint with Swift and MLX. Pull it with `krill pull lfm3-1.7b`, or give `krill run` or `krill code` the path to a local checkpoint.

LFM3-1.7B mixes gated causal convolutions, full attention, and sliding-window attention across 24 layers. Each convolution retains six previous inputs for its width-seven kernel. Sliding layers retain a 256-token KV window during decode, while full attention retains the full history. The checkpoint declares a 262,144-token context. Krill uses serial generation and prefills each request because the convolution state cannot be restored from a KV snapshot.

The native ChatML template starts assistant turns with thinking enabled. Set `KRILL_ENABLE_THINKING=0` for CLI generation, or send `chat_template_kwargs.enable_thinking: false` with an OpenAI chat request. Krill renders tool schemas inside `<tools>`, parses the model's `<tool_call><function=…><parameter=…>` format, and feeds back results in `tool` turns. The harness provides tool schemas eagerly. Liquid AI's deferred tool search requires a separate search integration.

## Local checks

Build the binary and its Metal shaders with `make build`. Set `KRILL_LFM3_MODEL_DIR` to the downloaded checkpoint directory before running these commands.

```sh
swift test --filter LFM3
memq run --need 4 -- .build/debug/krill bench "$KRILL_LFM3_MODEL_DIR" --prompt-len 300 --gen-len 2 --runs 1 --warmup 0
KRILL_ENABLE_THINKING=0 memq run --need 4 -- .build/debug/krill run "$KRILL_LFM3_MODEL_DIR" "What is 2 + 2? Reply with only the number." --temperature 0 --max-tokens 32
KRILL_ENABLE_THINKING=0 memq run --need 4 -- .build/debug/krill code "$KRILL_LFM3_MODEL_DIR" "Use read_file to read VERSION and report its contents." --classic --plan --no-bash --max-iterations 3 --max-tokens 512
```
