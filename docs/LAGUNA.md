# Poolside Laguna-XS.2

Krill runs Laguna natively in Swift and MLX. The `laguna-xs.2` alias pulls the published [MLX Community 4-bit checkpoint](https://huggingface.co/mlx-community/Laguna-XS.2-4bit). It has 33B parameters with about 3B active per token. The alias checkpoint declares a 131,072-token context and uses about 18.8 GB on disk. The original Poolside config declares 262,144 tokens.

Laguna uses per-head Q/K RMSNorm and softplus attention gates. Full-attention layers use partial YaRN RoPE and retain the full KV history. Sliding-attention layers use full RoPE and retain a 512-token KV window during decode. The first block uses a dense SwiGLU MLP. Each later block combines eight sigmoid-routed experts with a shared expert. The MLX checkpoint packs expert matrices under `mlp.switch_mlp`, keeps router projections at 8-bit, and stores the routing correction in bfloat16. Routing scores and normalization use float32.

The chat prompt opens thinking by default, following the original generation config. Set `KRILL_ENABLE_THINKING=0` to close the reasoning block at the start of generation. The coding harness supplies schemas in `<available_tools>`, parses Poolside's `<tool_call>` blocks with `<arg_key>` and `<arg_value>` pairs, and feeds back observations in `<tool_response>` turns.

## Local verification

Run from the repository root with the release checkpoint available locally and enough memory for the weights and cache. Set `KRILL_LAGUNA_MODEL_DIR` to the checkpoint directory and `MLX_LM_PYTHON` to a Python executable with mlx-lm 0.32.2 and MLX 0.32.5. This MLX version supports the quantized expert gather used by the reference.

```sh
make build
swift test --filter Laguna
krill_bin="$(swift build --show-bin-path)/krill"
"$krill_bin" bench "$KRILL_LAGUNA_MODEL_DIR" --prompt-len 520 --gen-len 2 --runs 1 --warmup 0
KRILL_ENABLE_THINKING=0 "$krill_bin" run "$KRILL_LAGUNA_MODEL_DIR" 'What is 2 + 2? Reply with only the number.' --temp 0 --max-tokens 32
KRILL_ENABLE_THINKING=0 "$krill_bin" code "$KRILL_LAGUNA_MODEL_DIR" 'Use read_file to read VERSION and report its contents.' --classic --plan --no-bash --max-iterations 3 --max-tokens 512
```

The parity check loads Krill and mlx-lm sequentially. It compares every prompt token ID and the complete greedy continuation, with thinking disabled in both engines.

```sh
"$MLX_LM_PYTHON" tools/verify_laguna_parity.py "$KRILL_LAGUNA_MODEL_DIR" --krill "$krill_bin"
```

For the coding check, look for a `read_file` invocation on `VERSION`, followed by the file contents in the final answer.
