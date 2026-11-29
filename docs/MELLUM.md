# Mellum2.1 Thinking

Krill runs JetBrains Mellum2.1-12B-A2.5B-Thinking (`model_type: mellum`)
natively on MLX. The model has 12.1B parameters, with 8 of 64 experts active
per token (2.5B active), and a 131,072-token context. Its 28 layers use
full attention with YaRN every fourth layer and 1,024-token sliding attention
with ordinary RoPE otherwise. Decode keeps full-history KV caches on the full
layers and rotating KV caches on the sliding layers.

The loader accepts mlx-lm's stacked `mlp.switch_mlp` expert tensors, including
packed checkpoints with per-module quantization overrides. The published
[mlx-community 6-bit checkpoint](https://huggingface.co/mlx-community/Mellum2.1-12B-A2.5B-Thinking-6bit?library=mlx)
uses 8-bit routers. No official or mlx-community 4-bit build for Mellum2.1 Thinking was found.
The loader also stacks the original safetensors expert
weights in expert order. Mellum support is experimental.

The ChatML template enables thinking by default. Set `KRILL_ENABLE_THINKING=0`
to prefill the empty thinking block. Tool calls carry JSON inside
`<tool_call>` tags. Krill groups consecutive tool results into a single user
turn using `<tool_response>` tags.

## Run and verify

Point `MELLUM_CHECKPOINT` to the same local MLX checkpoint for both runtimes.
Download the published 6-bit checkpoint with `hf`.

```sh
export MELLUM_CHECKPOINT="$PWD/.build/mellum-6bit"
hf download mlx-community/Mellum2.1-12B-A2.5B-Thinking-6bit --local-dir "$MELLUM_CHECKPOINT"
```

```sh
make build
export KRILL_BIN="$(swift build --show-bin-path)/krill"
export KRILL_ENABLE_THINKING=0
"$KRILL_BIN" run "$MELLUM_CHECKPOINT" "What is 2 + 2?" --temp 0 --max-tokens 1
"$KRILL_BIN" run "$MELLUM_CHECKPOINT" "Reply with the result of 2 + 2." --temp 0 --max-tokens 32
"$KRILL_BIN" code "$MELLUM_CHECKPOINT" \
  "Use read_file to read VERSION and report the exact version." --plan --classic --no-bash --max-tokens 512
```

Run parity in an environment with mlx-lm 0.32.2. The test checks prompt IDs,
argmax, maximum absolute logit difference, and cosine similarity at the final
prefill token and the first cached decode step. The reference records mlx-lm's
own difference at those positions between a full-sequence forward and a
token-by-token cached forward on the same checkpoint.

```sh
export MELLUM_REFERENCE="$PWD/.build/mellum-reference.safetensors"
mkdir -p .build
python tools/verify_mellum_parity.py "$MELLUM_CHECKPOINT" "$MELLUM_REFERENCE"
swift build --build-tests
make metallib REQUIRE_METALLIB=1
swift test --skip-build --filter 'MellumModelTests/testRealCheckpointParity'
```
