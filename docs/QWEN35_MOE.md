# Qwen3.5 MoE

The `qwen3_5_moe` family serves native text generation and XML tool calls. The
`ornith-1.5-35b` alias pulls the publisher's 4-bit Ornith-1.5-35B-A3B
checkpoint. It has a 262,144-token context and takes about 19.5 GB on disk.
[Published checkpoint](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit)

Ornith has 40 layers with full attention every fourth layer. Generation updates
the per-layer KV caches and the GatedDeltaNet convolution and recurrent states.
Each layer routes to 8 of 256 experts and adds a sigmoid-gated shared expert.
The MLX checkpoint packs the routed experts as stacked `switch_mlp`
projections, with 8-bit quantization for the router and shared expert gate.
The loader also accepts raw fused expert tensors and converts their layout.
It reads the text decoder from checkpoints that include vision metadata.

Single-shot chat uses the closed thinking scaffold by default. Set
`KRILL_ENABLE_THINKING=1` to open it. The coding agent sends tool schemas in
the system turn, reads `<tool_call><function=…>` calls, and groups consecutive
tool results into one ChatML user turn.

## Verification

Use the debug build from the worktree. Set `MODEL_DIR` to the directory printed
by `krill pull` or to an existing copy of the same checkpoint. Set
`MLX_LM_PYTHON` to a Python interpreter with `mlx-lm==0.32.2` installed.

```sh
make build
export KRILL_BIN="$(swift build --show-bin-path)/krill"
"$KRILL_BIN" pull ornith-1.5-35b
export MODEL_DIR=/path/to/Ornith-1.5-35B-A3B-MLX-4bit
export MLX_LM_PYTHON=/path/to/mlx-lm-venv/bin/python

KRILL_NO_AUTO_DAEMON=1 KRILL_ENABLE_THINKING=0 \
  "$KRILL_BIN" run "$MODEL_DIR" 'Reply with the capital of France.' --temp 0 --max-tokens 1
KRILL_NO_AUTO_DAEMON=1 KRILL_ENABLE_THINKING=0 \
  "$KRILL_BIN" run "$MODEL_DIR" 'Reply with the capital of France.' --temp 0 --max-tokens 24
```

Generate the reference prompt IDs and greedy token IDs with mlx-lm, then compare
them with the native tokenizer and cached Swift decoder.

```sh
export KRILL_QWEN35_MOE_MODEL_DIR="$MODEL_DIR"
export KRILL_QWEN35_MOE_REFERENCE="$(mktemp)"
"$MLX_LM_PYTHON" - <<'PY'
import json
import os
from mlx_lm import load, stream_generate

model, tokenizer = load(os.environ["KRILL_QWEN35_MOE_MODEL_DIR"])
prompt = "Reply with the capital of France."
ids = tokenizer.apply_chat_template(
    [{"role": "user", "content": prompt}], tokenize=True,
    add_generation_prompt=True, enable_thinking=False,
)
generated = [step.token for step in stream_generate(model, tokenizer, ids, max_tokens=16)]
with open(os.environ["KRILL_QWEN35_MOE_REFERENCE"], "w") as output:
    json.dump(dict(prompt=prompt, promptIDs=ids, generatedIDs=generated), output)
PY
swift build --build-tests
make metallib CONFIGURATION=debug
swift test --skip-build --filter Qwen35MoEModelTests/testOfficialCheckpointGreedyParity
```

From the repository root, check that the agent reports a `read_file` call and
then answers from its result.

```sh
"$KRILL_BIN" code "$MODEL_DIR" \
  'Use read_file on VERSION, then report the exact version from the file.' \
  --plan --no-bash --classic --max-iterations 3 --max-tokens 512
```
