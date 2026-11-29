# GLM-4.7-Flash

`krill pull glm-4.7-flash` installs the published [MLX Community 4-bit checkpoint](https://huggingface.co/mlx-community/GLM-4.7-Flash-4bit). The `glm4_moe_lite` runtime loads affine-quantized MLX weights and checks tensor names and shapes. Use mlx-lm to convert and affine-quantize a raw Hugging Face snapshot.

GLM-4.7-Flash has a 202,752-token context and 47 layers. Layer 0 has a dense SwiGLU MLP. The remaining layers route to four of 64 experts and add a shared expert. Attention caches one 512-wide latent and one 64-wide rotary key per token per layer. Single-token decode projects the query into that latent space and attends over the cached prefix.

The native chat template opens new assistant turns with `<think>`. Set `KRILL_ENABLE_THINKING=0` for CLI generation, or send `chat_template_kwargs.enable_thinking: false` with an OpenAI chat request. The agent exchanges tool calls using `<tool_call>`, `<arg_key>`, and `<arg_value>`, and returns tool results in `<|observation|>` turns.

## Verification

After `make build`, set `KRILL_GLM47_FLASH_MODEL_DIR` to the local checkpoint directory. The reference generation command uses mlx-lm 0.32.2.

```sh
swift test --filter Glm4MoeLite
.build/debug/krill run "$KRILL_GLM47_FLASH_MODEL_DIR" --classic </dev/null
prompt='List the first four prime numbers, separated by commas.'
KRILL_ENABLE_THINKING=0 .build/debug/krill run "$KRILL_GLM47_FLASH_MODEL_DIR" "$prompt" --temp 0 --max-tokens 32
mlx_lm.generate --model "$KRILL_GLM47_FLASH_MODEL_DIR" --prompt "$prompt" --temp 0 --max-tokens 32 --chat-template-config '{"enable_thinking":false}' --verbose false
KRILL_ENABLE_THINKING=0 .build/debug/krill code "$KRILL_GLM47_FLASH_MODEL_DIR" 'Use read_file to read VERSION and report its contents.' --classic --plan --no-bash --max-iterations 3 --max-tokens 512
```

Compare the two greedy replies and check that the agent executes `read_file` and reports the version from its result.
