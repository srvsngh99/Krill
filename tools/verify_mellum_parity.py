"""Write a Mellum parity reference using mlx-lm 0.32.2 and a local checkpoint."""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("reference", help="Output safetensors file")
    args = parser.parse_args()

    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    model, tokenizer = load(args.checkpoint)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is 2 + 2?"}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    cache = make_prompt_cache(model)
    prefill = model(mx.array([tokens]), cache=cache)[0, -1].astype(mx.float32)
    next_token = mx.argmax(prefill).item()
    decode = model(mx.array([[next_token]]), cache=cache)[0, -1].astype(mx.float32)
    mx.eval(decode)
    sequence = tokens + [next_token]

    full = model(mx.array([sequence]))[0, -2:].astype(mx.float32)
    mx.eval(full)
    cache = make_prompt_cache(model)
    incremental = []
    for index, token in enumerate(sequence):
        logits = model(mx.array([[token]]), cache=cache)[0, -1].astype(mx.float32)
        mx.eval(logits)
        if index >= len(sequence) - 2:
            incremental.append(logits)

    arrays = {"tokens": mx.array(tokens), "prefill": prefill, "decode": decode}
    for stage, batched, step in zip(("prefill", "decode"), full, incremental):
        max_abs = mx.max(mx.abs(batched - step)).item()
        cosine = min(1.0, ((batched * step).sum() / mx.sqrt(
            (batched * batched).sum() * (step * step).sum()
        )).item())
        arrays[f"{stage}_floor"] = mx.array([max_abs, cosine], dtype=mx.float32)
        print(f"mlx-lm {stage} floor: max abs diff {max_abs:.8g}, cosine {cosine:.8g}")

    mx.save_safetensors(args.reference, arrays)


if __name__ == "__main__":
    main()
