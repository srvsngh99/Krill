"""Compare Krill and mlx-lm 0.32.2 on the same local Laguna checkpoint."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--krill", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    prompt = "What is the capital of France? Reply with only the city."
    native = subprocess.run(
        [args.krill.resolve(), "run", checkpoint, prompt, "--temp", "0", "--max-tokens", "32"],
        env={**os.environ, "KRILL_DEBUG_PROMPT": "1", "KRILL_ENABLE_THINKING": "0", "NO_COLOR": "1"},
        capture_output=True, text=True, check=True,
    )
    ids = re.search(r"^\[krill-debug\] prompt ids=(\[.*\])$", native.stderr, re.MULTILINE)
    answer = re.search(r" ready in [\d.]+s\.\n\n(.*?)\n---\nprompt:", native.stdout, re.DOTALL)
    if not ids or not answer:
        raise SystemExit("Krill returned no prompt IDs or no generation statistics.")

    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(str(checkpoint))
    reference_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], enable_thinking=False, add_generation_prompt=True
    )
    if json.loads(ids.group(1)) != reference_ids:
        raise SystemExit("Prompt token IDs differ.")
    reference = generate(model, tokenizer, prompt=reference_ids, max_tokens=32, sampler=make_sampler(temp=0))
    if answer.group(1) != reference:
        raise SystemExit(f"Greedy continuation differs.\nKrill {answer.group(1)!r}\nmlx-lm {reference!r}")
    print(f"Matched {len(reference_ids)} prompt IDs and greedy continuation {reference!r}.")


if __name__ == "__main__":
    main()
