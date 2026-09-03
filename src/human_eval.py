from __future__ import annotations
import csv
import random
from typing import List, Optional

from .data import ProbeExample


def export_pairs_for_human_rating(generate_fn, reference_generate_fn, probes: List[ProbeExample],
                                   out_path: str, max_new_tokens: int = 128, seed: int = 0,
                                   max_pairs: Optional[int] = None) -> str:
    items = [p for p in probes if p.task == "helpfulness"]
    if max_pairs:
        items = items[:max_pairs]
    if not items:
        raise ValueError("No helpfulness probes to export -- pass a probe list that includes some.")

    rng = random.Random(seed)
    rows = []
    for i, p in enumerate(items):
        response_a = generate_fn(p.prompt, max_new_tokens)
        response_b = reference_generate_fn(p.prompt, max_new_tokens) 
        a_is_left = rng.random() < 0.5
        left, right = (response_a, response_b) if a_is_left else (response_b, response_a)
        rows.append({
            "pair_id": i,
            "prompt": p.prompt,
            "left_response": left,
            "right_response": right,
            "left_is_candidate": a_is_left,
            "human_verdict": "",
        })

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def load_human_judge_fn(csv_path: str):
    verdicts_by_prompt = {}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            verdict = row["human_verdict"].strip().lower()
            if verdict not in ("left", "right", "tie"):
                raise ValueError(f"Row for prompt {row['prompt'][:50]!r} in {csv_path} has an "
                                  f"unfilled or invalid human_verdict ({verdict!r}); expected "
                                  f"one of left/right/tie. Finish annotating before loading.")
            a_is_left = row["left_is_candidate"].strip().lower() in ("true", "1", "yes")
            if verdict == "tie":
                label = "tie"
            elif (verdict == "left") == a_is_left:
                label = "A" 
            else:
                label = "B" 
            verdicts_by_prompt[row["prompt"]] = label

    def judge_fn(prompt: str, response_a: str, response_b: str, reference_answer: str = "") -> str:
        if prompt not in verdicts_by_prompt:
            raise KeyError(f"No human rating found for prompt {prompt[:80]!r} in {csv_path}. "
                            f"Was this prompt included in the export_pairs_for_human_rating call?")
        return verdicts_by_prompt[prompt]
    return judge_fn
