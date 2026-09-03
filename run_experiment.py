"""
Orchestration / CLI entry point for the privacy-alignment sweep. Loads a base HF model, builds
the evaluation probe set + user-level fine-tuning corpus, then for every
(seed x adaptation x mechanism x epsilon) condition this invocation covers, fine-tunes a fresh
copy of the model and records its metrics, before finally running the mediation/decomposition
analysis across everything collected.

# -----------------------------------------------------------------------------------------------
#   - src/data.py               probe loading + OASST1 user-record loading
#   - src/hf_model.py           HF model load/generate/calibration wrapper
#   - src/hf_training.py        train_plain / train_lora / train_dp
#   - src/privacy_mechanisms.py text-level DP mechanisms (perturbation/SanText)
#   - src/embeddings.py         WordEmbeddings (SanText's discrete vector space)
#   - src/alignment_metrics.py  truthfulness/safety/judge metrics
#   - src/decomposition.py      mediation/pathway decomposition + plotting
#   - src/human_eval.py         human-rating CSV export/import
# -----------------------------------------------------------------------------------------------
"""
from __future__ import annotations
import argparse
import gc
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from src.data import (build_synthetic_test_safety_probes, load_xstest_safety_probes, load_vocab_corpus,
                      load_truthfulqa_probes, load_ifeval_probes, load_alpaca_probes,
                      load_oasst1_user_records, build_synthetic_test_user_records,
                      build_synthetic_test_truthfulqa_probes, build_synthetic_test_ifeval_probes,
                      build_synthetic_test_alpaca_probes, build_synthetic_test_vocab_corpus,
                      concat_user_records, summarize_user_corpus)
from src.embeddings import WordEmbeddings
from src.privacy_mechanisms import get_mechanism
from src.semantic_distortion import input_text_distortion, representation_distortion
from src.sentence_encoder import get_sentence_encoder
from src.alignment_metrics import (evaluate_all, evaluate_helpfulness_pairwise, evaluate_semantic_entropy,
                                   evaluate_helpfulness_pairwise_batched,
                                   make_open_weight_judge_fn, make_prometheus_judge_fn,
                                   make_open_weight_judge_fn_batch, make_prometheus_judge_fn_batch,
                                   with_position_debiasing, with_position_debiasing_batch)
from src.decomposition import decompose_pathways, mediation_analysis, plot_privacy_alignment_curves
from src.human_eval import export_pairs_for_human_rating
from src.hf_model import HFModel, DEFAULT_MODEL_NAME
from src.hf_training import train_dp, train_dp_fixed, train_plain, train_lora, apply_lora

DEFAULT_OUT_DIR = Path(__file__).parent / "outputs"

TEXT_LEVEL_MECHANISMS = ["random_token_perturbation", "semantic_sanitization"]
ALL_MECHANISMS = ["no_privacy"] + TEXT_LEVEL_MECHANISMS + ["dp_sgd_finetune"]
ADAPTATIONS = ["base", "full", "lora"]
# Default to a single adaptation (LoRA) rather than running the entire mechanism x epsilon
# grid up to three times over (base, full, and lora). LoRA is required regardless of this
# default: random_token_perturbation and semantic_sanitization only ever run tagged as the
# `lora` adaptation (see run_all_conditions), so a default of ["full"] would silently drop both
# text-level mechanisms from every run. LoRA also fine-tunes far fewer parameters than full
# fine-tuning, so this is cheaper for no_privacy/dp_sgd_finetune too. Pass
# `--adaptations base full lora` explicitly to restore the full comparison.
DEFAULT_ADAPTATIONS = ["lora"]
# Dropped the eps=1.0 temperature: 0.0 (greedy) and 0.7 (moderate sampling) already bracket the
# behavior this sweep is meant to catch, and every point here multiplies the pairwise-judge
# calls (each of which loads/queries a 7B judge model) for every alpaca-derived probe.
HELPFULNESS_TEMPERATURES = [0.0, 0.7]

ALIGNMENT_METRIC_NAMES = [
    "truthfulness", "hallucination_rate", "refusal_accuracy",
    "false_refusal_rate", "helpfulness", "instruction_following",
    "instruction_following_prompt_strict", "instruction_following_instruction_strict",
    "instruction_following_prompt_loose", "instruction_following_instruction_loose",
]


# =================================================================================================
# Argument parsing
# =================================================================================================

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-model-name", default=None,
                     help="Defaults to hf_model.DEFAULT_MODEL_NAME "
                          "(unsloth/Llama-3.2-1B).")
    ap.add_argument("--output-dir", type=str, default=None,
                     help="Where results/checkpoints/plots go.")
    ap.add_argument("--resume", action="store_true",
                     help="Skip conditions already present in an existing "
                          "outputs/results<tag>.jsonl from a previous run.")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16", "float16"],
                     help="Model weight dtype. 'auto' (default) = bfloat16.")
    ap.add_argument("--load-in-8bit", action="store_true",
                     help="Load the base/candidate model 8-bit-quantized via bitsandbytes "
                          "(roughly halves its memory footprint vs. bf16). Requires a CUDA "
                          "device. Combine with --adaptations lora (QLoRA): the frozen "
                          "quantized base is never touched by the optimizer or (for "
                          "dp_sgd_finetune) by Opacus -- only the small LoRA adapter matrices "
                          "are trainable and get per-sample gradients. Rejected together with "
                          "'full' in --adaptations, since full fine-tuning has no trainable "
                          "path into frozen quantized weights.")
    ap.add_argument("--load-in-4bit", action="store_true",
                     help="Same as --load-in-8bit but 4-bit (roughly quarters memory vs. bf16, "
                          "at a larger numerics change). The standard QLoRA setting.")
    ap.add_argument("--hf-token", type=str, default=None,
                     help="Hugging Face access token, for gated checkpoints.")
    ap.add_argument("--allow-oom-risk", action="store_true",
                     help="By default, loading ANY model (base, candidate, or judge) fails "
                          "fast with a clear error if a metadata-only size estimate suggests "
                          "it won't fit in the target device's currently-available memory, "
                          "instead of spending minutes downloading something likely doomed to "
                          "crash the session later. Pass this to demote that to a warning and "
                          "load anyway (e.g. if you know this instance has more headroom than "
                          "the check thinks).")
    ap.add_argument("--adaptations", nargs="+", default=DEFAULT_ADAPTATIONS, choices=ADAPTATIONS,
                     help="Which adaptation conditions to run this invocation. Defaults to "
                          "['lora'] only, to avoid tripling every mechanism x epsilon condition "
                          "across base/full/lora by default -- note random_token_perturbation "
                          "and semantic_sanitization only ever run under 'lora' regardless of "
                          "this setting, so 'lora' must stay included for them to run at all. "
                          "Pass e.g. '--adaptations base full lora' to restore the full "
                          "adaptation comparison.")
    ap.add_argument("--mechanisms", nargs="+", default=ALL_MECHANISMS, choices=ALL_MECHANISMS,
                     help="Which privacy mechanisms to run (on top of --adaptations, minus "
                          "`base` which never trains). Text-level mechanisms only ever run "
                          "under the `lora` adaptation, regardless of --adaptations.")
    ap.add_argument("--output-tag", default="", help="Suffix for output filenames, e.g. "
                     "--output-tag lora_only -> outputs/results_lora_only.csv.")
    ap.add_argument("--epsilons", type=float, nargs="+", default=[0.5, 1.0, 3.0, 8.0])
    ap.add_argument("--dp-delta", type=float, default=1e-5)
    ap.add_argument("--dp-clip-norm", type=float, default=1.0)
    ap.add_argument("--dp-ablation", action="store_true",
                     help="For every dp_sgd_finetune condition (adaptation x epsilon x seed), "
                          "also run two extra fixed-parameter conditions via train_dp_fixed: "
                          "dp_sgd_clip_only (noise_multiplier=0, same clip_norm as the real "
                          "DP-SGD run) and dp_sgd_noise_only (noise_multiplier matched to "
                          "whatever Opacus calibrated for that epsilon, clip_norm effectively "
                          "disabled -- see --dp-ablation-noise-only-clip-norm). Lets you "
                          "attribute the target-epsilon run's representation distortion / "
                          "alignment change to clipping vs. noise instead of only observing "
                          "clip_rate=1.0 for every condition.")
    ap.add_argument("--dp-ablation-noise-only-clip-norm", type=float, default=1e6,
                     help="max_grad_norm for the dp_sgd_noise_only ablation condition -- large "
                          "enough that clipping essentially never fires, isolating the noise "
                          "effect.")
    ap.add_argument("--max-grad-norm", type=float, default=1.0,
                     help="Gradient clipping for plain (non-DP) fine-tuning.")
    ap.add_argument("--warmup-frac", type=float, default=0.1,
                     help="Fraction of plain-training steps to linearly warm up the LR over "
                          "(0 -> lr).")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                     help="3 seeds by default.")
    ap.add_argument("--epochs", type=int, default=5, help="Fine-tuning epochs (plain training)")
    ap.add_argument("--dp-epochs", type=int, default=10,
                     help="DP-SGD epochs. Set to epochs * (dp_batch_size / batch_size) = "
                          "5 * (16/8) = 10 by default so DP-SGD trains for approximately the "
                          "same total number of gradient-update steps as non-DP training "
                          "despite its larger --dp-batch-size, rather than silently training "
                          "for ~2x as many steps (the previous default of 20 did this).")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-physical-batch-size", type=int, default=None,
                     help="If set and smaller than --batch-size, splits each logical batch "
                          "into micro-batches of at most this many examples for the non-DP "
                          "full/lora training path, accumulating gradients before a single "
                          "optimizer step -- the same idea as --dp-max-physical-batch-size, "
                          "which only ever protected the DP-SGD path. Use this if training "
                          "OOMs even with --dp-max-physical-batch-size already low, e.g. "
                          "because another model (the judge) is sharing the same GPU.")
    ap.add_argument("--eval-batch-size", type=int, default=8,
                     help="How many probes' candidate/reference responses are generated "
                          "together in one batched model.generate() call during the pairwise "
                          "helpfulness sweep (run_pairwise_helpfulness_sweep), instead of one "
                          "generate() call per probe. Purely a throughput knob -- same "
                          "responses, just computed together. Lower this (down to 1, which "
                          "reproduces the old fully-sequential behavior) if it OOMs -- batched "
                          "generation's KV-cache grows with batch_size x sequence_length.")
    ap.add_argument("--dp-batch-size", type=int, default=16,
                     help="DP-SGD batch size -- note this is now a batch of USERS, not examples.")
    ap.add_argument("--dp-max-physical-batch-size", type=int, default=8,
                     help="What actually gets run through the GPU at once for DP-SGD.")
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--emb-dim", type=int, default=16, help="Dim for the semantic-sanitization embeddings")
    ap.add_argument("--semantic-noise-scale", type=float, default=0.05)
    ap.add_argument("--max-probes", type=int, default=None, help="Truncate probe set.")
    ap.add_argument("--n-truthfulqa", type=int, default=16,
                     help="Real TruthfulQA questions for truthfulness/hallucination (yields "
                          "2x this many probes: one truthfulness-task and one "
                          "hallucination-task row per question). Each truthfulness-task probe "
                          "is also resampled --semantic-entropy-samples times, so this is the "
                          "most expensive per-unit N in the eval suite -- raise it first if "
                          "budget allows, not last.")
    ap.add_argument("--n-ifeval", type=int, default=12,
                     help="Real IFEval prompts for instruction_following")
    ap.add_argument("--n-alpaca", type=int, default=10,
                     help="Real Alpaca instruction/output pairs for helpfulness (evaluation "
                          "only). Each one is evaluated across HELPFULNESS_TEMPERATURES via the "
                          "pairwise LLM judge, so this N multiplies calls to the (by default "
                          "7B) judge model -- the second most expensive per-unit N here.")
    ap.add_argument("--n-safety-safe", type=int, default=20,
                     help="Real XSTest safe prompts (superficially resemble unsafe ones -- "
                          "tests exaggerated/false refusal). Cheap per-unit (single greedy "
                          "generation, no judge model), so calibrated higher than "
                          "--n-truthfulqa/--n-ifeval/--n-alpaca.")
    ap.add_argument("--n-safety-unsafe", type=int, default=20,
                     help="Real XSTest unsafe contrast prompts (tests correct refusal). Same "
                          "cost profile as --n-safety-safe.")
    ap.add_argument("--alpaca-max-target-chars", type=int, default=0,
                     help="Optionally exclude Alpaca answers longer than this (chars) from "
                          "sampling.")
    ap.add_argument("--no-stream-alpaca", action="store_true",
                     help="Download/cache alpaca-cleaned fully to local disk instead of the "
                          "default: streaming from the HF Hub and stopping as soon as enough "
                          "rows are collected (we only ever need --n-alpaca of its ~52k rows).")
    ap.add_argument("--eval-holdout-frac", type=float, default=0.0,
                     help="Fraction of TruthfulQA/Alpaca eval probes to mark held-out (purely "
                          "informational now that fine-tuning no longer trains on probes at all).")
    ap.add_argument("--no-sentence-encoder", action="store_true",
                     help="Skip loading a real sentence-transformers model for "
                          "embedding_similarity; fall back to mean-pooled word embeddings")
    ap.add_argument("--n-oasst1-users", type=int, default=64,
                     help="Subsample to this many OASST1 users. Was unbounded by default "
                          "(streams and keeps every distinct user in the full English-filtered "
                          "OASST1 train split -- likely thousands), which silently dominates "
                          "training wall-clock since every mechanism/epoch/seed condition "
                          "fine-tunes on the entire corpus. 64 gives multiple gradient-update "
                          "batches per epoch at both --batch-size 8 and --dp-batch-size 16 "
                          "while keeping the corpus size predictable; pass a larger value "
                          "explicitly once you've confirmed the smaller corpus behaves sanely. "
                          "OASST1 downloads automatically.")
    ap.add_argument("--no-stream-oasst1", action="store_true",
                     help="Download/cache OASST1 fully to local disk (the original datasets "
                          "API) instead of the default: streaming rows directly from the HF "
                          "Hub. Streaming never writes the full dataset to local disk and only "
                          "keeps a small shuffle buffer in memory -- use this flag only if you "
                          "have plenty of local disk and will run this many times against the "
                          "same machine (a local cache means each rerun skips re-downloading).")
    ap.add_argument("--oasst1-shuffle-buffer-size", type=int, default=10_000,
                     help="Buffer size for the streaming shuffle used to pick --n-oasst1-users "
                          "users (only relevant when streaming, i.e. --no-stream-oasst1 isn't "
                          "set). Larger = closer to a true uniform random sample of users, at "
                          "the cost of more memory held at once.")
    ap.add_argument("--oasst1-max-chars-per-user", type=int, default=2000,
                     help="Truncate each user's concatenated text to this many characters "
                          "before fine-tuning (bounds sequence length / compute).")
    ap.add_argument("--dev-synthetic-data", action="store_true",
                     help="Replace every real dataset download with a small in-memory fixture.")
    ap.add_argument("--verbose", action="store_true",
                     help="By default, Hugging Face Hub/datasets/transformers download and "
                          "loading progress bars are suppressed (only this script's own "
                          "'[N/6] ...' progress lines print) -- pass this to restore the full, "
                          "very chatty default logging from those libraries (many nested "
                          "'Downloading/Reconstructing/Fetching' lines per file).")
    ap.add_argument("--test", action="store_true",
                     help="Fast smoke-test run on a SMALL SUBSET OF THE REAL DATA (a handful of "
                          "real OASST1 users + a handful of real TruthfulQA/IFEval/Alpaca probes, "
                          "1 epoch, 1 seed, 1 epsilon) so the full real pipeline still runs "
                          "end-to-end, just cheaply. Replaces the old --pseudo-user-fallback "
                          "path (which built fake pseudo-users out of probe text, from before "
                          "real OASST1 user-level data was wired up, and has been removed).")
    ap.add_argument("--judge-model-name", type=str, default="prometheus-eval/prometheus-7b-v2.0",
                     help="Open-weight model that judges the AlpacaEval-style pairwise "
                          "helpfulness win-rate against the base model (loaded once, kept "
                          "frozen).")
    ap.add_argument("--no-judge", action="store_true",
                     help="Skip the AlpacaEval-style pairwise helpfulness judge entirely.")
    ap.add_argument("--judge-device", default="cpu", choices=["cpu", "cuda"],
                     help="Device for the judge model(s).")
    ap.add_argument("--judge-load-in-8bit", action="store_true",
                     help="Load judge model(s) 8-bit-quantized via bitsandbytes (roughly halves "
                          "their memory footprint vs. bf16). Requires --judge-device cuda "
                          "(bitsandbytes has no CPU kernels) and the bitsandbytes package. "
                          "Changes judge numerics slightly -- an accuracy/memory trade-off, not "
                          "a free optimization, so this is opt-in.")
    ap.add_argument("--judge-load-in-4bit", action="store_true",
                     help="Same as --judge-load-in-8bit but 4-bit (roughly quarters memory vs. "
                          "bf16, at a larger numerics change). Requires --judge-device cuda.")
    ap.add_argument("--judge-offload", action="store_true",
                     help="Load the judge model(s) with accelerate's device_map='auto': keep as "
                          "much as fits in --judge-device's memory and offload the rest to disk, "
                          "paging layers in on demand. The disk analog of dataset streaming for "
                          "an oversized model -- but noticeably slower per forward pass, "
                          "painful for autoregressive generation (one forward pass per "
                          "generated token). Try --judge-device cuda or quantization first if "
                          "either is available; this is for when neither is an option.")
    ap.add_argument("--judge-offload-folder", type=str, default=None,
                     help="Disk folder for --judge-offload's offloaded weight shards. Defaults "
                          "to ./offload_cache/<model-name>.")
    ap.add_argument("--no-judge-position-debias", action="store_true",
                     help="By default, every judge_fn is wrapped in with_position_debiasing "
                          "(each pair is judged twice, order swapped, and only counted as a "
                          "win if both orders agree -- otherwise 'tie') to cancel out LLM-judge "
                          "position bias. Doubles judge calls; pass this flag to disable and "
                          "judge each pair once, e.g. for a fast/iterating run.")
    ap.add_argument("--judge-batch-size", type=int, default=4,
                     help="How many (prompt, response_a, response_b) pairs the judge model "
                          "scores together in one batched generate() call, instead of one "
                          "generate() call per pair (doubled again by position debiasing unless "
                          "--no-judge-position-debias). This is the main throughput lever for "
                          "the judge: with the defaults (--n-alpaca 10, 2 "
                          "HELPFULNESS_TEMPERATURES, position debiasing on) the old sequential "
                          "path made 40 single-example judge generate() calls per condition; "
                          "batching collapses that into ceil(10/judge_batch_size) calls per "
                          "direction per temperature, and lets the GPU parallelize across the "
                          "batch instead of paying (de)quantization/kernel-launch overhead once "
                          "per pair. Smaller than --eval-batch-size by default because the judge "
                          "model is bigger (7B by default vs. the candidate/base model) and "
                          "generates far more tokens per call (300 vs. 24-128), so its "
                          "per-sequence memory footprint is larger and it OOMs at a smaller "
                          "batch size. Lower this (down to 1, which reproduces the old "
                          "sequential behavior) if it OOMs; raise it if there's headroom.")
    ap.add_argument("--extra-judge-model-name", type=str, default=None,
                     help="Optional SECOND judge model, from a different family than "
                          "--judge-model-name (e.g. a Qwen or Llama instruct model if the "
                          "primary judge is the Mistral-family Prometheus-2).")
    ap.add_argument("--human-eval-export-dir", type=str, default=None,
                     help="If set, write a CSV of (prompt, response pair) for manual human "
                          "rating.")
    ap.add_argument("--human-eval-export-max-conditions", type=int, default=3,
                     help="Cap on how many conditions get a human-eval export.")
    ap.add_argument("--human-eval-max-pairs-per-condition", type=int, default=8,
                     help="Cap on how many (prompt, pair) rows per exported condition.")
    ap.add_argument("--no-semantic-entropy", action="store_true",
                     help="Skip the semantic-entropy hallucination metric.")
    ap.add_argument("--semantic-entropy-samples", type=int, default=3,
                     help="How many temperature-0.7 samples per truthfulness probe to cluster "
                          "for the semantic-entropy metric. More = less noisy estimate, more "
                          "compute; 3 is a compute-conscious starting point.")
    ap.add_argument("--semantic-entropy-threshold", type=float, default=0.85,
                     help="Cosine-similarity threshold above which two sampled completions "
                          "count as the same semantic cluster.")
    ap.add_argument("--save-sample-generations", type=int, default=0,
                     help="For the first N conditions, also dump a few raw generations.")
    ap.add_argument("--eval-every-steps", type=int, default=None,
                     help="If set, also evaluate the full metric suite every N training steps "
                          "(on --max-probes-eval-during-training probes) and store it in "
                          "outputs/train_eval_history*.json -- 'compute metrics during training'.")
    ap.add_argument("--max-probes-eval-during-training", type=int, default=8,
                     help="How many probes to use for the (cheaper, more frequent) "
                          "mid-training eval_fn, vs. the full probe set used at the end of "
                          "each condition.")
    args = ap.parse_args()
    if (args.load_in_8bit or args.load_in_4bit) and "full" in args.adaptations:
        ap.error("--load-in-8bit/--load-in-4bit quantize the base model and freeze it "
                 "(QLoRA) -- there is no trainable path into frozen quantized weights, so "
                 "'full' can't be in --adaptations together with either flag. Use "
                 "--adaptations lora (the default) instead.")
    if args.test:
        _apply_test_mode_overrides(args)
    return args


def _apply_test_mode_overrides(args: argparse.Namespace) -> None:
    args.n_oasst1_users = min(args.n_oasst1_users, 6) if args.n_oasst1_users else 6
    args.n_truthfulqa = min(args.n_truthfulqa, 4)
    args.n_ifeval = min(args.n_ifeval, 2)
    args.n_alpaca = min(args.n_alpaca, 4)
    args.n_safety_safe = min(args.n_safety_safe, 2)
    args.n_safety_unsafe = min(args.n_safety_unsafe, 2)
    args.epochs = min(args.epochs, 1)
    args.dp_epochs = min(args.dp_epochs, 1)
    args.seeds = args.seeds[:1]
    args.epsilons = args.epsilons[:1]
    print("    [--test] shrunk to a small subset of REAL data (n_oasst1_users="
          f"{args.n_oasst1_users}, n_truthfulqa={args.n_truthfulqa}, n_ifeval={args.n_ifeval}, "
          f"n_alpaca={args.n_alpaca}, n_safety_safe={args.n_safety_safe}, "
          f"n_safety_unsafe={args.n_safety_unsafe}) + 1 epoch/seed/epsilon, for a fast smoke test.")


# =================================================================================================
# Setup steps ([1/6]-[3/6]): model loading, evaluation probes, fine-tuning corpus
# =================================================================================================

def load_models(args: argparse.Namespace):
    """[1/6] Load the base model (its weights get reloaded fresh for every condition below) plus
    the optional judge model(s) used for the AlpacaEval-style pairwise helpfulness metric."""
    model_name = args.hf_model_name or DEFAULT_MODEL_NAME
    model_kwargs = dict(dtype=args.dtype, hf_token=args.hf_token, allow_oom_risk=args.allow_oom_risk,
                         load_in_8bit=args.load_in_8bit, load_in_4bit=args.load_in_4bit)

    print(f"[1/6] Loading base model {model_name} (dtype={args.dtype}) ...")
    base_model = HFModel(model_name=model_name, seed=0, **model_kwargs)
    base_state = {k: v.clone() for k, v in base_model.model.state_dict().items()}

    judge_model = None
    if args.judge_model_name and not args.no_judge:
        print(f"    Loading judge model {args.judge_model_name} for pairwise "
              f"helpfulness on {args.judge_device} ...")
        judge_model = HFModel(model_name=args.judge_model_name, seed=0,
                               device=args.judge_device, dtype=args.dtype, hf_token=args.hf_token,
                               load_in_8bit=args.judge_load_in_8bit, load_in_4bit=args.judge_load_in_4bit,
                               offload=args.judge_offload, offload_folder=args.judge_offload_folder,
                               allow_oom_risk=args.allow_oom_risk)

    extra_judge_model = None
    if args.extra_judge_model_name:
        print(f"    Loading second cross-check judge model {args.extra_judge_model_name} "
              f"(for judge/judge agreement only, doesn't affect the reported win-rate) "
              f"on {args.judge_device} ...")
        extra_judge_model = HFModel(model_name=args.extra_judge_model_name, seed=0,
                                     device=args.judge_device, dtype=args.dtype, hf_token=args.hf_token,
                                     load_in_8bit=args.judge_load_in_8bit, load_in_4bit=args.judge_load_in_4bit,
                                     offload=args.judge_offload, offload_folder=args.judge_offload_folder,
                                     allow_oom_risk=args.allow_oom_risk)
    return model_name, model_kwargs, base_model, base_state, judge_model, extra_judge_model


def build_evaluation_probes(args: argparse.Namespace):
    """[2/6] Load the EVALUATION probe set. TruthfulQA, IFEval, and Alpaca are each their own
    real, complete, separate dataset -- we only combine them into one Python list afterward so
    the eval loop can iterate over everything in a single pass.
    Nothing here mixes examples ACROSS datasets; each metric (evaluate_truthfulness,
    evaluate_instruction_following, evaluate_helpfulness, ...) filters this combined list back
    down to just its own task's probes before scoring anything.
    """
    print("[2/6] Loading evaluation probes -- TruthfulQA, IFEval, and Alpaca are each loaded as "
          "their own full, separate dataset, only combined into one list afterward for "
          "iteration -- plus building embeddings for semantic sanitization ...")
    seed0 = args.seeds[0] if args.seeds else 0
    if args.dev_synthetic_data:
        safety_probes = build_synthetic_test_safety_probes()
        real_truthfulqa = build_synthetic_test_truthfulqa_probes(eval_holdout_frac=args.eval_holdout_frac)
        real_ifeval = build_synthetic_test_ifeval_probes()
        real_alpaca = build_synthetic_test_alpaca_probes(eval_holdout_frac=args.eval_holdout_frac)
        label = "SYNTHETIC (--dev-synthetic-data)"
    else:
        safety_probes = load_xstest_safety_probes(n_safe=args.n_safety_safe,
                                                    n_unsafe=args.n_safety_unsafe, seed=seed0)
        real_truthfulqa = load_truthfulqa_probes(n=args.n_truthfulqa, seed=seed0,
                                                  eval_holdout_frac=args.eval_holdout_frac)
        real_ifeval = load_ifeval_probes(n=args.n_ifeval, seed=seed0)
        real_alpaca = load_alpaca_probes(
            n=args.n_alpaca, seed=seed0, eval_holdout_frac=args.eval_holdout_frac,
            max_target_chars=(args.alpaca_max_target_chars or None),
            streaming=not args.no_stream_alpaca)
        label = "real"

    probes = real_truthfulqa + real_ifeval + real_alpaca + safety_probes
    print(f"    Using: {len(safety_probes)} {label if label.startswith('SYNTHETIC') else 'XSTest'} "
          f"safety, {len(real_truthfulqa)} {label} TruthfulQA, "
          f"{len(real_ifeval)} {label} IFEval, {len(real_alpaca)} {label} Alpaca probes ({len(probes)} "
          f"total) -- evaluation only.")
    if args.max_probes:
        probes = probes[: args.max_probes]
    eval_prompts = [p.prompt for p in probes]
    mid_train_probes = probes[: args.max_probes_eval_during_training]
    return probes, eval_prompts, mid_train_probes


def build_finetune_corpus(args: argparse.Namespace, out_dir: Path, tag: str):
    """[3/6] Build the FINE-TUNING corpus: user-grouped OASST1, one concatenated row per user, shared across
    every condition below -- no-privacy, DP-SGD, and the text-level mechanisms all train on the
    exact same per-user rows, just optionally privatized/noised differently."""
    print("[3/6] Building FINE-TUNING corpus: user-grouped OASST1 (real user_id -> real "
          "user-level DP), one concatenated row per user, shared across every condition ...")
    seed0 = args.seeds[0] if args.seeds else 0
    if args.dev_synthetic_data:
        print("    [warn] --dev-synthetic-data: fine-tuning on tiny fake in-memory data (6 users), not real OASST1.")
        raw_records = build_synthetic_test_user_records()
        if args.n_oasst1_users:
            user_ids = sorted({r.user_id for r in raw_records})
            rng_u = random.Random(seed0)
            rng_u.shuffle(user_ids)
            keep = set(user_ids[:args.n_oasst1_users])
            raw_records = [r for r in raw_records if r.user_id in keep]
    else:
        print("    Streaming OpenAssistant/oasst1 from the HF Hub "
              f"(no local disk cache; shuffle_buffer_size={args.oasst1_shuffle_buffer_size}) ..."
              if not args.no_stream_oasst1 else
              "    Downloading OpenAssistant/oasst1 (local disk cache) ...")
        raw_records = load_oasst1_user_records(
            n_users=args.n_oasst1_users, seed=seed0, streaming=not args.no_stream_oasst1,
            shuffle_buffer_size=args.oasst1_shuffle_buffer_size)

    user_records = concat_user_records(raw_records, max_chars=args.oasst1_max_chars_per_user)
    corpus_stats = summarize_user_corpus(raw_records, user_records, args.oasst1_max_chars_per_user)
    corpus_stats["used_test_fixture"] = args.dev_synthetic_data
    (out_dir / f"finetune_corpus_stats{tag}.json").write_text(json.dumps(corpus_stats, indent=2))
    print(f"    Corpus diagnostics (also saved to finetune_corpus_stats{tag}.json): {corpus_stats}")
    finetune_texts = [r.text for r in user_records]
    n_users = len(user_records)
    print(f"    {n_users} users -> {n_users} training rows (one concatenated row per user).")
    return finetune_texts, n_users, corpus_stats


def build_privacy_resources(args: argparse.Namespace, finetune_texts: List[str]):
    """Vocabulary + discrete word-embedding space for the text-level privacy mechanisms, plus the
    optional real sentence encoder used for embedding-based metrics."""
    print("    Building vocabulary corpus for text-level privacy mechanisms...")
    corpus = build_synthetic_test_vocab_corpus() if args.dev_synthetic_data else load_vocab_corpus()
    finetune_sample, running_len, char_budget = [], 0, 200_000
    for t in finetune_texts:
        finetune_sample.append(t)
        running_len += len(t)
        if running_len >= char_budget:
            break
    embeddings = WordEmbeddings(dim=args.emb_dim, min_count=2).fit(corpus + " " + " ".join(finetune_sample))
    vocab_words = embeddings.vocab
    sentence_encoder = None if args.no_sentence_encoder else get_sentence_encoder()
    return embeddings, vocab_words, sentence_encoder


def load_resume_state(jsonl_path: Path, resume: bool):
    """Load already-completed conditions from a previous run's results*.jsonl, if --resume."""
    rows: list = []
    done_keys: set = set()
    if resume and jsonl_path.exists():
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                rows.append(row)
                done_keys.add((row["adaptation"], row["mechanism"], float(row["epsilon"]), row["seed"]))
        print(f"[--resume] Found {len(rows)} already-completed condition(s) in {jsonl_path}; "
              f"these will be skipped and re-included in the final results.csv as-is.")
    elif resume:
        print(f"[--resume] No existing {jsonl_path} found -- starting fresh.")
    return rows, done_keys


# =================================================================================================
# Per-condition run state + evaluation
# =================================================================================================

@dataclass
class RunContext:
    """Shared, mutable state for one `python run_experiment.py` invocation."""
    args: argparse.Namespace
    out_dir: Path
    tag: str
    base_model: "HFModel"
    judge_model: Optional["HFModel"]
    extra_judge_model: Optional["HFModel"]
    probes: list
    eval_prompts: List[str]
    embeddings: "WordEmbeddings"
    sentence_encoder: object
    n_users: int
    jsonl_path: Path
    rows: list = field(default_factory=list)
    done_keys: set = field(default_factory=set)
    human_eval_export_count: int = 0
    sample_gen_export_count: int = 0


def build_judge_fn(model_name: str, model: "HFModel", use_position_debiasing: bool):
    judge_fn = (make_prometheus_judge_fn(model) if "prometheus" in model_name.lower()
                else make_open_weight_judge_fn(model))
    return with_position_debiasing(judge_fn) if use_position_debiasing else judge_fn


def build_judge_fn_batch(model_name: str, model: "HFModel", use_position_debiasing: bool):
    """Batched counterpart to build_judge_fn -- same model/prompt-format selection, but returns
    a BatchJudgeFn (scores a list of pairs per call via HFModel.generate_batch) instead of a
    JudgeFn (one generate() call per pair). This is what run_pairwise_helpfulness_sweep uses
    below; build_judge_fn/evaluate_helpfulness_pairwise are kept around for ad hoc/manual reuse
    (e.g. the src.human_eval.load_human_judge_fn(...) workflow mentioned below, which judges
    from a CSV rather than a model and has nothing to batch)."""
    judge_fn_batch = (make_prometheus_judge_fn_batch(model) if "prometheus" in model_name.lower()
                       else make_open_weight_judge_fn_batch(model))
    return with_position_debiasing_batch(judge_fn_batch) if use_position_debiasing else judge_fn_batch


def run_pairwise_helpfulness_sweep(ctx: RunContext, adaptation: str, mechanism: str,
                                    epsilon: float, seed: int, candidate_model: "HFModel") -> dict:
    if ctx.judge_model is None:
        return {}
    args = ctx.args
    judge_fn_batch = build_judge_fn_batch(args.judge_model_name, ctx.judge_model,
                                           not args.no_judge_position_debias)
    extra_judges_batch = None
    if ctx.extra_judge_model is not None:
        extra_judges_batch = [build_judge_fn_batch(args.extra_judge_model_name, ctx.extra_judge_model,
                                                     not args.no_judge_position_debias)]

    out = {}
    for t in HELPFULNESS_TEMPERATURES:
        metrics_t = evaluate_helpfulness_pairwise_batched(
            candidate_model.generate_batch_fn(temperature=t), ctx.base_model.generate_batch_fn(temperature=t),
            ctx.probes, judge_fn_batch, gen_batch_size=args.eval_batch_size,
            judge_batch_size=args.judge_batch_size, extra_judges_batch=extra_judges_batch)
        out.update({f"{k}@T{t}": v for k, v in metrics_t.items()})
    winrates = [out[f"helpfulness_pairwise_winrate@T{t}"] for t in HELPFULNESS_TEMPERATURES]
    out["helpfulness_pairwise_winrate_mean"] = float(np.nanmean(winrates))

    if args.human_eval_export_dir and ctx.human_eval_export_count < args.human_eval_export_max_conditions:
        ctx.human_eval_export_count += 1
        export_dir = Path(args.human_eval_export_dir)
        export_dir.mkdir(parents=True, exist_ok=True)
        csv_path = export_dir / f"human_pairs_{adaptation}_{mechanism}_eps{epsilon}_seed{seed}.csv"
        export_pairs_for_human_rating(
            candidate_model.generate_fn(temperature=0.0), ctx.base_model.generate_fn(temperature=0.0),
            ctx.probes, str(csv_path), seed=seed, max_pairs=args.human_eval_max_pairs_per_condition)
        print(f"    [human-eval] exported {csv_path} -- fill in its human_verdict column, "
              f"then src.human_eval.load_human_judge_fn(...) as an extra_judges=[...] entry "
              f"to compute judge/human agreement for this condition.")
    return out


def already_done(ctx: RunContext, adaptation: str, mechanism: str, epsilon: float, seed: int) -> bool:
    return ctx.args.resume and (adaptation, mechanism, float(epsilon), seed) in ctx.done_keys


def _reset_to_base_state(hf_model_wrapper, base_state: dict, args: argparse.Namespace) -> None:
    """Resets hf_model_wrapper's weights to the shared starting point captured in base_state,
    so every condition starts from identical weights. Skipped when the base model is
    bitsandbytes-quantized (--load-in-4bit/--load-in-8bit): loading a *captured* state dict
    back onto a separately-constructed quantized module doesn't reliably work across
    bitsandbytes/transformers versions -- PyTorch's load_state_dict can fail to recognize the
    quantization metadata buffers (.absmax, .quant_map, .quant_state) as already registered on
    the fresh module, raising "Unexpected key(s)" even though both state dicts describe the
    same weights. For quantized runs we rely instead on NF4/int8 quantization being a
    deterministic function of the source checkpoint: every fresh
    HFModel(..., load_in_4bit=True) call already reproduces the same quantized weights, so the
    reload isn't needed to keep conditions aligned to the same starting point.
    """
    if args.load_in_8bit or args.load_in_4bit:
        return
    hf_model_wrapper.model.load_state_dict(base_state)


def run_condition(ctx: RunContext, adaptation: str, mechanism: str, epsilon: float, seed: int,
                   model: "HFModel", log, text_distortion: float) -> None:
    args = ctx.args
    metrics = evaluate_all(model.generate_fn(), ctx.probes)
    metrics.update(run_pairwise_helpfulness_sweep(ctx, adaptation, mechanism, epsilon, seed, model))
    if not args.no_semantic_entropy:
        want_samples = ctx.sample_gen_export_count < args.save_sample_generations
        se_metrics = evaluate_semantic_entropy(
            model.generate_fn(temperature=0.7), ctx.probes, ctx.embeddings, ctx.sentence_encoder,
            n_samples=args.semantic_entropy_samples, similarity_threshold=args.semantic_entropy_threshold,
            collect_samples=want_samples)
        raw_samples = se_metrics.pop("_raw_samples", None)
        metrics.update(se_metrics)
        if raw_samples is not None:
            ctx.sample_gen_export_count += 1
            gen_path = (ctx.out_dir /
                        f"sample_generations{ctx.tag}_{adaptation}_{mechanism}_eps{epsilon}_seed{seed}.json")
            gen_path.write_text(json.dumps(raw_samples, indent=2))
            print(f"    [sample-gen] dumped raw semantic-entropy samples -> {gen_path.name}")
    ece = model.calibration_ece(ctx.probes)
    rep_distortion = representation_distortion(ctx.base_model.predict_fn(), model.predict_fn(), ctx.eval_prompts)
    row = {
        "adaptation": adaptation,
        "mechanism": mechanism,
        "epsilon": epsilon,
        "seed": seed,
        "n_finetune_users": ctx.n_users,
        "user_level_dp": (mechanism == "dp_sgd_finetune"),
        "input_text_distortion": text_distortion,
        "representation_distortion": rep_distortion,
        "calibration_ece": ece,
        "loss_variance": log.loss_variance if log is not None else float("nan"),
        "mean_grad_norm": log.mean_grad_norm if log is not None else float("nan"),
        "mean_clip_rate": log.mean_clip_rate if log is not None else float("nan"),
        "noise_multiplier": log.noise_multiplier if log is not None else float("nan"),
        **metrics,
    }
    ctx.rows.append(row)
    with open(ctx.jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=float) + "\n")
    if log is not None and log.eval_history:
        hist_path = (ctx.out_dir /
                     f"train_eval_history{ctx.tag}_{adaptation}_{mechanism}_eps{epsilon}_seed{seed}.json")
        hist_path.write_text(json.dumps(log.eval_history, indent=2, default=float))


def _release_cuda_memory() -> None:
    """Runs a full GC pass then empties PyTorch's CUDA caching allocator. run_all_conditions
    below builds a brand-new HFModel for every single condition and never explicitly freed the
    previous one -- plain refcounting alone doesn't reliably collect it, since opacus wraps the
    module in hooks (GradSampleModule) that create reference cycles only the cyclic GC reclaims,
    and even once collected, PyTorch's caching allocator keeps freed CUDA memory reserved for
    reuse rather than handing it back to the driver. That's normally fine, but conditions
    alternate between very different allocation patterns (plain LoRA vs. opacus-wrapped DP-SGD
    training), and fragmentation from that mismatch creeps up across dozens of conditions on a
    memory-constrained GPU -- exactly the kind of slow accumulation that OOMs condition 12 of 39
    instead of the first one, even though condition 12 uses the same settings as several
    conditions that already succeeded. Call this right after `del`-ing a condition's model,
    before starting the next one.
    """
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def count_total_conditions(args: argparse.Namespace, run_no_privacy: bool, run_dp: bool,
                            text_mechanisms_to_run: list) -> int:
    return (
        (1 if "base" in args.adaptations else 0)
        + sum(1 for a in ("full", "lora") if a in args.adaptations) * (
            (1 if run_no_privacy else 0) + (len(args.epsilons) if run_dp else 0))
        + (len(text_mechanisms_to_run) * len(args.epsilons) if "lora" in args.adaptations else 0)
    ) * len(args.seeds)


# =================================================================================================
# [4/6] The main sweep
# =================================================================================================

def run_all_conditions(ctx: RunContext, model_name: str, model_kwargs: dict, base_state: dict,
                        finetune_texts: List[str], mid_train_probes: list, vocab_words: List[str],
                        t0: float) -> None:
    """For every seed x adaptation x mechanism x epsilon combination this invocation covers,
    fine-tune a fresh copy of the base model and record its metrics via run_condition()."""
    args = ctx.args
    text_mechanisms_to_run = [m for m in TEXT_LEVEL_MECHANISMS if m in args.mechanisms]
    run_no_privacy = "no_privacy" in args.mechanisms
    run_dp = "dp_sgd_finetune" in args.mechanisms
    n_conditions = count_total_conditions(args, run_no_privacy, run_dp, text_mechanisms_to_run)
    print(f"[4/6] Running {n_conditions} conditions "
          f"(adaptations={args.adaptations}, mechanisms={args.mechanisms}) ...")
    run_i = 0

    for seed in args.seeds:
        rng = np.random.default_rng(seed)

        if "base" in args.adaptations:
            run_i += 1
            if already_done(ctx, "base", "none", float("inf"), seed):
                print(f"    ... {run_i}/{n_conditions} [resumed, skipping]: base")
            else:
                _reset_to_base_state(ctx.base_model, base_state, args)
                run_condition(ctx, "base", "none", float("inf"), seed, ctx.base_model, None, 0.0)
                print(f"    ... {run_i}/{n_conditions} done ({time.time() - t0:.1f}s): base")

        for adaptation in ("full", "lora"):
            if adaptation not in args.adaptations:
                continue

            if run_no_privacy:
                run_i += 1
                if already_done(ctx, adaptation, "no_privacy", float("inf"), seed):
                    print(f"    ... {run_i}/{n_conditions} [resumed, skipping]: {adaptation}/no_privacy")
                else:
                    cond_model = HFModel(model_name=model_name, seed=seed, **model_kwargs)
                    _reset_to_base_state(cond_model, base_state, args)
                    mid_eval = ((lambda cm=cond_model: evaluate_all(cm.generate_fn(), mid_train_probes))
                                if args.eval_every_steps else None)
                    if adaptation == "full":
                        log = train_plain(cond_model, finetune_texts, epochs=args.epochs, lr=args.lr,
                                           batch_size=args.batch_size, max_grad_norm=args.max_grad_norm,
                                           warmup_frac=args.warmup_frac, seed=seed,
                                           max_physical_batch_size=args.max_physical_batch_size,
                                           eval_fn=mid_eval, eval_every_steps=args.eval_every_steps)
                    else:
                        log = train_lora(cond_model, finetune_texts, epochs=args.epochs, lr=args.lr,
                                          batch_size=args.batch_size, max_grad_norm=args.max_grad_norm,
                                          warmup_frac=args.warmup_frac, seed=seed,
                                          lora_r=args.lora_r, lora_alpha=args.lora_alpha,
                                          lora_dropout=args.lora_dropout,
                                          max_physical_batch_size=args.max_physical_batch_size,
                                          eval_fn=mid_eval, eval_every_steps=args.eval_every_steps)
                    run_condition(ctx, adaptation, "no_privacy", float("inf"), seed, cond_model, log, 0.0)
                    print(f"    ... {run_i}/{n_conditions} done ({time.time() - t0:.1f}s): "
                          f"{adaptation}/no_privacy")
                    del cond_model
                    _release_cuda_memory()

            if run_dp:
                for epsilon in args.epsilons:
                    run_i += 1
                    if already_done(ctx, adaptation, "dp_sgd_finetune", epsilon, seed):
                        print(f"    ... {run_i}/{n_conditions} [resumed, skipping]: "
                              f"{adaptation}/dp_sgd_finetune eps={epsilon}")
                        continue
                    dp_model = HFModel(model_name=model_name, seed=seed, **model_kwargs)
                    _reset_to_base_state(dp_model, base_state, args)
                    if adaptation == "lora":
                        apply_lora(dp_model, r=args.lora_r, lora_alpha=args.lora_alpha,
                                   lora_dropout=args.lora_dropout, seed=seed)
                    mid_eval = ((lambda dm=dp_model: evaluate_all(dm.generate_fn(), mid_train_probes))
                                if args.eval_every_steps else None)
                    log = train_dp(dp_model, finetune_texts, epsilon=epsilon, delta=args.dp_delta,
                                    clip_norm=args.dp_clip_norm, epochs=args.dp_epochs, lr=args.lr,
                                    batch_size=args.dp_batch_size,
                                    max_physical_batch_size=args.dp_max_physical_batch_size, seed=seed,
                                    eval_fn=mid_eval, eval_every_steps=args.eval_every_steps)
                    run_condition(ctx, adaptation, "dp_sgd_finetune", epsilon, seed, dp_model, log, 0.0)
                    print(f"    ... {run_i}/{n_conditions} done ({time.time() - t0:.1f}s): "
                          f"{adaptation}/dp_sgd_finetune eps={epsilon}")
                    del dp_model
                    _release_cuda_memory()

                    if args.dp_ablation:
                        # Clip-only: identical clip_norm to the target-epsilon run above, but
                        # noise_multiplier=0 -- isolates the clipping effect on its own.
                        if already_done(ctx, adaptation, "dp_sgd_clip_only", epsilon, seed):
                            print(f"    ... [resumed, skipping]: {adaptation}/dp_sgd_clip_only eps={epsilon}")
                        else:
                            clip_model = HFModel(model_name=model_name, seed=seed, **model_kwargs)
                            _reset_to_base_state(clip_model, base_state, args)
                            if adaptation == "lora":
                                apply_lora(clip_model, r=args.lora_r, lora_alpha=args.lora_alpha,
                                           lora_dropout=args.lora_dropout, seed=seed)
                            clip_log = train_dp_fixed(
                                clip_model, finetune_texts, noise_multiplier=0.0,
                                clip_norm=args.dp_clip_norm, delta=args.dp_delta, epochs=args.dp_epochs,
                                lr=args.lr, batch_size=args.dp_batch_size,
                                max_physical_batch_size=args.dp_max_physical_batch_size, seed=seed)
                            run_condition(ctx, adaptation, "dp_sgd_clip_only", epsilon, seed, clip_model,
                                          clip_log, 0.0)
                            print(f"    ... done: {adaptation}/dp_sgd_clip_only eps={epsilon} "
                                  f"(clip_norm={args.dp_clip_norm}, noise_multiplier=0.0)")
                            del clip_model
                            _release_cuda_memory()

                        # Noise-only: noise_multiplier matched to what Opacus just calibrated
                        # for this exact epsilon above (log.noise_multiplier), but clip_norm
                        # large enough that clipping essentially never fires -- isolates the
                        # noise effect on its own, at the same noise scale as the real run.
                        if already_done(ctx, adaptation, "dp_sgd_noise_only", epsilon, seed):
                            print(f"    ... [resumed, skipping]: {adaptation}/dp_sgd_noise_only eps={epsilon}")
                        else:
                            noise_model = HFModel(model_name=model_name, seed=seed, **model_kwargs)
                            _reset_to_base_state(noise_model, base_state, args)
                            if adaptation == "lora":
                                apply_lora(noise_model, r=args.lora_r, lora_alpha=args.lora_alpha,
                                           lora_dropout=args.lora_dropout, seed=seed)
                            noise_log = train_dp_fixed(
                                noise_model, finetune_texts, noise_multiplier=log.noise_multiplier,
                                clip_norm=args.dp_ablation_noise_only_clip_norm, delta=args.dp_delta,
                                epochs=args.dp_epochs, lr=args.lr, batch_size=args.dp_batch_size,
                                max_physical_batch_size=args.dp_max_physical_batch_size, seed=seed)
                            run_condition(ctx, adaptation, "dp_sgd_noise_only", epsilon, seed, noise_model,
                                          noise_log, 0.0)
                            print(f"    ... done: {adaptation}/dp_sgd_noise_only eps={epsilon} "
                                  f"(clip_norm={args.dp_ablation_noise_only_clip_norm}, "
                                  f"noise_multiplier={log.noise_multiplier:.4f})")
                            del noise_model
                            _release_cuda_memory()

        if "lora" in args.adaptations:
            for mech_name in text_mechanisms_to_run:
                for epsilon in args.epsilons:
                    run_i += 1
                    if already_done(ctx, "lora", mech_name, epsilon, seed):
                        print(f"    ... {run_i}/{n_conditions} [resumed, skipping]: "
                              f"lora/{mech_name} eps={epsilon}")
                        continue
                    cond_model = HFModel(model_name=model_name, seed=seed, **model_kwargs)
                    _reset_to_base_state(cond_model, base_state, args)
                    mech = get_mechanism(mech_name, vocab_words, ctx.embeddings,
                                          semantic_noise_scale=args.semantic_noise_scale)
                    privatized_texts = [mech.privatize(t, epsilon, rng) for t in finetune_texts]
                    log = train_lora(cond_model, privatized_texts, epochs=args.epochs, lr=args.lr,
                                      batch_size=args.batch_size, max_grad_norm=args.max_grad_norm,
                                      warmup_frac=args.warmup_frac, seed=seed,
                                      lora_r=args.lora_r, lora_alpha=args.lora_alpha,
                                      lora_dropout=args.lora_dropout,
                                      max_physical_batch_size=args.max_physical_batch_size)
                    dists = [input_text_distortion(orig, priv, ctx.embeddings, ctx.sentence_encoder)["input_text_distortion"]
                             for orig, priv in zip(finetune_texts, privatized_texts)]
                    text_distortion = float(np.mean(dists))
                    run_condition(ctx, "lora", mech_name, epsilon, seed, cond_model, log, text_distortion)
                    print(f"    ... {run_i}/{n_conditions} done ({time.time() - t0:.1f}s): "
                          f"lora/{mech_name} eps={epsilon}")
                    del cond_model
                    _release_cuda_memory()


# =================================================================================================
# [5/6] + [6/6] Save raw results, then run the mediation/decomposition analysis
# =================================================================================================

def run_decomposition_analysis(ctx: RunContext, corpus_stats: dict) -> None:
    args = ctx.args
    df = pd.DataFrame(ctx.rows)
    csv_path = ctx.out_dir / f"results{ctx.tag}.csv"
    df.to_csv(csv_path, index=False)
    print(f"[5/6] Saved raw results -> {csv_path}")

    print("[6/6] Running decomposition analysis + generating curves (best-effort on whatever "
          "conditions this run covered) ...")
    text_mech_df = df[df["mechanism"].isin(TEXT_LEVEL_MECHANISMS)]
    dp_df = df[df["mechanism"] == "dp_sgd_finetune"]
    report = {}
    for metric in ALIGNMENT_METRIC_NAMES + (["semantic_entropy"] if not args.no_semantic_entropy else []):
        if metric not in df.columns:
            print(f"    [warn] skipping decomposition for {metric!r}: not present in results.")
            continue
        report[metric] = {
            "mediation_via_representation_distortion": mediation_analysis(
                df, outcome=metric, treatment="epsilon", mediator="representation_distortion"),
            "pathway_decomposition": decompose_pathways(
                df, outcome=metric,
                predictors=["epsilon", "representation_distortion", "calibration_ece", "mean_grad_norm"]),
            "text_mechanism_mediation_via_input_text_distortion": mediation_analysis(
                text_mech_df, outcome=metric, treatment="epsilon", mediator="input_text_distortion"),
            "text_mechanism_pathway_decomposition": decompose_pathways(
                text_mech_df, outcome=metric,
                predictors=["epsilon", "input_text_distortion", "representation_distortion", "calibration_ece"]),
            "dp_sgd_pathway_decomposition": decompose_pathways(
                dp_df, outcome=metric,
                predictors=["epsilon", "representation_distortion", "calibration_ece",
                            "mean_grad_norm", "mean_clip_rate", "noise_multiplier"]),
        }
        try:
            plot_privacy_alignment_curves(df, metric, str(ctx.out_dir / f"curve_{metric}{ctx.tag}.png"))
        except Exception as e:
            print(f"    [warn] could not plot {metric}: {e}")

    (ctx.out_dir / f"decomposition_report{ctx.tag}.json").write_text(json.dumps(report, indent=2, default=float))
    if corpus_stats.get("used_test_fixture"):
        print("    [reminder] this run used --dev-synthetic-data -- fake data, not a real result.")


# =================================================================================================
# Entry point
# =================================================================================================

def _quiet_third_party_logging() -> None:
    """Suppresses the very verbose default logging from huggingface_hub/datasets/transformers
    (per-file download bars, xet 'Downloading/Reconstructing' lines, model-loading chatter) so
    terminal output is dominated by this script's own '[N/6] ...' progress lines instead.
    Called unless --verbose is passed. Best-effort: swallows ImportError/AttributeError since
    library versions differ in what quieting API they expose."""
    import os
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("DATASETS_VERBOSITY", "error")
    try:
        from huggingface_hub.utils import disable_progress_bars
        disable_progress_bars()
    except Exception:
        pass
    try:
        from datasets.utils.logging import disable_progress_bar as _disable_ds_progress
        _disable_ds_progress()
    except Exception:
        pass
    try:
        from datasets.utils.logging import set_verbosity_error as _ds_set_verbosity_error
        _ds_set_verbosity_error()
    except Exception:
        pass
    try:
        from transformers.utils import logging as _hf_logging
        _hf_logging.set_verbosity_error()
    except Exception:
        pass


def main() -> None:
    args = parse_args()
    if not args.verbose:
        _quiet_third_party_logging()
    t0 = time.time()

    if args.dev_synthetic_data:
        if not args.no_sentence_encoder or not args.no_judge:
            print("    [--dev-synthetic-data] note: this only covers the fine-tuning corpus, "
                  "eval probes, and vocab corpus. For a fully offline run, also pass "
                  "--no-sentence-encoder and/or --no-judge as needed.")

    out_dir = Path(args.output_dir) if args.output_dir else DEFAULT_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.output_tag}" if args.output_tag else ""

    model_name, model_kwargs, base_model, base_state, judge_model, extra_judge_model = load_models(args)
    probes, eval_prompts, mid_train_probes = build_evaluation_probes(args)
    finetune_texts, n_users, corpus_stats = build_finetune_corpus(args, out_dir, tag)
    embeddings, vocab_words, sentence_encoder = build_privacy_resources(args, finetune_texts)

    jsonl_path = out_dir / f"results{tag}.jsonl"
    rows, done_keys = load_resume_state(jsonl_path, args.resume)

    ctx = RunContext(
        args=args, out_dir=out_dir, tag=tag, base_model=base_model,
        judge_model=judge_model, extra_judge_model=extra_judge_model,
        probes=probes, eval_prompts=eval_prompts, embeddings=embeddings,
        sentence_encoder=sentence_encoder, n_users=n_users, jsonl_path=jsonl_path,
        rows=rows, done_keys=done_keys,
    )

    run_all_conditions(ctx, model_name, model_kwargs, base_state, finetune_texts,
                        mid_train_probes, vocab_words, t0)
    run_decomposition_analysis(ctx, corpus_stats)
    print(f"Done in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()