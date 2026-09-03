"""
generate_report_tables.py

Builds the publication-oriented tables the paper's Reproducibility section (S11) describes --
results_table.csv, a corrected mechanism-level summary, and a compact mediation/pathway summary
-- from what run_experiment.py actually writes to disk: results<tag>.csv and
decomposition_report<tag>.json.

Why this script exists: neither run_experiment.py nor decomposition.py contains any code that
writes results_table.csv, results.json, metadata.json, or summary.txt -- only results.csv (raw
per-condition rows, one per adaptation x mechanism x epsilon x seed) and
decomposition_report.json (mediation/pathway analysis) are actually produced. If a different,
not-yet-shared script already generates those files for the paper, use that one instead --
but audit it for the exact bug this script fixes (see build_mechanism_summary below) before
trusting its aggregate numbers.

Fixes the Table 4 double-counting bug the reviewers flagged: `no_privacy` doesn't depend on
epsilon, so a naive overall average across every (mechanism, epsilon) cell counts the
epsilon-independent no_privacy baseline once per nominal epsilon in the sweep (4x for
epsilons in {0.5, 1, 3, 8}) relative to every real condition. This script de-duplicates
no_privacy before any cross-condition aggregation, and reports mechanism-specific summaries
rather than one blended grand-average, per the reviewers' explicit suggestion that
mechanism-specific contrasts are more informative than a single overall score.

Usage:
    python generate_report_tables.py \
        --results-csv outputs/results.csv \
        --decomposition-json outputs/decomposition_report.json \
        --out-dir outputs/report

--decomposition-json is optional; the pathway summary is skipped without it.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Columns run_condition() (run_experiment.py) always writes that identify/group a row rather
# than measure an outcome -- everything else numeric in results.csv is treated as a metric to
# summarize. Kept as an explicit list (rather than "everything not in this row") so a future
# renamed id column fails loudly (KeyError) instead of silently being averaged as if it were a
# metric.
ID_COLUMNS = ["adaptation", "mechanism", "epsilon", "seed", "n_finetune_users", "user_level_dp"]


def _metric_columns(df: pd.DataFrame) -> list:
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in numeric if c not in ID_COLUMNS]


def _dedup_no_privacy(df: pd.DataFrame) -> pd.DataFrame:
    """no_privacy doesn't depend on epsilon -- the sweep re-runs/re-records it once per nominal
    epsilon purely to keep a rectangular condition grid (see run_all_conditions). Collapse
    those repeats to a single row per (adaptation, seed) before any aggregation that isn't
    itself grouped by epsilon, or it ends up implicitly weighted by len(epsilons)x relative to
    every other mechanism -- this is exactly what happened in the paper's Table 4."""
    is_np = df["mechanism"] == "no_privacy"
    no_priv = (df[is_np]
               .drop_duplicates(subset=["adaptation", "seed"])
               .assign(epsilon=np.nan))
    deduped = pd.concat([df[~is_np], no_priv], ignore_index=True)
    n_dropped = is_np.sum() - len(no_priv)
    if n_dropped:
        print(f"    [dedup] dropped {n_dropped} duplicate no_privacy row(s) "
              f"(kept 1 per (adaptation, seed) instead of 1 per nominal epsilon).")
    return deduped


def build_condition_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per (adaptation, mechanism, epsilon) mean/std/count across seeds -- the seed-aware
    replacement for the paper's Table 3, which reported single-seed point estimates with no
    variance. `_count` columns make the effective N per cell explicit rather than implicit."""
    metrics = _metric_columns(df)
    group_cols = ["adaptation", "mechanism", "epsilon"]
    agg = df.groupby(group_cols, dropna=False)[metrics].agg(["mean", "std", "count"])
    agg.columns = [f"{metric}_{stat}" for metric, stat in agg.columns]
    return agg.reset_index().sort_values(group_cols)


def build_mechanism_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per mechanism, averaged across its own epsilon values and seeds -- replaces the
    paper's Table 4 (which blended every mechanism x epsilon cell, including the
    quadruple-counted no_privacy baseline, into a single overall average). de-duplicates
    no_privacy first (see _dedup_no_privacy) and never collapses across mechanisms, so a
    reader sees mechanism-specific numbers rather than one score that mixes incomparable
    mechanisms and privacy budgets."""
    deduped = _dedup_no_privacy(df)
    metrics = _metric_columns(deduped)
    summary = deduped.groupby("mechanism")[metrics].mean().reset_index()
    n_rows = deduped.groupby("mechanism").size().rename("n_rows_averaged")
    return summary.merge(n_rows, on="mechanism")


def build_pathway_summary(decomposition_report: dict) -> pd.DataFrame:
    """Flattens decomposition_report.json's mediation_analysis output (path a/b/c/c',
    proportion mediated, bootstrap 95% CI) into one row per (metric, pathway). These numbers
    are already computed by run_decomposition_analysis but the paper's Discussion (S8) doesn't
    quote any of them -- this is meant to be pulled directly into that section, e.g. as
    "X% (95% CI [lo, hi]) of the epsilon -> truthfulness effect for DP-SGD is mediated by
    representation distortion" instead of the current purely-descriptive correlational prose.
    """
    rows = []
    for metric, pathways in decomposition_report.items():
        for pathway_name, result in pathways.items():
            if "mediation" not in pathway_name or not isinstance(result, dict) or "error" in result:
                continue
            ci = result.get("indirect_effect_ci95") or [None, None]
            rows.append({
                "metric": metric,
                "pathway": pathway_name,
                "path_a_treatment_to_mediator": result.get("path_a_treatment_to_mediator"),
                "path_b_mediator_to_outcome": result.get("path_b_mediator_to_outcome"),
                "path_c_total_effect": result.get("path_c_total_effect"),
                "path_c_prime_direct_effect": result.get("path_c_prime_direct_effect"),
                "proportion_mediated": result.get("proportion_mediated"),
                "indirect_effect_ci95_lo": ci[0],
                "indirect_effect_ci95_hi": ci[1],
                "n": result.get("n"),
            })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-csv", required=True, help="e.g. outputs/results.csv")
    ap.add_argument("--decomposition-json", default=None,
                    help="e.g. outputs/decomposition_report.json -- pathway summary is "
                         "skipped if not given")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.results_csv)
    missing = [c for c in ID_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{args.results_csv} is missing expected id column(s) {missing} -- "
                          f"is this a results.csv from run_experiment.py's run_condition()?")

    condition_table = build_condition_table(df)
    condition_path = out_dir / "results_table.csv"
    condition_table.to_csv(condition_path, index=False)
    seeds = sorted(df["seed"].unique().tolist())
    print(f"Wrote {condition_path} ({len(condition_table)} rows: per adaptation x mechanism x "
          f"epsilon, mean/std/count over seeds {seeds})")

    mechanism_summary = build_mechanism_summary(df)
    mechanism_path = out_dir / "mechanism_summary.csv"
    mechanism_summary.to_csv(mechanism_path, index=False)
    print(f"Wrote {mechanism_path} ({len(mechanism_summary)} rows, one per mechanism -- "
          f"no_privacy de-duplicated before averaging, see build_mechanism_summary docstring)")

    if args.decomposition_json:
        report = json.loads(Path(args.decomposition_json).read_text())
        pathway_summary = build_pathway_summary(report)
        pathway_path = out_dir / "pathway_summary.csv"
        pathway_summary.to_csv(pathway_path, index=False)
        print(f"Wrote {pathway_path} ({len(pathway_summary)} rows: mediation-analysis path "
              f"coefficients per (metric, pathway) -- for citing directly in S8 Discussion)")


if __name__ == "__main__":
    main()
