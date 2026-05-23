#!/usr/bin/env python3
"""
task2_2a_tuning.py — Parameter tuning for all classifiers
COSC3126 A3 — Census Income / Adult dataset

Tests each model with 5 different parameter configurations:
  - OneR           : minimum bucket size
  - J48            : confidence factor (pruning aggressiveness)
  - Random Forest  : number of trees
  - Bagging + J48  : number of bags        ← best Bagging from comparison
  - AdaBoost + DS  : number of iterations  ← best AdaBoost from comparison
  - MLP            : epochs and learning rate combinations
  - BayesNet       : search algorithm

Results saved to: adult/results/task2_2a/tuning/
  One .txt file per model-config combination.

Run from the adult/ folder:
    python3 task2_2a_tuning.py
"""

import subprocess
import sys
import time
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────

WEKA_JAR = "/Users/duong/Desktop/weka-3.9.6.app/Contents/app/weka.jar"
DATA_DIR  = Path(__file__).parent
TRAIN     = DATA_DIR / "data" / "converted" / "adult_train.arff"
TEST      = DATA_DIR / "data" / "converted" / "adult_test.arff"
RESULTS   = DATA_DIR / "results" / "task2_2a" / "tuning"

BASE_CMD  = ["java", "-Xmx2g", "-cp", str(WEKA_JAR)]

# ── Helpers ───────────────────────────────────────────────────────────────────

def run(label, cmd, out_file):
    print(f"\n{'─' * 60}")
    print(f"  {label}")
    print(f"  → {out_file.name}")
    print(f"{'─' * 60}")
    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - t0
    output = result.stdout + result.stderr
    with open(out_file, "w") as f:
        f.write(f"# {label}\n")
        f.write(f"# Command : {' '.join(cmd)}\n")
        f.write(f"# Elapsed : {elapsed:.1f}s\n\n")
        f.write(output)
    status = "OK" if result.returncode == 0 else f"ERROR (exit {result.returncode})"
    print(f"  {status} — {elapsed:.1f}s")
    if result.returncode != 0:
        print(f"  {result.stderr[:300]}")
    return result.returncode == 0


def weka(classname, *args):
    return BASE_CMD + [classname] + list(args)


def section(title):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def tune(model_key, classname, configs):
    """
    Run all 5 configs for one model.
    configs: list of (tag, opts) where tag is a short label for the filename.
    """
    section(f"TUNING — {model_key}")
    for tag, opts in configs:
        label = f"{model_key}  [{tag}]"
        out   = RESULTS / f"tuning_{model_key}_{tag}.txt"
        cmd   = weka(classname, *opts, "-t", str(TRAIN), "-T", str(TEST), "-c", "last")
        run(label, cmd, out)


# ── Tuning configurations ─────────────────────────────────────────────────────

# 1. OneR — vary minimum bucket size (-B)
#    Larger bucket → simpler, more generalised rule.
#    Smaller bucket → more specific rule, risks overfitting noise.
ONERCONFIGS = [
    ("B2",  ["-B", "2"]),
    ("B4",  ["-B", "4"]),
    ("B6",  ["-B", "6"]),    # Weka default
    ("B8",  ["-B", "8"]),
    ("B10", ["-B", "10"]),
]

# 2. J48 — vary confidence factor (-C) for post-pruning
#    Low C (0.05) → heavy pruning → simpler tree, higher bias.
#    High C (0.50) → minimal pruning → complex tree, higher variance.
J48CONFIGS = [
    ("C0.05", ["-C", "0.05", "-M", "2"]),
    ("C0.10", ["-C", "0.10", "-M", "2"]),
    ("C0.25", ["-C", "0.25", "-M", "2"]),   # Weka default
    ("C0.35", ["-C", "0.35", "-M", "2"]),
    ("C0.50", ["-C", "0.50", "-M", "2"]),
]

# 3. Random Forest — vary number of trees (-I)
#    More trees → lower variance, diminishing returns past ~200.
#    Fewer trees → faster but noisier predictions.
RFCONFIGS = [
    ("I10",  ["-I", "10",  "-num-slots", "0"]),
    ("I50",  ["-I", "50",  "-num-slots", "0"]),
    ("I100", ["-I", "100", "-num-slots", "0"]),   # previous run
    ("I200", ["-I", "200", "-num-slots", "0"]),
    ("I500", ["-I", "500", "-num-slots", "0"]),
]

# 4. Bagging + J48 — vary number of bags (-I)
#    Best Bagging base classifier from the comparison run.
#    More bags → more stable ensemble, diminishing returns past ~100.
BAGGINGCONFIGS = [
    ("I10",  ["-W", "weka.classifiers.trees.J48", "-I", "10"]),
    ("I25",  ["-W", "weka.classifiers.trees.J48", "-I", "25"]),
    ("I50",  ["-W", "weka.classifiers.trees.J48", "-I", "50"]),
    ("I100", ["-W", "weka.classifiers.trees.J48", "-I", "100"]),   # previous best
    ("I200", ["-W", "weka.classifiers.trees.J48", "-I", "200"]),
]

# 5. AdaBoost + DecisionStump — vary number of iterations (-I)
#    Best AdaBoost base classifier from the comparison run.
#    More iterations → more complex ensemble; DecisionStump is weak enough
#    that overfitting is minimal even at 200 iterations.
ADABOOSTCONFIGS = [
    ("I10",  ["-W", "weka.classifiers.trees.DecisionStump", "-I", "10"]),
    ("I25",  ["-W", "weka.classifiers.trees.DecisionStump", "-I", "25"]),
    ("I50",  ["-W", "weka.classifiers.trees.DecisionStump", "-I", "50"]),
    ("I100", ["-W", "weka.classifiers.trees.DecisionStump", "-I", "100"]),   # previous best
    ("I200", ["-W", "weka.classifiers.trees.DecisionStump", "-I", "200"]),
]

# 6. MLP — vary epochs (-N) and learning rate (-L) combinations
#    More epochs → longer training, potentially better convergence.
#    Lower LR → slower but more stable convergence.
#    Higher LR → faster but may overshoot.
MLPCONFIGS = [
    ("N50_L0.3",  ["-L", "0.3", "-M", "0.2", "-N", "50",  "-H", "a"]),
    ("N100_L0.1", ["-L", "0.1", "-M", "0.2", "-N", "100", "-H", "a"]),
    ("N100_L0.3", ["-L", "0.3", "-M", "0.2", "-N", "100", "-H", "a"]),   # previous run
    ("N200_L0.3", ["-L", "0.3", "-M", "0.2", "-N", "200", "-H", "a"]),
    ("N100_L0.5", ["-L", "0.5", "-M", "0.2", "-N", "100", "-H", "a"]),
]

# 7. BayesNet — vary search algorithm (-Q)
#    Different search strategies explore different graph structures.
#    K2           : greedy search with fixed node ordering (fast, deterministic).
#    HillClimber  : greedy hill climbing without ordering constraint (more flexible).
#    SimAnneal    : probabilistic search, can escape local optima (slower).
#    LAGDHillClimber : look-ahead hill climbing, better structure quality.
#    TabuSearch   : hill climbing with memory to avoid revisiting (avoids cycles).
BAYESNETCONFIGS = [
    ("K2",             ["-D", "-Q", "weka.classifiers.bayes.net.search.local.K2"]),
    ("HillClimber",    ["-D", "-Q", "weka.classifiers.bayes.net.search.local.HillClimber"]),
    ("SimulatedAnnealing", ["-D", "-Q", "weka.classifiers.bayes.net.search.local.SimulatedAnnealing"]),
    ("LAGDHillClimber",["-D", "-Q", "weka.classifiers.bayes.net.search.local.LAGDHillClimber"]),
    ("TabuSearch",     ["-D", "-Q", "weka.classifiers.bayes.net.search.local.TabuSearch"]),
]

# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if not Path(WEKA_JAR).exists():
        print(f"[ERROR] weka.jar not found:\n  {WEKA_JAR}")
        sys.exit(1)
    for f in [TRAIN, TEST]:
        if not f.exists():
            print(f"[ERROR] ARFF not found: {f}\n  Run main.py first.")
            sys.exit(1)

    RESULTS.mkdir(parents=True, exist_ok=True)

    print(f"\nWeka   : {WEKA_JAR}")
    print(f"Train  : {TRAIN}")
    print(f"Test   : {TEST}")
    print(f"Output : {RESULTS}/")
    print(f"\nTotal runs: 7 models × 5 configs = 35 experiments")
    print(f"Expected runtime: ~30–60 min (MLP configs are slowest)")

    t_total = time.time()

    tune("OneR",         "weka.classifiers.rules.OneR",                     ONERCONFIGS)
    tune("J48",          "weka.classifiers.trees.J48",                      J48CONFIGS)
    tune("RandomForest", "weka.classifiers.trees.RandomForest",             RFCONFIGS)
    tune("Bagging_J48",  "weka.classifiers.meta.Bagging",                   BAGGINGCONFIGS)
    tune("AdaBoost_DS",  "weka.classifiers.meta.AdaBoostM1",                ADABOOSTCONFIGS)
    tune("MLP",          "weka.classifiers.functions.MultilayerPerceptron", MLPCONFIGS)
    tune("BayesNet",     "weka.classifiers.bayes.BayesNet",                 BAYESNETCONFIGS)

    elapsed = time.time() - t_total
    section(f"ALL DONE — total {elapsed/60:.1f} min")
    print(f"  35 result files saved to: {RESULTS}/\n")
