#!/usr/bin/env python3
"""
task2_2a.py — Task 2.2a: Classification
COSC3126 A3 — Census Income / Adult dataset

Runs 2 baselines + single classifiers + Bagging/AdaBoost with multiple
base learners to identify which combination gives the best performance.

Results saved to: adult/results/task2_2a/
  clf_baseline_*/    — OneR, J48
  clf_single_*/      — Random Forest, MLP, Bayes Network
  clf_bagging_*/     — Bagging × 3 base classifiers
  clf_adaboost_*/    — AdaBoost × 3 base classifiers

Run from the adult/ folder:
    python3 task2_2a.py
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
RESULTS   = DATA_DIR / "results" / "task2_2a"

BASE_CMD  = [
    "java", "-Xmx2g",
    # Suppress InaccessibleObjectException from Weka's MTJ class injection on Java 9+.
    # Without this every result file ends with a long stack trace (results are still correct).
    "--add-opens", "java.base/java.lang=ALL-UNNAMED",
    "-cp", str(WEKA_JAR),
]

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
        print(f"  {result.stderr[:400]}")
    return result.returncode == 0


def weka(classname, *args):
    return BASE_CMD + [classname] + list(args)


def section(title):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def run_group(group_label, entries):
    section(group_label)
    for label, classname, opts in entries:
        safe = label.replace(" ", "_").replace("/", "").replace("(", "").replace(")", "").replace("—", "").strip("_")
        out  = RESULTS / f"{safe}.txt"
        cmd  = weka(classname, *opts, "-t", str(TRAIN), "-T", str(TEST), "-c", "last")
        run(label, cmd, out)


# ── Baselines ─────────────────────────────────────────────────────────────────

BASELINES = [
    (
        "clf_baseline_OneR",
        "weka.classifiers.rules.OneR",
        [],
    ),
    (
        "clf_baseline_J48",
        "weka.classifiers.trees.J48",
        ["-C", "0.25", "-M", "2"],
    ),
]

# ── Single advanced classifiers ───────────────────────────────────────────────

SINGLE = [
    (
        "clf_single_RandomForest_100trees",
        "weka.classifiers.trees.RandomForest",
        ["-I", "100", "-num-slots", "0"],
    ),
    (
        "clf_single_MLP",
        "weka.classifiers.functions.MultilayerPerceptron",
        [
            "-L", "0.3",    # learning rate
            "-M", "0.2",    # momentum
            "-N", "100",    # epochs
            "-H", "a",      # hidden layer = (inputs + outputs) / 2
        ],
    ),
    (
        "clf_single_BayesNetwork_K2",
        "weka.classifiers.bayes.BayesNet",
        [
            "-D",
            "-Q", "weka.classifiers.bayes.net.search.local.K2",
            # Do NOT add -- here: it swallows -t/-T/-c causing "No training file" error.
        ],
    ),
]

# ── Bagging with multiple base classifiers ────────────────────────────────────
#
# Base classifiers compared:
#   J48          — full decision tree; deep, low bias, high variance → Bagging helps most
#   REPTree      — faster pruned tree; good balance of speed and accuracy
#   RandomTree   — random feature subset at each node; complements Bagging well
#
# 100 bags used throughout for a fair comparison.

BAGGING = [
    (
        "clf_bagging_J48_100bags",
        "weka.classifiers.meta.Bagging",
        # -num-slots 0 : use all available CPU cores for parallel bag training.
        # Reduces wall-clock time from ~45s to ~10s on a multi-core machine.
        ["-W", "weka.classifiers.trees.J48", "-I", "100", "-num-slots", "0"],
    ),
    (
        "clf_bagging_REPTree_100bags",
        "weka.classifiers.meta.Bagging",
        ["-W", "weka.classifiers.trees.REPTree", "-I", "100", "-num-slots", "0"],
    ),
    (
        "clf_bagging_RandomTree_100bags",
        "weka.classifiers.meta.Bagging",
        ["-W", "weka.classifiers.trees.RandomTree", "-I", "100", "-num-slots", "0"],
    ),
]

# ── AdaBoost with multiple base classifiers ───────────────────────────────────
#
# Base classifiers compared:
#   DecisionStump — single-level tree; the canonical AdaBoost base learner,
#                   weak enough that boosting provides maximum lift
#   J48           — stronger base; boosting may overfit but worth comparing
#   REPTree       — mid-strength; often a good compromise for AdaBoost
#
# 100 iterations used throughout for a fair comparison.

ADABOOST = [
    (
        "clf_adaboost_DecisionStump_100iter",
        "weka.classifiers.meta.AdaBoostM1",
        ["-W", "weka.classifiers.trees.DecisionStump", "-I", "100"],
    ),
    (
        "clf_adaboost_J48_100iter",
        "weka.classifiers.meta.AdaBoostM1",
        ["-W", "weka.classifiers.trees.J48", "-I", "100"],
    ),
    (
        "clf_adaboost_REPTree_100iter",
        "weka.classifiers.meta.AdaBoostM1",
        ["-W", "weka.classifiers.trees.REPTree", "-I", "100"],
    ),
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

    t_total = time.time()

    run_group("BASELINES", BASELINES)
    run_group("SINGLE ADVANCED CLASSIFIERS", SINGLE)
    run_group("BAGGING — base classifier comparison", BAGGING)
    run_group("ADABOOST — base classifier comparison", ADABOOST)

    elapsed = time.time() - t_total
    section(f"DONE — total {elapsed/60:.1f} min")
    print(f"  Results saved to: {RESULTS}/\n")
