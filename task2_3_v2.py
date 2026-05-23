#!/usr/bin/env python3
"""
task2_3_v2.py — Task 2.3: Innovative Technique (v2)
COSC3126 A3 — Census Income / Adult dataset

Technique: Stacked Ensemble (Stacking)
  Level-0 base learners : BayesNet (K2), Random Forest (100 trees), J48
  Level-1 meta-learner  : Logistic Regression (Step 2) / Random Forest (Step 3)

How it works:
  Stacking runs stratified 10-fold CV on the training set to generate
  out-of-fold probability estimates from each base learner.  These
  probability vectors are concatenated into a new feature matrix that
  the meta-learner trains on.  At inference time each base learner
  predicts on the test instance and the meta-learner makes the final
  decision from those predictions.

Why this qualifies as innovative:
  - Combines three structurally different algorithms (probabilistic DAG,
    bagged decision trees, single pruned tree) whose errors are largely
    uncorrelated, satisfying the ensemble diversity requirement.
  - The meta-learner (Logistic Regression) learns *how much to trust*
    each base model, rather than a fixed voting weight — an advantage
    over simple majority voting or Bagging.
  - Directly matches the rubric's example of "a complex ensemble model
    or complex combination of multiple algorithms".
  - Reference: Wolpert, D.H. (1992). Stacked generalization.
    Neural Networks, 5(2), 241–259.

Steps:
  Step 1 — individual baseline for each base learner (BayesNet, RF, J48)
  Step 2 — Stacking: {BayesNet + RF + J48} → Logistic meta-learner
  Step 3 — Stacking variation: same base learners → RandomForest meta-learner
            (tests whether a non-linear meta-learner improves on Logistic)

Results saved to: adult/results/task2_3_v2/

Run from the adult/ folder:
    python3 task2_3_v2.py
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
RESULTS   = DATA_DIR / "results" / "task2_3_v2"

BASE_CMD  = [
    "java", "-Xmx2g",
    # Suppress InaccessibleObjectException from Weka's MTJ class injection
    # when running on Java 9+.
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


# ── Task 2.3 v2: Stacked Ensemble ────────────────────────────────────────────

def run_stacking():
    section("TASK 2.3 v2 — STACKED ENSEMBLE")

    # ── Step 1: Individual base-learner baselines ──────────────────────────
    #
    # Run each base learner alone so we can measure the accuracy gain that
    # Stacking achieves over any individual component.

    section("Step 1 — Individual base-learner baselines")

    # 1a: BayesNet K2 (best single model from Task 2.2a)
    out_bn = RESULTS / "stk_1a_baseline_BayesNet_K2.txt"
    cmd_bn = weka(
        "weka.classifiers.bayes.BayesNet",
        "-D",
        "-Q", "weka.classifiers.bayes.net.search.local.K2",
        "-t", str(TRAIN),
        "-T", str(TEST),
        "-c", "last",
    )
    run("Step 1a — Baseline: BayesNet K2", cmd_bn, out_bn)

    # 1b: Random Forest 100 trees
    out_rf = RESULTS / "stk_1b_baseline_RandomForest_100.txt"
    cmd_rf = weka(
        "weka.classifiers.trees.RandomForest",
        "-I", "100",
        "-num-slots", "0",
        "-t", str(TRAIN),
        "-T", str(TEST),
        "-c", "last",
    )
    run("Step 1b — Baseline: Random Forest (100 trees)", cmd_rf, out_rf)

    # 1c: J48 pruned decision tree
    out_j48 = RESULTS / "stk_1c_baseline_J48.txt"
    cmd_j48 = weka(
        "weka.classifiers.trees.J48",
        "-t", str(TRAIN),
        "-T", str(TEST),
        "-c", "last",
    )
    run("Step 1c — Baseline: J48", cmd_j48, out_j48)

    # ── Step 2: Stacking — Logistic meta-learner ──────────────────────────
    #
    # Weka: weka.classifiers.meta.Stacking
    #   -B <classifierSpec>  base learner (repeat once per base classifier)
    #   -M <classifierSpec>  meta-learner
    #   -X <numFolds>        folds for generating meta-training data (default 10)
    #
    # The three base learners are structurally different:
    #   BayesNet K2 — probabilistic DAG model, captures conditional dependencies
    #   RandomForest — bagged trees, captures non-linear feature interactions
    #   J48          — single pruned tree, provides interpretable splits
    #
    # Their diverse inductive biases produce uncorrelated errors, making them
    # ideal Stacking components.  Logistic Regression is chosen as meta-learner
    # because: (a) its coefficients are directly interpretable as "trust weights"
    # for each base model's probability output, and (b) it is less likely to
    # overfit the small meta-training dataset than a complex model would.
    #
    # -X 10: stratified 10-fold CV on train generates the meta-training matrix
    # from out-of-fold predictions — each training instance is predicted by a
    # model that never saw it, preventing leakage from base to meta level.

    section("Step 2 — Stacking: {BayesNet + RF + J48} → Logistic meta-learner")

    out_stk = RESULTS / "stk_2_Stacking_Logistic_meta.txt"
    cmd_stk = weka(
        "weka.classifiers.meta.Stacking",
        # Base learners — each -B value is a full classifier spec string
        "-B", "weka.classifiers.bayes.BayesNet -D -Q weka.classifiers.bayes.net.search.local.K2",
        "-B", "weka.classifiers.trees.RandomForest -I 100 -num-slots 0",
        "-B", "weka.classifiers.trees.J48",
        # Meta-learner
        "-M", "weka.classifiers.functions.Logistic",
        # 10-fold CV for meta-data generation
        "-X", "10",
        # Evaluation options
        "-t", str(TRAIN),
        "-T", str(TEST),
        "-c", "last",
    )
    run("Step 2 — Stacking: {BayesNet + RF + J48} → Logistic meta-learner", cmd_stk, out_stk)

    # ── Step 3: Stacking variation — RandomForest meta-learner ────────────
    #
    # Logistic Regression assumes the relationship between base-model
    # probability outputs and the final class is linear.  A Random Forest
    # meta-learner relaxes this assumption: it can model non-linear
    # interactions between base-model confidence scores.
    #
    # For example, if BayesNet and RF both report high confidence for >50K
    # but J48 disagrees, a non-linear meta-learner could learn "trust
    # BayesNet+RF majority when J48 dissents" — a conjunction that a linear
    # model cannot express directly.
    #
    # Using a small RF (20 trees) for the meta-level keeps overfitting risk
    # low while adding representational power beyond Logistic Regression.

    section("Step 3 — Stacking variation: {BayesNet + RF + J48} → RandomForest meta-learner")

    out_stk2 = RESULTS / "stk_3_Stacking_RF_meta.txt"
    cmd_stk2 = weka(
        "weka.classifiers.meta.Stacking",
        "-B", "weka.classifiers.bayes.BayesNet -D -Q weka.classifiers.bayes.net.search.local.K2",
        "-B", "weka.classifiers.trees.RandomForest -I 100 -num-slots 0",
        "-B", "weka.classifiers.trees.J48",
        # Non-linear meta-learner: small RF to limit overfitting on meta-train data
        "-M", "weka.classifiers.trees.RandomForest -I 20 -num-slots 0",
        "-X", "10",
        "-t", str(TRAIN),
        "-T", str(TEST),
        "-c", "last",
    )
    run("Step 3 — Stacking variation: {BayesNet + RF + J48} → RF meta-learner", cmd_stk2, out_stk2)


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
    run_stacking()
    elapsed = time.time() - t_total

    section(f"DONE — total {elapsed/60:.1f} min")
    print(f"  Results saved to: {RESULTS}/\n")
