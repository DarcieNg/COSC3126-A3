#!/usr/bin/env python3
"""
task2_3.py — Task 2.3: Innovative Technique
COSC3126 A3 — Census Income / Adult dataset

Technique: CFS (Correlation-based Feature Selection) + BestFirst search
identifies the minimal non-redundant attribute subset, then Random Forest
is trained only on those attributes via AttributeSelectedClassifier.

Why this qualifies as innovative:
  - CfsSubsetEval selects attributes correlated with the class but NOT with
    each other, removing redundancy that can hurt model accuracy.
  - Wrapping selection inside AttributeSelectedClassifier creates a single
    reproducible pipeline — no manual attribute removal needed.
  - The selection report (step 1) identifies which attributes matter most,
    directly supporting the Task 2.1 insight goals.

Results saved to: adult/results/task2_3/

Run from the adult/ folder:
    python3 task2_3.py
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
RESULTS   = DATA_DIR / "results" / "task2_3"

BASE_CMD  = [
    "java", "-Xmx2g",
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


# ── Task 2.3: Innovative technique ───────────────────────────────────────────

def run_innovative():
    section("TASK 2.3 — INNOVATIVE TECHNIQUE")

    # Step 1: CFS attribute selection report via AttributeSelectedClassifier + ZeroR
    # weka.attributeSelection.AttributeSelection's standalone main() is broken in
    # Weka 3.9.6 (emits only "-E" regardless of arguments). Instead we use
    # AttributeSelectedClassifier with ZeroR as a dummy base learner — the same
    # code path as Step 2 — which reliably prints the selected attribute subset
    # and CFS evaluation metrics.  ZeroR accuracy is irrelevant; we only need
    # the "Selected attributes:" lines in the model output.
    out_sel = RESULTS / "innov_1_CFS_attribute_selection.txt"
    cmd_sel = weka(
        "weka.classifiers.meta.AttributeSelectedClassifier",
        "-E", "weka.attributeSelection.CfsSubsetEval",
        "-S", "weka.attributeSelection.BestFirst -D 1 -N 5",
        "-W", "weka.classifiers.rules.ZeroR",
        "-t", str(TRAIN),
        "-c", "last",
    )
    run("Step 1 — CFS + BestFirst attribute selection report (via ZeroR dummy)", cmd_sel, out_sel)

    # Step 2: AttributeSelectedClassifier — RF trained only on CFS-selected attrs
    # Fix: -t / -T / -c MUST come before -- so Weka's AbstractClassifier parser
    # sees them as general evaluation options.  Anything after -- is forwarded to
    # the base classifier (RandomForest); if -t/-T/-c are placed after --, they
    # are passed to RF which doesn't recognise them → "No training file" error.
    out_asc = RESULTS / "innov_2_AttributeSelectedClassifier_RF.txt"
    cmd_asc = weka(
        "weka.classifiers.meta.AttributeSelectedClassifier",
        "-E", "weka.attributeSelection.CfsSubsetEval",
        "-S", "weka.attributeSelection.BestFirst -D 1 -N 5",
        "-W", "weka.classifiers.trees.RandomForest",
        "-t", str(TRAIN),
        "-T", str(TEST),
        "-c", "last",
        "--", "-I", "100", "-num-slots", "0",
    )
    run("Step 2 — CFS + BestFirst + Random Forest (AttributeSelectedClassifier)", cmd_asc, out_asc)

    # Step 3: CFS + BayesNet — compare against the best classifier from Task 2.2a.
    # BayesNet (K2) achieved 86.14% test accuracy on all 14 attributes.
    # BayesNet internally models attribute correlations via a learned DAG, so it may
    # already handle redundancy well — CFS may not add benefit, or could even remove
    # attributes BayesNet uses to build informative edges.
    # Expected outcome: CFS+BayesNet ≈ full BayesNet if the network already captures
    # the right dependencies; worse if removing attributes breaks useful edges.
    # out_bn = RESULTS / "innov_3_CFS_BayesNet.txt"
    # cmd_bn = weka(
    #     "weka.classifiers.meta.AttributeSelectedClassifier",
    #     "-E", "weka.attributeSelection.CfsSubsetEval",
    #     "-S", "weka.attributeSelection.BestFirst -D 1 -N 5",
    #     "-W", "weka.classifiers.bayes.BayesNet",
    #     "-t", str(TRAIN),
    #     "-T", str(TEST),
    #     "-c", "last",
    #     "--", "-D", "-Q", "weka.classifiers.bayes.net.search.local.K2",
    # )
    # run("Step 3 — CFS + BestFirst + BayesNet K2 (AttributeSelectedClassifier)", cmd_bn, out_bn)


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
    run_innovative()
    elapsed = time.time() - t_total

    section(f"DONE — total {elapsed/60:.1f} min")
    print(f"  Results saved to: {RESULTS}/\n")
