#!/usr/bin/env python3
"""
run_task2.py
Automates Weka experiments for COSC3126 A3 — Task 2 (Census Income / Adult dataset).

Task 2.1  — Defined in report (no Weka runs needed).
Task 2.2  — Advanced techniques: classification, clustering, association rules.
Task 2.3  — Innovative technique: CFS attribute selection + Random Forest.

Run from the adult/ folder:
    python3 run_task2.py

Results are saved to adult/results/
Expected total runtime: ~15–25 min (MLP and EM are the slowest steps).

Fixes applied vs original version:
  1. run() now always captures both stdout + stderr (classifiers output to stderr).
  2. CFS BestFirst options passed as separate args, not one bundled string.
  3. Apriori: fnlwgt removed before association mining (it dominated all rules).
  4. Apriori: lower delta (-d 0.01) so support decreases gradually; more rules found.
  5. Apriori: three configs now use meaningfully different support floors.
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
RESULTS   = DATA_DIR / "results"

BASE_CMD  = ["java", "-Xmx2g", "-cp", str(WEKA_JAR)]

# ── Helpers ───────────────────────────────────────────────────────────────────

def run(label, cmd, out_file):
    """Run a Weka command, save output to file."""
    print(f"\n{'─' * 60}")
    print(f"  {label}")
    print(f"  → {out_file.name}")
    print(f"{'─' * 60}")
    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - t0

    # FIX 1: always capture both stdout AND stderr.
    # Weka writes evaluation results to stderr even on success.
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


def run_filter(label, args, out_path):
    """Run a Weka filter and report result."""
    cmd = weka("weka.filters.unsupervised.attribute.Remove", *args)
    result = subprocess.run(cmd, capture_output=True, text=True)
    msg = "OK" if result.returncode == 0 else f"FAILED — {result.stderr[:200]}"
    print(f"  {label} — {msg}")
    return result.returncode == 0


# ── Pre-processing ────────────────────────────────────────────────────────────

def build_preprocessed_arffs():
    """
    Two pre-processing steps:

    1. Discretize numeric attributes (5 equal-frequency bins) → required by Apriori.
    2. Remove fnlwgt (attribute 3) from the discretized ARFF before association mining.
       fnlwgt is a census survey weight variable — not a real predictor — and its
       heavily skewed distribution dominated all Apriori rules in the original run,
       preventing any income-related rules from appearing.
    """
    section("PRE-PROCESSING")

    disc_train = DATA_DIR / "data" / "converted" / "adult_train_disc.arff"
    disc_test  = DATA_DIR / "data" / "converted" / "adult_test_disc.arff"
    assoc_arff = DATA_DIR / "data" / "converted" / "adult_train_assoc.arff"

    # Step 1: discretize
    for src, dst in [(TRAIN, disc_train), (TEST, disc_test)]:
        cmd = weka(
            "weka.filters.unsupervised.attribute.Discretize",
            "-B", "5",
            "-i", str(src),
            "-o", str(dst),
        )
        result = subprocess.run(cmd, capture_output=True, text=True)
        msg = "OK" if result.returncode == 0 else f"FAILED — {result.stderr[:200]}"
        print(f"  Discretize {dst.name} — {msg}")

    # Step 2: remove fnlwgt (index 3) from discretized train for association rules
    cmd = weka(
        "weka.filters.unsupervised.attribute.Remove",
        "-R", "3",          # fnlwgt is attribute 3
        "-i", str(disc_train),
        "-o", str(assoc_arff),
    )
    result = subprocess.run(cmd, capture_output=True, text=True)
    msg = "OK" if result.returncode == 0 else f"FAILED — {result.stderr[:200]}"
    print(f"  Remove fnlwgt → {assoc_arff.name} — {msg}")

    return disc_train, assoc_arff


# ── Task 2.2a: Classification ─────────────────────────────────────────────────
#
# Two baselines + five advanced models.
# Evaluated on the supplied test set (adult_test.arff).
# -i  : per-class precision, recall, F-measure, ROC area.
# -c last : income is the class attribute (last column).

CLASSIFIERS = [
    (
        "Baseline — OneR",
        "weka.classifiers.rules.OneR",
        [],
    ),
    (
        "Baseline — J48 decision tree",
        "weka.classifiers.trees.J48",
        ["-C", "0.25", "-M", "2"],
    ),
    (
        "Advanced — Random Forest (100 trees)",
        "weka.classifiers.trees.RandomForest",
        ["-I", "100", "-num-slots", "0"],   # -num-slots 0: use all CPU cores
    ),
    (
        "Advanced — Bagging with J48 (100 bags)",
        "weka.classifiers.meta.Bagging",
        ["-W", "weka.classifiers.trees.J48", "-I", "100"],
    ),
    (
        "Advanced — AdaBoost with J48 (100 iterations)",
        "weka.classifiers.meta.AdaBoostM1",
        ["-W", "weka.classifiers.trees.J48", "-I", "100"],
    ),
    (
        "Advanced — Neural Network MLP",
        "weka.classifiers.functions.MultilayerPerceptron",
        [
            "-L", "0.3",    # learning rate
            "-M", "0.2",    # momentum
            "-N", "100",    # epochs (raise to 500 for better accuracy, slower)
            "-H", "a",      # hidden layer size = (inputs + outputs) / 2
        ],
    ),
    (
        "Advanced — Bayes Network",
        "weka.classifiers.bayes.BayesNet",
        [
            "-D",
            "-Q", "weka.classifiers.bayes.net.search.local.K2",
            # Note: K2 defaults are already -P 2 -S BAYES.
            # Do NOT use -- here: it swallows -t/-T/-c causing "No training file" error.
        ],
    ),
]


def run_classification():
    section("TASK 2.2a — CLASSIFICATION")
    for label, classname, opts in CLASSIFIERS:
        safe = label.replace(" ", "_").replace("/", "").replace("—", "").strip("_")
        out  = RESULTS / f"clf_{safe}.txt"
        cmd  = weka(classname, *opts, "-t", str(TRAIN), "-T", str(TEST), "-c", "last")
        run(label, cmd, out)


# ── Task 2.2b: Clustering ─────────────────────────────────────────────────────
#
# -c last : class label used for post-hoc cluster-vs-class evaluation only,
#           NOT used during clustering itself.
# K-Means k=3,5,8 explores different granularities.
# EM with -N -1 auto-selects k via cross-validation.

CLUSTERERS = [
    (
        "K-Means k=3",
        "weka.clusterers.SimpleKMeans",
        ["-N", "3", "-I", "500", "-S", "10"],
    ),
    (
        "K-Means k=5",
        "weka.clusterers.SimpleKMeans",
        ["-N", "5", "-I", "500", "-S", "10"],
    ),
    (
        "K-Means k=8",
        "weka.clusterers.SimpleKMeans",
        ["-N", "8", "-I", "500", "-S", "10"],
    ),
    (
        "EM clustering auto-k",
        "weka.clusterers.EM",
        ["-I", "100", "-N", "-1", "-M", "1.0E-6", "-S", "100"],
    ),
]


def run_clustering():
    section("TASK 2.2b — CLUSTERING")
    for label, classname, opts in CLUSTERERS:
        safe = label.replace(" ", "_").replace("=", "")
        out  = RESULTS / f"clu_{safe}.txt"
        cmd  = weka(classname, *opts, "-t", str(TRAIN), "-c", "last")
        run(label, cmd, out)


# ── Task 2.2c: Association Rules ──────────────────────────────────────────────
#
# Uses adult_train_assoc.arff (discretized, fnlwgt removed).
#
# FIX 3 & 4: three configs now have meaningfully different support floors and
# a small delta (-d 0.01) so Apriori decreases support gradually and finds
# income-related rules rather than stopping at the first high-support plateau.
#
# -N 20    : return top 20 rules
# -M       : minimum support lower bound
# -C       : minimum confidence
# -d 0.01  : decrease support by 1% each cycle (default 5% was too coarse)

APRIORI_CONFIGS = [
    (
        "Apriori  support>=0.20  confidence>=0.80",
        ["-N", "20", "-M", "0.20", "-C", "0.80", "-d", "0.01"],
    ),
    (
        "Apriori  support>=0.10  confidence>=0.70",
        ["-N", "20", "-M", "0.10", "-C", "0.70", "-d", "0.01"],
    ),
    (
        "Apriori  support>=0.05  confidence>=0.60",
        ["-N", "20", "-M", "0.05", "-C", "0.60", "-d", "0.01"],
    ),
]


def run_association(assoc_arff):
    section("TASK 2.2c — ASSOCIATION RULES")
    for label, opts in APRIORI_CONFIGS:
        safe = label.replace(" ", "_").replace("=", "").replace(">", "")
        out  = RESULTS / f"assoc_{safe}.txt"
        cmd  = weka("weka.associations.Apriori", *opts, "-t", str(assoc_arff))
        run(label, cmd, out)


# ── Task 2.3: Innovative technique ───────────────────────────────────────────
#
# Technique: CFS (Correlation-based Feature Selection) + BestFirst search
# identifies the minimal non-redundant attribute subset, then Random Forest
# is trained only on those attributes via AttributeSelectedClassifier.
#
# Why innovative:
#   - CfsSubsetEval selects attributes correlated with the class but not with
#     each other, removing redundancy that hurts accuracy.
#   - Wrapping selection inside AttributeSelectedClassifier means selection and
#     training happen in one reproducible pipeline — no manual attribute removal.
#   - The selected subset report (step 1) identifies which attributes matter most,
#     which directly answers Task 2.1's goal of extracting meaningful insights.


def run_innovative():
    section("TASK 2.3 — INNOVATIVE TECHNIQUE")

    # Step 1: standalone attribute selection — shows which attributes are selected
    # FIX 2: BestFirst options passed as separate args, not one bundled string.
    out_sel = RESULTS / "innov_1_CFS_attribute_selection.txt"
    cmd_sel = weka(
        "weka.attributeSelection.AttributeSelection",
        "-E", "weka.attributeSelection.CfsSubsetEval",
        "-S", "weka.attributeSelection.BestFirst",
        "-D", "1",      # search direction: forward
        "-N", "5",      # terminate after 5 non-improving nodes
        "-i", str(TRAIN),
        "-c", "last",
    )
    run("CFS + BestFirst — attribute selection report", cmd_sel, out_sel)

    # Step 2: AttributeSelectedClassifier — RF trained on CFS-selected attrs only
    out_asc = RESULTS / "innov_2_AttributeSelectedClassifier_RF.txt"
    cmd_asc = weka(
        "weka.classifiers.meta.AttributeSelectedClassifier",
        "-E", "weka.attributeSelection.CfsSubsetEval",
        "-S", "weka.attributeSelection.BestFirst",
        "-W", "weka.classifiers.trees.RandomForest",
        "--", "-I", "100", "-num-slots", "0",
        "-t", str(TRAIN),
        "-T", str(TEST),
        "-c", "last",
    )
    run("CFS + BestFirst + Random Forest (AttributeSelectedClassifier)", cmd_asc, out_asc)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if not Path(WEKA_JAR).exists():
        print(f"[ERROR] weka.jar not found:\n  {WEKA_JAR}")
        sys.exit(1)
    for f in [TRAIN, TEST]:
        if not f.exists():
            print(f"[ERROR] ARFF not found: {f}\n  Run main.py first.")
            sys.exit(1)

    RESULTS.mkdir(exist_ok=True)

    print(f"\nWeka   : {WEKA_JAR}")
    print(f"Train  : {TRAIN}")
    print(f"Test   : {TEST}")
    print(f"Output : {RESULTS}/")

    t_total = time.time()

    _, assoc_arff = build_preprocessed_arffs()
    run_classification()
    run_clustering()
    run_association(assoc_arff)
    run_innovative()

    elapsed = time.time() - t_total
    section(f"ALL DONE — total {elapsed/60:.1f} min")
    print(f"  Results saved to: {RESULTS}/\n")
