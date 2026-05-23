#!/usr/bin/env python3
"""
task2_2b.py — Task 2.2b: Clustering + Task 2.2c: Association Rules
COSC3126 A3 — Census Income / Adult dataset

Clustering : K-Means (k=3,5,8) and EM (auto-k).
Association: Apriori at three support/confidence thresholds.
             Runs on a pre-processed ARFF (discretized, fnlwgt removed).
Results saved to: adult/results/task2_2b/

Run from the adult/ folder:
    python3 task2_2b.py
"""

import subprocess
import sys
import time
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────

WEKA_JAR  = "/Users/duong/Desktop/weka-3.9.6.app/Contents/app/weka.jar"
DATA_DIR  = Path(__file__).parent
TRAIN     = DATA_DIR / "data" / "converted" / "adult_train.arff"
RESULTS   = DATA_DIR / "results" / "task2_2b"

BASE_CMD  = [
    "java", "-Xmx2g",
    # Fix: --add-opens suppresses InaccessibleObjectException thrown by Weka's
    # MTJ class injection when running on Java 9+. Without this, clustering
    # completes successfully but prints a long stack trace at the end.
    "--add-opens", "java.base/java.lang=ALL-UNNAMED",
    "-cp", str(WEKA_JAR),
]

# ── Helpers ───────────────────────────────────────────────────────────────────

def run(label, cmd, out_file, suppress=None):
    """
    Run a Weka command and save output to out_file.

    suppress: optional list of substrings — any output line containing one of
              these strings is dropped before writing.  Used to remove
              informational messages that are hardcoded in Weka and cannot be
              disabled via CLI flags (e.g. SimpleKMeans always prints
              "Missing values globally replaced with mean/mode" even when there
              are none, because the message is emitted unconditionally inside
              buildClusterer()).
    """
    print(f"\n{'─' * 60}")
    print(f"  {label}")
    print(f"  → {out_file.name}")
    print(f"{'─' * 60}")
    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - t0
    output = result.stdout + result.stderr
    if suppress:
        output = "\n".join(
            line for line in output.splitlines()
            if not any(s in line for s in suppress)
        ) + "\n"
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


# ── Pre-processing ────────────────────────────────────────────────────────────

def build_clustering_arff():
    """
    Produce adult_train_nomissing.arff for clustering.

    The Adult dataset has missing values (encoded as '?') in three attributes:
      workclass (1,836 instances), occupation (1,843), native-country (583).

    SimpleKMeans replaces missing values on-the-fly with attribute mean/mode and
    prints "Missing values globally replaced with mean/mode" for each cluster run.
    Pre-applying ReplaceMissingValues makes the substitution explicit, removes the
    warning from all output files, and ensures EM and K-Means operate on identical
    data.
    """
    nomissing = DATA_DIR / "data" / "converted" / "adult_train_nomissing.arff"
    cmd = weka(
        "weka.filters.unsupervised.attribute.ReplaceMissingValues",
        "-i", str(TRAIN),
        "-o", str(nomissing),
    )
    result = subprocess.run(cmd, capture_output=True, text=True)
    msg = "OK" if result.returncode == 0 else f"FAILED — {result.stderr[:200]}"
    print(f"  ReplaceMissingValues → {nomissing.name}  {msg}")
    return nomissing


def build_assoc_arff():
    """
    Produce two ARFF files for Apriori:

    adult_train_assoc.arff  (standard)
      Step 1 — Discretize all numerics into 5 equal-frequency bins.
      Step 2 — Remove fnlwgt (attr 3): census sampling weight, not a predictor;
               dominated all rules in early runs.

    adult_train_assoc_focused.arff  (focused)
      Step 3 — Also remove race (attr 9) and native-country (attr 14) from the
               original discretized file. These two attributes cover 85% and 90%
               of instances respectively (race=White, native-country=United-States),
               flooding the rule space at support >= 0.80 and preventing any
               income-related rules from surfacing. The focused ARFF enables a
               much lower support threshold (0.02) where income rules can appear.
    """
    section("PRE-PROCESSING — building association ARFFs (discretize + remove)")

    disc_train        = DATA_DIR / "data" / "converted" / "adult_train_disc.arff"
    assoc_arff        = DATA_DIR / "data" / "converted" / "adult_train_assoc.arff"
    assoc_focused     = DATA_DIR / "data" / "converted" / "adult_train_assoc_focused.arff"

    # Step 1: discretize
    cmd = weka(
        "weka.filters.unsupervised.attribute.Discretize",
        "-B", "5",
        "-i", str(TRAIN),
        "-o", str(disc_train),
    )
    result = subprocess.run(cmd, capture_output=True, text=True)
    msg = "OK" if result.returncode == 0 else f"FAILED — {result.stderr[:200]}"
    print(f"  Discretize → {disc_train.name}  {msg}")

    # Step 2: remove fnlwgt (attribute index 3) → standard assoc ARFF
    cmd = weka(
        "weka.filters.unsupervised.attribute.Remove",
        "-R", "3",
        "-i", str(disc_train),
        "-o", str(assoc_arff),
    )
    result = subprocess.run(cmd, capture_output=True, text=True)
    msg = "OK" if result.returncode == 0 else f"FAILED — {result.stderr[:200]}"
    print(f"  Remove fnlwgt → {assoc_arff.name}  {msg}")

    # Step 3: remove fnlwgt (3) + race (9) + native-country (14) → focused assoc ARFF.
    # Indices are from the original discretized ARFF (before any removal).
    # race=White ~85%, native-country=United-States ~90%: removing them stops these
    # dominant items from saturating every rule at support >= 0.80.
    cmd = weka(
        "weka.filters.unsupervised.attribute.Remove",
        "-R", "3,9,14",
        "-i", str(disc_train),
        "-o", str(assoc_focused),
    )
    result = subprocess.run(cmd, capture_output=True, text=True)
    msg = "OK" if result.returncode == 0 else f"FAILED — {result.stderr[:200]}"
    print(f"  Remove fnlwgt+race+native-country → {assoc_focused.name}  {msg}")

    return assoc_arff, assoc_focused


# ── Task 2.2b: Clustering ─────────────────────────────────────────────────────
#
# -c last : class label used only for post-hoc cluster-vs-class evaluation,
#           NOT used during clustering itself.
# K-Means k=3,5,8 explores different granularities.
# EM with -N -1 auto-selects k via cross-validation (slowest step).

CLUSTERERS = [
    (
        # k=2 added to directly compare K-Means against EM, which auto-selected k=2.
        # This isolates whether EM's advantage is the number of clusters (k=2) or its
        # soft probabilistic assignments and per-cluster covariance model.
        "K-Means k=2",
        "weka.clusterers.SimpleKMeans",
        ["-N", "2", "-I", "500", "-S", "10"],
    ),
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


def run_clustering(nomissing_arff):
    section("TASK 2.2b — CLUSTERING")
    # suppress: SimpleKMeans unconditionally prints this line inside
    # buildClusterer() regardless of whether missing values exist — it cannot
    # be disabled via a CLI flag.  We strip it from output to keep results clean.
    suppress = ["Missing values globally replaced with mean/mode"]
    for label, classname, opts in CLUSTERERS:
        safe = label.replace(" ", "_").replace("=", "")
        out  = RESULTS / f"clu_{safe}.txt"
        cmd  = weka(classname, *opts, "-t", str(nomissing_arff), "-c", "last")
        run(label, cmd, out, suppress=suppress)


# ── Task 2.2c: Association Rules ──────────────────────────────────────────────
#
# Three configs with meaningfully different support floors.
# -D 0.01 : decrease support by 1% each Apriori cycle (uppercase D in Weka 3.9.x;
#            lowercase -d was removed — caused "Illegal options" error).
#            Default 5% step is too coarse: all configs hit the same plateau
#            and returned identical rules in the original run.
# -N 20   : return top 20 rules per run.

# Standard configs on adult_train_assoc.arff (fnlwgt removed).
# All three converge at support=0.80 because race=White and
# native-country=United-States saturate the rule space — expected, documented.
APRIORI_CONFIGS = [
    (
        "Apriori  support>=0.20  confidence>=0.80",
        ["-N", "20", "-M", "0.20", "-C", "0.80", "-D", "0.01"],
    ),
    (
        "Apriori  support>=0.10  confidence>=0.70",
        ["-N", "20", "-M", "0.10", "-C", "0.70", "-D", "0.01"],
    ),
    (
        "Apriori  support>=0.05  confidence>=0.60",
        ["-N", "20", "-M", "0.05", "-C", "0.60", "-D", "0.01"],
    ),
]

# Focused config on adult_train_assoc_focused.arff (fnlwgt + race + native-country removed).
# Low support floor (0.02) allows Apriori to descend below the demographic-majority
# plateau and surface income-related rules. income=>50K covers ~24% of instances,
# so meaningful antecedents can have support as low as 0.05–0.10.
APRIORI_FOCUSED_CONFIGS = [
    (
        "Apriori_focused  support>=0.02  confidence>=0.50",
        ["-N", "20", "-M", "0.02", "-C", "0.50", "-D", "0.01"],
    ),
]


def run_association(assoc_arff, assoc_focused):
    section("TASK 2.2c — ASSOCIATION RULES")

    # Standard configs — demonstrate convergence behaviour
    for label, opts in APRIORI_CONFIGS:
        safe = label.replace(" ", "_").replace("=", "").replace(">", "")
        out  = RESULTS / f"assoc_{safe}.txt"
        cmd  = weka("weka.associations.Apriori", *opts, "-t", str(assoc_arff))
        run(label, cmd, out)

    # Focused config — income-related rules with dominant attributes removed
    for label, opts in APRIORI_FOCUSED_CONFIGS:
        safe = label.replace(" ", "_").replace("=", "").replace(">", "")
        out  = RESULTS / f"assoc_{safe}.txt"
        cmd  = weka("weka.associations.Apriori", *opts, "-t", str(assoc_focused))
        run(label, cmd, out)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if not Path(WEKA_JAR).exists():
        print(f"[ERROR] weka.jar not found:\n  {WEKA_JAR}")
        sys.exit(1)
    if not TRAIN.exists():
        print(f"[ERROR] ARFF not found: {TRAIN}\n  Run main.py first.")
        sys.exit(1)

    RESULTS.mkdir(parents=True, exist_ok=True)

    print(f"\nWeka   : {WEKA_JAR}")
    print(f"Train  : {TRAIN}")
    print(f"Output : {RESULTS}/")

    t_total = time.time()

    nomissing_arff             = build_clustering_arff()
    assoc_arff, assoc_focused  = build_assoc_arff()
    run_clustering(nomissing_arff)
    run_association(assoc_arff, assoc_focused)

    elapsed = time.time() - t_total
    section(f"DONE — total {elapsed/60:.1f} min")
    print(f"  Results saved to: {RESULTS}/\n")
