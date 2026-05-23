import pandas as pd
import numpy as np

# ── Configuration ─────────────────────────────────────────────────────────────

DATA_PATH  = "data/original/adult.data"
TEST_PATH  = "data/original/adult.test"
TRAIN_ARFF = "data/converted/adult_train.arff"
TEST_ARFF  = "data/converted/adult_test.arff"

COLS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income",
]

CAT_ATTRS = [
    "workclass", "education", "marital-status", "occupation",
    "relationship", "race", "sex", "native-country", "income",
]

# ── Load data ─────────────────────────────────────────────────────────────────

def load_data():
    df_train = pd.read_csv(
        DATA_PATH, header=None, names=COLS,
        na_values=" ?", skipinitialspace=True,
    )
    df_test = pd.read_csv(
        TEST_PATH, header=None, names=COLS,
        na_values=" ?", skipinitialspace=True, skiprows=1,
    )
    # Test set income labels have a trailing dot — strip it
    df_test["income"] = df_test["income"].str.rstrip(".")
    return df_train, df_test


# ── Section 1: Dataset overview ───────────────────────────────────────────────

def print_overview(df):
    print("=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)

    print(f"\nShape: {df.shape[0]} instances, {df.shape[1]} attributes")

    print("\nAttribute types:")
    print(df.dtypes)

    print("\nMissing values (? encoded as NaN):")
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.any() else "  None")

    print("\nClass distribution (income):")
    counts = df["income"].value_counts()
    for label, n in counts.items():
        print(f"  {label}: {n} ({n/len(df)*100:.1f}%)")


# ── Section 2: Descriptive statistics ────────────────────────────────────────

def print_descriptive_stats(df):
    print("\n" + "=" * 60)
    print("DESCRIPTIVE STATISTICS — NUMERIC ATTRIBUTES")
    print("=" * 60)
    print(df.describe().round(2))

    print("\n" + "=" * 60)
    print("DESCRIPTIVE STATISTICS — CATEGORICAL ATTRIBUTES")
    print("=" * 60)
    for col in CAT_ATTRS[:-1]:   # exclude income (class label)
        print(f"\n{col}:")
        print(df[col].value_counts().to_string())


# ── Section 3: Income rate by attribute ──────────────────────────────────────

def print_income_rates(df):
    print("\n" + "=" * 60)
    print("INCOME RATE (>50K) BY KEY ATTRIBUTES")
    print("=" * 60)

    for col in ["education", "occupation", "marital-status", "sex", "workclass"]:
        rates = (
            df.groupby(col)["income"]
            .apply(lambda x: (x == ">50K").mean())
            .sort_values(ascending=False)
            .round(3)
        )
        print(f"\n{col}:")
        print(rates.to_string())


# ── Section 4: Numeric comparison across income groups ───────────────────────

def print_group_comparison(df):
    print("\n" + "=" * 60)
    print("MEAN VALUES BY INCOME GROUP")
    print("=" * 60)
    means = df.groupby("income")[
        ["capital-gain", "capital-loss", "hours-per-week", "age"]
    ].mean().round(2)
    print(means)

    print("\nPercentage of people with capital-gain > 0:")
    pct = df[df["capital-gain"] > 0].groupby("income").size() / df.groupby("income").size()
    print(pct.round(4))

    print("\nHours-per-week distribution by income group:")
    print(df.groupby("income")["hours-per-week"].describe().round(2))


# ── Section 5: ARFF export ───────────────────────────────────────────────────

def build_arff_header(attr_vals):
    lines = [
        "@attribute age numeric",
        "@attribute workclass {" + ",".join(attr_vals["workclass"]) + "}",
        "@attribute fnlwgt numeric",
        "@attribute education {" + ",".join(attr_vals["education"]) + "}",
        "@attribute education-num numeric",
        "@attribute marital-status {" + ",".join(attr_vals["marital-status"]) + "}",
        "@attribute occupation {" + ",".join(attr_vals["occupation"]) + "}",
        "@attribute relationship {" + ",".join(attr_vals["relationship"]) + "}",
        "@attribute race {" + ",".join(attr_vals["race"]) + "}",
        "@attribute sex {" + ",".join(attr_vals["sex"]) + "}",
        "@attribute capital-gain numeric",
        "@attribute capital-loss numeric",
        "@attribute hours-per-week numeric",
        "@attribute native-country {" + ",".join(attr_vals["native-country"]) + "}",
        "@attribute income {" + ",".join(attr_vals["income"]) + "}",
    ]
    return lines


def build_arff(relation_name, df, attr_vals):
    lines = [f"@relation {relation_name}", ""]
    lines += build_arff_header(attr_vals)
    lines += ["", "@data"]
    for _, row in df.iterrows():
        vals = ["?" if pd.isna(row[col]) else str(row[col]) for col in COLS]
        lines.append(",".join(vals))
    return "\n".join(lines)


def export_arff(df_train, df_test):
    df_all = pd.concat([df_train, df_test], ignore_index=True)

    attr_vals = {
        col: sorted(df_all[col].dropna().unique().tolist())
        for col in CAT_ATTRS
    }

    with open(TRAIN_ARFF, "w") as f:
        f.write(build_arff("adult_train", df_train, attr_vals))
    print(f"\nWrote {TRAIN_ARFF}  ({len(df_train)} instances)")

    with open(TEST_ARFF, "w") as f:
        f.write(build_arff("adult_test", df_test, attr_vals))
    print(f"Wrote {TEST_ARFF}   ({len(df_test)} instances)")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df_train, df_test = load_data()

    print_overview(df_train)
    print_descriptive_stats(df_train)
    print_income_rates(df_train)
    print_group_comparison(df_train)
    export_arff(df_train, df_test)
