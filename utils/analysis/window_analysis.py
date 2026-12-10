import pandas as pd

print("FTF")

DATASET_PATH = ['./dataset_ftf_1793987224_2_10.csv', './dataset_ftf_1793987224_3_10.csv', './dataset_ftf_1793987224_4_10.csv']

TARGET = "label"
SCENARIO_COL = "scenario_id"
ROUND_COL = "round"

for dataset_path in DATASET_PATH:
    df = pd.read_csv(dataset_path)
    print(f"Numero di entry del dataset: {len(df)}")

    """
    Order by scenario_id, label, round
    """
    df = df.sort_values([SCENARIO_COL, TARGET, ROUND_COL]).reset_index(drop=True)

    counts = df.groupby([SCENARIO_COL, TARGET]).size().unstack(fill_value=0)
    print(counts)

    print(f"\nDeviazione standard tra scenari: {counts.sum(axis=1).std()}")

print("MFR")

DATASET_PATH = ['./dataset_mfr_1793987224_2_10.csv', './dataset_mfr_1793987224_3_10.csv', './dataset_mfr_1793987224_4_10.csv']

RULE_KEY_COL = "match_hash"
FLOW_KEY_COL = "flow_key"

for dataset_path in DATASET_PATH:
    df = pd.read_csv(dataset_path)
    print(f"Numero di entry del dataset: {len(df)}")

    """
    Group and Order by scenario_id+match_hash
    """
    df[FLOW_KEY_COL] = df[SCENARIO_COL].astype(str) + "_" + df[RULE_KEY_COL].astype(str)
    df = df.sort_values([SCENARIO_COL, FLOW_KEY_COL, ROUND_COL]).reset_index(drop=True)

    counts = df.groupby([SCENARIO_COL, TARGET]).size().unstack(fill_value=0)
    print(counts)
    print(f"\nDeviazione standard tra scenari: {counts.sum(axis=1).std()}")