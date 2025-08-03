"""Aggregates CSV from multiple ptvg seeds files into a single dir."""
import os
import re
import pandas as pd


compare_ptvg_seeds_dir = [
    "./results_4s_1e5_1_1",
    "./results_4s_1e5_1_2",
    "./results_4s_1e5_1_3",
]
output_dir = "./results_4s_1e5_1_1-3"
os.makedirs(output_dir, exist_ok=True)
len_seeds = len(compare_ptvg_seeds_dir)

# parse filename
#    e.g: "4_42_EVLManager_1e5b_4s_1_1.csv"
#    groups: nodes=4, contacts=42, manager=EVLManager, constrain1=1e5b, constrain2=4s, scenario_seed=1, ptvg_seed=1
fname_re = re.compile(
    r"^(\d+)_"          # nodes
    r"(\d+)_"           # contacts
    r"([A-Za-z0-9]+)_"  # manager_type
    r"([^_]+)_"         # constrain1
    r"([^_]+)_"         # constrain2
    r"(\d+)_"           # scenario_seed
    r"(\d+)\.csv$"      # ptvg_seed
)

# group by key (excluding ptvg_seed)
groups = {}
for dir_path in compare_ptvg_seeds_dir:
    for fn in os.listdir(dir_path):
        m = fname_re.match(fn)
        if not m:
            continue
        nodes, contacts, mgr, c1, c2, scenario, ptvg = m.groups()
        key = (nodes, contacts, mgr, c1, c2, scenario)
        groups.setdefault(key, []).append(os.path.join(dir_path, fn))

# aggregate each group
for key, file_list in groups.items():
    nodes, contacts, mgr, c1, c2, scenario = key
    if len(file_list) != len_seeds:
        print(f"Skipping {key}, only {len(file_list)} seeds used")
        continue
    # read and merge CSV files
    dfs = [pd.read_csv(fp) for fp in file_list]
    # calculate mean for numeric columns
    merged = pd.concat(dfs, axis=0, ignore_index=True)
    numeric_cols = merged.columns.drop("algo")
    agg_df = (
        merged
        .groupby("algo", as_index=False)[numeric_cols]
        .mean()
    )
    # export new CSV
    out_fname = f"{nodes}_{contacts}_{mgr}_{c1}_{c2}_{scenario}_1-3.csv"
    out_path = os.path.join(output_dir, out_fname)
    agg_df.to_csv(out_path, index=False)
    print(f"saved: {out_path}")
