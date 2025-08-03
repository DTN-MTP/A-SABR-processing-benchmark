"""Using the CSV output. Visualize failure rates across different algorithms
and the routing time differences introduced by contact manager types."""
import os
import re

import matplotlib.pyplot as plt
import pandas as pd


def parse_filename(filename: str) -> tuple[int, int, str]:
    """Parses the filename to extract nodes, contacts, and manager type."""
    match = re.match(r'(\d+)_(\d+)_([a-zA-Z0-9]+)_.*\.csv', filename)
    if match:
        nodes = int(match.group(1))
        contacts = int(match.group(2))
        manager_type = match.group(3)
        return nodes, contacts, manager_type
    return None, None, None


def load_data(filepath: str) -> pd.DataFrame:
    """Loads CSV data, extracts relevant columns, returns DataFrame of 12 points of different algos
    for 1 (node, contact, manager type)."""
    df = pd.read_csv(filepath)
    required_cols = ["algo", "mean_ns", "fail_rate"]
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"CSV {filepath} must contain: {required_cols}")
    # Add nodes, contacts, and manager type columns
    nodes, contacts, manager_type = parse_filename(os.path.basename(filepath))
    df["nodes"] = nodes
    df["contacts"] = contacts
    df["manager_type"] = manager_type
    return df[["algo", "nodes", "contacts", "manager_type", "mean_ns", "fail_rate"]]


def load_all_csv_files(directory_path: str) -> pd.DataFrame:
    """Loads and combines data from all CSV files in the directory."""
    all_data = []
    for filename in os.listdir(directory_path):
        if filename.endswith(".csv"):
            try:
                all_data.append(load_data(os.path.join(directory_path, filename)))
            except Exception as e:
                print(f"Error processing {filename}: {e}")
    if not all_data:
        raise FileNotFoundError(f"No CSVs in {directory_path}")
    return pd.concat(all_data, ignore_index=True)


def aggregate_across_managers(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates mean_ns and fail_rate by taking the average across managers for each (algo, nodes, contacts)."""
    agg = (df.groupby(["algo", "nodes", "contacts"], as_index=False)
    .agg({'mean_ns': 'mean', 'fail_rate': 'mean'})
    .rename(columns={
        'mean_ns': 'mean_ns_avg',
        'fail_rate': 'fail_rate_avg'
    }))
    return agg


def filter_low_failure(df: pd.DataFrame, fail_threshold: float = 0.01, print_counts: bool = False) -> pd.DataFrame:
    """Filters the DataFrame for rows with fail_rate ≤ fail_threshold and optionally prints bundle counts."""
    df_low = df[df['fail_rate'] <= fail_threshold].copy()
    if print_counts:
        # bundle counts for algorithms
        algo_counts = df_low['algo'].value_counts()
        print(f"Routing Time counts for algorithms (fail_rate ≤ {fail_threshold:.2f}):")
        for algo in sorted(algo_counts.index):
            print(f"  {algo}: {algo_counts[algo]}")
        # bundle counts for managers
        mgr_counts = df_low['manager_type'].value_counts()
        print(f"Routing Time counts for contact managers (fail_rate ≤ {fail_threshold:.2f}):")
        for mgr in sorted(mgr_counts.index):
            print(f"  {mgr}: {mgr_counts[mgr]}")
    return df_low


def print_points_counts(df: pd.DataFrame):
    """Prints the counts of points for each algorithm, nodes, and contacts."""
    algo_counts = df['algo'].value_counts()
    print("Points counts for algorithms:")
    for algo in sorted(algo_counts.index):
        print(f"  {algo}: {algo_counts[algo]}")
    nodes_counts = df['nodes'].value_counts()
    print("Points counts for nodes:")
    for node in sorted(nodes_counts.index):
        print(f"  {node}: {nodes_counts[node]}")
    contacts_counts = df['contacts'].value_counts()
    print("Points counts for contacts:")
    for contact in sorted(contacts_counts.index):
        print(f"  {contact}: {contacts_counts[contact]}")


def plot_failure_rate_by_contacts(df: pd.DataFrame, contacts_range: tuple[int, int] = None, save_prefix: str = ""):
    """Plots failure rate (%) vs contacts for each algorithm with chosen range."""
    # counts per contact
    grouped = (df.groupby(["algo", "contacts"])['fail_rate']
        .agg(['mean', 'std']).reset_index()
        .rename(columns={'mean': 'fail_rate_avg', 'std': 'fail_rate_std'})
    )
    if contacts_range:
        grouped = grouped[(grouped['contacts'] >= contacts_range[0]) & (grouped['contacts'] <= contacts_range[1])]
    grouped['fail_rate_avg'] *= 100
    grouped['fail_rate_std'] *= 100
    plt.figure(figsize=(6, 6))
    base_colors = plt.colormaps["tab20b"].colors
    algo_colors = [c for i, c in enumerate(base_colors) if (i + 1) % 4 != 0]
    algo_list = grouped['algo'].unique()
    for i, algo in enumerate(algo_list):
        sub = grouped[grouped['algo'] == algo]
        algo_color = algo_colors[i % len(algo_colors)]
        plt.errorbar(sub['contacts'], sub['fail_rate_avg'], yerr=sub['fail_rate_std'],
                     capsize=5, markersize=5, linestyle='-' if contacts_range else 'None', marker='s', label=algo,
                     color=algo_color)
    plt.xlabel('Number of Contacts')
    plt.ylabel('Average Failure Rate (mean+std %)')
    plt.title('Failure Rate by Contacts')
    if contacts_range:
        plt.xlim(contacts_range)
    plt.legend(fontsize=8, loc='upper right')
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    if save_prefix:
        suffix = f"_{contacts_range[0]}-{contacts_range[1]}" if contacts_range else ''
        plt.savefig(f"{save_prefix}_failure-rate_contacts{suffix}.pdf")
    plt.show()


def plot_failure_rate_by_nodes(df: pd.DataFrame, nodes_range: tuple[int, int] = None, save_prefix: str = ""):
    """Plots failure rate (%) vs nodes for each algorithm with optional nodes range."""
    # counts per node
    grouped = (df.groupby(["algo", "nodes"])['fail_rate']
        .agg(['mean', 'std']).reset_index()
        .rename(columns={'mean': 'fail_rate_avg', 'std': 'fail_rate_std'})
    )
    if nodes_range:
        grouped = grouped[(grouped['nodes'] >= nodes_range[0]) & (grouped['nodes'] <= nodes_range[1])]
    grouped['fail_rate_avg'] *= 100
    grouped['fail_rate_std'] *= 100
    plt.figure(figsize=(6, 6))
    base_colors = plt.colormaps["tab20b"].colors
    algo_colors = [c for i, c in enumerate(base_colors) if (i + 1) % 4 != 0]
    algo_list = grouped['algo'].unique()
    for i, algo in enumerate(algo_list):
        sub = grouped[grouped['algo'] == algo]
        algo_color = algo_colors[i % len(algo_colors)]
        plt.errorbar(sub['nodes'], sub['fail_rate_avg'], yerr=sub['fail_rate_std'],
                     capsize=5, markersize=5, linestyle='-', marker='s', label=algo, color=algo_color)
    plt.xlabel('Number of Nodes')
    plt.ylabel('Average Failure Rate (mean+std %)')
    plt.title('Failure Rate by Nodes')
    if nodes_range:
        plt.xlim(nodes_range)
    plt.legend(fontsize=8, loc='upper right')
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    if save_prefix:
        suffix = f"_{nodes_range[0]}-{nodes_range[1]}" if nodes_range else ''
        plt.savefig(f"{save_prefix}_failure-rate_nodes{suffix}.pdf")
    plt.show()


def plot_manager_diff(df: pd.DataFrame, fail_threshold: float = 0.01, save_prefix: str = "",
                      print_counts: bool = False):
    """Plots centered routing time differences for each manager type among low-failure runs."""
    df_low_failure = filter_low_failure(df, fail_threshold, print_counts=print_counts)
    overall_mean = df_low_failure['mean_ns'].mean()
    # Compute per-manager differences
    df_low_failure.loc[:, 'diff_from_overall'] = df_low_failure['mean_ns'] - overall_mean
    df_diff_managers = (df_low_failure
        .groupby('manager_type')['diff_from_overall']
        .agg(['mean', 'std'])
        .reset_index()
    )
    mgr_counts_dict = df_low_failure['manager_type'].value_counts().to_dict()
    x = range(len(df_diff_managers))
    x_labels = [
        f"{row['manager_type']}\n({mgr_counts_dict[row['manager_type']]} points)"
        for _, row in df_diff_managers.iterrows()
    ]
    plt.figure(figsize=(6, 6))
    for i, row in df_diff_managers.iterrows():
        plt.errorbar(i, row['mean'], yerr=row['std'], capsize=5, markersize=8, linestyle='None', marker='s')
        plt.text(i, row['mean'] + 0.1 * row['std'], f"{row['mean']:.1f}", va='bottom', ha='center', fontsize=12)
    plt.xticks(x, x_labels)
    plt.xlabel('Manager Type', fontweight='bold')
    plt.ylabel('Average Δ Routing Time (mean+std ns)', fontweight='bold')
    plt.title(f'Centered Routing Time Differences for Contact Managers\n(failure rate ≤ {fail_threshold})', fontsize=14)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    if save_prefix:
        plt.savefig(f"{save_prefix}_manager_diff_fail-{fail_threshold}.pdf")
    plt.show()


def plot_ptvg_seed_diff(dfs: list[pd.DataFrame], labels: list[str], save_prefix: str = "", fail_threshold: float = 0.01,
                        print_counts: bool = False):
    """Compares failure rates and routing times across different PTVG seeds."""
    # add seed labels to each DataFrame
    if len(dfs) != len(labels):
        raise ValueError("Number of DataFrames must match number of labels.")
    for df, lbl in zip(dfs, labels):
        df['seed'] = lbl
    df_all = pd.concat(dfs, ignore_index=True)
    # compare failure rates across seeds without filtering
    group_keys = ['algo', 'nodes', 'contacts', 'manager_type']
    df_fail_avg = (df_all
        .groupby(group_keys, as_index=False)['fail_rate']
        .mean()
        .rename(columns={'fail_rate': 'fail_rate_avg_across_seeds'})
    )
    df_fail_merged = df_all.merge(df_fail_avg, on=group_keys, how='left')
    df_fail_merged.loc[:, 'diff_fail_rate'] = df_fail_merged['fail_rate'] - df_fail_merged['fail_rate_avg_across_seeds']
    df_fail_diff = (df_fail_merged
        .groupby('seed')['diff_fail_rate']
        .agg(['mean', 'std'])
        .reset_index()
    )
    plt.figure(figsize=(6, 6))
    xs = range(len(df_fail_diff))
    for i, row in df_fail_diff.iterrows():
        plt.errorbar(i, row['mean'] * 100, yerr=row['std'] * 100,
                     capsize=5, markersize=8, linestyle='None', marker='s')
        plt.text(i, row['mean'] * 100 + 0.1 * row['std'] * 100, f"{row['mean'] * 100:.2f}%",
                 ha='center', va='bottom', fontsize=12)
    plt.xticks(xs, df_fail_diff['seed'])
    plt.xlabel('PTVG Seed', fontweight='bold')
    plt.ylabel('Average Δ Failure Rate (mean+std %)', fontweight='bold')
    plt.title('Centered Failure Rate Differences for Different PTVG Seeds', fontsize=14)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    if save_prefix:
        plt.savefig(f"{save_prefix}_failure-rate_diff_fail-{fail_threshold}.pdf")
    plt.show()
    # compare routing times across seeds
    filtered_dfs = filter_low_failure(df_all, fail_threshold, print_counts=print_counts)
    df_time_avg = (
        filtered_dfs
        .groupby(group_keys, as_index=False)['mean_ns']
        .mean()
        .rename(columns={'mean_ns': 'mean_ns_avg_across_seeds'})
    )
    df_time_merged = filtered_dfs.merge(df_time_avg, on=group_keys, how='left')
    df_time_merged.loc[:, 'diff_time_ns'] = df_time_merged['mean_ns'] - df_time_merged['mean_ns_avg_across_seeds']
    df_time_diff = (df_time_merged
        .groupby('seed')['diff_time_ns']
        .agg(['mean', 'std'])
        .reset_index()
    )
    plt.figure(figsize=(6, 6))
    xs = range(len(df_time_diff))
    for i, row in df_time_diff.iterrows():
        plt.errorbar(i, row['mean'], yerr=row['std'],
                     capsize=5, markersize=8, linestyle='None', marker='s')
        plt.text(i, row['mean'] + 0.1 * abs(row['std'] if row['std'] else 1), f"{row['mean']:.1f}",
                 ha='center', va='bottom', fontsize=12)
    plt.xticks(xs, df_time_diff['seed'])
    plt.xlabel('PTVG Seed', fontweight='bold')
    plt.ylabel('Average Δ Routing Time (mean+std ns)', fontweight='bold')
    plt.title(f'Routing Time Differences for PTVG Seeds\n(failure rate ≤ {fail_threshold})', fontsize=14)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    if save_prefix:
        plt.savefig(f"{save_prefix}_time_diff_fail-{fail_threshold}.pdf")
    plt.show()


if __name__ == "__main__":
    csv_dir = "./results_4s_1e5_1_1-3"
    save_figs_prefix = "eval_4s_1e5_1_1-3"
    compare_ptvg_seeds_dir = ["./results_4s_1e5_1_1", "./results_4s_1e5_1_2", "./results_4s_1e5_1_3"]
    compare_ptvg_seeds_labels = ["seed1", "seed2", "seed3"]
    save_compare_prefix = f"eval_ptvg_{len(compare_ptvg_seeds_dir)}seeds"

    df_all = load_all_csv_files(csv_dir)
    print_points_counts(df_all)
    plot_failure_rate_by_contacts(df_all, save_prefix=save_figs_prefix)
    plot_failure_rate_by_contacts(df_all, contacts_range=(0, 4000), save_prefix=save_figs_prefix)
    plot_failure_rate_by_contacts(df_all, contacts_range=(4000, 20000), save_prefix=save_figs_prefix)
    plot_failure_rate_by_nodes(df_all, save_prefix=save_figs_prefix)
    plot_failure_rate_by_nodes(df_all, nodes_range=(4, 28), save_prefix=save_figs_prefix)
    plot_manager_diff(df_all, fail_threshold=0.01, save_prefix=save_figs_prefix, print_counts=True)

    dfs_comparison = [load_all_csv_files(d) for d in compare_ptvg_seeds_dir]
    for df in dfs_comparison:
        print_points_counts(df)
    plot_ptvg_seed_diff(dfs_comparison, compare_ptvg_seeds_labels, save_prefix=save_compare_prefix, print_counts=True)
