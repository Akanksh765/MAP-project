
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Project folders
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "results", "all_results.csv")
FIG = os.path.join(ROOT, "figures")
OUT = os.path.join(ROOT, "results")

os.makedirs(FIG, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

GRAPHS = ["rmat18", "rmat20", "road512", "road1024"]
ORDER = ["OpenMP-1", "OpenMP-2", "MPI-1", "MPI-2", "CUDA"]

# --------------------------------------------------
# 1. LOAD AND PREPARE RESULTS
# --------------------------------------------------

if not os.path.exists(CSV):
    sys.exit("ERROR: results/all_results.csv not found.")

df = pd.read_csv(CSV)

required = {"platform", "algorithm", "graph", "time_s"}
missing = required - set(df.columns)

if missing:
    sys.exit(f"Missing CSV columns: {missing}")

df["platform"] = df["platform"].astype(str).str.lower()
df["algorithm"] = df["algorithm"].astype(str).str.lower()
df["graph"] = df["graph"].astype(str).str.lower()

if "workers" not in df.columns:
    df["workers"] = 1

df["workers"] = pd.to_numeric(
    df["workers"], errors="coerce"
).fillna(1).astype(int)

def get_config(row):
    p = row["platform"]
    w = row["workers"]

    if p in ["omp", "openmp"]:
        return f"OpenMP-{w}"
    if p == "mpi":
        return f"MPI-{w}"
    if p == "cuda":
        return "CUDA"
    return None

df["config"] = df.apply(get_config, axis=1)
df = df[df["config"].notna()]
df = df[df["graph"].isin(GRAPHS)]

print("\nAvailable benchmark configurations:")
print(df.groupby("config").size())

# --------------------------------------------------
# 2. PAGERANK EXECUTION TIME
# --------------------------------------------------

pr = df[df["algorithm"].isin(["pagerank", "pr"])].copy()

if "time_per_iter_ms" not in pr.columns:
    pr["time_per_iter_ms"] = np.nan

pr["time_per_iter_ms"] = pd.to_numeric(
    pr["time_per_iter_ms"], errors="coerce"
)

# Calculate time per iteration if not already available
if "iterations" in pr.columns:
    iterations = pd.to_numeric(
        pr["iterations"], errors="coerce"
    ).replace(0, np.nan)

    calculated = pr["time_s"] * 1000 / iterations
    pr["time_per_iter_ms"] = (
        pr["time_per_iter_ms"].fillna(calculated)
    )

pr = pr.dropna(subset=["time_per_iter_ms"])

pr_summary = (
    pr.groupby(["graph", "config"])["time_per_iter_ms"]
    .median()
    .unstack()
    .reindex(GRAPHS)
)

pr_summary = pr_summary.reindex(
    columns=[c for c in ORDER if c in pr_summary.columns]
)

ax = pr_summary.plot(
    kind="bar",
    figsize=(11, 6),
    width=0.8
)

ax.set_title("PageRank: Execution Time Comparison")
ax.set_xlabel("Graph")
ax.set_ylabel("Time per iteration (milliseconds)")
ax.set_xticklabels(GRAPHS, rotation=0)
ax.legend(title="Implementation")
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.savefig(
    os.path.join(FIG, "simple_1_pagerank_time.png"),
    dpi=220
)
plt.close()

# --------------------------------------------------
# 3. BFS THROUGHPUT
# --------------------------------------------------

bfs = df[df["algorithm"] == "bfs"].copy()

bfs["time_s"] = pd.to_numeric(
    bfs["time_s"], errors="coerce"
)

if "edges_processed" in bfs.columns:
    bfs["edges_processed"] = pd.to_numeric(
        bfs["edges_processed"], errors="coerce"
    )
else:
    bfs["edges_processed"] = np.nan

if "teps" in bfs.columns:
    bfs["teps"] = pd.to_numeric(
        bfs["teps"], errors="coerce"
    )

rows = []

for (graph, config), group in bfs.groupby(
    ["graph", "config"]
):
    total_time = group["time_s"].sum()
    total_edges = group["edges_processed"].sum()

    if total_time <= 0:
        continue

    if pd.notna(total_edges):
        throughput = total_edges / total_time
    elif group["teps"].notna().any():
        throughput = (
            (group["teps"].fillna(0) * group["time_s"]).sum()
            / total_time
        )
    else:
        continue

    rows.append({
        "graph": graph,
        "config": config,
        "MTEPS": throughput / 1_000_000
    })

bfs_summary = pd.DataFrame(rows)

bfs_pivot = (
    bfs_summary.pivot(
        index="graph",
        columns="config",
        values="MTEPS"
    )
    .reindex(GRAPHS)
)

bfs_pivot = bfs_pivot.reindex(
    columns=[c for c in ORDER if c in bfs_pivot.columns]
)

ax = bfs_pivot.plot(
    kind="bar",
    figsize=(11, 6),
    width=0.8
)

ax.set_title("BFS: Processing Speed Comparison")
ax.set_xlabel("Graph")
ax.set_ylabel("Millions of edges per second (MTEPS)")
ax.set_xticklabels(GRAPHS, rotation=0)
ax.legend(title="Implementation")
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.savefig(
    os.path.join(FIG, "simple_2_bfs_throughput.png"),
    dpi=220
)
plt.close()

# --------------------------------------------------
# 4. PERFORMANCE DIFFERENCE VS OPENMP-1
# --------------------------------------------------

performance_rows = []

def add_comparisons(summary, metric, algorithm, direction):
    for graph in GRAPHS:
        part = summary[summary["graph"] == graph]

        if part.empty:
            continue

        values = part.set_index("config")[metric]

        if "OpenMP-1" not in values.index:
            continue

        baseline = values["OpenMP-1"]

        for config in ORDER:
            if config not in values.index:
                continue

            value = values[config]

            if direction == "lower":
                speedup = baseline / value
                difference = (baseline - value) / baseline * 100
                meaning = (
                    "less time" if difference >= 0
                    else "more time"
                )
            else:
                speedup = value / baseline
                difference = (value / baseline - 1) * 100
                meaning = (
                    "more throughput" if difference >= 0
                    else "less throughput"
                )

            performance_rows.append({
                "algorithm": algorithm,
                "graph": graph,
                "configuration": config,
                "measured_value": value,
                "metric": metric,
                "OpenMP1_baseline": baseline,
                "speedup": speedup,
                "difference_percent": difference,
                "plain_english": (
                    "Baseline" if config == "OpenMP-1"
                    else f"{abs(difference):.1f}% {meaning}"
                )
            })

pr_comparison = (
    pr_summary.reset_index()
    .melt(
        id_vars="graph",
        var_name="config",
        value_name="time_per_iter_ms"
    )
    .dropna(subset=["time_per_iter_ms"])
)

add_comparisons(
    pr_comparison,
    "time_per_iter_ms",
    "PageRank",
    "lower"
)

add_comparisons(
    bfs_summary,
    "MTEPS",
    "BFS",
    "higher"
)

performance = pd.DataFrame(performance_rows)

performance.to_csv(
    os.path.join(OUT, "simple_performance_comparison.csv"),
    index=False
)

# Speed-up charts
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, algorithm in zip(axes, ["PageRank", "BFS"]):
    part = performance[
        performance["algorithm"] == algorithm
    ]

    pivot = part.pivot(
        index="graph",
        columns="configuration",
        values="speedup"
    ).reindex(GRAPHS)

    pivot = pivot.reindex(
        columns=[c for c in ORDER if c in pivot.columns]
    )

    pivot.plot(kind="bar", ax=ax, width=0.8)

    ax.axhline(1.0, linestyle="--", linewidth=1.2)
    ax.set_title(f"{algorithm}: Speed-up vs OpenMP-1")
    ax.set_xlabel("Graph")
    ax.set_ylabel("Times as fast as OpenMP-1")
    ax.set_xticklabels(GRAPHS, rotation=0)
    ax.grid(axis="y", alpha=0.25)

fig.suptitle(
    "Above 1 = Faster | Below 1 = Slower",
    fontsize=14
)

plt.tight_layout()
plt.savefig(
    os.path.join(FIG, "simple_3_speedup_vs_openmp1.png"),
    dpi=220
)
plt.close()

# --------------------------------------------------
# 5. GRAPH STRUCTURE COMPARISON
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, algorithm, title, ylabel in [
    (
        axes[0], ["pagerank", "pr"],
        "PageRank Convergence",
        "Iterations to converge"
    ),
    (
        axes[1], ["bfs"],
        "BFS Graph Exploration",
        "Number of BFS levels"
    )
]:
    part = df[df["algorithm"].isin(algorithm)].copy()

    if "iterations" not in part.columns:
        ax.set_axis_off()
        continue

    part["iterations"] = pd.to_numeric(
        part["iterations"], errors="coerce"
    )

    values = (
        part.groupby("graph")["iterations"]
        .median()
        .reindex(GRAPHS)
    )

    values.plot(kind="bar", ax=ax)

    ax.set_title(title)
    ax.set_xlabel("Graph")
    ax.set_ylabel(ylabel)
    ax.set_xticklabels(GRAPHS, rotation=0)
    ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.savefig(
    os.path.join(FIG, "simple_4_graph_structure.png"),
    dpi=220
)
plt.close()

# --------------------------------------------------
# 6. PRINT RESULTS IN SIMPLE LANGUAGE
# --------------------------------------------------

print("\n====================================")
print("PERFORMANCE COMPARISON")
print("Baseline: OpenMP with one thread")
print("====================================\n")

if not performance.empty:
    print(
        performance[
            [
                "algorithm",
                "graph",
                "configuration",
                "speedup",
                "plain_english"
            ]
        ].round(2).to_string(index=False)
    )

print("\n====================================")
print("GENERATED GRAPHS")
print("====================================")

for filename in [
    "simple_1_pagerank_time.png",
    "simple_2_bfs_throughput.png",
    "simple_3_speedup_vs_openmp1.png",
    "simple_4_graph_structure.png"
]:
    print(os.path.join(FIG, filename))

print("\nComparison CSV:")
print(os.path.join(OUT, "simple_performance_comparison.csv"))

print("\nFinished successfully!")

