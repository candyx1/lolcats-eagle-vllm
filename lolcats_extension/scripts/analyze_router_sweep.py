import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze router sweep results and generate comparison plots."
    )
    parser.add_argument(
        "--csv",
        required=True,
        help="Path to the *_router_sweep.csv file.",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Directory to save analysis outputs. Defaults to <csv_dir>/analysis_<csv_stem>.",
    )
    parser.add_argument(
        "--baseline_name",
        default=None,
        help="Use the row whose name matches this value as baseline.",
    )
    parser.add_argument(
        "--baseline_action_idx",
        type=int,
        default=None,
        help="Use the row whose action_idx matches this value as baseline.",
    )
    parser.add_argument(
        "--title",
        default="Router Strategy Comparison",
        help="Plot title prefix.",
    )
    return parser.parse_args()


def choose_baseline(df: pd.DataFrame, baseline_name: str | None, baseline_action_idx: int | None):
    if baseline_name is not None:
        matched = df[df["name"] == baseline_name]
        if matched.empty:
            raise ValueError(f"baseline_name='{baseline_name}' not found in CSV")
        return matched.iloc[0]

    if baseline_action_idx is not None:
        matched = df[df["action_idx"] == baseline_action_idx]
        if matched.empty:
            raise ValueError(f"baseline_action_idx={baseline_action_idx} not found in CSV")
        return matched.iloc[0]

    # Default: choose the fastest strategy among the minimum-loss bucket.
    valid = df.dropna(subset=["avg_loss", "avg_forward_ms"]).copy()
    min_loss = valid["avg_loss"].min()
    near_best = valid[valid["avg_loss"] <= min_loss + 1e-8]
    return near_best.sort_values("avg_forward_ms", ascending=True).iloc[0]


def enrich_metrics(df: pd.DataFrame, baseline: pd.Series):
    out = df.copy()
    out["label"] = out.apply(
        lambda row: f'{row["action_idx"]}: {row["name"]}', axis=1
    )

    baseline_loss = float(baseline["avg_loss"])
    baseline_ppl = float(baseline["avg_ppl"])
    baseline_ms = float(baseline["avg_forward_ms"])

    out["delta_loss"] = out["avg_loss"] - baseline_loss
    out["delta_ppl"] = out["avg_ppl"] - baseline_ppl
    out["delta_forward_ms"] = out["avg_forward_ms"] - baseline_ms
    out["speedup_vs_baseline"] = baseline_ms / out["avg_forward_ms"]
    out["latency_reduction_pct"] = (
        (baseline_ms - out["avg_forward_ms"]) / baseline_ms * 100.0
    )
    out["loss_change_pct"] = (
        (out["avg_loss"] - baseline_loss) / baseline_loss * 100.0
    )
    out["pareto_optimal"] = False

    rows = out[["avg_loss", "avg_forward_ms"]].to_dict("records")
    pareto_mask = []
    for i, point_i in enumerate(rows):
        dominated = False
        for j, point_j in enumerate(rows):
            if i == j:
                continue
            not_worse = (
                point_j["avg_loss"] <= point_i["avg_loss"]
                and point_j["avg_forward_ms"] <= point_i["avg_forward_ms"]
            )
            strictly_better = (
                point_j["avg_loss"] < point_i["avg_loss"]
                or point_j["avg_forward_ms"] < point_i["avg_forward_ms"]
            )
            if not_worse and strictly_better:
                dominated = True
                break
        pareto_mask.append(not dominated)
    out["pareto_optimal"] = pareto_mask
    return out


def save_summary(enriched: pd.DataFrame, baseline: pd.Series, output_dir: str):
    summary_cols = [
        "action_idx",
        "name",
        "window_size",
        "mix_alpha",
        "preserve_softmax_layers",
        "avg_loss",
        "avg_ppl",
        "avg_forward_ms",
        "delta_loss",
        "loss_change_pct",
        "delta_forward_ms",
        "latency_reduction_pct",
        "speedup_vs_baseline",
        "pareto_optimal",
    ]
    summary = enriched[summary_cols].sort_values(
        ["avg_loss", "avg_forward_ms"], ascending=[True, True]
    )
    summary_path = os.path.join(output_dir, "router_sweep_analysis.csv")
    summary.to_csv(summary_path, index=False)

    report_lines = [
        f"Baseline: action_idx={int(baseline['action_idx'])}, name={baseline['name']}",
        "",
        "Top 5 by lowest loss:",
    ]
    for _, row in summary.nsmallest(5, "avg_loss").iterrows():
        report_lines.append(
            f"- {row['action_idx']}: {row['name']} | loss={row['avg_loss']:.4f} | "
            f"ms={row['avg_forward_ms']:.2f} | speedup={row['speedup_vs_baseline']:.3f}x"
        )

    report_lines.extend(["", "Top 5 by lowest latency:"])
    for _, row in summary.nsmallest(5, "avg_forward_ms").iterrows():
        report_lines.append(
            f"- {row['action_idx']}: {row['name']} | ms={row['avg_forward_ms']:.2f} | "
            f"loss={row['avg_loss']:.4f} | dloss={row['delta_loss']:+.4f}"
        )

    report_lines.extend(["", "Pareto-optimal strategies:"])
    pareto = summary[summary["pareto_optimal"]]
    for _, row in pareto.iterrows():
        report_lines.append(
            f"- {row['action_idx']}: {row['name']} | loss={row['avg_loss']:.4f} | "
            f"ms={row['avg_forward_ms']:.2f}"
        )

    report_path = os.path.join(output_dir, "router_sweep_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")


def plot_scatter(enriched: pd.DataFrame, baseline: pd.Series, output_dir: str, title: str):
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = enriched["pareto_optimal"].map({True: "#d55e00", False: "#4c78a8"})
    ax.scatter(
        enriched["avg_forward_ms"],
        enriched["avg_loss"],
        c=colors,
        s=90,
        alpha=0.9,
    )

    for _, row in enriched.iterrows():
        ax.annotate(
            f'{int(row["action_idx"])}',
            (row["avg_forward_ms"], row["avg_loss"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9,
        )

    ax.scatter(
        [baseline["avg_forward_ms"]],
        [baseline["avg_loss"]],
        c="#2ca02c",
        s=180,
        marker="*",
        label=f'baseline: {baseline["name"]}',
    )
    ax.set_xlabel("Average Forward Time (ms)")
    ax.set_ylabel("Average Loss")
    ax.set_title(f"{title}: Loss vs Latency")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "loss_vs_latency.png"), dpi=180)
    plt.close(fig)


def plot_speedup_loss(enriched: pd.DataFrame, output_dir: str, title: str):
    plot_df = enriched.sort_values("speedup_vs_baseline", ascending=False)
    fig, ax1 = plt.subplots(figsize=(12, 7))
    x = range(len(plot_df))

    ax1.bar(x, plot_df["speedup_vs_baseline"], color="#4c78a8", alpha=0.85)
    ax1.set_ylabel("Speedup vs Baseline (x)")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(plot_df["label"], rotation=45, ha="right")
    ax1.set_title(f"{title}: Speedup and Loss Change")
    ax1.grid(axis="y", alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(x, plot_df["delta_loss"], color="#d55e00", marker="o", linewidth=2)
    ax2.set_ylabel("Delta Loss vs Baseline")

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "speedup_vs_loss_change.png"), dpi=180)
    plt.close(fig)


def plot_rankings(enriched: pd.DataFrame, output_dir: str, title: str):
    best_loss = enriched.nsmallest(8, "avg_loss").copy()
    fastest = enriched.nsmallest(8, "avg_forward_ms").copy()

    fig, axes = plt.subplots(1, 2, figsize=(15, 7))

    axes[0].barh(best_loss["label"], best_loss["avg_loss"], color="#59a14f")
    axes[0].invert_yaxis()
    axes[0].set_title(f"{title}: Lowest Loss")
    axes[0].set_xlabel("Average Loss")

    axes[1].barh(fastest["label"], fastest["avg_forward_ms"], color="#f28e2b")
    axes[1].invert_yaxis()
    axes[1].set_title(f"{title}: Lowest Latency")
    axes[1].set_xlabel("Average Forward Time (ms)")

    for ax in axes:
        ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "rankings.png"), dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    df = pd.read_csv(args.csv)

    required_cols = {
        "action_idx",
        "name",
        "window_size",
        "mix_alpha",
        "preserve_softmax_layers",
        "avg_loss",
        "avg_ppl",
        "avg_forward_ms",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    csv_stem = os.path.splitext(os.path.basename(args.csv))[0]
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(args.csv), f"analysis_{csv_stem}")
    os.makedirs(output_dir, exist_ok=True)

    baseline = choose_baseline(df, args.baseline_name, args.baseline_action_idx)
    enriched = enrich_metrics(df, baseline)

    enriched.to_csv(os.path.join(output_dir, "router_sweep_enriched.csv"), index=False)
    save_summary(enriched, baseline, output_dir)
    plot_scatter(enriched, baseline, output_dir, args.title)
    plot_speedup_loss(enriched, output_dir, args.title)
    plot_rankings(enriched, output_dir, args.title)

    print(f"Analysis saved to: {output_dir}")
    print(
        f"Baseline -> action_idx={int(baseline['action_idx'])}, "
        f"name={baseline['name']}, "
        f"loss={baseline['avg_loss']:.4f}, "
        f"ms={baseline['avg_forward_ms']:.2f}"
    )


if __name__ == "__main__":
    main()
