import argparse
import json
import os

import matplotlib.pyplot as plt
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze online router adaptation replay logs."
    )
    parser.add_argument(
        "--replay",
        required=True,
        help="Path to the *_router_replay.json file.",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Directory to save outputs. Defaults to <replay_dir>/analysis_<replay_stem>.",
    )
    parser.add_argument(
        "--title",
        default="Online Router Adaptation",
        help="Plot title prefix.",
    )
    parser.add_argument(
        "--ma_window",
        type=int,
        default=10,
        help="Moving-average window for smoother curves.",
    )
    return parser.parse_args()


def moving_average(series: pd.Series, window: int) -> pd.Series:
    if window <= 1:
        return series
    return series.rolling(window=window, min_periods=1).mean()


def save_report(df: pd.DataFrame, output_dir: str):
    updated = df[df["updated"] == True].copy()
    action_counts = df["action_name"].value_counts().to_dict()

    report_lines = [
        f"Total steps: {len(df)}",
        f"Updated steps: {len(updated)}",
        f"Average reward: {df['reward'].mean():.4f}",
        f"Average loss: {df['loss'].mean():.4f}",
        f"Average forward ms: {df['forward_ms'].mean():.2f}",
        "",
        "Action counts:",
    ]
    for action_name, count in action_counts.items():
        report_lines.append(f"- {action_name}: {count}")

    if len(updated) > 0:
        report_lines.extend(
            [
                "",
                "Updated-only averages:",
                f"- reward: {updated['reward'].mean():.4f}",
                f"- loss: {updated['loss'].mean():.4f}",
                f"- forward_ms: {updated['forward_ms'].mean():.2f}",
            ]
        )

    best_reward_row = df.loc[df["reward"].idxmax()]
    report_lines.extend(
        [
            "",
            "Best reward step:",
            f"- step={int(best_reward_row['step'])}",
            f"- action={best_reward_row['action_name']}",
            f"- reward={best_reward_row['reward']:.4f}",
            f"- loss={best_reward_row['loss']:.4f}",
            f"- forward_ms={best_reward_row['forward_ms']:.2f}",
        ]
    )

    with open(os.path.join(output_dir, "online_router_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")


def plot_reward(df: pd.DataFrame, output_dir: str, title: str, ma_window: int):
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(df["step"], df["reward"], alpha=0.35, label="reward")
    ax.plot(df["step"], moving_average(df["reward"], ma_window), linewidth=2, label=f"reward MA({ma_window})")
    if "baseline" in df.columns:
        ax.plot(df["step"], df["baseline"], linewidth=2, label="baseline")
    ax.set_title(f"{title}: Reward Over Time")
    ax.set_xlabel("Step")
    ax.set_ylabel("Reward")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "reward_over_time.png"), dpi=180)
    plt.close(fig)


def plot_loss_latency(df: pd.DataFrame, output_dir: str, title: str, ma_window: int):
    fig, ax1 = plt.subplots(figsize=(11, 6))
    ax1.plot(df["step"], moving_average(df["loss"], ma_window), color="#4c78a8", linewidth=2, label="loss")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Loss", color="#4c78a8")
    ax1.tick_params(axis="y", labelcolor="#4c78a8")
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(df["step"], moving_average(df["forward_ms"], ma_window), color="#f58518", linewidth=2, label="forward_ms")
    ax2.set_ylabel("Forward Time (ms)", color="#f58518")
    ax2.tick_params(axis="y", labelcolor="#f58518")

    fig.suptitle(f"{title}: Loss and Latency Over Time")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "loss_latency_over_time.png"), dpi=180)
    plt.close(fig)


def plot_actions(df: pd.DataFrame, output_dir: str, title: str):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    axes[0].scatter(df["step"], df["action_idx"], c=df["updated"].astype(int), cmap="coolwarm", alpha=0.85)
    axes[0].set_title(f"{title}: Action Timeline")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Action Index")
    axes[0].grid(alpha=0.25)

    counts = df["action_name"].value_counts().sort_values(ascending=True)
    axes[1].barh(counts.index, counts.values, color="#54a24b")
    axes[1].set_title(f"{title}: Action Histogram")
    axes[1].set_xlabel("Count")
    axes[1].grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "action_usage.png"), dpi=180)
    plt.close(fig)


def plot_action_probs(df: pd.DataFrame, output_dir: str, title: str, ma_window: int):
    if "batch_probs" not in df.columns:
        return
    if df["batch_probs"].isnull().all():
        return

    probs = pd.DataFrame(df["batch_probs"].tolist())
    if probs.empty:
        return

    fig, ax = plt.subplots(figsize=(11, 6))
    for col in probs.columns:
        ax.plot(df["step"], moving_average(probs[col], ma_window), linewidth=2, label=f"action_{col}")
    ax.set_title(f"{title}: Router Action Probabilities")
    ax.set_xlabel("Step")
    ax.set_ylabel("Probability")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "action_probabilities.png"), dpi=180)
    plt.close(fig)


def main():
    args = parse_args()

    with open(args.replay, "r", encoding="utf-8") as f:
        records = json.load(f)
    if not isinstance(records, list) or len(records) == 0:
        raise ValueError("Replay log is empty or invalid")

    df = pd.DataFrame(records)
    df["updated"] = df["updated"].astype(bool)

    replay_stem = os.path.splitext(os.path.basename(args.replay))[0]
    output_dir = args.output_dir or os.path.join(
        os.path.dirname(args.replay),
        f"analysis_{replay_stem}",
    )
    os.makedirs(output_dir, exist_ok=True)

    df.to_csv(os.path.join(output_dir, "online_router_replay.csv"), index=False)
    save_report(df, output_dir)
    plot_reward(df, output_dir, args.title, args.ma_window)
    plot_loss_latency(df, output_dir, args.title, args.ma_window)
    plot_actions(df, output_dir, args.title)
    plot_action_probs(df, output_dir, args.title, args.ma_window)

    print(f"Online router analysis saved to: {output_dir}")


if __name__ == "__main__":
    main()
