import argparse
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


PROFILE_RE = re.compile(
    r"lolcats_profile\s+tp_rank=(?P<tp_rank>\d+)\s+stage=(?P<stage>\S+)\s+"
    r"elapsed_ms=(?P<elapsed_ms>\d+(?:\.\d+)?)(?P<extra>.*)$"
)


@dataclass
class ProfileEvent:
    line_no: int
    tp_rank: int
    stage: str
    elapsed_ms: float
    extra: str
    raw_line: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize lolcats profiling logs from vLLM speculative runs."
    )
    parser.add_argument("logfile", type=Path, help="Path to the profile log file.")
    parser.add_argument(
        "--top-n",
        type=int,
        default=20,
        help="Number of slowest events to print. Default: 20.",
    )
    parser.add_argument(
        "--stage",
        default=None,
        help="Optional stage filter, e.g. _hybrid_window_attention.",
    )
    return parser.parse_args()


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return math.nan
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (len(sorted_values) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def load_events(logfile: Path, stage_filter: str | None) -> list[ProfileEvent]:
    events: list[ProfileEvent] = []
    with logfile.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, raw_line in enumerate(f, start=1):
            match = PROFILE_RE.search(raw_line)
            if match is None:
                continue
            stage = match.group("stage")
            if stage_filter is not None and stage != stage_filter:
                continue
            events.append(
                ProfileEvent(
                    line_no=line_no,
                    tp_rank=int(match.group("tp_rank")),
                    stage=stage,
                    elapsed_ms=float(match.group("elapsed_ms")),
                    extra=match.group("extra").strip(),
                    raw_line=raw_line.rstrip(),
                )
            )
    return events


def print_summary(events: list[ProfileEvent]) -> None:
    by_stage_rank: dict[tuple[str, int], list[float]] = defaultdict(list)
    for event in events:
        by_stage_rank[(event.stage, event.tp_rank)].append(event.elapsed_ms)

    print("=" * 88)
    print(f"Parsed {len(events)} lolcats_profile events")
    print("=" * 88)
    print(
        f"{'stage':36} {'tp_rank':>7} {'count':>8} {'mean_ms':>10} "
        f"{'p50_ms':>10} {'p95_ms':>10} {'max_ms':>10}"
    )
    print("-" * 88)
    for (stage, tp_rank), values in sorted(by_stage_rank.items()):
        sorted_values = sorted(values)
        mean_ms = sum(sorted_values) / len(sorted_values)
        p50_ms = percentile(sorted_values, 0.50)
        p95_ms = percentile(sorted_values, 0.95)
        max_ms = sorted_values[-1]
        print(
            f"{stage:36} {tp_rank:7d} {len(sorted_values):8d} "
            f"{mean_ms:10.2f} {p50_ms:10.2f} {p95_ms:10.2f} {max_ms:10.2f}"
        )


def print_stage_imbalance(events: list[ProfileEvent]) -> None:
    by_stage: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for event in events:
        by_stage[event.stage][event.tp_rank].append(event.elapsed_ms)

    print()
    print("=" * 88)
    print("Stage Imbalance")
    print("=" * 88)
    print(
        "Compares mean runtime across TP ranks. A large ratio suggests one rank "
        "is doing much more work or another is mostly waiting."
    )
    print("-" * 88)
    print(f"{'stage':36} {'ranks':>10} {'slow/fast mean':>16}")
    print("-" * 88)
    for stage, rank_values in sorted(by_stage.items()):
        if len(rank_values) < 2:
            continue
        means = {rank: sum(vals) / len(vals) for rank, vals in rank_values.items()}
        slow = max(means.values())
        fast = min(means.values())
        ratio = float("inf") if fast == 0 else slow / fast
        ranks = ",".join(str(rank) for rank in sorted(rank_values))
        print(f"{stage:36} {ranks:>10} {ratio:16.2f}")


def print_slowest(events: list[ProfileEvent], top_n: int) -> None:
    print()
    print("=" * 88)
    print(f"Top {min(top_n, len(events))} Slowest Events")
    print("=" * 88)
    for event in sorted(events, key=lambda e: e.elapsed_ms, reverse=True)[:top_n]:
        extra = f" {event.extra}" if event.extra else ""
        print(
            f"line={event.line_no:6d} tp_rank={event.tp_rank} "
            f"stage={event.stage:28} elapsed_ms={event.elapsed_ms:10.2f}{extra}"
        )


def main() -> None:
    args = parse_args()
    events = load_events(args.logfile, args.stage)
    if not events:
        stage_msg = f" for stage={args.stage}" if args.stage else ""
        raise SystemExit(f"No lolcats_profile events found in {args.logfile}{stage_msg}.")

    print_summary(events)
    print_stage_imbalance(events)
    print_slowest(events, args.top_n)


if __name__ == "__main__":
    main()
