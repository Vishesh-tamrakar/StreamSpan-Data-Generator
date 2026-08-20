#!/usr/bin/env python3

import argparse
import pandas as pd
from pathlib import Path


def analyze_dataset(csv_path):
    df = pd.read_csv(csv_path)

    total_signals = len(df)
    total_events = df["event_id"].nunique()

    # Delay
    delay = df["processing_time"] - df["event_time"]

    avg_delay = delay.mean()
    p95_delay = delay.quantile(0.95)
    p99_delay = delay.quantile(0.99)

    # Timestamp collisions
    collision_pct = (
        (df.groupby("event_time").size() > 1).sum()
        / df["event_time"].nunique()
        * 100
    )

    # Span & Disorder
    starts = (
        df[df.signal_type == 0]
        .set_index("event_id")[["event_time", "processing_time"]]
    )

    ends = (
        df[df.signal_type == 1]
        .set_index("event_id")[["event_time", "processing_time"]]
    )

    merged = starts.join(
        ends,
        lsuffix="_start",
        rsuffix="_end"
    )

    spans = merged.event_time_end - merged.event_time_start

    disorder = (
        merged.processing_time_end
        < merged.processing_time_start
    ).mean() * 100

    return {
        "Signals": total_signals,
        "Events": total_events,
        "Avg Delay (s)": avg_delay / 1000,
        "P95 Delay (s)": p95_delay / 1000,
        "P99 Delay (s)": p99_delay / 1000,
        "Avg Span (s)": spans.mean() / 1000,
        "Min Span (s)": spans.min() / 1000,
        "Median Span (s)": spans.median() / 1000,
        "Max Span (s)": spans.max() / 1000,
        "Disorder (%)": disorder,
        "Collision (%)": collision_pct,
    }


def print_stats(name, stats):
    print(f"\n{name}")
    print("-" * 60)

    for k, v in stats.items():
        if isinstance(v, float):
            print(f"{k:<20} : {v:.2f}")
        else:
            print(f"{k:<20} : {v}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dir",
        required=True,
        help="Directory containing dataset_A.csv and dataset_X.csv"
    )

    args = parser.parse_args()

    root = Path(args.dir)

    stats_a = analyze_dataset(root / "dataset_A.csv")
    stats_x = analyze_dataset(root / "dataset_X.csv")

    print_stats("Dataset A", stats_a)
    print_stats("Dataset X", stats_x)


if __name__ == "__main__":
    main()