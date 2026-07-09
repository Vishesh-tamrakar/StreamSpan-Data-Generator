import numpy as np
import pandas as pd
import random
from dataclasses import dataclass
from typing import List, Dict, Tuple
import os
import statistics

# =============================================================================
# CONFIGURATION
# =============================================================================

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# Scale for typical benchmark runs.
THROUGHPUT_SIGNALS_PER_SEC = 10
DURATION_SECONDS = 14400

# Single Lognormal distribution defines all system delays.
# Percentile bounds classify delays as Normal (middle) or Outlier (tails).
# Matching Delay parameters (Fixed to preserve legacy benchmark matching logic)
MATCHING_DELAY_MU = 12.60
MATCHING_DELAY_SIGMA = 0.84

# Arrival Delay parameters (Tuned to achieve realistic network latencies while preserving outliers)
# Selected mu=11.60, sigma=0.90 to balance low latency ratio vs preserving stream disorder
ARRIVAL_DELAY_MU = 11.60
ARRIVAL_DELAY_SIGMA = 0.90
P_LOW = 0.30
P_HIGH = 0.70

boundary_low = np.exp(MATCHING_DELAY_MU + MATCHING_DELAY_SIGMA * statistics.NormalDist().inv_cdf(P_LOW))
boundary_high = np.exp(MATCHING_DELAY_MU + MATCHING_DELAY_SIGMA * statistics.NormalDist().inv_cdf(P_HIGH))

PAYLOAD_TYPES = ["VIEW", "CLICK", "PURCHASE"]
PAYLOAD_DISTRIBUTION = {
    "VIEW": 0.4,
    "CLICK": 0.4,
    "PURCHASE": 0.2
}

# Matching window settings for finding logical END signals.
WINDOW_SIZE_MS = 5000
WINDOW_EXPANSION_MS = 5000
BUFFER_SECONDS = 7200

# Arrival mode probability distributions
ARRIVAL_MODE_PROBS = {
    "A": [0.20, 0.15, 0.15, 0.50],
    "X": [0.05, 0.20, 0.20, 0.55]
}
ARRIVAL_MODES = ["NEITHER", "START_ONLY", "END_ONLY", "BOTH"]

# =============================================================================
# EXPERIMENTAL V3 CONFIGURATION
# =============================================================================

# Options: "80_20" or "90_10"
RIGHT_BIASED_OUTLIER_MODE = "80_20"

# Target profiles (compositions of Left / Center / Right)
STABLE_PROFILE_V3 = {
    "left": 0.05,
    "center": 0.90,
    "right": 0.05
}

# Unstable profile targets depend on mode:
# If "80_20": 19% Left Tail, 5% Center, 76% Right Tail
# If "90_10": 9.5% Left Tail, 5% Center, 85.5% Right Tail

# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class Signal:
    signal_id: int
    payload: str
    event_time: int # Milliseconds
    matched: bool = False

@dataclass
class Event:
    event_id: int
    event_type: str
    start_signal: Signal
    end_signal: Signal
    processing_time_start: int
    processing_time_end: int
    # Audit tracking
    matching_delay: float
    matching_class: str
    start_delay: float
    start_class: str
    end_delay: float
    end_class: str

# =============================================================================
# DELAY GENERATION
# =============================================================================

def sample_classified_delay(is_normal_requested: bool, outlier_mode: str = "50_50", mu: float = ARRIVAL_DELAY_MU, sigma: float = ARRIVAL_DELAY_SIGMA) -> Tuple[float, str]:
    """
    Samples from the underlying lognormal distribution.
    Uses Inverse CDF mapping to strictly enforce N/H bounds and outlier tail splits.
    """
    if is_normal_requested:
        # Sample middle P30-P70 range.
        u = random.uniform(P_LOW, P_HIGH)
        label = "N"
    else:
        # Sample outlier tails based on mode
        if outlier_mode == "80_20":
            # 80% Right Tail, 20% Left Tail
            if random.random() < 0.20:
                u = random.uniform(0.0001, P_LOW)
            else:
                u = random.uniform(P_HIGH, 0.9999)
        elif outlier_mode == "90_10":
            # 90% Right Tail, 10% Left Tail
            if random.random() < 0.10:
                u = random.uniform(0.0001, P_LOW)
            else:
                u = random.uniform(P_HIGH, 0.9999)
        else: # Standard "50_50"
            if random.random() < 0.5:
                u = random.uniform(0.0001, P_LOW)
            else:
                u = random.uniform(P_HIGH, 0.9999)
        label = "H"
    
    # Map uniform sample to LogNormal (Probit).
    z = statistics.NormalDist().inv_cdf(u)
    delay = np.exp(mu + sigma * z)
    return delay, label

def get_is_normal_target(n_ratio: float) -> bool:
    """Determine if the next delay should be an outlier based on scenario ratio."""
    return random.random() < n_ratio

# =============================================================================
# CORE ENGINE
# =============================================================================

def generate_signal_pool(throughput: int, duration: int, buffer_seconds: int = BUFFER_SECONDS) -> List[Signal]:
    """
    Generate unstructured signals via Poisson process with internal buffer.
    Matches are performed later to create logical events.
    """
    total_duration = duration + buffer_seconds
    total_signals = throughput * total_duration
    mean_inter_arrival_ns = 1_000_000_000 / throughput
    inter_arrival_times = np.random.exponential(mean_inter_arrival_ns, total_signals)
    
    current_time_ns = 0
    signals = []
    payload_counts = {p: 0 for p in PAYLOAD_TYPES}
    
    for i in range(total_signals):
        current_time_ns += int(inter_arrival_times[i])
        # Convert ns -> ms intentionally to create timestamp collisions.
        event_time_ms = current_time_ns // 1_000_000
        
        payload = np.random.choice(PAYLOAD_TYPES, p=[PAYLOAD_DISTRIBUTION[p] for p in PAYLOAD_TYPES])
        payload_counts[payload] += 1
        
        signals.append(Signal(signal_id=i, payload=payload, event_time=event_time_ms))

    # Pair-based swap ensures every payload count is even for perfect matching.
    odd_payloads = [p for p, c in payload_counts.items() if c % 2 != 0]
    for i in range(0, len(odd_payloads), 2):
        p1 = odd_payloads[i]
        p2 = odd_payloads[i+1]
        for s in signals:
            if s.payload == p1:
                s.payload = p2
                payload_counts[p1] -= 1
                payload_counts[p2] += 1
                break
    return signals

def match_signals(signals: List[Signal], n_ratio: float, outlier_mode: str = "50_50", duration: int = DURATION_SECONDS, dataset_type: str = "A") -> List[Event]:
    """
    Model A matching:
    delay determines where we search, not the final span.
    Uses internal buffer to prevent end-of-stream boundary truncation.
    """
    import bisect
    buckets = {p: [] for p in PAYLOAD_TYPES}
    for s in signals:
        buckets[s.payload].append(s)
    
    for p in PAYLOAD_TYPES:
        buckets[p].sort(key=lambda x: x.event_time)
        
    events = []
    event_id_counter = 1
    duration_ms = duration * 1000
    
    for payload in PAYLOAD_TYPES:
        bucket = buckets[payload]
        bucket_times = [s.event_time for s in bucket]
        n_bucket = len(bucket)
        anchor_idx = 0

        while anchor_idx < n_bucket:
            while anchor_idx < n_bucket and bucket[anchor_idx].matched:
                anchor_idx += 1
            if anchor_idx >= n_bucket:
                break
            
            anchor = bucket[anchor_idx]
            anchor.matched = True
            anchor_idx += 1
            
            match_delay, match_class = sample_classified_delay(get_is_normal_target(n_ratio), outlier_mode, mu=MATCHING_DELAY_MU, sigma=MATCHING_DELAY_SIGMA)
            target_time = anchor.event_time + match_delay
            
            current_window = WINDOW_SIZE_MS
            candidate = None
            max_possible_distance = max(
                abs(bucket[-1].event_time - target_time),
                abs(anchor.event_time - target_time)
            )
            
            while not candidate:
                idx_start = bisect.bisect_left(bucket_times, target_time - current_window)
                idx_end = bisect.bisect_right(bucket_times, target_time + current_window)
                candidates = [
                    s for s in bucket[idx_start:idx_end] 
                    if not s.matched 
                    and s.event_time >= anchor.event_time
                ]
                
                if candidates:
                    # Random selection from window prevents bias toward nearest neighbor.
                    candidate = random.choice(candidates)
                else:
                    current_window += WINDOW_EXPANSION_MS
                    # Safety check to avoid infinite loops in sparse buckets.
                    if current_window > max_possible_distance + WINDOW_EXPANSION_MS:
                        idx_after = bisect.bisect_left(bucket_times, anchor.event_time)
                        remaining = [s for s in bucket[idx_after:] if not s.matched]
                        if remaining:
                            candidate = random.choice(remaining)
                        else:
                            raise RuntimeError("No matching candidates remain.")
            
            candidate.matched = True
            
            # Four-state arrival-delay sampling
            mode_probs = ARRIVAL_MODE_PROBS.get(dataset_type, ARRIVAL_MODE_PROBS["A"])
            arrival_mode = np.random.choice(ARRIVAL_MODES, p=mode_probs)
            
            start_delay = 0.0
            start_class = "NONE"
            end_delay = 0.0
            end_class = "NONE"
            
            if arrival_mode in ["START_ONLY", "BOTH"]:
                start_delay, start_class = sample_classified_delay(get_is_normal_target(n_ratio), outlier_mode, mu=ARRIVAL_DELAY_MU, sigma=ARRIVAL_DELAY_SIGMA)
            if arrival_mode in ["END_ONLY", "BOTH"]:
                end_delay, end_class = sample_classified_delay(get_is_normal_target(n_ratio), outlier_mode, mu=ARRIVAL_DELAY_MU, sigma=ARRIVAL_DELAY_SIGMA)
            
            events.append(Event(
                event_id=event_id_counter,
                event_type=payload,
                start_signal=anchor,
                end_signal=candidate,
                processing_time_start=int(anchor.event_time + start_delay),
                processing_time_end=int(candidate.event_time + end_delay),
                matching_delay=match_delay,
                matching_class=match_class,
                start_delay=start_delay,
                start_class=start_class,
                end_delay=end_delay,
                end_class=end_class
            ))
            event_id_counter += 1
            
    return events

def transform_to_dataframe(events: List[Event]) -> pd.DataFrame:
    """
    Transform logical events into a structured DataFrame.
    """
    rows = []
    for e in events:
        rows.append({
            "event_id": e.event_id,
            "event_type": e.event_type,
            "signal_type": 0,
            "event_time": e.start_signal.event_time,
            "processing_time": e.processing_time_start,
            "delay_class": e.start_class
        })
        rows.append({
            "event_id": e.event_id,
            "event_type": e.event_type,
            "signal_type": 1,
            "event_time": e.end_signal.event_time,
            "processing_time": e.processing_time_end,
            "delay_class": e.end_class
        })
        
    df = pd.DataFrame(rows)
    df["signal_type"] = df["signal_type"].astype("uint8")
    df["event_time"] = df["event_time"].astype("int64")
    df = df.sort_values("processing_time").reset_index(drop=True)
    return df

# =============================================================================
# VALIDATION
# =============================================================================

def run_validation(df: pd.DataFrame, events: List[Event], original_signals: List[Signal], scenario_name: str, n_ratio: float, outlier_mode: str = "50_50"):
    """Rigorous audit for structural and statistical integrity."""
    print(f"\n{'='*60}")
    print(f"VALIDATION (V3): {scenario_name}")
    print(f"{'='*60}")
    
    results = {}
    
    counts = df["event_id"].value_counts()
    results["Event IDs appear exactly twice"] = all(counts == 2)
    
    results["signal_type contains only 0 and 1"] = all(df["signal_type"].isin([0, 1]))
    
    type_counts = df.groupby("event_id")["signal_type"].sum()
    results["One START and one END per event"] = all(type_counts == 1)
    
    payload_counts_group = df.groupby("event_id")["event_type"].nunique()
    results["Payloads match within events"] = all(payload_counts_group == 1)
    
    starts = df[df["signal_type"] == 0].set_index("event_id")
    ends = df[df["signal_type"] == 1].set_index("event_id")
    joined = starts.join(ends, lsuffix="_start", rsuffix="_end")
    
    spans = joined["event_time_end"] - joined["event_time_start"]
    results["Span is non-negative"] = all(spans >= 0)
    
    results["Unmatched signal count in events is 0"] = sum(1 for e in events if not e.start_signal.matched or not e.end_signal.matched) == 0
    results["Total row count integrity"] = len(df) == 2 * len(events)
    results["No duplicate event_id assignments"] = df["event_id"].nunique() == len(events)
    results["Correct sorting by processing_time"] = all(df["processing_time"].diff().dropna() >= 0)

    for check, passed in results.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {check}")
        
    disordered = (joined["processing_time_end"] < joined["processing_time_start"]).sum()
    print(f"Disorder Percentage: {disordered/len(events)*100:.1f}%")

    return all(results.values())

def generate_dataset(scenario_name: str, n_ratio: float, csv_file: str, parquet_file: str, throughput: int, duration: int, outlier_mode: str = "50_50", dataset_type: str = "A"):
    print(f"\nGenerating {scenario_name} (Mode: {outlier_mode}, Type: {dataset_type})...")
    
    signals = generate_signal_pool(throughput, duration)
    all_events = match_signals(signals, n_ratio, outlier_mode, duration=duration, dataset_type=dataset_type)
    
    # Export Logic: Select the first target_num_events in chronological start_signal order
    target_num_events = (throughput * duration) // 2
    all_events.sort(key=lambda e: e.start_signal.event_time)
    events = all_events[:target_num_events]
    
    df = transform_to_dataframe(events)
    
    if run_validation(df, events, signals, scenario_name, n_ratio, outlier_mode):
        df.drop(columns=["delay_class"], errors="ignore").to_csv(csv_file, index=False)
        df.drop(columns=["delay_class"], errors="ignore").to_parquet(parquet_file, index=False)
        print(f"Saved to {csv_file}")
    else:
        exit(1)

def main():
    print("=== STARTING EXPERIMENTAL GENERATOR V3 ===")
    print(f"Active Dataset X Outlier Mode: {RIGHT_BIASED_OUTLIER_MODE}")
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--throughput", type=int, default=THROUGHPUT_SIGNALS_PER_SEC)
    parser.add_argument("--duration", type=int, default=DURATION_SECONDS)
    parser.add_argument("--suffix", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="")
    args = parser.parse_args()

    # Seed random generators
    random.seed(args.seed)
    np.random.seed(args.seed)

    # Derive absolute output directory paths
    if args.output_dir:
        output_dir = os.path.abspath(args.output_dir)
    else:
        generator_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(generator_dir)
        output_dir = os.path.join(project_root, "datasets", "v3")
        
    os.makedirs(output_dir, exist_ok=True)
    
    csv_a = os.path.join(output_dir, f"dataset_A{args.suffix}.csv")
    parquet_a = os.path.join(output_dir, f"dataset_A{args.suffix}.parquet")
    csv_x = os.path.join(output_dir, f"dataset_X{args.suffix}.csv")
    parquet_x = os.path.join(output_dir, f"dataset_X{args.suffix}.parquet")

    # Dataset A (Stable) always uses standard 50_50 (since it has 90% N, 10% H)
    generate_dataset("Dataset A (Stable) V3", STABLE_PROFILE_V3["center"], csv_a, parquet_a, args.throughput, args.duration, "50_50", dataset_type="A")
    
    # Dataset X (Unstable) uses right-biased outliers
    generate_dataset("Dataset X (Unstable) V3", 0.05, csv_x, parquet_x, args.throughput, args.duration, RIGHT_BIASED_OUTLIER_MODE, dataset_type="X")


if __name__ == "__main__":
    main()
