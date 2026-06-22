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
THROUGHPUT_SIGNALS_PER_SEC = 100
DURATION_SECONDS = 10

# Single Lognormal distribution defines all system delays.
# Percentile bounds classify delays as Normal (middle) or Outlier (tails).
MU = 2.5
SIGMA = 1.5
P_LOW = 0.30
P_HIGH = 0.70

boundary_low = np.exp(MU + SIGMA * statistics.NormalDist().inv_cdf(P_LOW))
boundary_high = np.exp(MU + SIGMA * statistics.NormalDist().inv_cdf(P_HIGH))

PAYLOAD_TYPES = ["VIEW", "CLICK", "PURCHASE"]
PAYLOAD_DISTRIBUTION = {
    "VIEW": 0.4,
    "CLICK": 0.4,
    "PURCHASE": 0.2
}

# Matching window settings for finding logical END signals.
WINDOW_SIZE_MS = 5
WINDOW_EXPANSION_MS = 5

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

def sample_classified_delay(is_normal_requested: bool, outlier_mode: str = "50_50") -> Tuple[float, str]:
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
    delay = np.exp(MU + SIGMA * z)
    return delay, label

def get_is_normal_target(n_ratio: float) -> bool:
    """Determine if the next delay should be an outlier based on scenario ratio."""
    return random.random() < n_ratio

# =============================================================================
# CORE ENGINE
# =============================================================================

def generate_signal_pool(throughput: int, duration: int) -> List[Signal]:
    """
    Generate unstructured signals via Poisson process.
    Matches are performed later to create logical events.
    """
    total_signals = throughput * duration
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

def match_signals(signals: List[Signal], n_ratio: float, outlier_mode: str = "50_50") -> List[Event]:
    """
    Model A matching:
    delay determines where we search, not the final span.
    """
    import bisect
    buckets = {p: [] for p in PAYLOAD_TYPES}
    for s in signals:
        buckets[s.payload].append(s)
    
    for p in PAYLOAD_TYPES:
        buckets[p].sort(key=lambda x: x.event_time)
        
    events = []
    event_id_counter = 1
    
    for payload in PAYLOAD_TYPES:
        bucket = buckets[payload]
        bucket_times = [s.event_time for s in bucket]
        while True:
            # Chronological anchor selection prevents dead-ends and negative spans.
            anchor = next((s for s in bucket if not s.matched), None)
            if not anchor:
                break
            
            anchor.matched = True
            
            match_delay, match_class = sample_classified_delay(get_is_normal_target(n_ratio), outlier_mode)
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
            
            # Independent arrival delays for realistic stream disorder.
            start_delay, start_class = sample_classified_delay(get_is_normal_target(n_ratio), outlier_mode)
            end_delay, end_class = sample_classified_delay(get_is_normal_target(n_ratio), outlier_mode)
            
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
    Encode signal type into the MSB to avoid an extra column.
    START = 0, END = 1
    """
    rows = []
    for e in events:
        start_time_encoded = e.start_signal.event_time
        end_time_encoded = (1 << 63) | e.end_signal.event_time
        
        rows.append({
            "event_id": e.event_id,
            "event_type": e.event_type,
            "event_time": start_time_encoded,
            "processing_time": e.processing_time_start,
            "delay_class": e.start_class
        })
        rows.append({
            "event_id": e.event_id,
            "event_type": e.event_type,
            "event_time": end_time_encoded,
            "processing_time": e.processing_time_end,
            "delay_class": e.end_class
        })
        
    df = pd.DataFrame(rows)
    df = df.sort_values("processing_time").reset_index(drop=True)
    return df

# =============================================================================
# VALIDATION
# =============================================================================

def run_validation(df: pd.DataFrame, events: List[Event], original_signals: List[Signal], scenario_name: str, n_ratio: float, outlier_mode: str):
    """Rigorous audit for structural and statistical integrity."""
    print(f"\n{'='*60}")
    print(f"VALIDATION (V3): {scenario_name} (Mode: {outlier_mode})")
    print(f"{'='*60}")
    
    results = {}
    
    counts = df["event_id"].value_counts()
    results["Event IDs appear exactly twice"] = all(counts == 2)
    
    def is_end(t): return (t >> 63) & 1
    df["is_end"] = df["event_time"].apply(is_end)
    type_counts = df.groupby("event_id")["is_end"].sum()
    results["One START and one END per event"] = all(type_counts == 1)
    
    payload_counts_group = df.groupby("event_id")["event_type"].nunique()
    results["Payloads match within events"] = all(payload_counts_group == 1)
    
    starts = df[df["is_end"] == 0].set_index("event_id")
    ends = df[df["is_end"] == 1].set_index("event_id")
    joined = starts.join(ends, lsuffix="_start", rsuffix="_end")
    
    def decode_ts(t): return t & ((1 << 63) - 1)
    spans = decode_ts(joined["event_time_end"]) - decode_ts(joined["event_time_start"])
    results["Span is non-negative"] = all(spans >= 0)
    
    results["Unmatched signal count is 0"] = sum(1 for s in original_signals if not s.matched) == 0
    results["Total row count integrity"] = len(df) == 2 * len(events)
    results["No duplicate event_id assignments"] = df["event_id"].nunique() == len(events)
    results["Correct sorting by processing_time"] = all(df["processing_time"].diff().dropna() >= 0)

    all_classes = []
    all_delays = []
    left_count = 0
    center_count = 0
    right_count = 0
    
    for e in events:
        all_classes.extend([e.matching_class, e.start_class, e.end_class])
        all_delays.extend([e.matching_delay, e.start_delay, e.end_delay])
        for delay in [e.matching_delay, e.start_delay, e.end_delay]:
            if delay < boundary_low:
                left_count += 1
            elif delay > boundary_high:
                right_count += 1
            else:
                center_count += 1
    
    n_count = all_classes.count("N")
    h_count = all_classes.count("H")
    n_percent = (n_count / len(all_classes)) * 100
    total_delays = len(all_delays)
    
    print(f"N Count: {n_count}, H Count: {h_count} ({n_percent:.1f}% N)")
    print(f"Tail Breakdown: Left={left_count/total_delays*100:.1f}%, Center={center_count/total_delays*100:.1f}%, Right={right_count/total_delays*100:.1f}%")
    results["N/H distribution matches target profile"] = abs(n_percent - n_ratio*100) < 7.0

    for check, passed in results.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {check}")
        
    print(f"\nDelay Audit: Avg={np.mean(all_delays):.2f}, P95={np.percentile(all_delays, 95):.2f}, P99={np.percentile(all_delays, 99):.2f}")
    
    disordered = (joined["processing_time_end"] < joined["processing_time_start"]).sum()
    print(f"Disorder Percentage: {disordered/len(events)*100:.1f}%")

    return all(results.values())

def generate_dataset(scenario_name: str, n_ratio: float, csv_file: str, parquet_file: str, throughput: int, duration: int, outlier_mode: str = "50_50"):
    print(f"\nGenerating {scenario_name} (Mode: {outlier_mode})...")
    
    signals = generate_signal_pool(throughput, duration)
    events = match_signals(signals, n_ratio, outlier_mode)
    df = transform_to_dataframe(events)
    
    if run_validation(df, events, signals, scenario_name, n_ratio, outlier_mode):
        df.drop(columns=["is_end", "delay_class"]).to_csv(csv_file, index=False)
        df.drop(columns=["is_end", "delay_class"]).to_parquet(parquet_file, index=False)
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
    generate_dataset("Dataset A (Stable) V3", STABLE_PROFILE_V3["center"], csv_a, parquet_a, args.throughput, args.duration, "50_50")
    
    # Dataset X (Unstable) uses right-biased outliers
    generate_dataset("Dataset X (Unstable) V3", 0.05, csv_x, parquet_x, args.throughput, args.duration, RIGHT_BIASED_OUTLIER_MODE)


if __name__ == "__main__":
    main()
