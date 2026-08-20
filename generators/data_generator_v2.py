import numpy as np
import pandas as pd
import random
import os
import sys
import time
import gc
from numba import njit

# =============================================================================
# GLOBAL CONFIGURATION & MATHEMATICAL PARAMETERS
# =============================================================================

# Reproducibility seed for consistent dataset generation across runs
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# Default throughput (signals/sec) and simulation duration (seconds)
THROUGHPUT_SIGNALS_PER_SEC = 100
DURATION_SECONDS = 1440

# LogNormal distribution parameters for Event Construction (Matching Delay)
# LogNormal(mu=12.60, sigma=0.84) models business process event spans (~5 minutes median)
MATCHING_DELAY_MU = 12.60
MATCHING_DELAY_SIGMA = 0.84

# LogNormal distribution parameters for Physical Ingestion (Arrival Delay)
# LogNormal(mu=11.60, sigma=0.90) models network latency and processing jitter (~1.3 - 2.4 minutes avg delay)
ARRIVAL_DELAY_MU = 11.60
ARRIVAL_DELAY_SIGMA = 0.90

# Percentile classification bounds defining the "Normal (N)" center region (30th to 70th percentiles)
P_LOW = 0.30
P_HIGH = 0.70

# Categorical payloads and their generation probabilities (40% VIEW, 40% CLICK, 20% PURCHASE)
PAYLOAD_TYPES = ["VIEW", "CLICK", "PURCHASE"]
PAYLOAD_PROBS = [0.4, 0.4, 0.2]

# Proximity candidate search parameters (5,000 ms window, 7,200 s / 2-hour buffer pool)
WINDOW_SIZE_MS = 5000
WINDOW_EXPANSION_MS = 5000
BUFFER_SECONDS = 7200

# Four-state physical arrival delay sampling probabilities: [NEITHER, START_ONLY, END_ONLY, BOTH]
# Dataset A (Stable): 20% NEITHER, 15% START_ONLY, 15% END_ONLY, 50% BOTH
# Dataset X (Unstable): 5% NEITHER, 20% START_ONLY, 20% END_ONLY, 55% BOTH
ARRIVAL_MODE_PROBS = {
    "A": [0.20, 0.15, 0.15, 0.50],
    "X": [0.05, 0.20, 0.20, 0.55]
}

# V2 Profile percentile sampling allocations [Left Tail (< P30), Center Normal (P30-P70), Right Tail (> P70)]
# Dataset A (Stable): 5% Left Tail / 90% Center Normal / 5% Right Tail (90% N / 10% H)
# Dataset X (Unstable): 47.5% Left Tail / 5% Center Normal / 47.5% Right Tail (5% N / 95% H)
STABLE_PROFILE_V2 = {"left": 0.05, "center": 0.90, "right": 0.05}
UNSTABLE_PROFILE_V2 = {"left": 0.475, "center": 0.05, "right": 0.475}

# =============================================================================
# ACKLAM PROBIT FUNCTION & LOGNORMAL SAMPLING (NUMBA JIT ACCELERATED)
# =============================================================================

@njit(fastmath=True)
def probit(p):
    """
    Computes the Inverse Standard Normal Cumulative Distribution Function (CDF),
    also known as the Probit function, using Peter J. Acklam's high-precision approximation algorithm.
    Used to map uniform random probability u in [0, 1] to a standard normal z-score.
    """
    if p <= 0.0:
        return -5.0
    if p >= 1.0:
        return 5.0
    
    a0, a1, a2, a3, a4, a5 = -3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,  1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00
    b0, b1, b2, b3, b4     = -5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,  6.680131188771972e+01, -1.328068155288572e+01
    c0, c1, c2, c3, c4, c5 = -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00
    d0, d1, d2, d3         =  7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,  3.754408661907416e+00
          
    p_low = 0.02425
    p_high = 1.0 - p_low
    
    if p < p_low:
        q = np.sqrt(-2.0 * np.log(p))
        return (((((c0*q+c1)*q+c2)*q+c3)*q+c4)*q+c5) / ((((d0*q+d1)*q+d2)*q+d3)*q+1.0)
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        return (((((a0*r+a1)*r+a2)*r+a3)*r+a4)*r+a5)*q / (((((b0*r+b1)*r+b2)*r+b3)*r+b4)*r+1.0)
    else:
        q = np.sqrt(-2.0 * np.log(1.0 - p))
        return -(((((c0*q+c1)*q+c2)*q+c3)*q+c4)*q+c5) / ((((d0*q+d1)*q+d2)*q+d3)*q+1.0)

@njit(fastmath=True)
def sample_delay_numba(is_normal, mu, sigma):
    """
    Samples a LogNormal delay value classified by percentile region:
    - Normal (N): Uniform probability drawn between 30th and 70th percentiles [0.30, 0.70].
    - Outlier (H): Uniform probability drawn 50/50 from Left Tail [0.0001, 0.30] or Right Tail [0.70, 0.9999].
    Returns delay in milliseconds: exp(mu + sigma * probit(u)).
    """
    if is_normal:
        u = np.random.uniform(P_LOW, P_HIGH)
    else:
        if np.random.random() < 0.5:
            u = np.random.uniform(0.0001, P_LOW)
        else:
            u = np.random.uniform(P_HIGH, 0.9999)
    z = probit(u)
    return np.exp(mu + sigma * z)

# =============================================================================
# NUMBA ACCELERATED CANDIDATE MATCHING ENGINE
# =============================================================================

@njit(fastmath=True)
def match_bucket_numba(b_times, n_ratio, matching_mu, matching_sigma, arrival_mu, arrival_sigma, is_dataset_A):
    """
    Core event construction engine (Numba JIT Accelerated):
    1. Iterates chronologically through unmatched signals as START anchors.
    2. Enforces a 10.0-second domain minimum span floor (min_span_offset = 10000 ms).
    3. Uses an amortized monotonic search pointer (free_ptr) for O(1) candidate lookup.
    4. Applies 4-state physical arrival delay sampling (NEITHER, START_ONLY, END_ONLY, BOTH).
    5. Returns anchor times, candidate times, processing start times, and processing end times.
    """
    n_b = len(b_times)
    matched = np.zeros(n_b, dtype=np.bool_)
    
    max_events = n_b // 2
    out_anchor_times = np.empty(max_events, dtype=np.int64)
    out_cand_times = np.empty(max_events, dtype=np.int64)
    out_proc_start = np.empty(max_events, dtype=np.int64)
    out_proc_end = np.empty(max_events, dtype=np.int64)
    
    anchor_idx = 0
    event_cnt = 0
    free_ptr = 0
    
    while anchor_idx < n_b:
        while anchor_idx < n_b and matched[anchor_idx]:
            anchor_idx += 1
        if anchor_idx >= n_b:
            break
            
        matched[anchor_idx] = True
        anchor_time = b_times[anchor_idx]
        anchor_pos = anchor_idx
        anchor_idx += 1
        
        is_normal = (np.random.random() < n_ratio)
        min_span_offset = 10000 # 10 seconds domain minimum span
        match_delay = max(min_span_offset, sample_delay_numba(is_normal, matching_mu, matching_sigma))
        target_time = anchor_time + match_delay
        
        cand_idx = -1
        min_cand_idx = np.searchsorted(b_times, anchor_time + min_span_offset, side='left')
        target_pos = max(min_cand_idx, np.searchsorted(b_times, target_time, side='left'))
        
        # 1. Target window search +/- 100
        w_start = max(min_cand_idx, target_pos - 100)
        w_end = min(n_b, target_pos + 100)
        for r_i in range(target_pos, w_end):
            if not matched[r_i]:
                cand_idx = r_i
                break
        if cand_idx == -1:
            for r_i in range(target_pos - 1, w_start - 1, -1):
                if not matched[r_i]:
                    cand_idx = r_i
                    break
                    
        # 2. Monotonic free_ptr fallback (NEVER skips unmatched signals)
        if cand_idx == -1:
            while free_ptr < n_b and (matched[free_ptr] or free_ptr < min_cand_idx):
                free_ptr += 1
            if free_ptr < n_b:
                cand_idx = free_ptr
                
        if cand_idx == -1:
            break
            
        matched[cand_idx] = True
        cand_time = b_times[cand_idx]
            
        mode_r = np.random.random()
        start_delay = 0.0
        end_delay = 0.0
        
        if is_dataset_A:
            if mode_r < 0.20:
                pass # NEITHER
            elif mode_r < 0.35: # START_ONLY
                start_delay = sample_delay_numba(np.random.random() < n_ratio, arrival_mu, arrival_sigma)
            elif mode_r < 0.50: # END_ONLY
                end_delay = sample_delay_numba(np.random.random() < n_ratio, arrival_mu, arrival_sigma)
            else: # BOTH
                start_delay = sample_delay_numba(np.random.random() < n_ratio, arrival_mu, arrival_sigma)
                end_delay = sample_delay_numba(np.random.random() < n_ratio, arrival_mu, arrival_sigma)
        else: # Dataset X
            if mode_r < 0.05:
                pass # NEITHER
            elif mode_r < 0.25: # START_ONLY
                start_delay = sample_delay_numba(np.random.random() < n_ratio, arrival_mu, arrival_sigma)
            elif mode_r < 0.45: # END_ONLY
                end_delay = sample_delay_numba(np.random.random() < n_ratio, arrival_mu, arrival_sigma)
            else: # BOTH
                start_delay = sample_delay_numba(np.random.random() < n_ratio, arrival_mu, arrival_sigma)
                end_delay = sample_delay_numba(np.random.random() < n_ratio, arrival_mu, arrival_sigma)
                
        proc_start = int(anchor_time + start_delay)
        proc_end = int(cand_time + end_delay)
        
        out_anchor_times[event_cnt] = anchor_time
        out_cand_times[event_cnt] = cand_time
        out_proc_start[event_cnt] = proc_start
        out_proc_end[event_cnt] = proc_end
        event_cnt += 1
        
    return event_cnt, out_anchor_times[:event_cnt], out_cand_times[:event_cnt], out_proc_start[:event_cnt], out_proc_end[:event_cnt]

# =============================================================================
# HIGH LEVEL GENERATION & MATCHING PIPELINE
# =============================================================================

def generate_signal_pool(throughput: int, duration: int, buffer_seconds: int = None):
    """
    Step 1: Poisson Signal Pool Generation
    - Generates unstructured raw signals following a Poisson process.
    - Inter-arrival times Delta t ~ Exponential(lambda = throughput).
    - Accumulates nanosecond timestamps and floors to integer milliseconds (cum_ns // 1_000_000).
    - Assigns categorical payload types (VIEW, CLICK, PURCHASE) and balances odd counts.
    Returns: event_times array and payload_indices array.
    """
    import gc
    if buffer_seconds is None:
        buffer_seconds = BUFFER_SECONDS
        
    total_duration = duration + buffer_seconds
    total_signals = throughput * total_duration
    print(f"[PROGRESS] Generating signal pool: {total_signals:,} signals (Duration: {duration}s, Buffer: {buffer_seconds}s)...", flush=True)
    
    t0 = time.time()
    mean_inter_arrival_ns = 1_000_000_000 / throughput
    inter_arrival_times = np.random.exponential(mean_inter_arrival_ns, total_signals)
    cum_ns = np.cumsum(inter_arrival_times, dtype=np.int64)
    del inter_arrival_times
    
    event_times = cum_ns // 1_000_000
    del cum_ns
    gc.collect()
    
    payload_indices = np.random.choice(3, size=total_signals, p=PAYLOAD_PROBS).astype(np.uint8)
    
    # Balance odd payload counts to ensure exact 1:1 bi-signal pairing
    counts = np.bincount(payload_indices, minlength=3)
    odd_payloads = [p for p in range(3) if counts[p] % 2 != 0]
    for i in range(0, len(odd_payloads), 2):
        p1, p2 = odd_payloads[i], odd_payloads[i+1]
        idx = np.where(payload_indices == p1)[0][0]
        payload_indices[idx] = p2
        counts[p1] -= 1
        counts[p2] += 1
        
    t1 = time.time()
    print(f"[PROGRESS] Completed signal pool generation ({total_signals:,} signals) in {t1 - t0:.2f}s", flush=True)
    return event_times, payload_indices

def match_signals(event_times, payload_indices, n_ratio: float, duration: int = DURATION_SECONDS, dataset_type: str = "A"):
    """
    Step 2: Signal Bucketing & Bi-Signal Event Construction
    - Groups signals into VIEW, CLICK, and PURCHASE payload buckets.
    - Invokes Numba JIT ARM64 hardware-accelerated bucket matching engine.
    - Aggregates matched events into compact uint8 enum dictionary and releases raw signal arrays.
    Returns: events_dict containing event_ids, event_types, start/end event_times, and processing_times.
    """
    t0 = time.time()
    print(f"[PROGRESS] Matching signals into logical events with Numba ARM64 JIT acceleration...", flush=True)
    
    all_anchor_times = []
    all_cand_times = []
    all_proc_start = []
    all_proc_end = []
    all_payloads = []
    
    is_dataset_A = (dataset_type == "A")
    
    for p_idx, payload in enumerate(PAYLOAD_TYPES):
        t_b0 = time.time()
        mask = (payload_indices == p_idx)
        b_times = event_times[mask]
        if len(b_times) == 0:
            continue
            
        print(f"[PROGRESS]   Matching {payload} bucket ({len(b_times):,} signals)...", flush=True)
        cnt, a_times, c_times, p_st, p_en = match_bucket_numba(
            b_times, n_ratio, MATCHING_DELAY_MU, MATCHING_DELAY_SIGMA,
            ARRIVAL_DELAY_MU, ARRIVAL_DELAY_SIGMA, is_dataset_A
        )
        
        all_anchor_times.append(a_times)
        all_cand_times.append(c_times)
        all_proc_start.append(p_st)
        all_proc_end.append(p_en)
        all_payloads.append(np.full(cnt, p_idx, dtype=np.uint8))
        
        t_b1 = time.time()
        print(f"[PROGRESS]   Matched {payload} bucket ({len(b_times):,} signals -> {cnt:,} events) in {t_b1 - t_b0:.2f}s", flush=True)

    del event_times, payload_indices
    gc.collect()

    concat_a = np.concatenate(all_anchor_times)
    concat_c = np.concatenate(all_cand_times)
    concat_st = np.concatenate(all_proc_start)
    concat_en = np.concatenate(all_proc_end)
    concat_p = np.concatenate(all_payloads)
    
    del all_anchor_times, all_cand_times, all_proc_start, all_proc_end, all_payloads
    gc.collect()
    
    total_events = len(concat_a)
    event_ids = np.arange(1, total_events + 1, dtype=np.int64)
    
    t1 = time.time()
    print(f"[PROGRESS] Completed signal matching into {total_events:,} events in {t1 - t0:.2f}s!", flush=True)
    return {
        "event_ids": event_ids,
        "event_types": concat_p,
        "start_event_times": concat_a,
        "end_event_times": concat_c,
        "proc_times_start": concat_st,
        "proc_times_end": concat_en,
    }

def transform_to_dataframe(events_dict, target_num_events: int) -> pd.DataFrame:
    """
    Step 3: Memory-Efficient Event Slicing & DataFrame Construction
    - Uses O(N) np.argpartition to slice the exact top target_num_events (150 Million events / 300 Million rows).
    - Immediately releases events_dict to free ~50 GB RAM.
    - Interleaves START (0) and END (1) signal rows.
    - Performs NumPy 64-bit integer argsort on processing_time to eliminate Pandas Timsort memory spikes.
    Returns: Chronologically sorted pandas DataFrame.
    """
    t0 = time.time()
    print(f"[PROGRESS] Sorting events chronologically by start event time...", flush=True)
    
    start_times = events_dict["start_event_times"]
    if len(start_times) > target_num_events:
        part_idx = np.argpartition(start_times, target_num_events)[:target_num_events]
        sort_idx = part_idx[np.argsort(start_times[part_idx])]
    else:
        sort_idx = np.argsort(start_times)
    
    n_events = len(sort_idx)
    n_rows = n_events * 2
    
    PAYLOAD_TYPES = np.array(["VIEW", "CLICK", "PURCHASE"])
    sliced_ev_ids = events_dict["event_ids"][sort_idx]
    sliced_ev_types = PAYLOAD_TYPES[events_dict["event_types"][sort_idx]]
    sliced_e_start = events_dict["start_event_times"][sort_idx]
    sliced_e_end = events_dict["end_event_times"][sort_idx]
    sliced_p_start = events_dict["proc_times_start"][sort_idx]
    sliced_p_end = events_dict["proc_times_end"][sort_idx]
    
    # Free heavy events_dict from RAM immediately!
    del events_dict
    gc.collect()
    
    ev_ids = np.empty(n_rows, dtype=np.int64)
    ev_types = np.empty(n_rows, dtype=object)
    sig_types = np.empty(n_rows, dtype=np.uint8)
    e_times = np.empty(n_rows, dtype=np.int64)
    p_times = np.empty(n_rows, dtype=np.int64)
    
    ev_ids[0::2] = sliced_ev_ids
    ev_ids[1::2] = sliced_ev_ids
    
    ev_types[0::2] = sliced_ev_types
    ev_types[1::2] = sliced_ev_types
    
    sig_types[0::2] = 0
    sig_types[1::2] = 1
    
    e_times[0::2] = sliced_e_start
    e_times[1::2] = sliced_e_end
    
    p_times[0::2] = sliced_p_start
    p_times[1::2] = sliced_p_end
    
    print(f"[PROGRESS] Sorting arrays by processing_time ({n_rows:,} rows)...", flush=True)
    p_sort_idx = np.argsort(p_times)
    
    df = pd.DataFrame({
        "event_id": ev_ids[p_sort_idx],
        "event_type": ev_types[p_sort_idx],
        "signal_type": sig_types[p_sort_idx],
        "event_time": e_times[p_sort_idx],
        "processing_time": p_times[p_sort_idx]
    })
    
    del p_sort_idx, ev_ids, ev_types, sig_types, e_times, p_times
    gc.collect()
    
    t1 = time.time()
    print(f"[PROGRESS] Built DataFrame in {t1 - t0:.2f}s", flush=True)
    return df

# =============================================================================
# DATASET VALIDATION PIPELINE
# =============================================================================

def run_validation(df: pd.DataFrame, num_events: int, scenario_name: str):
    """
    Step 4: Automated Structural & Statistical Dataset Validation
    Checks:
    1. Total row count integrity (exactly 2 * num_events rows).
    2. signal_type contains only valid 0 (START) and 1 (END) indicators.
    3. Span is strictly positive (span > 0, zero_spans == 0, neg_spans == 0).
    4. No duplicate event_id assignments (each event ID appears exactly twice).
    5. Correct chronological sorting by processing_time.
    Calculates and prints minimum span, zero span counts, and physical disorder percentage.
    """
    print(f"\n{'='*60}", flush=True)
    print(f"VALIDATION: {scenario_name}", flush=True)
    print(f"{'='*60}", flush=True)
    
    results = {}
    
    n_rows = len(df)
    results["Total row count integrity"] = (n_rows == 2 * num_events)
    results["signal_type contains only 0 and 1"] = set(df["signal_type"].unique()).issubset({0, 1})
    
    starts = df[df["signal_type"] == 0].set_index("event_id")
    ends = df[df["signal_type"] == 1].set_index("event_id")
    common = starts.index.intersection(ends.index)
    
    spans = (ends.loc[common, "event_time"] - starts.loc[common, "event_time"]).values
    zero_spans = (spans == 0).sum()
    neg_spans = (spans < 0).sum()
    min_span = spans.min() if len(spans) > 0 else 0
    
    results["Span is strictly positive (span > 0)"] = (zero_spans == 0 and neg_spans == 0)
    results["No duplicate event_id assignments"] = (len(df["event_id"].unique()) == num_events)
    results["Correct sorting by processing_time"] = df["processing_time"].is_monotonic_increasing
    
    print(f"Diagnostics: zero_span_count = {zero_spans:,}, negative_span_count = {neg_spans:,}, minimum_span = {min_span} ms ({min_span/1000.0:.4f} s)", flush=True)
    
    for check, passed in results.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {check}", flush=True)
        
    event_times = df["event_time"].values
    max_ev = np.maximum.accumulate(event_times)
    disordered = (event_times < np.roll(max_ev, 1)).sum()
    print(f"Disorder Percentage: {disordered / len(df) * 100:.2f}%", flush=True)

    return all(results.values())

def generate_dataset(scenario_name: str, n_ratio: float, csv_file: str, parquet_file: str, throughput: int, duration: int, dataset_type: str = "A"):
    import gc
    print(f"\nGenerating {scenario_name} (Type: {dataset_type})...", flush=True)
    
    event_times, payload_indices = generate_signal_pool(throughput, duration)
    events_dict = match_signals(event_times, payload_indices, n_ratio, duration=duration, dataset_type=dataset_type)
    
    del event_times, payload_indices
    gc.collect()
    
    target_num_events = (throughput * duration) // 2

    print("\n========== DEBUG ==========", flush=True)
    print(f"Throughput      : {throughput:,}", flush=True)
    print(f"Duration        : {duration:,}s", flush=True)
    print(f"Target events   : {target_num_events:,}", flush=True)
    print(f"Matched events  : {len(events_dict['event_ids']):,}", flush=True)
    print("===========================\n", flush=True)

    df = transform_to_dataframe(events_dict, target_num_events)
    
    print(f"[PROGRESS] Validating dataset integrity...", flush=True)
    if run_validation(df, target_num_events, scenario_name):
        import pyarrow as pa
        import pyarrow.parquet as pq
        import pyarrow.csv as pcsv
        
        print(f"[PROGRESS] Converting to PyArrow Table ({len(df):,} rows)...", flush=True)
        table = pa.Table.from_pandas(df)
        del df
        gc.collect()
        
        print(f"[PROGRESS] Saving dataset to Parquet ({parquet_file})...", flush=True)
        pq.write_table(table, parquet_file, compression="snappy")
        
        print(f"[PROGRESS] Saving dataset to CSV ({csv_file})...", flush=True)
        pcsv.write_csv(table, csv_file)
        print(f"✅ Successfully saved {scenario_name} to {csv_file}\n", flush=True)
        del table
        gc.collect()
    else:
        sys.exit(1)

def main():
    print("=== STARTING EXPERIMENTAL GENERATOR V2 (NUMBA ACCELERATED) ===", flush=True)
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--throughput", type=int, default=THROUGHPUT_SIGNALS_PER_SEC)
    parser.add_argument("--duration", type=int, default=DURATION_SECONDS)
    parser.add_argument("--suffix", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--dataset_type", type=str, default="all")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    if args.output_dir:
        output_dir = os.path.abspath(args.output_dir)
    else:
        generator_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(generator_dir)
        output_dir = os.path.join(project_root, "datasets", "v2")
        
    os.makedirs(output_dir, exist_ok=True)
    
    csv_a = os.path.join(output_dir, f"dataset_A{args.suffix}.csv")
    parquet_a = os.path.join(output_dir, f"dataset_A{args.suffix}.parquet")
    csv_x = os.path.join(output_dir, f"dataset_X{args.suffix}.csv")
    parquet_x = os.path.join(output_dir, f"dataset_X{args.suffix}.parquet")

    if args.dataset_type in ["all", "A"]:
        # Stable: 90% Normal / 10% Outliers
        generate_dataset("Dataset A (Stable) V2", STABLE_PROFILE_V2["center"], csv_a, parquet_a, args.throughput, args.duration, dataset_type="A")
    
    if args.dataset_type in ["all", "X"]:
        # Unstable: 5% Normal / 95% Outliers
        generate_dataset("Dataset X (Unstable) V2", UNSTABLE_PROFILE_V2["center"], csv_x, parquet_x, args.throughput, args.duration, dataset_type="X")

if __name__ == "__main__":
    main()
