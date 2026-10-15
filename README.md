# StreamSpan: Synthetic Bi-Signal Event Stream Dataset Generator

## Overview

**StreamSpan Generator** is a high-performance synthetic bi-signal event stream dataset generator designed for benchmarking stream-processing engines (Apache Flink, Spark Streaming) and adaptive watermark generation algorithms.

The generator constructs spanning events consisting of 1:1 paired **START** and **END** signals. It models real-world out-of-order ingestion, network jitter, and long-tail latency using independent **LogNormal distributions** ($\mu_{matching}=12.60, \sigma=0.84$ for business spans; $\mu_{arrival}=11.60, \sigma=0.90$ for ingestion latency) and a **Percentile-Classified N/H Framework**.

---

## Dataset Schema

Exported datasets contain 5 primary columns in both **CSV** and zero-copy **Parquet** format:

| Column | Datatype | Description |
| :--- | :--- | :--- |
| `event_id` | `int64` | Unique logical event identifier (appears exactly twice: START and END) |
| `event_type` | `string` | Categorical payload category (`VIEW`, `CLICK`, `PURCHASE`) |
| `signal_type` | `uint8` | Signal phase indicator (`0` = START, `1` = END) |
| `event_time` | `int64` | Logical occurrence timestamp (milliseconds) |
| `processing_time` | `int64` | Physical system arrival timestamp (milliseconds) |

---

## 4-State Arrival Delay Model

To accurately simulate physical network ingestion realities, every generated event stochastically samples a physical arrival delay mode:

- **`NEITHER`**: Both START and END signals arrive instantaneously ($delay_{arrival}=0$).
- **`START_ONLY`**: Only the START signal is delayed; END signal arrives instantaneously ($t_{proc, end} = t_{end}$).
- **`END_ONLY`**: Only the END signal is delayed; START signal arrives instantaneously ($t_{proc, start} = t_{start}$).
- **`BOTH`**: Both START and END signals independently sample LogNormal arrival delays.

### State Probability Allocations:
- **Dataset A (Stable)**: `NEITHER` (20%), `START_ONLY` (15%), `END_ONLY` (15%), `BOTH` (50%)
- **Dataset X (Unstable)**: `NEITHER` (5%), `START_ONLY` (20%), `END_ONLY` (20%), `BOTH` (55%)

---

## Generator Versions (V1, V2, V3)

The project evaluates three generator strategies based on percentile classification of the LogNormal distribution ($P_{30} \le delay \le P_{70}$ defines the Normal Tier Center **N**):

| Generator Strategy | Profile | Left Tail ($< P_{30}$) | Center Normal ($P_{30} - P_{70}$) | Right Tail ($> P_{70}$) | Key Characteristics |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **V1 (Reference centre--tail contrast)** | **Dataset A** | 15.0% | **70.0%** | 15.0% | Authoritative reference baseline design. |
| | **Dataset X** | 35.0% | **30.0%** | 35.0% | Moderate disorder separation ($6.77\%$). |
| **V2 (Amplified, symmetric centre--tail contrast)** | **Dataset A** | 5.0% | **90.0%** | 5.0% | Composition amplification strategy. |
| | **Dataset X** | 47.5% | **5.0%** | 47.5% | **Doubles disorder separation ($12.37\%$) & 10.06x ratio.** |
| **V3 (Right-Tail Bias Experiment)** | **Dataset A** | 5.0% | **90.0%** | 5.0% | 80/20 right-tail biased outlier sampling. |
| | **Dataset X** | 19.0% | **5.0%** | 76.0% | High average latency ($211\text{s}$), reduced disorder ($7.36\%$). |

---

## Execution Commands

Use the unified [`generate.py`](file:///Users/vishesh/Desktop/StreamSpan/Data%20Generator/generate.py) entrypoint script to run any generator version, throughput rate, or simulation duration.

### 1. Run the Amplified, symmetric centre--tail contrast Generator (V2 - Recommended)
Generates both Dataset A (Stable) and Dataset X (Unstable) at 1,000 signals/sec for 100 seconds:
```bash
python3 generate.py --version v2 --throughput 1000 --duration 100 --seed 42
```

### 2. High-Throughput Production Run (1 Million Signals/Sec)
Runs the memory-optimized Numba ARM64 JIT engine producing **1.5 Billion signals / 300 Million exported rows**:
```bash
python3 generate.py --version v2 --throughput 1000000 --duration 1500 --seed 42
```

### 3. Generate a Specific Dataset Profile Only (A or X)
Generate only Dataset A (Stable) or Dataset X (Unstable):
```bash
# Generate Dataset A only
python3 generate.py --version v2 --throughput 1000 --duration 100 --type A

# Generate Dataset X only
python3 generate.py --version v2 --throughput 1000 --duration 100 --type X
```

### 4. Run Baseline (V1) or Experimental (V3) Generators
```bash
# Run V1 Baseline
python3 generate.py --version v1 --throughput 1000 --duration 100

# Run V3 Right-Tail Experiment
python3 generate.py --version v3 --throughput 1000 --duration 100
```

### 5. Execute All Versions Simultaneously
```bash
python3 generate.py --version all --throughput 1000 --duration 100
```

---

## Directory Layout

```text
StreamSpan/Data Generator/
├── generate.py                   # Unified CLI entrypoint wrapper
├── README.md                     # Documentation & usage guide
├── analyze_dataset_metrics.py    # Empirical metrics analysis script
├── generators/
│   ├── data_generator.py         # Version 1 (Reference centre--tail contrast)
│   ├── data_generator_v2.py      # Version 2 (Amplified, symmetric centre--tail contrast)
│   └── data_generator_v3.py      # Version 3 (Right-Tail Bias Experiment)
└── datasets/                     # Dynamic output directory
    └── {version}_t{throughput}/
        └── seed_{seed}/
            ├── dataset_A.csv
            ├── dataset_A.parquet
            ├── dataset_X.csv
            └── dataset_X.parquet
```

---

## Dataset Validation Guarantees

Every generated dataset undergoes automated validation enforcing 5 structural guarantees:
1. **Row Count Integrity**: Exactly $2 \times N_{events}$ rows exported.
2. **Binary Signal Indicator**: `signal_type` contains only `0` (START) and `1` (END).
3. **Strictly Positive Spans**: Domain minimum span floor enforced ($span = t_{end} - t_{start} \ge 10.0\text{ seconds}$).
4. **Unique Event Pairing**: Each `event_id` appears exactly twice in 1:1 bi-signal pairing.
5. **Physical Sorting**: Dataset is strictly sorted chronologically by `processing_time`.
