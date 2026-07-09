# Synthetic Bi-Signal Event Stream Dataset Generator

## Overview

This repository contains a synthetic bi-signal event stream dataset generator designed for benchmarking stream-processing systems and adaptive watermark generation algorithms.

The generator creates spanning events consisting of START and END signals and models realistic event-time disorder through independent arrival delays sampled from a LogNormal distribution.

The project evaluates three generator variants:

* **V1** – Original baseline generator
* **V2** – Composition amplification strategy
* **V3** – Right-tail biased outlier strategy (80/20)

---

## Dataset Structure

Each generated dataset contains:

| Column          | Description                         |
| --------------- | ----------------------------------- |
| event_id        | Unique logical event identifier     |
| event_type      | Payload category                    |
| signal_type     | 0=START, 1=END signal type indicator|
| event_time      | Logical occurrence timestamp        |
| processing_time | Physical arrival timestamp          |

---

## 4-State Arrival Delay Model

To accurately simulate complex real-world data pipelines, all generators apply a 4-state probabilistic arrival delay model to each logical spanning event. An event's START and END signals independently undergo physical arrival delays according to the following states:

* **NEITHER**: Both START and END signals arrive instantly (no network delay).
* **START_ONLY**: Only the START signal is delayed; the END signal arrives instantly.
* **END_ONLY**: Only the END signal is delayed; the START signal arrives instantly.
* **BOTH**: Both START and END signals independently experience arrival delays.

This probabilistic structure ensures that the generators produce realistic physical disorder and spanning durations across the resulting event streams.

---

## Generator Versions

### V1 (Baseline)

Stable Dataset A:

* 15% Left Tail
* 70% Center
* 15% Right Tail

Unstable Dataset X:

* 35% Left Tail
* 30% Center
* 35% Right Tail

### V2 (Composition Amplification)

Stable Dataset A:

* 5% Left Tail
* 90% Center
* 5% Right Tail

Unstable Dataset X:

* 47.5% Left Tail
* 5% Center
* 47.5% Right Tail

### V3 (Tail Bias Experiment)

Stable Dataset A:

* 5% Left Tail
* 90% Center
* 5% Right Tail

Unstable Dataset X:

* Right-tail biased outlier sampling (80/20)

---

## Large-Scale Evaluation

Benchmark configuration:

* Throughput: 1000 signals/sec
* Duration: 100 seconds
* Total signals: 100,000
* Random seeds:

  * 42
  * 123
  * 456
  * 789
  * 999

---

## Repository Layout

```text
datasets/
├── v1/
├── v2/
├── v3/
└── benchmark_runs/

generators/
├── data_generator.py
├── data_generator_v2.py
└── data_generator_v3.py

results/
├── large_scale_summary.csv
├── seed_level_results.csv
├── methodology_report.md
└── latex_table_*.tex
```

### Official Datasets

The directories:

```text
datasets/v1/
datasets/v2/
datasets/v3/
```

contain the official Seed-42 datasets used in the report.

### Benchmark Reproducibility

The directory:

```text
datasets/benchmark_runs/
```

contains all benchmark runs across all versions and seeds used to compute the reported averages.

---

## Reproducing Experiments

Example:

```bash
python3 generators/data_generator_v2.py \
  --seed 42 \
  --throughput 1000 \
  --duration 100
```


