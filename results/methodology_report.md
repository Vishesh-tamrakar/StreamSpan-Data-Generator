# Methodology Report & Dataset Provenance

## Configuration Parameters
* **Throughput (T)**: 1000 signals/sec
* **Duration (D)**: 100 seconds
* **Logical Spanning Events**: ~50,000 events (100,000 signals) per dataset
* **Seeds Used**: [42, 123, 456, 789, 999]
* **Underlying LogNormal Parameters**: MU = 2.5, SIGMA = 1.5
* **Percentile Boundaries**: P_LOW = 0.3 (P30 = 5.5478 ms), P_HIGH = 0.7 (P70 = 26.7518 ms)

## Formula Definitions
1. **Delay**: $delay = processing\_time - decoded\_event\_time$
2. **Span**: $span = end\_event\_time - start\_event\_time$
3. **Disorder**: $processing\_time(END) < processing\_time(START)$
4. **Collision**: $(1 - \frac{\text{Unique decoded event times}}{\text{Total signals}}) \times 100$
5. **Overall Separation Score**:
   $$OverallScore = \frac{DelayRatio + P95Ratio + P99Ratio + DisorderRatio}{4}$$

## Generator Profiles Verified
* **V1**: Stable A (70% Center / 30% Outliers split 50/50), Unstable X (30% Center / 70% Outliers split 50/50)
* **V2**: Stable A (90% Center / 10% Outliers split 50/50), Unstable X (5% Center / 95% Outliers split 50/50)
* **V3**: Stable A (90% Center / 10% Outliers split 50/50), Unstable X (5% Center / 95% Outliers split 80% Right / 20% Left)
