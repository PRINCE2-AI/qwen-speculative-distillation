# GSM8K latency profile

| Variant | Median tok/s | Median request ms | Acceptance | Accepted per verification round |
|---|---:|---:|---:|---:|
| target_only | 23.03 | 5380.3 | — | — |
| stock | 23.72 | 5281.8 | 72.3% | 3.56 |
| reverse_kl | 24.28 | 5159.0 | 74.2% | 3.66 |

Reverse KL / target-only throughput: 1.054×.

The stage totals use CUDA events in a separate pass. The sampling/cache category also contains host dispatch and idle gaps between model calls. It is not a kernel-time estimate.
The Chrome trace and operator table provide a separate view of synchronization and dispatch.
