| Method | Bytes vs FP16 | Needle acc. | Made-up | Abstain | Degenerate | Needle kept FP16 / INT / deleted | PPL ratio |
|---|---|---|---|---|---|---|---|
| soft_h2o_f0.385 | 50% | 96% | 3% | 0% | 0% | 27% / 73% / 0% |  |
| soft_h2o_f0.25 | 39% | 96% | 3% | 1% | 0% | 22% / 78% / 0% |  |
| soft_h2o_f0.1 | 27% | 94% | 5% | 1% | 0% | 20% / 80% / 0% |  |
| soft_h2o_f0.05 | 23% | 97% | 2% | 0% | 0% | 20% / 80% / 0% |  |
| soft_sink_window_f0.385 | 50% | 97% | 3% | 0% | 0% | 40% / 60% / 0% |  |
| soft_sink_window_f0.25 | 39% | 97% | 3% | 1% | 0% | 20% / 80% / 0% |  |
| soft_sink_window_f0.1 | 27% | 96% | 4% | 0% | 0% | 20% / 80% / 0% |  |
| soft_sink_window_f0.05 | 23% | 97% | 3% | 0% | 0% | 20% / 80% / 0% |  |
