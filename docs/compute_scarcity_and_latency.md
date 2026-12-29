# Compute Scarcity and Latency

The primary replay target is 100 fps: one frame arrives every 10 ms. The `last.pt` profile on an RTX 5060 Laptop GPU measured `frame_640` at 15.721 ms mean and 15.012 ms P50. Running it on every frame requires about 157% of one GPU at the mean, so it already exceeds the budget. A 20 fps (50 ms) budget is secondary context only.

Native-resolution tiles preserve detail for small pieces and create real compute demand without artificial delays (ADR-006). The 160 px overlap layout uses 40 tiles per frame. The shared 160 px grid has 231 crop positions, including the bottom boundary at y=1520.

| Stage | Mean ms | P50 ms | P95 ms | P99 ms |
|---|---:|---:|---:|---:|
| `frame_640` | 15.721 | 15.012 | 20.003 | 29.161 |
| `tile_1` | 12.399 | 11.670 | 15.957 | 21.174 |
| `tile_row` | 37.035 | 35.549 | 48.207 | 56.965 |
| `tiles_all` | 188.335 | 183.464 | 236.222 | 268.854 |
| `cpu_jpeg_decode` | 29.759 | 28.929 | 36.340 | 40.727 |
| `cpu_tile_extract` | 0.153 | 0.145 | 0.209 | 0.253 |

A line-scan row is needed only once per 10?25 frames. At 100 fps, its mean cost therefore occupies about 15?37% of one GPU, depending on cadence. Full-frame tiling on every frame needs about 1,883% at the mean. Selective `tile_1` costs 11.670 ms P50 standalone, versus about 4.6 ms per tile amortized over `tiles_all` P50.

JPEG decode is measured for file-based profiling, but is excluded from the camera replay budget because camera frames arrive in memory. Replay ordered samples from [headroom_raw_samples.json](headroom_raw_samples.json); summary statistics are in [headroom_profile.json](headroom_profile.json). These are separate stage timings, not a measured concurrent pipeline.

The cross-tile merge uses intersection divided by the smaller box area inside the shared visible region, with a provisional 0.8 threshold. Check it on training labels and later on predictions before relying on it for evaluation.
