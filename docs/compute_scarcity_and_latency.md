# Compute Scarcity & Latency Spike Design

> Companion to [PLAN.md](../.agent-tasks/PLAN.md) (Phase 3) and [DECISIONS.md](../.agent-tasks/DECISIONS.md) (ADR-006).
> Recorded profile: [headroom_profile.json](headroom_profile.json) | Raw ordered samples: [headroom_raw_samples.json](headroom_raw_samples.json).

## Why Compute Scarcity Is Intentionally Injected

At `640 px` input resolution on an RTX 5060 Laptop GPU, single-frame `YOLO26n-seg` (`last.pt`, FP16) finishes in **15.012 ms P50**, leaving substantial GPU slack inside a 20 fps (`50 ms`) frame budget. Under that baseline alone, bounded queues, frame drops, `ComputeAdmissionGate` rejections, and refresh policies rarely contend—collapsing the primary policy comparison into a tie (see [RISKS.md](../.agent-tasks/RISKS.md), Risk 1).

To make policy comparisons meaningful **without artificial `sleep()` delays** (ADR-006), ScrapSeg intentionally injects real compute scarcity via **native-resolution `3840×2160` tiling**:

- Each `640×640` tile preserves full native pixel detail (critical for thin copper wire and small fragments lost at `640 px` downscaling).
- With `160 px` overlap (`stride=480 px`), a full frame requires **40 tiles** (`8×5`), creating an honest GPU latency spike well above the `50 ms` frame budget.
- Using a shared `160 px`-stepped grid (`21×11 = 231` crops/frame, bottom row clamped to `y0=1520`) supports pre-cached replay across `tile_1`, `tile_row`, and `tiles_all`.

## Measured Latency Spike Profile (`last.pt`, 1,000 Samples)

Measured on **NVIDIA GeForce RTX 5060 Laptop GPU** (`torch 2.12.1+cu130`, `20` warmup frames, `tile_batch=8`, `peak_vram_mb=240.0 MB`, `1,000` ordered samples per stage):

| Workload / Stage | Budget Role | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | vs. 50 ms (20 fps) Budget |
|---|---|---:|---:|---:|---:|---|
| `cpu_jpeg_decode` | Full-frame CPU decode | 29.759 | 28.929 | 36.340 | 40.727 | 0.58× at P50 (dominates `frame_640` GPU time) |
| `cpu_tile_extract` | Zero-copy tile slicing | 0.153 | 0.145 | 0.209 | 0.253 | Negligible |
| `frame_640` | Fast full-frame discovery pass | 15.721 | 15.012 | 20.003 | 29.161 | 0.30× at P50 (ample GPU headroom) |
| `tile_1` | Single snapped `640×640` ROI recheck | 12.399 | 11.670 | 15.957 | 21.174 | 0.23× at P50 (~3× higher than batched avg) |
| `tile_row` | 1 line-scan row (`8` tiles, `160 px` overlap) | 37.035 | 35.549 | 48.207 | 56.965 | Near-saturation (exceeds 50 ms at P99) |
| `tiles_all` | Full native-res frame (`40` tiles, `160 px` overlap) | 188.335 | 183.464 | 236.222 | 268.854 | **3.67× over budget at P50** (overloaded) |

## Implications for Policy Comparisons

1. **Operating regimes are physically grounded:**
   - **Nominal / Slack:** `frame_640` (`15.0 ms` P50) and selective `tile_1` (`11.7 ms` P50) leave room for scheduling decisions.
   - **Near-Saturation:** `tile_row` (`35.5 ms` P50, `57.0 ms` P99) pushes the 50 ms budget on tail spikes.
   - **Intentional Overload:** `tiles_all` (`183.5 ms` P50, `268.9 ms` P99) guarantees real backlog, queue pressure, and `ComputeAdmissionGate` rejections when requested naively.
2. **Single-tile cost matters:** `tile_1` runs at **11.670 ms P50** standalone rather than the ~4 ms/tile batched average, so evidence policies must budget actual single-ROI launch latency.
3. **CPU decode bottleneck:** `cpu_jpeg_decode` (**28.929 ms P50**) is nearly twice as expensive as `frame_640` GPU inference and must be accounted for in end-to-end replay budgets.
4. **Trace replay:** Track B should replay ordered samples from [headroom_raw_samples.json](headroom_raw_samples.json) rather than sampling IID summaries, preserving temporal correlation and tail spikes.
5. **Merge threshold caveat:** Cross-tile overlap-area merging in `src/scrapseg/runtime/tiler.py` defaults to an overlap-area IoU threshold of `0.5`; validate/tune it against cached model predictions.
