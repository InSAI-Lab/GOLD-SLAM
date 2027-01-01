# Performance and reconstruction quality

## Full sequences

GOLD-SLAM v2 processed **86,915 frames in 10,197.71 s** on an RTX 5090 D v2. The clock runs from pipeline startup through the last online mapping frame. It includes tracking, asynchronous depth prediction, queue waits and mapping. Each frame counts once. Final refinement, map export and evaluation are excluded. FPS is the total frame count divided by total processing time.

| Dataset | Runs | Frames | Processing (s) | FPS |
| :--- | ---: | ---: | ---: | ---: |
| Hilti-Oxford | 4 | 4,585 | 315.37 | 14.54 |
| M2DGR | 4 | 5,948 | 672.93 | 8.84 |
| WHOLE | 20 | 47,852 | 5,010.04 | 9.55 |
| M3DGR | 5 | 15,652 | 2,187.42 | 7.16 |
| Oxford Spires | 4 | 12,878 | 2,011.95 | 6.40 |
| All | 37 | 86,915 | 10,197.71 | 8.52 |

[Per-sequence times](runtime.csv) · [Mapping quality and speed](benchmark.csv)

In the CSV files, `gold_` denotes v1 and `plus_` denotes v2.

## Mapping speed and quality

Across 37 sequences, GOLD-SLAM v2 achieved **4.12× the online mapping throughput** of GOLD-SLAM v1. Both systems used the same frame and keyframe timestamps. The v1 archive recorded tracking and mapping separately, so the full-system comparison uses the [three paired clips](#paired-streaming-profiles).

| Method | Online mapping ↓ | Final refinement ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | Depth L1 (m) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| GOLD-SLAM v1 | 10.74 h | 4.80 h | 25.18 ± 3.65 | 0.835 ± 0.113 | 0.200 ± 0.099 | 1.425 ± 1.494 |
| GOLD-SLAM v2 | **2.60 h** | Off | 24.63 ± 3.62 | 0.827 ± 0.116 | 0.218 ± 0.101 | 1.444 ± 1.490 |

Speedup is the ratio of total online mapping times. We exclude the frontend, queue waits, final refinement and export. We evaluated both final maps on the same 62,730 held-out 512 × 384 views (97° horizontal FoV). Quality scores show the mean ± sample standard deviation across sequences. Depth L1 uses only pixels with LiDAR returns.

Each total below includes optimization.

| Online mapper | Optimization (ms/frame) | Other work (ms/frame) | Total (ms/frame) | Optimization share |
| :--- | ---: | ---: | ---: | ---: |
| GOLD-SLAM v1 | 419.11 | 25.61 | 444.72 | 94.2% |
| GOLD-SLAM v2 | 89.25 | 18.58 | 107.83 | 82.8% |

On M3DGR outdoor01 we used an archived GOLD-SLAM v1 timing run with matching timestamps. GOLD-SLAM v2 starts tracking four frames before mapping on this sequence to align keyframes.

## Paired streaming profiles

We ran both pipelines on three matching excerpts using the same timing boundaries as above. These shorter runs spend more time on smaller maps. Click an excerpt for its timeline.

| Excerpt | Frames | GOLD-SLAM v1 | GOLD-SLAM v2 | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| [WHOLE · outdoor_01](assets/timeline.png) | 594 | 54.23 s · 10.95 FPS | 25.44 s · 23.35 FPS | 2.13× |
| [Hilti-Oxford · exp14](assets/timeline-exp14.png) | 593 | 54.25 s · 10.93 FPS | 31.22 s · 19.00 FPS | 1.74× |
| [Oxford Spires · keble03](assets/timeline-keble03.png) | 593 | 121.10 s · 4.90 FPS | 48.76 s · 12.16 FPS | 2.48× |
| **All** | **1,780** | **229.58 s · 7.75 FPS** | **105.42 s · 16.89 FPS** | **2.18×** |

### Time by stage

The frontend percentages use its elapsed time up to the last mapped frame. Mapper percentages use the sum of active mapping intervals. The thin DAP strip shows work on a separate depth prediction thread. Stages on different tracks can overlap, so their times cannot be added to recover elapsed time.

| Stage | GOLD-SLAM v1 | GOLD-SLAM v2 |
| :--- | ---: | ---: |
| **Frontend** | **228.53 s** | **104.28 s** |
| LiDAR–IMU | 39.69 s (17.4%) | 30.87 s (29.6%) |
| Visual–IMU | 35.86 s (15.7%) | 34.30 s (32.9%) |
| Frame transfer | 4.89 s (2.1%) | 4.73 s (4.5%) |
| Queue and drain | 128.54 s (56.2%) | 14.81 s (14.2%) |
| Startup, sensor I/O and other | 19.53 s (8.5%) | 19.58 s (18.8%) |
| **Online mapping** | **203.09 s** | **55.83 s** |
| Prepare observations | 22.23 s (10.9%) | 12.25 s (21.9%) |
| Initialization and DAEP | 15.88 s (7.8%) | 4.67 s (8.4%) |
| Gaussian optimization | 164.86 s (81.2%) | 38.68 s (69.3%) |
| Other frame work | 0.12 s (0.1%) | 0.23 s (0.4%) |

DAP ran for 15.76 s in GOLD-SLAM v1 and 13.29 s in GOLD-SLAM v2. Tracking overlapped mapping or DAP for 67.84 s and 43.66 s, respectively. We intersected the union of LiDAR–IMU and visual–IMU intervals with the union of mapping and DAP intervals.

[Per-stage measurements](profile.csv) use a monotonic host clock. Stage durations can include GPU synchronization. The enlarged region shows the same events at a finer time scale. The full runs lack the individual tracking spans, so these frontend percentages apply only to the three excerpts.
