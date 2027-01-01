# Configuration

GOLD-SLAM v2 applies `config/defaults.yaml`, the `dataset` YAML, and your run YAML in that order. Paths are absolute container paths or relative to the repository root. After preparing the [Exp14 example](datasets.md#run-exp14), inspect the resolved settings with `tools/gold config --config data_prepared/exp14/run.yaml`.

- `defaults.yaml`: algorithm settings shared across sequences. PBU gain/offset standard deviations 0.05/2, blind-zone weight 1.4, base voxel size 0.5 m, online adaptive scale selection with 0.8 information retention, 70 optimization views including 10 recent views, keyframe interval 5, SH degree 3 and four views per update. Final refinement is off by default. Set `refinement.enabled: true` for 25 attribute epochs followed by 5 position epochs.
- `datasets/*.yaml`: topics, intrinsics/extrinsics, noise settings, validity mask and sensor-specific preprocessing. The supplied M3DGR MID360 calibration requires the normalized 1024×512 ERP stream; it is not a calibration for an arbitrary new device.
- Your run YAML: input path, output directory and explicit overrides. Dataset conversion creates `run.yaml`; edit it directly or copy it to an ignored local file, e.g. `config/local/my_sequence.yaml` (create `config/local/` if needed). Set `mapping.enabled: false` for localization only. Set `input.duration_s` for a short verification; `-1` uses the complete bag. The inherited `laserMapping.frame_limit` is unsupported by this entry and nonzero values are rejected; use the converter's `--max-frames` for a frame-limited input.
- `input.mapping_warmup_frames` defaults to 0. In sequential mapping, the frontend still processes these extra visual observations after initialization. They are excluded from the exported mapping trajectory, map and keyframe count. The 37-sequence benchmark sets this to 4 for M3DGR outdoor01 so the first mapped frame and keyframes match the original evaluation. Every other sequence uses 0. This option requires mapping and is unavailable in latest-frame mode.

The dataset profiles also hold conversion settings where needed, such as M2DGR’s `preparation.camera_rig`. Converters read this section; SLAM does not. Prepared data has its own `dataset.yaml` containing the actual calibration and mask. Personal run files belong in the ignored `config/local/` directory.

Names describe what a switch controls: `visual_update.evaluate_final_step` evaluates the final proposed visual update; `include_state_prior` includes the state prior in its acceptance cost; `sort_lidar_points_by_time` orders points before deskewing. `blind_zone.account_for_shared_pose_uncertainty` models correlated historical pose uncertainty for blind-zone triangulation. PBU means Patch Brightness Uncertainty and has separate gain/offset standard deviations.

Depth options have different roles:

| Setting | Default | Meaning |
|---|---|---|
| `depth.weights` | `depth_estimation/weights/model.pth` | Path to the DAP checkpoint. |
| `depth.buffered_input` | `true` | Reuse pinned RGB and depth buffers, transfer RGB in uint8, normalize on the GPU and skip the unused DAP mask decoder. Set to `false` to compare with the original depth worker. |
| `depth.packed_input` | `true` | With buffered DAP, upload packed BGR and convert to the normalized planar tensor using the gold_normalize CUDA library. |
| `depth.fp16_weights` | `true` | With buffered FP16 inference, store convolutional and linear weights in FP16. FP32 inference ignores this setting. |
| `depth.precision` | `fp16` | Use FP16 mixed precision for DAP inference; set `fp32` for full precision. Returned depth is float32; Gaussian optimization precision is unchanged. |
| `mapping_parameters.online_dap` | `true` | Estimate panoramic depth for mapping keyframes using DAP. |
| `mapping_parameters.dap_dense_depth_supervision` | `false` | Add dense DAP depth to the optimization loss; disabling this does not disable DAP inference or initialization. |
| `mapping_parameters.optimize_depth` | `true` | Optimize using the configured depth loss, including LiDAR depth. |

The inherited SPNet/TensorRT `depth_completion` option is omitted from the defaults and remains disabled. It is a separate optional path, not the DAP switch.

### GOLD-SLAM v2 multi-view training

Set `mapping.batch_views` to 4 (default), 3, 2, or 1. The number of views visited is unchanged. The fused ERP trainer averages each batch and performs one Adam update. Set 0 to use the original per-view training loop. The accelerated depth selection and preprocessing remain in place. Use the original checkout for an exact baseline.

`mapping.batch_lr_scale` is a positive finite multiplier, default 1.0. It applies to a full multi-view batch. Incomplete batches interpolate from 1.0 at one view. The online path falls back to per-view training for incompatible options such as adaptive DAEP, dense DAP depth loss or exposure optimization. Refinement selects its path independently. Actual batch sizes, workspace sizes, and retries appear in `intermediates/mapping/batches.csv` when intermediates are retained. See the [full-sequence results](runtime.md#full-sequences).

`mapping.optimizer_prune_fraction` defaults to 0.005. With pruning enabled, nominate up to 0.5% of the map every fourth keyframe from low-opacity candidates ranked by the opacity logit’s Adam second moment. The geometry test and contribution test share one compaction.

`mapping.probe_interval` defaults to 4 for DAEP probes every fourth keyframe. Set 0 to disable or 1 for every keyframe. Requires the batched equirectangular trainer with standard DAEP. The probes guide measured-point insertion. The two controls are independent. Inherited defaults are disabled automatically if their prerequisites are missing. Explicit incompatible settings raise an error.

For the four-view ERP trainer the following options control point density and update cost.

- `mapping.probe_min_views` defaults to 1. At 2, require evidence from two views of the same parent before gating new DAEP candidates.
- `mapping.cull_inactive` defaults to true. With geometric pruning and batched ERP, additionally remove mature non-sky rows below 0.999 / 255 every fourth keyframe. These rows are excluded from the optimizer budget.
- `mapping.adaptive_pruning` defaults to false. Use cumulative estimated damage to select a subset of the optimizer pruning budget.
- `mapping.single_compaction` defaults to true. In the normal online path, mask rejected rows until insertion and write surviving rows directly into the new allocation. Audit, diagnostic and per-point adaptive DAEP modes keep the separate paths.
- `mapping.opacity_entropy` defaults to 0.01. Positive values up to 1 enable the regularizer on mature visible points in alternating joint updates. Experiments use 0.01 and 0.03.
- `mapping.coarse_fraction` defaults to 0. A fraction up to 0.5 of complete batches at the start of each joint schedule can use half width and height. Odd dimensions, small inputs or an empty coarse valid region use full resolution.

### Experimental DAEP adaptive updates

`mapping_parameters.daep_adaptive.enabled` defaults to `false`. Enabling it targets only Gaussians admitted by the depth-conflict condition when opacity-only insertion would reject them. Ordinary initialization, including the first map, is unchanged. The option requires ERP mapping and `mapping.daep: true`.

```yaml
mapping_parameters:
  daep_adaptive:
    enabled: true
    initial_opacity: 0.12
    initial_scale_multiplier: 1.1
    max_update_multiplier: 1.2
    ema_decay: 0.9
```

Target Gaussians start at opacity 0.12 instead of 0.1, with all three linear scale axes multiplied by 1.1. Opacity and scale remain trainable through the existing map losses; these initial values are not lower bounds. Legacy `map_extension_depth_rescued_*` initialization overrides cannot be combined with the new enabled option.

During online optimization, a target Gaussian receives additional update priority only when it is visible, the view is not earlier than its insertion, the projected pixel is valid, and its radial depth agrees with the fused LiDAR/DAP reference within the existing DAEP tolerance. The positive rendered-minus-reference depth discrepancy is normalized by that tolerance and clamped to [0,1]. Its exponential moving average controls a multiplier between 1 and `max_update_multiplier`, starting at the maximum and decreasing as the conflict is resolved. Invalid observations leave the moving average unchanged and use multiplier 1 for that view.

The multiplier scales the actual sparse-Adam displacement for the Gaussian's trainable attributes, including its center; it does not scale input gradients or modify Adam moments. This avoids cancellation by Adam's moment normalization. The multiplier is residual-adaptive, not an independently learned loss coefficient. DAP contributes a reference for priority in the blind zone without enabling DAP depth supervision in the loss. Gaussian provenance and moving averages are kept aligned during insertion and pruning.

This extension applies to online mapping. The final refinement stage retains its ordinary optimization schedule and weights. Disabled runs use the original initialization and optimizer path without allocating adaptive state. Enabling this extension does not establish that existing manuscript results used it; runs must retain their resolved configuration when reporting results. No accuracy or efficiency improvement is assumed by this implementation.

Inspect the merged configuration for a particular sequence with `tools/gold config --config YOUR_RUN.yaml`. Dataset files can override more than calibration, including LiDAR and visual noise parameters; the merged configuration is the authoritative view of their values. Additional native fallback parameters are defined in `src/mapping/src/mapping.h`; explicit YAML values take precedence.

The runner stores the resolved `config.yaml`, binary hashes, logs and `summary.json`. An existing nonempty output directory is never overwritten. The default run uses `runtime.pipeline: streaming`: frontend observations feed embedded DAP and online mapping while the frontend continues processing, followed by offline refinement only if requested. For full-system throughput, divide `processed_frames` by `processing_s`, or use `processing_fps` in `summary.json`. The clock starts with the run and stops when the last online mapping frame finishes. It includes startup and queue waits and counts concurrent work once. Refinement, export and output finalization are outside this interval. The separate diagnostic field `wall_s` includes these steps. Raw sensor data must be normalized to the configured ERP stream with valid timestamps and calibration first.

`frontend_parameters` and `mapping_parameters` expose the native ROS/YAML settings for advanced use. They are kept separate from public feature switches. Their upstream spelling is preserved (including `patch_pyrimid_level`). Do not duplicate a feature's shell variables in a launch script; the YAML-to-runtime mapping lives in `python/gold_slam/config.py`.

The default `frontend_parameters.uav.gravity_align_en: true` aligns the estimated gravity with world −Z after IMU initialization, so +Z points upward. It defines the map frame; it does not set the floor height or constrain later drift.

Build settings are in `.env`: `GOLD_CUDA_ARCHITECTURES` (empty for auto-detection; explicit CUDA architecture numbers are also supported), `GOLD_BUILD_JOBS`, dataset mount and visible GPU. These are build/device settings, not algorithm tuning.

`runtime.completion_timeout_s` detects stalled mapping outputs (default 300 seconds; 0 disables it). `startup_timeout_s` bounds DAP initialization. Increase the completion timeout for unusually large checkpoint exports. Interrupting the runner terminates its own child processes and retains a failed/interrupted run record.

`runtime.console_interval_s` defaults to 1 second. The console shows frontend frame count, completed DAP depths, mapping frames/keyframes and outstanding transported frames, then completed refinement epochs/steps. DAP and mapping share one status line. Stage transitions, completion and failures appear immediately. Counters come from workers' flushed records; a full frame count can precede checkpoint export. The default offline bag entry pipelines frontend, DAP and mapping; optional refinement starts after the online pipeline has drained. Frontend frame count is not treated as a final total while that process is still producing observations. Detailed worker logs remain in `logs/` after success. TTY output uses module colors; redirected output is plain text, and `NO_COLOR=1` disables colors. Set the interval to 0 for stage events only.

Internal resource paths resolve from the project root, independent of the invoking shell's working directory. Logs stay below the configured run directory, never in the source checkout. Container installation prefixes such as `/opt/ros/noetic` and `/opt/venv` are environment locations, not host-user paths. External datasets may be absolute paths or project-relative paths. The inherited pinhole COLMAP exporter is rejected for ERP input; native camera/pose export remains available.

## Outputs

A successful default run contains:

```text
run/
├── model/          # gaussians.ply, native cameras, indices, mask, format metadata
├── trajectory.txt  # Post-VIO IMU poses: timestamp tx ty tz qx qy qz qw (TUM format)
├── trajectory_plots/ # XY, XZ and YZ PNG projections; optional GT overlay
├── previews/       # Final-map RGB and GT at sparse keyframes, plus the final keyframe
├── config.yaml     # Resolved settings, including the actual input/calibration paths
├── summary.json    # Frame count, processing time, FPS and map hash
└── logs/           # Stage logs, timing records, checks and cleanup receipt
```

`output.map_format: ply` saves only the final optimized `model/gaussians.ply`. It is a binary float32 Gaussian PLY containing XYZ centers, SH color coefficients, opacity logits, log scales and quaternions (w, x, y, z), with no parameter quantization. It is not an ordinary RGB point cloud; viewing it requires a compatible Gaussian renderer. Native BIN is available explicitly with `map_format: bin`; the runner does not retain both formats. Conversion verifies all parameter values before deleting the temporary native map.

To convert an existing final BIN map without rerunning SLAM:

```bash
tools/gold export-map --run output/my_sequence --output output/my_sequence/model/gaussians.ply
```

This explicit export preserves the original map and summary, and refuses to overwrite an existing destination.

`output.preview_stride` defaults to 300 source mapping frames. RGB and rendered previews show the whole panorama including the sensor mask area. The masks still apply to supervision and evaluation. Refined previews use keyframes only; these are visual checks, not held-out benchmark scores. Full evaluation requires the original RGB/depth input, as the map alone cannot reconstruct ground truth. Exact native cameras are retained for every mapped frame.

`output.diagnostics: false` disables detailed feature/point traces and diagnostic images. Lightweight timing and correctness checks remain. `output.keep_intermediates: false` skips online/stage maps when refinement is enabled. The default streaming path does not create an observation bag. The exact Adam/keyframe checkpoint used for final refinement is removed after successful export. Non-keyframe observation caches are written only when evaluation or unrefined previews require them, then removed. This saves disk writes and space; it is not a claim of reduced peak GPU memory.

Set `output.keep_intermediates: true` explicitly for debugging or optimizer-state inspection; those files then live in `intermediates/`. This does not enable automatic resume. Interrupted or failed runs keep `.work/` and a failure `summary.json`. The runner never overwrites an existing run. A completed default run retains the final map for rendering, but does not retain the optimizer state for exact training continuation.

Trajectory plots are enabled by default. To overlay GT, set the following in your run YAML:

```yaml
trajectory_visualization:
  ground_truth: data/ground_truth.txt
```

GT accepts `timestamp x y z` or TUM's eight columns, in seconds and metres, for the same tracked body point as the IMU trajectory. Missing GT leaves an estimate-only plot. The three projections share a single rigid 3D alignment (`alignment: se3`, no scale fit); use `alignment: none` if both files already share a world frame. A common origin is subtracted for readable ticks. Alignment details are in `trajectory_plots/metadata.json`; images contain only the trajectories, start/end markers, axes and legend. The pose TXT is never transformed or overwritten.

Only GT within the estimated time range is shown. Identical repeated timestamps are deduplicated; conflicting duplicates are rejected. Estimates are interpolated at GT timestamps only across gaps of at most `max_gap_s` (default 0.2). Longer gaps in either plotted path are left disconnected. `gt_time_offset_s` adds a known timestamp offset to GT; no offset is fitted. Collinear or insufficient matches use translation only and record that in the metadata. Set `enabled: false` to disable these images.

To regenerate plots from saved poses, without SLAM or a map load:

```bash
tools/gold plot --run output/my_sequence --ground-truth data/ground_truth.txt
```

Omit `--ground-truth` for estimate-only plots. The plotting command replaces only the three generated images and their metadata, and updates the summary's plotting record. It does not change the recorded SLAM time. Plotting uses the container's Python scientific environment and Matplotlib's headless backend.

## Optional map evaluation

All four metric switches are off by default. Enabling metrics does not change the training losses. For example:

```yaml
evaluation:
  psnr: true
  ssim: true
  lpips: false
  depth_l1: true
  frame_stride: 10
  online_map: false
```

`online_map: false` evaluates the final map after refinement; `true` selects the map before refinement. A map without refinement is evaluated at the end of online mapping. With all four switches false, no evaluation process or observation cache is created. Existing run files containing only `online_map: true` retain their former all-metrics behavior; explicitly specifying all four switches as false disables evaluation.

`frame_stride: 1` evaluates every mapped frame, including keyframes and non-keyframes. A stride of N selects indices 0, N, 2N, … independently of preview retention. Selected RGB observations are stored temporarily as lossless PNG and LiDAR depth as sparse float32. The evaluator processes one frame at a time without gradients, after mapping and refinement have exited. It loads LPIPS weights only when `lpips: true`. No full sequence of evaluation render images is saved. Temporary observations and any requested online-map snapshot are removed after successful export unless `keep_intermediates: true` was explicitly selected.

Results are `evaluation/per_frame.csv`, `evaluation/metrics.json` and `evaluation/timing.json`; the summary also includes the aggregated metrics. Reports separate keyframe (`train`) and non-keyframe (`test`) views and provide an overall arithmetic mean of per-frame scores. Test views come from the same sequence, not a separate camera trajectory. PSNR/SSIM/LPIPS use the image validity mask without latitude weighting; Depth-L1 uses positive finite measured LiDAR radial depths in metres, not DAP predictions or independent dense ground truth. Frames without valid depth comparisons have no depth score and do not contribute a fabricated zero to the mean. These scores follow the reported protocol and are not automatically interchangeable with a paper benchmark using a different frame subset or reference.

Full evaluation requires re-rendering the selected views. PSNR and Depth-L1 are relatively inexpensive after rendering; SSIM adds image operations, and LPIPS adds neural-network inference and GPU memory. Total run time includes temporary input preparation and the evaluation process. Its separate runtime stage and timing file expose evaluation cost. Increase `frame_stride` for a quick inspection, and use 1 for complete coverage.

## Pipeline execution

`runtime.input_mode` selects the scheduling policy:

- `sequential` (default): process every input frame, waiting when the mapping queue is full.
- `latest`: replay sensor timestamps at 1× wall-clock speed. The frontend takes the newest synchronized observation, retaining intervening IMU samples. Mapping receives complete RGB/depth/pose/cloud packets and keeps one pending candidate, replacing it when a newer candidate arrives. `runtime.keyframe_interval_s` defaults to 0.5 seconds. At the input deadline, retain the last completed map update and stop processing pending frames.

```bash
tools/gold run --config data_prepared/exp14/run.yaml --input-mode latest
```

Latest-frame mode automatically disables final refinement. Resolution, SH degree, depth precision and optimization budgets retain their configured values. It requires the streaming pipeline. Model/input preload is recorded separately; sensor initialization is inside the replay window. `clock.json`, `frontend/realtime_poses.csv` and `mapping_candidates.csv` retain timing and frame-selection evidence. Export and metric computation may finish after the deadline without changing the frozen map. Reported Hz uses the sensor window, not total task wall time. This bag replay does not launch live sensor drivers.

Optional built-in metrics in this mode evaluate completed mapping candidates and therefore describe training views. A benchmark must supply a fixed held-out query set, including frames skipped by scheduling.

The following queue and drain behavior applies to sequential mode.

`runtime.pipeline: streaming` starts frontend and mapper together. Observations travel over ROS using the same RGB, LiDAR depth, camera pose and point-cloud conversion as the staged exporter. Embedded DAP runs asynchronously for mapping keyframes. The mapper acknowledges completed frame counts; the frontend waits when `runtime.transport_backlog` (default 20 frames) is reached. This bounds outstanding observations without dropping frames. Acknowledgements carry counts only: the backend cannot send pose corrections to the frontend.

The run verifies frontend/map frame counts, ordered timestamps, keyframe and DAP schedules, and the observed window limit before refinement. `logs/pipeline.json` records this check and transport wait time. The end-of-input handshake keeps the publisher alive until all observations are consumed. Any process failure stops the rest of that run and retains `.work/`. `runtime.pipeline: staged` retains the explicit bag-export/replay path for comparison or debugging; it is no longer the default.
