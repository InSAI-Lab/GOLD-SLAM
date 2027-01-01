# Dataset preparation

Complete the [installation](../README.md#installation) and run these commands from the repository root inside the container. To mount an existing dataset directory at `/datasets/shared`, set `GOLD_DATA_DIR` in `.env` on the host before starting Docker Compose.

## WHOLE

### Run motion_blur_03

Download the sensor bag, verify its checksum and run the [benchmark profile](../config/examples/whole_motion_blur_03_benchmark.yaml).

```bash
mkdir -p data/WHOLE/motion_blur_03
curl --fail --location --retry 5 --continue-at - \
  https://huggingface.co/datasets/InSAI-Lab/WHOLE/resolve/main/motion_blur_03/sensors.bag \
  --output data/WHOLE/motion_blur_03/sensors.bag
printf '%s\n' '1067be0494f970c0a1582cbd8b8fc0e4ccb06bd42baa7b494339a17e88de88d7  data/WHOLE/motion_blur_03/sensors.bag' \
  | sha256sum --check --strict

tools/gold doctor --config config/examples/whole_motion_blur_03_benchmark.yaml
tools/gold run --config config/examples/whole_motion_blur_03_benchmark.yaml
```

## Converting other datasets

All four converters default to 1024 × 512 BGR panoramas sampled at approximately 10 Hz. Selected images retain their original sensor timestamps. `--max-frames 100` prepares a short prefix; omit it to prepare the complete input bag. The output directory must be empty. LiDAR and IMU are retained, including their initialization prefix and a short trailing margin for bounded runs.

## HILTI-Oxford 2022

### Download Exp14

Download the 6.26 GB bag, calibration, and ground truth from the pinned [HILTI-Oxford dataset release](https://hilti-challenge.com/dataset-2022).

```bash
mkdir -p data/raw/exp14/calibration
hilti_url=https://huggingface.co/datasets/Hilti-Research/hilti-slam-challenge-2022/resolve/e62017f907007fdc5ab8c721842e4ae7359d7f49
curl --fail --location --retry 5 --continue-at - \
  "$hilti_url/rosbags/exp14_basement_2.bag" \
  --output data/raw/exp14/exp14_basement_2.bag
printf '%s\n' '18eea013076b8263ababf4f36eb68d331564a0a493262b006dc0dddc2aa85b82  data/raw/exp14/exp14_basement_2.bag' | sha256sum --check --strict
for name in lidar_calibration.yaml calib_3_cam0-1-camchain-imucam.yaml \
  calib_3_cam2-camchain-imucam.yaml calib_3_cam3-camchain-imucam.yaml \
  calib_3_cam4-camchain-imucam.yaml; do
  curl --fail --location --retry 5 \
    "$hilti_url/calibration/calibration_files/$name" \
    --output "data/raw/exp14/calibration/$name"
done
curl --fail --location --retry 5 \
  "$hilti_url/ground_truth/exp14_basement_2_imu.txt" \
  --output data/raw/exp14/exp14_basement_2_imu.txt
```

### Run Exp14

Convert the full sequence and run the [benchmark profile](../config/examples/hilti_exp14_benchmark.yaml).

```bash
python scripts/prepare_hilti.py \
  --source-bag data/raw/exp14/exp14_basement_2.bag \
  --calibration-dir data/raw/exp14/calibration \
  --ground-truth data/raw/exp14/exp14_basement_2_imu.txt \
  --output-dir data_prepared/exp14
tools/gold doctor --config config/examples/hilti_exp14_benchmark.yaml
tools/gold run --config config/examples/hilti_exp14_benchmark.yaml
```

For a short run, add `--max-frames 107` to the converter and set its output directory to `data_prepared/exp14_short`. Pass the generated `run.yaml` to the run commands.

The converter synchronizes the five monochrome cameras with LiDAR, projects their images into the cam0-oriented panorama, and masks unobserved directions.

## Oxford Spires

```bash
python scripts/prepare_oxford.py \
  --source-bag /datasets/shared/oxford/sequence.bag \
  --calibration-dir /datasets/shared/oxford/calibration \
  --output-dir /workspace/data_prepared/oxford_sequence
```

Provide `cam-lidar-imu.yaml` and `cam0.yaml`, `cam1.yaml`, `cam2.yaml` from the calibration associated with the recording. The converter stitches three fisheye cameras, applies shared temporal white balance and masks uncovered directions. The virtual origin is the camera-center centroid, with cam0 orientation. `--reference-depth-m` defaults to 2.5 m for finite-depth reprojection.

Oxford's optional `--ground-truth` accepts a TUM-format trajectory at the dataset's `base_link` origin and transforms it to the tracked IMU origin. Other converters expect an already prepared IMU-origin TUM trajectory.

## M3DGR

```bash
python scripts/prepare_m3dgr.py \
  --source-bag /datasets/shared/m3dgr/raw/Varying-illu05.bag \
  --output-dir /workspace/data_prepared/varying_illu05
```

The bag must contain `/cv_camera/image_raw/compressed`, `/livox/mid360/lidar` and `/livox/mid360/imu`. Only MID360 is used. LiDAR/IMU payloads and point timing are preserved; the compatible Livox ROS message package name is normalized for the ROS1 frontend. Sequences without panoramic RGB cannot be processed by this entry.

## M2DGR

```bash
python scripts/prepare_m2dgr.py \
  --source-bag /datasets/shared/m2dgr/raw/hall_02.bag \
  --output-dir /workspace/data_prepared/hall_02
```

The bundled [rig calibration](../config/datasets/m2dgr.yaml) selects four camera directions from the six-camera rig. Use `--rig-calibration` for a different calibrated recording. The default `--reference-depth-m 0` uses rotation-only projection; the room_01 preparation used 2.5 m. The converter shifts each Velodyne scan header and point-time offsets together so offsets are nonnegative while preserving absolute point acquisition times. IMU measurements are unchanged.

## Run and outputs

```bash
tools/gold doctor --config data_prepared/exp14/run.yaml
tools/gold run --config data_prepared/exp14/run.yaml
```

Prepared directories contain an LZ4-compressed `input.bag`, `dataset.yaml`, `run.yaml`, `valid_mask.png`, `frames.csv`, one preview and `preparation.json` with counts and sensor-payload hashes. Oxford also writes a converted GT file when requested. Intermediate stitching files are removed on success. Generated paths refer to the environment where preparation ran; prepare inside the same container mount layout used for SLAM, or update these paths after moving data.

The converters share sampling, bag writing, and configuration generation through `dataset_common.py`.
