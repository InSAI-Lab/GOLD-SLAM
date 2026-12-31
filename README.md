<div align="center">

# GOLD-SLAM

**Gaussian-splatting Omnidirectional LiDAR-Depth SLAM**

<a href="https://arxiv.org/abs/2611.32335"><img src="docs/assets/links/paper.svg" alt="Paper" height="38"></a>
&nbsp;
<a href="https://gold-slam.insailab.org/"><img src="docs/assets/links/project.svg" alt="Project page" height="38"></a>
&nbsp;
<a href="https://huggingface.co/datasets/InSAI-Lab/WHOLE"><img src="docs/assets/links/dataset.svg" alt="WHOLE Dataset on Hugging Face" height="38"></a>

</div>

GOLD-SLAM combines panoramic images, LiDAR, and IMU measurements to estimate camera poses and reconstruct scenes with 3D Gaussians. The frontend tracks visual features beyond the LiDAR field of view. The mapper uses measured depth to guide Gaussian insertion and pruning.

With optimizations adapted from [InstantGS](https://github.com/jonggul2/InstantGS), **GOLD-SLAM++** reached **4.12× GOLD-SLAM’s online mapping throughput** across 37 sequences (mean PSNR 25.18 → 24.63 dB, depth L1 1.425 → 1.444 m).

## Video

https://github.com/user-attachments/assets/066ef3c1-db08-4e02-b15a-578a183a9527

## Reconstruction demos

<p align="center"><strong>Oxford Spires · ChristChurch03</strong><br><img src="docs/assets/showcase/christchurch03.webp" width="640" alt="GOLD-SLAM reconstruction of Oxford Spires ChristChurch03"></p>
<p align="center"><strong>WHOLE · night_03</strong><br><img src="docs/assets/showcase/night_03.webp" width="640" alt="GOLD-SLAM reconstruction of WHOLE night_03"></p>
<p align="center"><strong>WHOLE · motion_blur_03</strong><br><img src="docs/assets/showcase/motion_blur_03.webp" width="640" alt="GOLD-SLAM reconstruction of WHOLE motion_blur_03"></p>
<p align="center"><strong>WHOLE · garage_02</strong><br><img src="docs/assets/showcase/garage_02.webp" width="640" alt="GOLD-SLAM reconstruction of WHOLE garage_02"></p>

<details>
<summary><strong>WHOLE · indoor_02</strong></summary>

<p align="center"><img src="docs/assets/showcase/indoor_02.webp" width="640" alt="GOLD-SLAM reconstruction of WHOLE indoor_02"></p>

</details>

<details>
<summary><strong>HILTI-Oxford · Exp21</strong></summary>

<p align="center"><img src="docs/assets/showcase/exp21.webp" width="640" alt="GOLD-SLAM reconstruction of HILTI-Oxford Exp21"></p>

</details>

## System overview

![Panoramic LiDAR–inertial–visual odometry and depth-aware Gaussian mapping](docs/assets/system_overview.png)

## Installation

Use a Linux x86-64 host with an NVIDIA GPU and a driver compatible with CUDA 12.8. Install Docker Engine, Docker Compose, and the NVIDIA Container Toolkit. The container uses Ubuntu 20.04 and ROS Noetic.

On the host, clone the repository and start the container.

```bash
git clone https://github.com/InSAI-Lab/GOLD-SLAM.git
cd GOLD-SLAM
cp .env.example .env
# Set GOLD_DATA_DIR in .env to mount your dataset directory at /datasets/shared.
bash docker/build.sh
docker compose up -d
docker compose exec dev bash
```

Inside the container, fetch the dependencies and build GOLD-SLAM.

```bash
python3 tools/prepare_sources.py
tools/gold prepare-models
tools/gold build
```

`prepare_sources.py` fetches [pinned files](config/sources.json) from FAST-LIVO2, Gaussian-LIC, rpg_vikit and Livox, applies the GOLD-SLAM patches and verifies each checksum. `prepare-models` installs DAP and prepares the [model weights](config/models.yaml).

## Reproduce

Run the following commands from the repository root inside the container.

### WHOLE · motion_blur_03

```bash
mkdir -p data/WHOLE/motion_blur_03
curl --fail --location --retry 5 --continue-at - \
  https://huggingface.co/datasets/InSAI-Lab/WHOLE/resolve/main/motion_blur_03/sensors.bag \
  --output data/WHOLE/motion_blur_03/sensors.bag
printf '%s\n' '1067be0494f970c0a1582cbd8b8fc0e4ccb06bd42baa7b494339a17e88de88d7  data/WHOLE/motion_blur_03/sensors.bag' \
  | sha256sum --check --strict

tools/gold doctor --config config/examples/whole_motion_blur_03.yaml
tools/gold run --config config/examples/whole_motion_blur_03.yaml
```

### HILTI-Oxford 2022 · Exp14

Follow the [Exp14 download instructions](docs/datasets.md#download-exp14) for the sensor bag, calibration, and ground truth. Convert the full sequence and run GOLD-SLAM.

```bash
python scripts/prepare_hilti.py \
  --source-bag data/raw/exp14/exp14_basement_2.bag \
  --calibration-dir data/raw/exp14/calibration \
  --ground-truth data/raw/exp14/exp14_basement_2_imu.txt \
  --output-dir data_prepared/exp14
tools/gold doctor --config data_prepared/exp14/run.yaml
tools/gold run --config data_prepared/exp14/run.yaml
```

## Configuration

GOLD-SLAM loads [algorithm defaults](config/defaults.yaml), then the [dataset profile](config/datasets) for sensor topics and calibration, then your run YAML for paths and overrides.

The final Gaussian map and trajectory are saved as `model/gaussians.ply` and `trajectory.txt` under `output.directory`.
See [Configuration](docs/configuration.md) and [Dataset preparation](docs/datasets.md) for details.

## License

The odometry frontend builds on [FAST-LIVO2](https://github.com/hku-mars/FAST-LIVO2), and the Gaussian mapping backend builds on [Gaussian-LIC](https://github.com/APRIL-ZJU/Gaussian-LIC).
See [LICENSE.md](LICENSE.md) for licensing terms.

## Acknowledgement

We thank the authors and contributors of [FAST-LIVO2](https://github.com/hku-mars/FAST-LIVO2), [Gaussian-LIC2](https://github.com/APRIL-ZJU/Gaussian-LIC), [DAP](https://github.com/Insta360-Research-Team/DAP), and [ODGS-SLAM](https://github.com/odgs-slam/odgs-slam) for sharing their work.

## Citation

```bibtex
@article{zhang2026goldslam,
  title   = {{GOLD-SLAM}: Gaussian-splatting Omnidirectional {LiDAR}-Depth {SLAM}},
  author  = {Weicong Zhang and Yuan Huang and Yu Zheng and Lin Chenxiao and
             Yingying Li and Lilong Fan and Liangdong Zhuang and Yufan Chen and
             Ruiping Liu and Junwei Zheng and Jiaming Zhang},
  journal = {arXiv preprint arXiv:2611.32335},
  year    = {2026},
  doi     = {10.48550/arXiv.2611.32335}
}
```
