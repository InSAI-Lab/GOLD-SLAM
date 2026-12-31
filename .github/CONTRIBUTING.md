# Contributing

Follow the [installation steps](../README.md#installation) to fetch sources and model weights. Build with `tools/gold build` and run with `tools/gold run --config ...`. Shared settings belong in `config/defaults.yaml`, calibration in `config/datasets/`, and paths and overrides in a run YAML.

## Contributions

Keep upstream copyright and license notices intact. See [LICENSE.md](../LICENSE.md) for the licenses that apply to each component.

## Build and test

Run tests from the repository root inside the container.

```bash
PYTHONPATH=python python -m unittest discover -s tests -v
```

Use `tools/gold build --component frontend` for odometry alone. Set `GOLD_CUDA_ARCHITECTURES` in `.env` to select GPU architectures.

To build the optional SPNet/TensorRT path, run these commands on the host.

```bash
bash docker/build.sh --build-arg GOLD_WITH_TENSORRT=ON
docker compose up -d --force-recreate
docker compose exec -T dev tools/gold build --with-tensorrt
```

Keep datasets, model weights, build artifacts, credentials, and run outputs out of commits.

See [configuration](../docs/configuration.md) and [dataset preparation](../docs/datasets.md).
