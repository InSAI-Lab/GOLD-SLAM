# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepare the exact upstream files required by the GOLD-SLAM v2 build."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"Source differs from the pinned version: {path}")


def prepare(group, stage):
    repo, revision = group["repo"], group["revision"]
    files = {Path(group["destination"]) / name: sha
             for name, sha in group["files"].items()}
    missing = []
    for rel, sha in files.items():
        if (ROOT / rel).exists():
            verify(ROOT / rel, sha)
        else:
            missing.append(rel)
    if not missing:
        print(f"{repo} verified")
        return

    print(f"Fetching {repo} at {revision}", flush=True)
    archive = stage / "source.zip"
    url = f"https://codeload.github.com/{repo}/zip/{revision}"
    subprocess.run(["curl", "-fsSL", "--retry", "4", "--connect-timeout", "30",
                    "-o", str(archive), url], check=True)
    with zipfile.ZipFile(archive) as source:
        prefix = Path(source.namelist()[0].split("/")[0]) / group.get("subdir", "")
        for rel in files:
            target = stage / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            member = prefix / rel.relative_to(group["destination"])
            target.write_bytes(source.read(member.as_posix()))
    if "patch" in group:
        # Keep the original whitespace for the byte-for-byte verification below.
        subprocess.run(["git", "apply", "--unidiff-zero", "--whitespace=nowarn",
                        str(ROOT / group["patch"])],
                       cwd=stage, check=True)
    for rel, sha in files.items():
        verify(stage / rel, sha)
    for rel in missing:
        target = ROOT / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as output:
            output.write((stage / rel).read_bytes())


def main():
    for group in json.loads((ROOT / "config/sources.json").read_text()):
        with tempfile.TemporaryDirectory(prefix="gold-sources-") as work:
            prepare(group, Path(work))
    print("Upstream sources verified.")


if __name__ == "__main__":
    main()
