"""Fetch NPULH/LLMRouterBench from Hugging Face into data/raw (HLD 5.1).

The archive is third-party data: it is extracted into its own directory, and every
member path is checked so nothing can land outside that directory.
"""
from __future__ import annotations

import tarfile
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = "bench-release.tar.gz"


def safe_extract(tar_path: Path, dest: Path) -> int:
    dest = dest.resolve()
    n = 0
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf:
            target = (dest / m.name).resolve()
            if dest not in target.parents and target != dest:
                raise RuntimeError(f"unsafe path in archive: {m.name}")
            if m.issym() or m.islnk() or m.isdev():
                raise RuntimeError(f"refusing link/device member: {m.name}")
            tf.extract(m, dest, filter="data")
            n += 1
    return n


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    raw = ROOT / "data" / "raw"
    if (raw / "bench-release").exists():
        print(f"{raw / 'bench-release'} exists, skipping download")
        return
    raw.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(cfg["data"]["hf_repo"], ARCHIVE, repo_type="dataset",
                           local_dir=ROOT / "data" / "_download")
    n = safe_extract(Path(path), raw)
    print(f"extracted {n} members into {raw}")


if __name__ == "__main__":
    main()
