import argparse
import tarfile
from pathlib import Path
import yaml
from huggingface_hub import snapshot_download


REPO_ID = "Aryan006/cone-distance-v1"


def download_and_prepare(out_dir: Path, val_only: bool = False) -> Path:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    allow_patterns = [
        "data.yaml",
        "class_priors.yaml",
        "manifest.parquet",
        "calib/*.yaml",
        "shards/val_*.tar",
    ]
    if not val_only:
        allow_patterns.append("shards/train_*.tar")

    print(f"Downloading {REPO_ID} to {out_dir} (val_only={val_only})...")
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(out_dir),
        allow_patterns=allow_patterns,
    )

    shards_dir = out_dir / "shards"
    for tar_path in sorted(shards_dir.glob("*.tar")):
        print(f"Extracting {tar_path.name}...")
        with tarfile.open(tar_path, "r") as tf:
            tf.extractall(path=out_dir)

    data_yaml_path = out_dir / "data.yaml"
    with open(data_yaml_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    data_cfg["path"] = str(out_dir)
    if val_only:
        data_cfg["train"] = data_cfg.get("val", "val/images")

    with open(data_yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_cfg, f, sort_keys=False)

    print(f"Dataset ready. Ultralytics config: {data_yaml_path}")
    return data_yaml_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and unpack Aryan006/cone-distance-v1.")
    parser.add_argument("--out-dir", type=str, default="data/cone_distance", help="Target dataset folder.")
    parser.add_argument(
        "--val-only",
        action="store_true",
        help="Download only the validation shard (~440 MB) for local CPU evaluation.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download_and_prepare(Path(args.out_dir), val_only=args.val_only)
