"""Download the pinned Unlimited-OCR-2 model and verify that all weight shards exist."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "baidu/Unlimited-OCR-2"
REVISION = "cb16b920ec2249c4b280f3aa67942e00b5099122"


def model_directory():
    folder = Path(os.environ.get("UOCR_MODEL_DIR", "models/Unlimited-OCR-2")).expanduser()
    return folder if folder.is_absolute() else ROOT / folder


def verify_weights(folder):
    folder = Path(folder)
    index = json.loads((folder / "model.safetensors.index.json").read_text())
    names = set(index["weight_map"].values())
    if not names or any(Path(name).name != name or not name.endswith(".safetensors") for name in names):
        raise ValueError("The model index contains no valid weight shards.")
    shards = [folder / name for name in names]
    missing = [shard.name for shard in shards if not shard.is_file()]
    if missing:
        raise RuntimeError("Missing weight shards: " + ", ".join(sorted(missing)))
    if sum(shard.stat().st_size for shard in shards) < index["metadata"]["total_size"]:
        raise RuntimeError("The downloaded weight shards are incomplete.")


def main():
    from huggingface_hub import snapshot_download

    folder = Path(snapshot_download(
        REPOSITORY, revision=REVISION, local_dir=model_directory(),
        allow_patterns=["*.safetensors", "*.json", "*.py"],
    ))
    verify_weights(folder)
    print(f"Model ready: {folder}")


if __name__ == "__main__":
    main()
