"""Save MovingLibriMix examples in the legacy PyTorch .pt cache layout.

Run from the repository root in WSL:

    python -m sfm.scripts.generate_moving_librimix_pt --count 5
    python -m sfm.scripts.generate_moving_librimix_pt --all --resume

BaseExp.preprocessing adds diffuse noise later when requested.
"""

import argparse
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import time

import torch
import yaml

from sfm.data.moving_librimix import MovingLibriMix


SFM_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = SFM_ROOT / "config" / "base_config.yaml"
DEFAULT_LIBRISPEECH = Path(
    "/mnt/d/邵鹏远/UCL/博1/code/DSENet/data/LibriSpeech/dev-clean/LibriSpeech"
)
DEFAULT_LIBRIMIX_META = Path(
    "/mnt/d/邵鹏远/UCL/博1/code/DSENet/data/LibriMix-master/metadata"
)
DEFAULT_OUTPUT_ROOT = Path("/mnt/e/MovingSpeakerData")


def source_hashes():
    """Detect code changes before resuming a partially generated split."""
    paths = [
        SFM_ROOT / "data" / name
        for name in ("base_librimix.py", "librimix.py", "moving_librimix.py", "utils.py")
    ]
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--librispeech", type=Path, default=DEFAULT_LIBRISPEECH,
                        help="LibriSpeech root directly containing dev-clean (or train-clean-*).")
    parser.add_argument("--librimix-meta", type=Path, default=DEFAULT_LIBRIMIX_META,
                        help="Metadata root directly containing Libri2Mix.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT,
                        help="Cache root; defaults to E:\\MovingSpeakerData in WSL.")
    parser.add_argument("--split", choices=("train", "val", "test"), default="val",
                        help="Dataset split; val uses the LibriMix dev-clean CSV.")
    parser.add_argument("--start", type=int, default=0,
                        help="First metadata row to generate (zero based).")
    amount = parser.add_mutually_exclusive_group(required=True)
    amount.add_argument("--count", type=int, help="Number of examples to generate.")
    amount.add_argument("--all", action="store_true", help="Generate all rows from --start onward.")
    parser.add_argument("--resume", action="store_true",
                        help="Skip completed examples if their manifest matches this run.")
    args = parser.parse_args()

    if os.name != "posix":
        parser.error("Run this script from WSL using the WSL Python environment")
    if args.start < 0 or (args.count is not None and args.count < 1):
        parser.error("--start must be nonnegative and --count must be positive")

    librispeech = args.librispeech.resolve()
    metadata = args.librimix_meta.resolve()
    output_root = args.output_root.resolve()
    if not librispeech.is_dir():
        parser.error(f"LibriSpeech root does not exist: {librispeech}")
    if not metadata.is_dir():
        parser.error(f"LibriMix metadata root does not exist: {metadata}")
    if Path("/mnt/e") in (output_root, *output_root.parents) and not os.path.ismount("/mnt/e"):
        parser.error("E: is not mounted at /mnt/e in WSL")

    with args.config.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    # A non-null cache_path would load old examples instead of generating new ones.
    config["data_params"]["corpus_params"]["cache_path"] = None
    if config["audio_params"]["n_speaker"] != 2 or config["audio_params"]["n_channel"] != 4:
        parser.error("This script expects the notebook's 2-speaker, 4-microphone config")
    if config["data_params"]["acoustic_params"]["array"]["type"] != "respeaker_4mic":
        parser.error("Set acoustic_params.array.type to respeaker_4mic in the config")
    if config["exp_params"]["cond_arange_params"][1][:2] != [0, 360]:
        parser.error("Set the azimuth bins in cond_arange_params to start at 0 and end at 360")

    os.environ["LIBRISPEECH"] = str(librispeech)
    # BaseLibriMix concatenates this string directly with "Libri2Mix/...".
    os.environ["LIBRIMIX_META"] = str(metadata) + os.sep
    dataset = MovingLibriMix(dataset_name=args.split, **config)
    end = len(dataset) if args.all else args.start + args.count
    if args.start >= len(dataset) or end > len(dataset):
        parser.error(f"Requested rows [{args.start}, {end}) exceed {len(dataset)} metadata rows")

    # Check the first referenced utterances before creating the output directory.
    for source in dataset.meta_df.loc[args.start, "source_path"]:
        if not (librispeech / source).is_file():
            parser.error(f"Missing source audio: {librispeech / source}")

    cache_subdir = f"MovingLibri{dataset.n_speaker}Mix_pt"
    split_dir = output_root / cache_subdir / args.split
    manifest_path = split_dir / "generation_manifest.yaml"
    manifest = {
        "split": args.split,
        "librispeech": str(librispeech),
        "librimix_meta": str(metadata),
        "metadata_rows": len(dataset),
        "config": config,
        "source_sha256": source_hashes(),
    }

    if split_dir.exists() and any(split_dir.iterdir()):
        if not args.resume:
            parser.error(f"Output is not empty; use --resume or a new output root: {split_dir}")
        if not manifest_path.is_file() or yaml.safe_load(manifest_path.read_text(encoding="utf-8")) != manifest:
            parser.error(f"Existing examples were generated with different inputs or code: {split_dir}")
    else:
        split_dir.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        cache_config = deepcopy(config)
        cache_config["data_params"]["corpus_params"]["cache_path"] = str(output_root)
        cache_config["data_params"]["corpus_params"]["cache_subdir"] = cache_subdir
        (split_dir / "generation_config.yaml").write_text(
            yaml.safe_dump(cache_config, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )

    print(f"Generating {args.split} rows [{args.start}, {end}) into {split_dir}", flush=True)
    saved = skipped = 0
    started = time.perf_counter()
    for idx in range(args.start, end):
        destination = split_dir / f"example_{idx}.pt"
        if destination.exists():
            skipped += 1
            continue
        print(f"Generating example {idx}...", flush=True)
        example = dataset[idx]
        temporary = split_dir / f"example_{idx}.pt.tmp"
        torch.save(example, temporary)
        temporary.replace(destination)
        saved += 1
        print(f"Saved example {idx} ({time.perf_counter() - started:.1f} s elapsed)", flush=True)

    print(f"Done: {saved} saved, {skipped} already present, {end - args.start} requested.")
    print(f"Output: {split_dir}")


if __name__ == "__main__":
    main()
