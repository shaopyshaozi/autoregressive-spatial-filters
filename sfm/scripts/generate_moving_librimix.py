"""Generate and save MovingLibriMix examples from LibriSpeech and LibriMix metadata.

Run from the repository root with ``python -m sfm.scripts.generate_moving_librimix``.
The saved examples contain spatialized speech; diffuse noise is added later by
``BaseExp.preprocessing`` when the examples are used by an experiment.
"""

import argparse
import os
from pathlib import Path

import torch
import yaml

from sfm.data.moving_librimix import MovingLibriMix


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "base_config.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--librispeech", type=Path, required=True,
                        help="Root containing train-clean-100, train-clean-360, dev-clean, etc.")
    parser.add_argument("--librimix-meta", type=Path, required=True,
                        help="Root containing Libri2Mix and/or Libri3Mix CSV folders.")
    parser.add_argument("--output-root", type=Path, required=True,
                        help="New cache root; examples go under MovingLibri{n}Mix/<split>.")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--start", type=int, default=0, help="First metadata row to generate.")
    amount = parser.add_mutually_exclusive_group(required=True)
    amount.add_argument("--count", type=int, help="Number of examples to generate.")
    amount.add_argument("--all", action="store_true", help="Generate all remaining examples.")
    args = parser.parse_args()

    if args.start < 0 or (args.count is not None and args.count < 1):
        parser.error("--start must be nonnegative and --count must be positive")

    librispeech = args.librispeech.resolve()
    metadata = args.librimix_meta.resolve()
    if not librispeech.is_dir():
        parser.error(f"LibriSpeech directory does not exist: {librispeech}")
    if not metadata.is_dir():
        parser.error(f"LibriMix metadata directory does not exist: {metadata}")

    with args.config.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    # A non-null cache_path makes __getitem__ load old files instead of generating.
    config["data_params"]["corpus_params"]["cache_path"] = None
    os.environ["LIBRISPEECH"] = str(librispeech)
    # BaseLibriMix concatenates this value with "Libri{n}Mix/..." directly.
    os.environ["LIBRIMIX_META"] = str(metadata) + os.sep

    dataset = MovingLibriMix(dataset_name=args.split, **config)
    end = len(dataset) if args.all else args.start + args.count
    if args.start >= len(dataset) or end > len(dataset):
        parser.error(f"Requested rows [{args.start}, {end}) exceed dataset length {len(dataset)}")

    output_root = args.output_root.resolve()
    split_dir = output_root / f"MovingLibri{dataset.n_speaker}Mix" / args.split
    if split_dir.exists() and any(split_dir.glob("example_*.pt")):
        parser.error(f"Output already contains examples; choose a new output root: {split_dir}")
    split_dir.mkdir(parents=True, exist_ok=True)

    # This config can be used later with the existing cache-loading code.
    config["data_params"]["corpus_params"]["cache_path"] = str(output_root)
    with (split_dir / "generation_config.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False, allow_unicode=True)

    for idx in range(args.start, end):
        example = dataset[idx]
        destination = split_dir / f"example_{idx}.pt"
        temporary = split_dir / f"example_{idx}.pt.tmp"
        torch.save(example, temporary)
        temporary.replace(destination)
        if (idx - args.start + 1) % 100 == 0 or idx + 1 == end:
            print(f"Saved {idx - args.start + 1}/{end - args.start}: {destination}", flush=True)

    print(f"Done. Saved examples in {split_dir}")


if __name__ == "__main__":
    main()
