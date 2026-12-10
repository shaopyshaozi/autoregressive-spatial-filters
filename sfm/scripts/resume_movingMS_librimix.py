"""Start or resume a moving-array export in bounded WSL processes.

    ./venv_wsl/bin/python -m sfm.scripts.resume_movingMS_librimix --split val --start 1877
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

import yaml


def count_new_split_rows(split, config_path):
    """Use the exporter's metadata loader without loading an audio example."""
    from sfm.data.base_librimix import BaseLibriMix
    from sfm.scripts.generate_moving_librimix import DEFAULT_LIBRIMIX_META, DEFAULT_LIBRISPEECH

    metadata_root = Path(os.environ.get("LIBRIMIX_META", DEFAULT_LIBRIMIX_META))
    os.environ["LIBRIMIX_META"] = str(metadata_root.resolve()) + os.sep
    # BaseLibriMix requires a speech root at construction and reads speech only on indexing.
    os.environ.setdefault("LIBRISPEECH", str(DEFAULT_LIBRISPEECH))
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return len(BaseLibriMix(dataset_name=split, **config))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--start", type=int, required=True, help="First metadata row to check.")
    parser.add_argument("--count", type=int, help="Number of rows to check (default: remaining rows).")
    parser.add_argument("--batch-size", type=int, default=16, help="Rows per fresh process.")
    parser.add_argument("--output-root", type=Path, default=Path("/mnt/e/MovingMicrophoneData"))
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1]
                        / "config" / "movingMS_config.yaml")
    args = parser.parse_args()
    manifest_path = args.output_root / "MovingLibri2Mix" / args.split / "generation_manifest.yaml"
    input_args = []
    if manifest_path.is_file():
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        rows = manifest["metadata_rows"]
        input_args = ["--librispeech", manifest["librispeech"], "--librimix-meta", manifest["librimix_meta"]]
    else:
        # Exit the metadata process before starting the first memory-limited audio worker.
        with ProcessPoolExecutor(max_workers=1) as pool:
            rows = pool.submit(count_new_split_rows, args.split, args.config).result()
    stop = rows if args.count is None else args.start + args.count
    if not (0 <= args.start < stop <= rows) or args.batch_size < 1:
        parser.error(f"Choose a positive batch size and a nonempty range within [0, {rows})")

    for start in range(args.start, stop, args.batch_size):
        count = min(args.batch_size, stop - start)
        print(f"{args.split}: checking rows {start} through {start + count - 1}", flush=True)
        command = [
            "systemd-run", "--user", "--scope", "-p", "MemoryMax=6G", "-p", "MemorySwapMax=512M",
            sys.executable, "-u", "-m", "sfm.scripts.generate_movingMS_librimix",
            "--split", args.split, "--start", str(start), "--count", str(count), "--resume",
            "--output-root", str(args.output_root), "--config", str(args.config),
            *input_args,
        ]
        result = subprocess.run(command)
        if result.returncode:
            sys.exit(f"Batch stopped at rows [{start}, {start + count}); resume with --start {start}.")


if __name__ == "__main__":
    main()
