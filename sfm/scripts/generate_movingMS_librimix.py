"""Export moving-speaker, moving-array LibriMix recordings and board-local DoAs.

From the repository root in WSL:
    python -m sfm.scripts.generate_movingMS_librimix --split val --count 10

Default output: /mnt/e/MovingMicrophoneData/MovingLibri2Mix/<split>/<zero-based metadata row>/.
Speaker indices 0 and 1 follow the LibriMix metadata source order.
"""

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import soundfile as sf
import yaml
from tqdm import tqdm

from sfm.data.movingMS_librimix import MovingLibriMix
from sfm.scripts.generate_moving_librimix import (
    DEFAULT_LIBRIMIX_META, DEFAULT_LIBRISPEECH, SFM_ROOT, as_numpy,
    plot_doa, plot_waveforms, source_hashes, update_index, write_wav,
)
import matplotlib.pyplot as plt


DEFAULT_CONFIG = SFM_ROOT / "config" / "movingMS_config.yaml"
DEFAULT_OUTPUT_ROOT = Path("/mnt/e/MovingMicrophoneData")
FORMAT_VERSION = 2
REQUIRED = ("mixture.wav", "labels/doa.csv", "labels/geometry.npz", "labels/metadata.json",
            "plots/scene.png", "plots/doa.png", "plots/waveforms.png") + tuple(
    name for s in range(2) for name in (
        f"images/speaker_{s}.wav", f"sources/speaker_{s}_clean.wav",
        f"targets/speaker_{s}_dry_ref.wav", f"targets/multichannel/speaker_{s}.wav"))


def plot_robot_scene(path, example):
    room = as_numpy(example["room_sz"])
    center = as_numpy(example["array_traj"])
    fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
    for label, track, color in [("Robot", center, "0.25")] + [
            (f"Speaker {s}", xyz, f"C{s}") for s, xyz in enumerate(as_numpy(example["spk_traj"]))]:
        ax.plot(*track[:, :2].T, color=color, label=label)
        ax.scatter(*track[0, :2], marker="+", color=color)
        ax.scatter(*track[-1, :2], marker="o", color=color, s=16)
    frames = np.unique(np.linspace(0, len(center) - 1, 5, dtype=int))
    yaw = np.deg2rad(as_numpy(example["array_yaw_deg"])[frames])
    ax.quiver(*center[frames, :2].T, -0.35*np.sin(yaw), 0.35*np.cos(yaw),
              angles="xy", scale_units="xy", scale=1, color="#a22066", label="Board +y (90°)")
    ax.set(xlim=(0, room[0]), ylim=(0, room[1]), aspect="equal", xlabel="Room x (m)",
           ylabel="Room y (m)", title="Robot and speaker trajectories")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def export_example(folder, example, dataset, ref_channel):
    rate = dataset.sample_rate
    mixture = as_numpy(example["mix_td"])
    direct = as_numpy(example["dry_td"])
    images = as_numpy(example["image_td"])
    clean = as_numpy(example["clean_td"])
    doa = as_numpy(example["target_angle"])
    times = as_numpy(example["frame_time_s"])
    frames = len(times)
    samples = int(example["audio_samples"])
    if (mixture.shape != (4, samples) or direct.shape != (2, 4, samples)
            or images.shape != direct.shape or clean.shape != (2, samples)
            or doa.shape != (2, frames, 2) or frames != samples // dataset.stft_shift + 1):
        raise ValueError("Unexpected audio or DoA dimensions")
    np.testing.assert_allclose(mixture, images.sum(axis=0),
                               atol=1e-6, rtol=1e-5)

    waves = {"mixture.wav": mixture}
    for s in range(2):
        waves[f"images/speaker_{s}.wav"] = images[s]
        waves[f"sources/speaker_{s}_clean.wav"] = clean[s]
        waves[f"targets/speaker_{s}_dry_ref.wav"] = direct[s, ref_channel]
        waves[f"targets/multichannel/speaker_{s}.wav"] = direct[s]
    for name, wave in waves.items():
        path = folder / name
        write_wav(path, wave, rate)
        stored, stored_rate = sf.read(path, dtype="float32", always_2d=True)
        if stored_rate != rate or not np.array_equal(stored.T, np.atleast_2d(wave)):
            raise ValueError(f"WAV readback failed for {name}")

    labels = folder / "labels"
    labels.mkdir()
    with (labels / "doa.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s"] + [f"speaker_{s}_{angle}_deg" for s in range(2)
                                      for angle in ("elevation", "azimuth")])
        for k, t in enumerate(times):
            writer.writerow([float(t), *doa[:, k].astype(float).ravel()])
    np.savez_compressed(
        labels / "geometry.npz", frame_time_s=times,
        speaker_xyz_m=as_numpy(example["spk_traj"]),
        mic_xyz_m=as_numpy(example["mic_traj"]),
        array_center_xyz_m=as_numpy(example["array_traj"]),
        array_yaw_deg=as_numpy(example["array_yaw_deg"]),
        mic_rotation_deg=as_numpy(example["array_yaw_deg"]),
        robot_heading_deg=as_numpy(example["robot_heading_deg"]),
        room_size_m=as_numpy(example["room_sz"]),
    )
    metadata = {
        "format_version": FORMAT_VERSION, "example_id": f"{int(example['idx']):06d}",
        "metadata_row": int(example["idx"]), "mixture_id": example["mixture_ID"],
        "source_ids": example["source_ID"], "source_paths": example["source_path"],
        "source_gains": [float(gain) for gain in example["source_gain"]],
        "seed": int(example["seed"]), "sample_rate_hz": rate, "samples": samples,
        "duration_s": samples / rate, "trajectory_frames": frames,
        "stft_hop_samples": dataset.stft_shift, "t60_s": float(example["t60"]),
        "channel_order": ["MIC1", "MIC2", "MIC3", "MIC4"],
        "channel_names": ["MIC1", "MIC2", "MIC3", "MIC4"],
        "reference_channel_zero_based": ref_channel,
        "board_local_mic_angles_deg": (np.rad2deg(np.arctan2(
            as_numpy(example["mic_offsets_body"])[:, 1], as_numpy(example["mic_offsets_body"])[:, 0]
        )) % 360).round(4).tolist(),
        "mixture_kind": "sum of reverberant speech images; no diffuse noise",
        "reverberation_time_s": float(example["t60"]),
        "doa_convention": "Board-local geometric azimuth [0,360), right +x = 0, forward +y = 90. "
                          "Elevation is degrees above horizontal. Labels include silence.",
    }
    (labels / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    plots = folder / "plots"
    plots.mkdir()
    plot_robot_scene(plots / "scene.png", example)
    plot_doa(plots / "doa.png", doa, times, samples / rate)
    plot_waveforms(plots / "waveforms.png", mixture, images, direct, rate, ref_channel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--librispeech", type=Path,
                        default=os.environ.get("LIBRISPEECH"))
    parser.add_argument("--librimix-meta", type=Path,
                        default=Path(os.environ.get("LIBRIMIX_META", DEFAULT_LIBRIMIX_META)))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--start", type=int, default=0)
    amount = parser.add_mutually_exclusive_group(required=True)
    amount.add_argument("--count", type=int)
    amount.add_argument("--all", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Skip complete rows from a matching export.")
    args = parser.parse_args()
    if args.start < 0 or (args.count is not None and args.count < 1):
        parser.error("--start must be nonnegative and --count must be positive")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if (config["audio_params"]["n_channel"], config["audio_params"]["n_speaker"]) != (4, 2):
        parser.error("This export expects four microphones and two speakers")
    if not 0 <= config["exp_params"]["ref_channel"] < 4:
        parser.error("Reference channel must be 0, 1, 2, or 3")
    corpus = {"val": "dev-clean", "test": "test-clean",
              "train": "train-clean-100"}[args.split]
    speech_root = args.librispeech or (DEFAULT_LIBRISPEECH.parents[1] / corpus / "LibriSpeech")
    os.environ["LIBRISPEECH"] = str(speech_root.resolve())
    os.environ["LIBRIMIX_META"] = str(args.librimix_meta.resolve()) + os.sep
    dataset = MovingLibriMix(dataset_name=args.split, **dict(config, render_audio=True, compute_rirs=False))
    stop = len(dataset) if args.all else args.start + args.count
    if args.start >= len(dataset) or stop > len(dataset):
        parser.error(f"Requested rows [{args.start}, {stop}) exceed {len(dataset)} rows")

    output_root = args.output_root.resolve()
    if Path("/mnt/e") in (output_root, *output_root.parents) and not os.path.ismount("/mnt/e"):
        parser.error("E: is not mounted at /mnt/e in WSL")
    split_dir = output_root / "MovingLibri2Mix" / args.split
    split_dir.mkdir(parents=True, exist_ok=True)
    hashes = source_hashes()
    for path in (Path(__file__), SFM_ROOT / "data" / "movingMS_librimix.py"):
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "format_version": FORMAT_VERSION, "split": args.split, "config": config, "source_sha256": hashes,
        "librispeech": os.environ["LIBRISPEECH"], "librimix_meta": os.environ["LIBRIMIX_META"],
        "metadata_rows": len(dataset),
    }
    manifest_path = split_dir / "generation_manifest.yaml"
    with (split_dir / ".export.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if manifest_path.exists():
            if not args.resume or yaml.safe_load(manifest_path.read_text(encoding="utf-8")) != manifest:
                parser.error("Use a new output root or --resume with the same inputs and code")
        else:
            if any(p.name != ".export.lock" for p in split_dir.iterdir()):
                parser.error(f"Output directory already contains an unrelated export: {split_dir}")
            manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")

        saved = 0
        try:
            for idx in tqdm(range(args.start, stop), desc=args.split, unit="example"):
                dest = split_dir / f"{idx:06d}"
                if dest.exists():
                    if not all((dest / name).is_file() for name in REQUIRED):
                        raise ValueError(f"Incomplete export: {dest}")
                    continue
                with tempfile.TemporaryDirectory(prefix=f".{idx:06d}-", dir=split_dir) as tmp:
                    staging = Path(tmp) / dest.name
                    staging.mkdir()
                    export_example(staging, dataset[idx], dataset, config["exp_params"]["ref_channel"])
                    staging.rename(dest)
                saved += 1
        finally:
            update_index(split_dir, dataset)
    print(f"{saved} saved, {stop - args.start - saved} skipped. Output: {split_dir}")


if __name__ == "__main__":
    main()
