"""Export MovingLibriMix as WAV audio, CSV/NumPy labels, JSON, and PNG plots.

From the repository root in WSL:
    python -m sfm.scripts.generate_moving_librimix --count 10
    python -m sfm.scripts.generate_moving_librimix --all --resume

Default output: /mnt/e/MovingSpeakerData/MovingLibri2Mix/{split}/{metadata_row:06d}/.
The separate legacy PyTorch cache generator is generate_moving_librimix_pt.py.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from tqdm import tqdm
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
FORMAT_VERSION = 1

README = """# MovingLibriMix ReSpeaker 4-mic export

Each split contains folders named by the zero-based LibriMix metadata row.
The split's index.csv maps folder IDs to LibriMix mixture IDs.

Audio is 16 kHz, IEEE float32 WAV. mixture.wav has channels MIC1–MIC4.
It is the sum of the reverberant speaker images; no diffuse noise is added.
images/speaker_N.wav is each speaker's four-channel reverberant contribution.
targets/speaker_N_dry_ref.wav is the direct-path signal at the configured
reference microphone. sources/speaker_N_clean.wav is the gain-scaled original
LibriSpeech signal cropped or padded to the mixture length. The original clean
signal is not propagation-delay aligned and is not a direct waveform target.

labels/doa.csv contains exact frame times, elevation, and board-local 0–360°
azimuth. labels/geometry.npz stores frame_time_s (frames), speaker_xyz_m
(speakers, frames, 3), mic_xyz_m (4, 3), array_center_xyz_m (3),
room_size_m (3), and mic_rotation_deg (scalar). Coordinates are room xyz;
board-local DoA 0° is +x and 90° is +y after array rotation.
labels/metadata.json records source IDs, gains, channel order, and seed.
plots/ contains scene, DoA, and waveform previews.

This format is separate from the repository's legacy .pt cache loader.
"""


def as_numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def source_hashes():
    paths = [SFM_ROOT / "data" / name for name in
             ("base_librimix.py", "librimix.py", "moving_librimix.py", "utils.py")]
    paths.append(Path(__file__))
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def write_wav(path, channels_by_samples, sample_rate):
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.asarray(channels_by_samples, dtype=np.float32)
    if audio.ndim == 1:
        frames_by_channels = audio
    elif audio.ndim == 2:
        frames_by_channels = audio.T
    else:
        raise ValueError(f"Expected mono or multichannel audio, got {audio.shape}")
    if not np.isfinite(frames_by_channels).all():
        raise ValueError(f"Audio contains NaN or Inf: {path}")
    sf.write(path, frames_by_channels, sample_rate, subtype="FLOAT")


def plot_scene(path, example):
    room = as_numpy(example["room_sz"])
    center = as_numpy(example["array_pos"])
    mic = as_numpy(example["mic_pos"])
    trajectories = as_numpy(example["spk_traj"])
    rotation = np.deg2rad(float(as_numpy(example["mic_rot"])))
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set(xlim=(0, room[0]), ylim=(0, room[1]), xlabel="Room x (m)",
           ylabel="Room y (m)", title="Top-down speaker trajectories")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.5)
    ax.scatter(mic[:, 0], mic[:, 1], c="black", s=18, label="Microphones", zorder=4)
    ax.scatter(center[0], center[1], c="black", s=16, marker="x", zorder=5)
    arrow_length = 0.15 * float(min(room[:2]))
    for local_angle, label, color in ((0, "DoA 0°", "black"),
                                      (np.pi / 2, "DoA 90°", "dimgray")):
        angle = rotation + local_angle
        tip = center[:2] + arrow_length * np.array([np.cos(angle), np.sin(angle)])
        ax.annotate("", xy=tip, xytext=center[:2],
                    arrowprops={"arrowstyle": "->", "color": color, "lw": 1.5})
        ax.annotate(label, xy=tip, xytext=(4, 4), textcoords="offset points",
                    color=color, fontsize=9)
    for speaker, points in enumerate(trajectories):
        color = f"C{speaker}"
        ax.plot(points[:, 0], points[:, 1], color=color, label=f"Speaker {speaker}")
        ax.plot(points[0, 0], points[0, 1], "+", color=color, markersize=10)
        ax.plot(points[-1, 0], points[-1, 1], "o", color=color, markersize=4)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_doa(path, doa, frame_times, duration):
    fig, ax = plt.subplots(figsize=(10, 4))
    for speaker, angles in enumerate(doa[:, :, 1]):
        plotted = angles.copy()
        wraps = np.abs(np.diff(plotted)) > 180
        plotted[np.where(wraps)[0] + 1] = np.nan
        ax.plot(frame_times, plotted, label=f"Speaker {speaker}")
    ax.set(xlim=(0, duration), ylim=(0, 360), xlabel="Time (s)",
           ylabel="Board-local azimuth (degrees)")
    ax.set_yticks(np.arange(0, 361, 45))
    ax.grid(True, alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_waveforms(path, mixture, images, dry, sample_rate, ref_channel):
    n_speaker = images.shape[0]
    time_s = np.arange(mixture.shape[-1]) / sample_rate
    fig, axes = plt.subplots(n_speaker + 1, 1,
                             figsize=(10, 2 * (n_speaker + 1)), sharex=True)
    axes[0].plot(time_s, mixture[ref_channel], lw=0.6)
    axes[0].set_ylabel("Mixture\nreference mic")
    for speaker in range(n_speaker):
        axes[speaker + 1].plot(time_s, images[speaker, ref_channel],
                               lw=0.6, label="Reverberant")
        axes[speaker + 1].plot(time_s, dry[speaker, ref_channel],
                               lw=0.6, alpha=0.75, label="Dry")
        axes[speaker + 1].set_ylabel(f"Speaker {speaker}")
        axes[speaker + 1].legend(loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def export_example(destination, example, config, example_id):
    sample_rate = int(config["audio_params"]["sample_rate"])
    ref_channel = int(config["exp_params"]["ref_channel"])
    mixture = as_numpy(example["mix_td"])
    images = as_numpy(example["image_td"])
    dry = as_numpy(example["dry_td"])
    clean = as_numpy(example["clean_td"])
    doa = as_numpy(example["target_angle"])
    trajectories = as_numpy(example["spk_traj"])
    n_speaker, n_frames, n_angles = doa.shape
    n_samples = mixture.shape[-1]
    duration = n_samples / sample_rate
    frame_times = np.arange(n_frames, dtype=np.float64) * duration / n_frames
    if (n_angles != 2 or mixture.shape != (4, n_samples)
            or images.shape != (n_speaker, 4, n_samples)
            or dry.shape != images.shape
            or clean.shape != (n_speaker, n_samples)
            or trajectories.shape != (n_speaker, n_frames, 3)):
        raise ValueError("Unexpected dataset audio or trajectory shapes")
    if not np.allclose(images.sum(axis=0), mixture, rtol=1e-5, atol=1e-6):
        raise ValueError("Reverberant speaker images do not sum to mixture")
    if not ((doa[:, :, 1] >= 0).all() and (doa[:, :, 1] < 360).all()):
        raise ValueError("Azimuth is outside [0, 360)")

    write_wav(destination / "mixture.wav", mixture, sample_rate)
    for speaker in range(n_speaker):
        write_wav(destination / "images" / f"speaker_{speaker}.wav",
                  images[speaker], sample_rate)
        write_wav(destination / "targets" / f"speaker_{speaker}_dry_ref.wav",
                  dry[speaker, ref_channel], sample_rate)
        write_wav(destination / "sources" / f"speaker_{speaker}_clean.wav",
                  clean[speaker], sample_rate)

    labels_dir = destination / "labels"
    labels_dir.mkdir()
    with (labels_dir / "doa.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["time_s"] + [
            f"speaker_{speaker}_{angle}_deg"
            for speaker in range(n_speaker)
            for angle in ("elevation", "azimuth")
        ])
        for frame, time_s in enumerate(frame_times):
            writer.writerow([format(time_s, ".9f")] + [
                format(float(doa[speaker, frame, angle]), ".9f")
                for speaker in range(n_speaker) for angle in range(2)
            ])
    np.savez_compressed(
        labels_dir / "geometry.npz",
        frame_time_s=frame_times,
        speaker_xyz_m=trajectories,
        mic_xyz_m=as_numpy(example["mic_pos"]),
        array_center_xyz_m=as_numpy(example["array_pos"]),
        room_size_m=as_numpy(example["room_sz"]),
        mic_rotation_deg=as_numpy(example["mic_rot"]),
    )
    metadata = {
        "format_version": FORMAT_VERSION,
        "example_id": example_id,
        "metadata_row": int(as_numpy(example["idx"])),
        "mixture_id": example["mixture_ID"],
        "source_ids": example["source_ID"],
        "source_paths": example["source_path"],
        "source_gains": [float(gain) for gain in example["source_gain"]],
        "seed": int(example["seed"]),
        "sample_rate_hz": sample_rate,
        "samples": n_samples,
        "duration_s": duration,
        "trajectory_frames": n_frames,
        "reference_channel_zero_based": ref_channel,
        "channel_names": ["MIC1", "MIC2", "MIC3", "MIC4"],
        "board_local_mic_angles_deg": [45, 135, 225, 315],
        "doa_convention": "board-local; +x=0°, +y=90°; azimuth in [0, 360)",
        "mixture_kind": "sum of reverberant speech images; no diffuse noise",
        "reverberation_time_s": float(as_numpy(example["t60"])),
    }
    (labels_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    plots_dir = destination / "plots"
    plots_dir.mkdir()
    plot_scene(plots_dir / "scene.png", example)
    plot_doa(plots_dir / "doa.png", doa, frame_times, duration)
    plot_waveforms(plots_dir / "waveforms.png", mixture, images, dry,
                   sample_rate, ref_channel)


def update_index(split_dir, dataset):
    rows = []
    for folder in sorted(split_dir.iterdir()):
        if folder.is_dir() and folder.name.isdecimal():
            idx = int(folder.name)
            if idx >= len(dataset):
                raise ValueError(f"Unexpected example ID: {folder.name}")
            metadata_path = folder / "labels" / "metadata.json"
            if not metadata_path.is_file():
                raise ValueError(f"Incomplete example directory: {folder}")
            rows.append((folder.name, idx, dataset.meta_df.loc[idx, "mixture_ID"],
                         folder.name))
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", suffix=".tmp", prefix="index.",
        dir=split_dir, delete=False
    ) as file:
        temporary = Path(file.name)
        writer = csv.writer(file)
        writer.writerow(("example_id", "metadata_row", "mixture_id", "relative_path"))
        writer.writerows(rows)
    temporary.replace(split_dir / "index.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--librispeech", type=Path, default=DEFAULT_LIBRISPEECH)
    parser.add_argument("--librimix-meta", type=Path, default=DEFAULT_LIBRIMIX_META)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--start", type=int, default=0)
    amount = parser.add_mutually_exclusive_group(required=True)
    amount.add_argument("--count", type=int)
    amount.add_argument("--all", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Skip complete example folders if the manifest matches.")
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
    config["data_params"]["corpus_params"]["cache_path"] = None
    if config["audio_params"]["n_speaker"] != 2 or config["audio_params"]["n_channel"] != 4:
        parser.error("This export expects 2 speakers and 4 microphones")
    if config["data_params"]["acoustic_params"]["array"]["type"] != "respeaker_4mic":
        parser.error("Set acoustic_params.array.type to respeaker_4mic")
    if config["exp_params"]["cond_arange_params"][1][:2] != [0, 360]:
        parser.error("Set the azimuth bins to start at 0 and end at 360")
    if not 0 <= config["exp_params"]["ref_channel"] < 4:
        parser.error("Reference channel must be 0, 1, 2, or 3")

    os.environ["LIBRISPEECH"] = str(librispeech)
    os.environ["LIBRIMIX_META"] = str(metadata) + os.sep
    dataset = MovingLibriMix(dataset_name=args.split, **config)
    end = len(dataset) if args.all else args.start + args.count
    if args.start >= len(dataset) or end > len(dataset):
        parser.error(f"Requested rows [{args.start}, {end}) exceed {len(dataset)} rows")
    for source in dataset.meta_df.loc[args.start, "source_path"]:
        if not (librispeech / source).is_file():
            parser.error(f"Missing source audio: {librispeech / source}")

    export_dir = output_root / f"MovingLibri{dataset.n_speaker}Mix"
    split_dir = export_dir / args.split
    manifest_path = split_dir / "generation_manifest.yaml"
    manifest = {
        "format_version": FORMAT_VERSION,
        "split": args.split,
        "librispeech": str(librispeech),
        "librimix_meta": str(metadata),
        "metadata_rows": len(dataset),
        "config": config,
        "source_sha256": source_hashes(),
    }
    if split_dir.exists() and any(split_dir.iterdir()):
        if not args.resume:
            parser.error(f"Output is not empty; use --resume or a new root: {split_dir}")
        if (not manifest_path.is_file() or
                yaml.safe_load(manifest_path.read_text(encoding="utf-8")) != manifest):
            parser.error(f"Existing export has different inputs or code: {split_dir}")
    else:
        split_dir.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True),
            encoding="utf-8"
        )
        readme = export_dir / "README.md"
        if not readme.exists():
            readme.write_text(README, encoding="utf-8")

    print(f"Exporting {args.split} rows [{args.start}, {end}) to {split_dir}", flush=True)
    saved = skipped = 0
    started = time.perf_counter()
    progress = tqdm(range(args.start, end), desc=f"{args.split} export",
                    unit="example", dynamic_ncols=True)
    try:
        for idx in progress:
            example_id = f"{idx:06d}"
            destination = split_dir / example_id
            if destination.exists():
                if not (destination / "labels" / "metadata.json").is_file():
                    raise ValueError(f"Incomplete existing example: {destination}")
                skipped += 1
                progress.set_postfix(saved=saved, skipped=skipped)
                continue
            example = dataset[idx]
            staging = Path(tempfile.mkdtemp(prefix=f".{example_id}.", dir=split_dir))
            try:
                export_example(staging, example, config, example_id)
                staging.rename(destination)
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
            saved += 1
            progress.set_postfix(saved=saved, skipped=skipped)
    finally:
        progress.close()
        update_index(split_dir, dataset)
    print(f"Done: {saved} saved, {skipped} already present, "
          f"{end - args.start} requested ({time.perf_counter() - started:.1f} s).")
    print(f"Output: {split_dir}")


if __name__ == "__main__":
    main()
