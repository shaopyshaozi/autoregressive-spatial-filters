"""Export staggered movingMS speech and one stationary DEMAND noise emitter."""

import csv
import argparse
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
import matplotlib.pyplot as plt

from sfm.data.staggered_noise_movingMS_librimix import StaggeredNoiseMovingMSLibriMix
from sfm.scripts import generate_movingMS_librimix as moving
from sfm.scripts.generate_moving_librimix import (
    DEFAULT_LIBRISPEECH, DEFAULT_LIBRIMIX_META, SFM_ROOT, as_numpy,
    source_hashes, update_index, write_wav,
)

DEFAULT_CONFIG = moving.DEFAULT_CONFIG
DEFAULT_OUTPUT_ROOT = moving.DEFAULT_OUTPUT_ROOT / "MovingLibri2MixNoiseStaggered"
FORMAT_VERSION = 3
REQUIRED = ("mixture.wav", "targets/speaker_0_dry_ref.wav", "targets/speaker_1_dry_ref.wav",
            "labels/doa.csv", "labels/geometry.npz", "labels/metadata.json",
            "plots/scene.png", "plots/doa.png", "plots/waveforms.png")


def plot_noise_scene(geometry):
    fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
    center = geometry["array_center_xyz_m"]
    for label, path in [("Array centre", center)] + [
        (f"Speaker {i}", path) for i, path in enumerate(geometry["speaker_xyz_m"])
    ]:
        line, = ax.plot(*path[:, :2].T, label=label)
        ax.scatter(*path[0, :2], marker="+", color=line.get_color())
    frames = np.unique(np.linspace(0, len(center) - 1, 5, dtype=int))
    heading = np.radians(geometry["robot_heading_deg"][frames])
    ax.quiver(*center[frames, :2].T, np.cos(heading), np.sin(heading), scale=15)
    ax.scatter(*geometry["noise_source_xyz_m"][:2], marker="*", s=140, color="purple", label="DEMAND emitter")
    room = geometry["room_size_m"]
    ax.set(xlim=(0, room[0]), ylim=(0, room[1]), xlabel="Room x (m)", ylabel="Room y (m)", aspect="equal")
    ax.legend()
    return fig


def save_scene_plots(folder):
    labels = folder / "labels"
    plots = folder / "plots"
    plots.mkdir(exist_ok=True)
    meta = json.loads((labels / "metadata.json").read_text(encoding="utf-8"))
    with np.load(labels / "geometry.npz") as geometry:
        fig = plot_noise_scene(geometry)
        bearing = geometry["noise_bearing_deg"]
    fig.savefig(plots / "scene.png", dpi=150)
    plt.close(fig)

    doa = np.genfromtxt(labels / "doa.csv", delimiter=",", names=True, ndmin=1)
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    for azimuth, label, style in [(doa[f"speaker_{s}_azimuth_deg"], f"Speaker {s}", "-") for s in range(2)] + [
            (bearing, "DEMAND emitter bearing", ":")]:
        curve = azimuth.copy()
        curve[1:][np.abs(np.diff(azimuth)) > 180] = np.nan
        ax.plot(doa["time_s"], curve, style, label=label)
    ax.set(xlabel="Scene time (s)", ylabel="Board-local azimuth (degrees)", ylim=(0, 360))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(plots / "doa.png", dpi=150)
    plt.close(fig)

    mix, rate = sf.read(folder / "mixture.wav", always_2d=True)
    time = np.arange(len(mix)) / rate
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True, layout="constrained")
    scale = max(np.max(np.abs(mix)), 1e-9)
    for ch, wave in enumerate(mix.T):
        axes[0].plot(time, ch + 0.45 * wave / scale, color="0.25", lw=0.5)
    axes[0].set(yticks=range(mix.shape[1]), yticklabels=meta["channel_order"], ylabel="Mixture")
    ref = meta["reference_channel_zero_based"] + 1
    for s, ax in enumerate(axes[1:]):
        target, _ = sf.read(folder / "targets" / f"speaker_{s}_dry_ref.wav")
        ax.plot(time, target, color=f"C{s}", lw=0.55)
        ax.set_ylabel(f"Speaker {s} target\nMic {ref} amplitude")
    for ax in axes:
        ax.axvline(max(meta["source_start_samples"]) / rate, color="0.4", ls="--")
    axes[-1].set_xlabel("Scene time (s)")
    fig.savefig(plots / "waveforms.png", dpi=150)
    plt.close(fig)


def export_example(folder, example, dataset, ref_channel):
    images = as_numpy(example["image_td"])
    speech = images.sum(axis=0)
    noise = as_numpy(example["noise_td"])
    mix = as_numpy(example["mix_td"])
    np.testing.assert_allclose(mix, speech + noise, rtol=1e-5, atol=1e-6)
    rate = dataset.sample_rate
    clean = as_numpy(example["clean_td"])
    targets = as_numpy(example["dry_td"])[:, ref_channel]
    if not all(np.isfinite(a).all() for a in (mix, clean, targets)):
        raise ValueError("Nonfinite audio in compact scene")
    clean_power = np.mean(np.square(clean, dtype=np.float64), axis=-1)
    target_power = np.mean(np.square(targets, dtype=np.float64), axis=-1)
    if np.any(target_power <= 0):
        raise ValueError("Silent direct-path target has undefined RMS matching gain")
    gains = np.sqrt(clean_power / target_power)
    write_wav(folder / "mixture.wav", mix, rate)
    for speaker, target in enumerate(targets):
        write_wav(folder / "targets" / f"speaker_{speaker}_dry_ref.wav", target, rate)

    labels = folder / "labels"
    labels.mkdir()
    times = as_numpy(example["frame_time_s"])
    angles = as_numpy(example["target_angle"])
    with (labels / "doa.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s"] + [f"speaker_{s}_{a}_deg" for s in range(len(targets))
                                      for a in ("elevation", "azimuth")])
        for k, t in enumerate(times):
            writer.writerow([float(t), *angles[:, k].astype(float).ravel()])

    pos = as_numpy(example["noise_source_pos"])
    yaw = as_numpy(example["array_yaw_deg"])
    np.savez_compressed(labels / "geometry.npz", frame_time_s=times,
                        speaker_xyz_m=as_numpy(example["spk_traj"]), mic_xyz_m=as_numpy(example["mic_traj"]),
                        array_center_xyz_m=as_numpy(example["array_traj"]), array_yaw_deg=yaw,
                        mic_rotation_deg=yaw, robot_heading_deg=as_numpy(example["robot_heading_deg"]),
                        room_size_m=as_numpy(example["room_sz"]), noise_source_xyz_m=pos,
                        noise_bearing_deg=as_numpy(example["noise_bearing_deg"]))
    metadata = labels / "metadata.json"
    noise_path = Path(example["noise_file"])
    info = dict(format_version=FORMAT_VERSION, example_id=f"{int(example['idx']):06d}",
                metadata_row=int(example["idx"]), mixture_id=example["mixture_ID"],
                source_ids=example["source_ID"], source_paths=example["source_path"],
                source_gains=[float(v) for v in example["source_gain"]], seed=int(example["seed"]),
                sample_rate_hz=rate, samples=mix.shape[-1], duration_s=mix.shape[-1] / rate,
                trajectory_frames=len(times), stft_hop_samples=dataset.stft_shift,
                reference_channel_zero_based=ref_channel, channel_order=["MIC1", "MIC2", "MIC3", "MIC4"],
                doa_convention="Board-local azimuth in [0, 360), +x right, +y forward; elevation above horizontal.",
                t60_s=float(example["t60"]), target_rms_gain=gains.tolist(),
                demand_relative_path=noise_path.relative_to(dataset.demand_root).as_posix())
    starts = as_numpy(example["source_start_samples"]).astype(int)
    ends = as_numpy(example["source_end_samples"]).astype(int)
    first = int(starts.argmin())
    snr = 10 * np.log10(np.mean(np.square(speech[ref_channel], dtype=np.float64)) /
                        np.mean(np.square(noise[ref_channel], dtype=np.float64)))
    if abs(snr - float(example["noise_snr_db"])) > 0.001 or not np.isfinite(snr):
        raise ValueError("Rendered reference-microphone SNR differs from requested SNR")
    info.update(mixture_kind="moving speech images plus one fixed DEMAND emitter at a moving array",
                source_start_samples=starts.tolist(), source_end_samples=ends.tolist(), first_speaker=first,
                delay_fraction=float(starts.max() / ends[first]), noise_source_xyz_m=pos.tolist(),
                noise_start_sample=int(example["noise_start_sample"]),
                requested_snr_db=float(example["noise_snr_db"]), measured_snr_db=float(snr))
    metadata.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    save_scene_plots(folder)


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
    dataset = StaggeredNoiseMovingMSLibriMix(dataset_name=args.split, **dict(config, render_audio=True, compute_rirs=False))
    stop = len(dataset) if args.all else args.start + args.count
    if args.start >= len(dataset) or stop > len(dataset):
        parser.error(f"Requested rows [{args.start}, {stop}) exceed {len(dataset)} rows")

    output_root = args.output_root.resolve()
    if Path("/mnt/e") in (output_root, *output_root.parents) and not os.path.ismount("/mnt/e"):
        parser.error("E: is not mounted at /mnt/e in WSL")
    split_dir = output_root / args.split
    split_dir.mkdir(parents=True, exist_ok=True)
    hashes = source_hashes()
    for path in (Path(__file__), SFM_ROOT / "scripts/generate_movingMS_librimix.py",
                 *(SFM_ROOT / "data" / name for name in ("movingMS_librimix.py", "staggered_noise_movingMS_librimix.py",
                     "staggered_noise_librimix.py", "staggered_moving_librimix.py"))):
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "format_version": FORMAT_VERSION, "split": args.split, "config": config, "source_sha256": hashes,
        "librispeech": os.environ["LIBRISPEECH"], "librimix_meta": os.environ["LIBRIMIX_META"],
        "metadata_rows": len(dataset), "demand_root": str(dataset.demand_root.resolve()),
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
