"""Export staggered moving speech with a fixed, spatialized DEMAND noise source.

From the WSL project root:
    python -m sfm.scripts.generate_staggered_noise_librimix --split val --count 10
"""

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import yaml

from sfm.data.staggered_noise_librimix import StaggeredNoiseLibriMix
from sfm.scripts import generate_moving_librimix as original


DEFAULT_ROOT = original.DEFAULT_OUTPUT_ROOT / "MovingLibri2MixNoiseStaggered"
FORMAT_VERSION = 3
REQUIRED = ("mixture.wav", "targets/speaker_0_dry_ref.wav", "targets/speaker_1_dry_ref.wav",
            "labels/doa.csv", "labels/geometry.npz", "labels/metadata.json",
            "plots/scene.png", "plots/doa.png", "plots/waveforms.png")
NOISE_NOTES = """
Each scene contains a four-channel mixture and two mono direct-path targets
at the reference microphone. The two moving speakers have staggered starts.
One DEMAND recording plays from a fixed location in the room.
labels/doa.csv gives the board-local speaker directions at each trajectory frame.
labels/geometry.npz stores the speaker trajectories, fixed array pose and emitter
position. labels/metadata.json records the DEMAND-relative path and start sample.
For clean-source RMS matching, multiply each target by its target_rms_gain.
plots/ contains the scene, DoA and waveform previews.
"""


def plot_scene_with_noise(path, example):
    room = original.as_numpy(example["room_sz"])
    center = original.as_numpy(example["array_pos"])
    microphones = original.as_numpy(example["mic_pos"])
    trajectories = original.as_numpy(example["spk_traj"])
    noise_position = original.as_numpy(example["noise_source_pos"])
    rotation = np.deg2rad(float(original.as_numpy(example["mic_rot"])))
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set(xlim=(0, room[0]), ylim=(0, room[1]), xlabel="Room x (m)",
           ylabel="Room y (m)", title="Speaker trajectories and DEMAND source")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.5)
    ax.scatter(microphones[:, 0], microphones[:, 1], c="black", s=18,
               label="Microphones", zorder=4)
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
    ax.scatter(noise_position[0], noise_position[1], marker="*", s=130,
               c="purple", label="DEMAND source", zorder=6)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def export_example(folder, example, config, example_id):
    rate = int(config["audio_params"]["sample_rate"])
    ref = int(config["exp_params"]["ref_channel"])
    mix, images, noise, dry, clean = (
        original.as_numpy(example[key]) for key in ("mix_td", "image_td", "noise_td", "dry_td", "clean_td")
    )
    samples = mix.shape[-1]
    targets = dry[:, ref]
    angles = original.as_numpy(example["target_angle"])
    if (mix.shape != (4, samples) or noise.shape != mix.shape or images.shape != (2, 4, samples)
            or dry.shape != images.shape or clean.shape != targets.shape):
        raise ValueError("Unexpected audio dimensions")
    speech = images.sum(axis=0)
    np.testing.assert_allclose(mix, speech + noise, rtol=1e-5, atol=1e-6)
    if not all(np.isfinite(a).all() for a in (mix, targets, clean)):
        raise ValueError("Nonfinite audio in compact scene")

    def power(wave):
        return np.mean(np.square(wave, dtype=np.float64), axis=-1)

    target_power = power(targets)
    if np.any(target_power <= 0):
        raise ValueError("Silent direct-path target has undefined RMS matching gain")
    gains = np.sqrt(power(clean) / target_power)
    requested = float(example["noise_snr_db"])
    measured = float(10 * np.log10(power(speech[ref]) / power(noise[ref])))
    if not np.isfinite(measured) or abs(measured - requested) > 0.001:
        raise ValueError("Reference-microphone SNR differs from requested SNR")
    original.write_wav(folder / "mixture.wav", mix, rate)
    for speaker, target in enumerate(targets):
        original.write_wav(folder / "targets" / f"speaker_{speaker}_dry_ref.wav", target, rate)

    labels = folder / "labels"
    labels.mkdir()
    frames = angles.shape[1]
    duration = samples / rate
    # The stationary-array motion generator uses duration / frames for its trajectory clock.
    times = np.arange(frames, dtype=np.float64) * duration / frames
    with (labels / "doa.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s"] + [f"speaker_{s}_{a}_deg" for s in range(2)
                                      for a in ("elevation", "azimuth")])
        for k, t in enumerate(times):
            writer.writerow([t, *angles[:, k].astype(float).ravel()])

    pos = original.as_numpy(example["noise_source_pos"])
    center = original.as_numpy(example["array_pos"])
    rotation = float(example["mic_rot"])
    dx, dy = (pos - center)[:2]
    bearing = (np.degrees(np.arctan2(dy, dx)) - rotation) % 360
    np.savez_compressed(labels / "geometry.npz", frame_time_s=times,
                        speaker_xyz_m=original.as_numpy(example["spk_traj"]),
                        mic_xyz_m=original.as_numpy(example["mic_pos"]), array_center_xyz_m=center,
                        mic_rotation_deg=rotation, room_size_m=original.as_numpy(example["room_sz"]),
                        noise_source_xyz_m=pos, noise_bearing_deg=bearing)
    starts = original.as_numpy(example["source_start_samples"]).astype(int)
    ends = original.as_numpy(example["source_end_samples"]).astype(int)
    first = int(starts.argmin())
    demand_root = os.environ.get("DEMAND_ROOT", config["data_params"]["noise_params"]["demand"]["root"])
    channel_names = ["MIC1", "MIC2", "MIC3", "MIC4"]
    metadata = dict(format_version=FORMAT_VERSION, example_id=example_id,
                    metadata_row=int(example["idx"]), mixture_id=example["mixture_ID"],
                    source_ids=example["source_ID"], source_paths=example["source_path"],
                    source_gains=[float(v) for v in example["source_gain"]], seed=int(example["seed"]),
                    sample_rate_hz=rate, samples=samples, duration_s=duration, trajectory_frames=frames,
                    stft_hop_samples=config["audio_params"]["stft_shift"],
                    reference_channel_zero_based=ref, channel_order=channel_names, channel_names=channel_names,
                    doa_convention="Board-local azimuth in [0,360), +x right, +y forward; elevation above horizontal.",
                    t60_s=float(example["t60"]), target_rms_gain=gains.tolist(),
                    source_start_samples=starts.tolist(), source_end_samples=ends.tolist(), first_speaker=first,
                    delay_fraction=float(starts.max() / ends[first]), noise_source_xyz_m=pos.tolist(),
                    demand_relative_path=Path(example["noise_file"]).relative_to(demand_root).as_posix(),
                    noise_start_sample=int(example["noise_start_sample"]),
                    requested_snr_db=requested, measured_snr_db=measured,
                    mixture_kind="reverberant speech images plus one fixed DEMAND emitter at a stationary array")
    (labels / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plots = folder / "plots"
    plots.mkdir()
    plot_scene_with_noise(plots / "scene.png", example)
    original.plot_doa(plots / "doa.png", angles, times, duration)
    original.plot_waveforms(plots / "waveforms.png", mix, images, dry, rate, ref)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--start", type=int, default=0)
    amount = parser.add_mutually_exclusive_group(required=True)
    amount.add_argument("--count", type=int)
    amount.add_argument("--all", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--config", type=Path, default=original.DEFAULT_CONFIG)
    parser.add_argument("--librispeech", type=Path, default=os.environ.get("LIBRISPEECH"))
    parser.add_argument("--librimix-meta", type=Path,
                        default=os.environ.get("LIBRIMIX_META", original.DEFAULT_LIBRIMIX_META))
    args = parser.parse_args()
    root = args.output_root.resolve()
    if Path("/mnt/e") in (root, *root.parents) and not os.path.ismount("/mnt/e"):
        parser.error("Mount E: at /mnt/e before exporting")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config["data_params"]["corpus_params"].update(cache_path=None, audio_time=None)
    audio = config["audio_params"]
    if (audio["n_speaker"], audio["n_channel"]) != (2, 4) or not 0 <= config["exp_params"]["ref_channel"] < 4:
        parser.error("Expected two speakers, four microphones and a reference channel in [0, 3]")
    if config["data_params"]["acoustic_params"]["array"]["type"] != "respeaker_4mic":
        parser.error("Expected the ReSpeaker 4-mic array")

    corpus = {"train": "train-clean-100", "val": "dev-clean", "test": "test-clean"}[args.split]
    speech = (args.librispeech or original.DEFAULT_LIBRISPEECH.parents[1] / corpus / "LibriSpeech").resolve()
    metadata = (args.librimix_meta or original.DEFAULT_LIBRIMIX_META).resolve()
    if not speech.is_dir() or not metadata.is_dir():
        parser.error(f"Check LibriSpeech ({speech}) and LibriMix metadata ({metadata})")
    os.environ.update(LIBRISPEECH=str(speech), LIBRIMIX_META=str(metadata) + os.sep)
    dataset = StaggeredNoiseLibriMix(dataset_name=args.split, **config)
    stop = len(dataset) if args.all else args.start + args.count
    if not 0 <= args.start < stop <= len(dataset):
        parser.error(f"Choose a nonempty range within [0, {len(dataset)})")

    hashes = original.source_hashes()
    for path in (
        Path(__file__), original.SFM_ROOT / "data" / "staggered_moving_librimix.py",
        original.SFM_ROOT / "data" / "staggered_noise_librimix.py",
    ):
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = dict(dataset="StaggeredNoiseLibriMix", format_version=FORMAT_VERSION,
                    split=args.split, librispeech=str(speech), librimix_meta=str(metadata),
                    demand_root=str(dataset.demand_root), metadata_rows=len(dataset),
                    config=config, source_sha256=hashes)
    split_dir = root / args.split
    split_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = split_dir / "generation_manifest.yaml"
    with (split_dir / ".export.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if manifest_path.exists():
            if not args.resume or yaml.safe_load(manifest_path.read_text(encoding="utf-8")) != manifest:
                parser.error("To resume an existing export, use --resume with the same inputs and code")
        else:
            if any(p.name != ".export.lock" for p in split_dir.iterdir()):
                parser.error(f"Existing files without a matching export manifest in {split_dir}")
            manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8")
        readme = root / "README.md"
        if not readme.exists():
            readme.write_text(NOISE_NOTES.strip() + "\n", encoding="utf-8")

        saved = 0
        try:
            for idx in tqdm(range(args.start, stop), desc=args.split, unit="example"):
                dest = split_dir / f"{idx:06d}"
                if dest.exists():
                    if not all((dest / name).is_file() for name in REQUIRED):
                        raise ValueError(f"Incomplete example: {dest}")
                    continue
                with tempfile.TemporaryDirectory(prefix=f".{dest.name}-", dir=split_dir) as tmp:
                    staging = Path(tmp) / dest.name
                    staging.mkdir()
                    export_example(staging, dataset[idx], config, dest.name)
                    staging.rename(dest)
                saved += 1
        finally:
            original.update_index(split_dir, dataset)
    print(f"{saved} saved, {stop - args.start - saved} skipped in {split_dir}")


if __name__ == "__main__":
    main()
