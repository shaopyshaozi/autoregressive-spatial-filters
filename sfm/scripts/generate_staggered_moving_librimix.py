"""Export staggered speech from two moving speakers at a stationary array.

From the WSL project root:
    python -m sfm.scripts.generate_staggered_moving_librimix --split val --count 10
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
from tqdm import tqdm
import yaml

from sfm.data.staggered_moving_librimix import StaggeredMovingLibriMix
from sfm.scripts import generate_moving_librimix as original


DEFAULT_ROOT = original.DEFAULT_OUTPUT_ROOT / "MovingLibri2MixStaggered"
FORMAT_VERSION = 3
STAGGERED_NOTES = """# Staggered moving speakers at a stationary array

Each scene contains a four-channel speech mixture and two mono direct-path targets
in targets/speaker_N_dry_ref.wav. To match the original source RMS during training,
multiply the selected target by target_rms_gain[N] from labels/metadata.json.
The metadata also gives the first speaker and the start and exclusive end sample
of each utterance. labels/doa.csv and labels/geometry.npz use the trajectory frame
clock. plots/ contains scene, DoA and waveform previews.
"""
REQUIRED = (
    "mixture.wav", "targets/speaker_0_dry_ref.wav", "targets/speaker_1_dry_ref.wav",
    "labels/doa.csv", "labels/geometry.npz", "labels/metadata.json",
    "plots/scene.png", "plots/doa.png", "plots/waveforms.png",
)


def export_example(folder, example, config, example_id):
    rate = int(config["audio_params"]["sample_rate"])
    ref = int(config["exp_params"]["ref_channel"])
    mix, images, dry, clean = (original.as_numpy(example[k]) for k in
                               ("mix_td", "image_td", "dry_td", "clean_td"))
    targets = dry[:, ref]
    np.testing.assert_allclose(mix, images.sum(axis=0), atol=1e-6, rtol=1e-5)
    if not all(np.isfinite(a).all() for a in (mix, clean, targets)):
        raise ValueError("Nonfinite audio in compact scene")
    target_power = np.mean(np.square(targets, dtype=np.float64), axis=-1)
    if np.any(target_power <= 0):
        raise ValueError("Silent direct-path target has undefined RMS matching gain")
    gains = np.sqrt(np.mean(np.square(clean, dtype=np.float64), axis=-1) / target_power)
    original.write_wav(folder / "mixture.wav", mix, rate)
    for speaker, target in enumerate(targets):
        original.write_wav(folder / "targets" / f"speaker_{speaker}_dry_ref.wav", target, rate)

    labels = folder / "labels"
    labels.mkdir()
    angles = original.as_numpy(example["target_angle"])
    duration = mix.shape[-1] / rate
    frames = angles.shape[1]
    times = np.arange(frames) * duration / frames
    with (labels / "doa.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s"] + [f"speaker_{s}_{a}_deg" for s in range(2)
                                      for a in ("elevation", "azimuth")])
        for k, t in enumerate(times):
            writer.writerow([t, *angles[:, k].astype(float).ravel()])
    np.savez_compressed(labels / "geometry.npz", frame_time_s=times,
                        speaker_xyz_m=original.as_numpy(example["spk_traj"]),
                        mic_xyz_m=original.as_numpy(example["mic_pos"]),
                        array_center_xyz_m=original.as_numpy(example["array_pos"]),
                        room_size_m=original.as_numpy(example["room_sz"]),
                        mic_rotation_deg=float(example["mic_rot"]))
    starts = original.as_numpy(example["source_start_samples"]).astype(int)
    ends = original.as_numpy(example["source_end_samples"]).astype(int)
    first = int(starts.argmin())
    channels = ["MIC1", "MIC2", "MIC3", "MIC4"]
    metadata = dict(format_version=FORMAT_VERSION, example_id=example_id, metadata_row=int(example["idx"]),
                    mixture_id=example["mixture_ID"], source_ids=example["source_ID"],
                    source_paths=example["source_path"], source_gains=[float(v) for v in example["source_gain"]],
                    sample_rate_hz=rate, samples=mix.shape[-1], duration_s=duration, trajectory_frames=frames,
                    seed=int(example["seed"]), reference_channel_zero_based=ref, channel_order=channels,
                    channel_names=channels, board_local_mic_angles_deg=[45,135,225,315],
                    stft_hop_samples=config["audio_params"]["stft_shift"],
                    doa_convention="Board-local azimuth in [0,360), +x right, +y forward; elevation above horizontal.",
                    mixture_kind="sum of reverberant speech images", reverberation_time_s=float(example["t60"]),
                    first_speaker=first, source_start_samples=starts.tolist(), source_end_samples=ends.tolist(),
                    delay_fraction=float(starts.max() / ends[first]), target_rms_gain=gains.tolist())
    (labels / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plots = folder / "plots"
    plots.mkdir()
    original.plot_scene(plots / "scene.png", example)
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
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT,
                        help="Dataset directory containing the split folders.")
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
    metadata = args.librimix_meta.resolve()
    if not speech.is_dir() or not metadata.is_dir():
        parser.error(f"Check LibriSpeech ({speech}) and LibriMix metadata ({metadata})")
    os.environ.update(LIBRISPEECH=str(speech), LIBRIMIX_META=str(metadata) + os.sep)
    dataset = StaggeredMovingLibriMix(dataset_name=args.split, **config)
    stop = len(dataset) if args.all else args.start + args.count
    if not 0 <= args.start < stop <= len(dataset):
        parser.error(f"Choose a nonempty range within [0, {len(dataset)})")

    hashes = original.source_hashes()
    for path in (Path(__file__), original.SFM_ROOT / "data" / "staggered_moving_librimix.py"):
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = dict(dataset="StaggeredMovingLibriMix", format_version=FORMAT_VERSION,
                    split=args.split, librispeech=str(speech), librimix_meta=str(metadata),
                    metadata_rows=len(dataset), config=config, source_sha256=hashes)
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
            readme.write_text(STAGGERED_NOTES, encoding="utf-8")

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
