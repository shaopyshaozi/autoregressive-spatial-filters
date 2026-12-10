"""Staggered moving speakers, a moving robot array and one room-fixed DEMAND emitter."""

import gpuRIR
import numpy as np
from scipy.signal import fftconvolve

from sfm.data import utils
from sfm.data.movingMS_librimix import MovingLibriMix as MovingArrayLibriMix
from sfm.data.staggered_noise_librimix import StaggeredNoiseLibriMix, _minimum_path_distance_xy


class StaggeredNoiseMovingMSLibriMix(MovingArrayLibriMix, StaggeredNoiseLibriMix):
    """Use movingMS geometry and speech rendering with the staggered DEMAND loader."""

    def __init__(self, *args, render_audio=True, **kwargs):
        super().__init__(*args, render_audio=render_audio, **kwargs)

    def get_scenario(self, example):
        super().get_scenario(example)
        params = self.demand_params
        room = example["room_sz"]
        margin, height = params["wall_distance_m"], params["height_m"]
        if np.any(room[:2] <= 2 * margin) or not 0 < height < room[2]:
            raise ValueError("DEMAND source margin or height does not fit the room")
        centers = example["array_traj"]
        rng = np.random.default_rng(np.random.SeedSequence(example["seed"], spawn_key=(2,)))
        for _ in range(10000):
            xy = rng.uniform(margin, room[:2] - margin)
            if (_minimum_path_distance_xy(xy, centers[None]) >= params["min_array_distance_m"]
                    and _minimum_path_distance_xy(xy, example["spk_traj"]) >= params["min_speaker_distance_m"]):
                break
        else:
            raise ValueError("No DEMAND source position clear of the robot and both speaker paths")
        example["noise_source_pos"] = np.r_[xy, height]
        direction = xy - centers[:, :2]
        yaw = example["array_yaw_deg"]
        example["noise_bearing_deg"] = (np.degrees(np.arctan2(direction[:, 1], direction[:, 0])) - yaw) % 360

        samples = np.arange(example["audio_samples"])
        frames = np.arange(len(centers)) * self.stft_shift
        center_samples = np.column_stack([np.interp(samples, frames, axis) for axis in centers.T])
        angles = np.degrees(utils.cart2sph(example["spk_pos"] - center_samples)[..., 1:])
        angles[..., 1] = (angles[..., 1] - np.interp(samples, frames, yaw)) % 360
        example["target_angle_samples"] = angles

    def _render_noise(self, example, signal):
        """Select a receiver pose for each output hop and include its input history."""
        room, t60 = example["room_sz"], example["t60"]
        beta = gpuRIR.beta_SabineEstimation(room, t60)
        diffuse = gpuRIR.att2t_SabineEstimator(12, t60)
        duration = gpuRIR.att2t_SabineEstimator(40, t60)
        images = gpuRIR.t2n(diffuse, room)
        hop = self.stft_shift
        output = np.empty((self.n_channel, len(signal)), dtype=np.float32)
        poses = example["mic_traj"][:(len(signal) + hop - 1) // hop]
        for first in range(0, len(poses), 8):
            group = poses[first:first + 8]
            rirs = gpuRIR.simulateRIR(
                room, beta, example["noise_source_pos"][None], group.reshape(-1, 3),
                images, duration, self.sample_rate, Tdiff=diffuse,
            ).reshape(len(group), self.n_channel, -1)
            for frame, rir in enumerate(rirs, first):
                start = frame * hop
                end = min(start + hop, len(signal))
                history = start - (rir.shape[-1] - 1)
                block = signal[max(0, history):end]
                if history < 0:
                    block = np.pad(block, (-history, 0))
                output[:, start:end] = fftconvolve(block[None], rir, mode="valid", axes=-1)
        return output

    def get_simulation(self, example):
        super().get_simulation(example)
        if not self.render_audio:
            return
        rng = np.random.default_rng(np.random.SeedSequence(example["seed"], spawn_key=(3,)))
        noise = self._render_noise(example, self._load_noise(example, rng))
        speech = example["mix_td"]
        sp = np.mean(np.square(speech[self.ref_channel], dtype=np.float64))
        npower = np.mean(np.square(noise[self.ref_channel], dtype=np.float64))
        if not (np.isfinite(sp) and np.isfinite(npower) and sp > 0 and npower > 0):
            raise ValueError("Cannot set reference SNR with silent or nonfinite audio")
        db = float(rng.uniform(*self.demand_params["snr_db_range"]))
        gain = np.sqrt(sp / npower) * 10 ** (-db / 20)
        noise *= gain
        example.update(noise_td=noise, mix_td=speech + noise, noise_gain=float(gain), noise_snr_db=db)
