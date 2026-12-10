"""Staggered speech from two moving speakers recorded by a moving microphone array."""

import numpy as np

from sfm.data import utils
from sfm.data.movingMS_librimix import MovingLibriMix as MovingArrayLibriMix
from sfm.data.staggered_moving_librimix import StaggeredMovingLibriMix


class StaggeredMovingMSLibriMix(MovingArrayLibriMix):
    """Use the movingMS robot and room simulation with staggered source onsets."""

    # Utterance placement is independent of the robot and room geometry.
    get_utterances = StaggeredMovingLibriMix.get_utterances

    def __init__(self, *args, render_audio=True, **kwargs):
        super().__init__(*args, render_audio=render_audio, **kwargs)

    def get_scenario(self, example):
        super().get_scenario(example)
        # Express sample-level directions in the moving board's local coordinates.
        centers = example["array_traj"]
        frames = np.arange(len(centers)) * self.stft_shift
        samples = np.arange(example["audio_samples"])
        center = np.column_stack([np.interp(samples, frames, axis) for axis in centers.T])
        yaw = np.interp(samples, frames, example["array_yaw_deg"])
        angles = np.degrees(utils.cart2sph(example["spk_pos"] - center)[..., 1:])
        angles[..., 1] = (angles[..., 1] - yaw) % 360
        example["target_angle_samples"] = angles
