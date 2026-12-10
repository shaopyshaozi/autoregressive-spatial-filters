"""Moving speakers and a stationary array, with staggered utterance starts."""

from pathlib import Path

import numpy as np
import soundfile as sf

from sfm.data import utils
from sfm.data.librimix import LibriMix
from sfm.data.moving_librimix import MovingLibriMix


class StaggeredMovingLibriMix(MovingLibriMix):
    """Delay one source by a configured fraction of the first source's duration.

    Set corpus_params.audio_time to None to keep both complete utterances.
    With a fixed scene length, the first source's in-scene duration sets the
    delay and both tracks are cropped or zero-padded at the scene boundary.
    """

    def get_utterances(self, example: dict):
        if self.n_speaker != 2:
            raise ValueError("StaggeredMovingLibriMix requires two speakers")

        sources = []
        for path, gain in zip(example["source_path"], example["source_gain"]):
            samples, rate = sf.read(Path(self.librispeech_path) / path)
            if rate != self.sample_rate or samples.ndim != 1 or not len(samples):
                raise ValueError(f"Expected nonempty mono audio at {self.sample_rate} Hz: {path}")
            sources.append(samples * gain)

        # A separate stream leaves the original room and motion RNG untouched.
        rng = np.random.default_rng(np.random.SeedSequence(example["seed"], spawn_key=(1,)))
        first = int(rng.integers(2))
        later = 1 - first
        first_length = len(sources[first])
        if self.audio_samples is not None:
            first_length = min(first_length, self.audio_samples)
        fraction_range = self.corpus_params.get("stagger_fraction_range", [0.10, 0.30])
        if (len(fraction_range) != 2 or not np.isfinite(fraction_range).all()
                or not 0 <= fraction_range[0] <= fraction_range[1] <= 1):
            raise ValueError("stagger_fraction_range must be two ordered fractions between 0 and 1")
        starts = np.zeros(2, dtype=np.int64)
        starts[later] = round(rng.uniform(*fraction_range) * first_length)

        ends = starts + [len(source) for source in sources]
        length = int(ends.max()) if self.audio_samples is None else self.audio_samples
        ends = np.minimum(ends, length)
        clean = np.zeros((2, length), dtype=sources[0].dtype)
        for speaker, source in enumerate(sources):
            start, end = starts[speaker], ends[speaker]
            clean[speaker, start:end] = source[:end - start]

        example.update(
            clean_td=clean,
            audio_samples=length,
            audio_time=length / self.sample_rate,
            source_start_samples=starts,
            source_end_samples=ends,  # Exclusive; both arrays are in speaker-ID order.
        )

    def get_scenario(self, example: dict):
        super().get_scenario(example)
        # Keep the original frame-rate target_angle for STFT consumers. Derive
        # the sample-rate angles from positions to handle azimuth wraparound.
        angles = utils.cart2sph(example["spk_pos"] - example["array_pos"])[..., 1:]
        angles = np.rad2deg(angles)
        angles[..., 1] = (angles[..., 1] - example["mic_rot"]) % 360
        example["target_angle_samples"] = angles

    def get_convolution(self, signal: np.ndarray, rir: np.ndarray) -> np.ndarray:
        if rir.shape[1] == 1:
            return LibriMix.get_convolution(self, signal, rir)
        return super().get_convolution(signal, rir)
