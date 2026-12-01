"""Waypoint robot and social-force speakers on the same STFT frame clock."""
from copy import deepcopy

import gpuRIR
import numpy as np

from sfm.data import utils
from sfm.data.librimix import LibriMix
from sfm.data.moving_librimix import (
    MovingLibriMix,
    respeaker_4mic_positions_3d,
)


def _rotate_z(points, yaw):
    """Rotate [M, 3] offsets about +z for each yaw [F] in radians."""
    cos = np.cos(yaw)[:, None]
    sin = np.sin(yaw)[:, None]
    x, y, z = points.T
    return np.stack((cos * x - sin * y, sin * x + cos * y,
                     np.broadcast_to(z, (len(yaw), len(z)))), axis=-1)


def robot_route(start, yaw0, room, t, rng, array, speed, turn_rate, arrival_radius):
    """Robot moves forward every step, steering toward its current waypoint."""
    margin = max(array['wall_dist'], array['radius'] + 1e-3)
    upper = room[:2] - margin
    if np.any(upper <= margin) or np.any(start[:2] < margin) or np.any(start[:2] > upper):
        raise ValueError("Robot operating area is empty or start violates the wall margin")
    center = np.repeat(start[None], len(t), axis=0)
    yaw = np.full(len(t), yaw0)
    velocity = np.zeros((len(t), 2))
    goals = np.empty_like(velocity)
    goal = None
    for k in range(len(t)):
        xy = center[k, :2]
        if goal is None or np.linalg.norm(goal - xy) <= arrival_radius:
            for _ in range(64):
                candidate = rng.uniform(margin, upper)
                if np.linalg.norm(candidate - xy) > 2 * arrival_radius:
                    goal = candidate
                    break
            else:
                return None
        goals[k] = goal
        velocity[k] = speed * np.array([np.cos(yaw[k]), np.sin(yaw[k])])
        if k + 1 < len(t):
            dt = t[k + 1] - t[k]
            dx, dy = goal - xy
            desired = np.arctan2(dy, dx)
            error = (desired - yaw[k] + np.pi) % (2 * np.pi) - np.pi
            yaw[k + 1] = yaw[k] + np.clip(error, -turn_rate * dt, turn_rate * dt)
            center[k + 1, :2] = xy + dt * velocity[k]
            if np.any(center[k + 1, :2] < margin) or np.any(center[k + 1, :2] > upper):
                return None
    return center, yaw, velocity, goals


class MovingLibriMix(MovingLibriMix):
    """Waypoint scenes with board-local DoA, optional audio and optional RIR banks."""

    def __init__(
        self,
        audio_params: dict = {
            'n_channel': 3,
            'n_speaker': 2,
            'sample_rate': 16000,
            'stft_length': 512,
            'stft_shift': 256,
        },
        *,
        robot_speed=None,
        turn_rate_deg=None,
        arrival_radius=None,
        compute_rirs=False,
        render_audio=False,
        **kwargs,
    ):
        super().__init__(audio_params=audio_params, **kwargs)
        robot = self.motion_params.get("robot", {})
        if robot_speed is None:
            robot_speed = robot.get("forward_speed_m_s", 0.25)
        if turn_rate_deg is None:
            turn_rate_deg = robot.get("max_turn_rate_deg_s", 60.0)
        if arrival_radius is None:
            arrival_radius = robot.get("arrival_radius_m", 0.25)
        values = np.asarray([robot_speed, turn_rate_deg, arrival_radius], dtype=float)
        if not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError("Robot speed, turn rate and arrival radius must be finite and positive")
        robot_speed, turn_rate_deg, arrival_radius = values
        self.robot_speed = robot_speed
        self.turn_rate = np.deg2rad(turn_rate_deg)
        self.arrival_radius = arrival_radius
        self.compute_rirs = compute_rirs
        self.render_audio = render_audio

    def get_scenario(
        self,
        example: dict,
    ):
        rng = example['rng']

        # room parameters
        room_sz = rng.uniform(
            *self.acoustic_params['room']['size']
        )  # (3)
        example['room_sz'] = room_sz
        example['t60'] = rng.uniform(
            *self.acoustic_params['room']['t60']
        )

        # microphone placement
        array_pos = np.append(
            room_sz[:2] * rng.uniform(*self.acoustic_params['array']['rel_pos'], size=2),
            np.clip(
                rng.normal(*self.acoustic_params['array']['height']),
                a_min=0.2, a_max=room_sz[-1] - 0.2
            )  # at least 20cm from floor / ceiling
        )  # (3)
        array_type = self.acoustic_params['array']['type']
        if array_type == 'respeaker_4mic':
            if self.n_channel != 4:
                raise ValueError('respeaker_4mic requires n_channel=4')
            mic_pos = respeaker_4mic_positions_3d(
                np.zeros(3), self.acoustic_params['array']['radius']
            )
        elif array_type == 'circular':
            mic_pos = self.acoustic_params['array']['radius'] * np.stack(
                (
                    np.cos(np.linspace(0, 2 * np.pi, num=self.n_channel, endpoint=False)),
                    np.sin(np.linspace(0, 2 * np.pi, num=self.n_channel, endpoint=False)),
                    np.zeros(self.n_channel)
                ), axis=-1
            )  # (CHANNEL, 3)
        else:
            raise NotImplementedError(array_type)
        initial_heading = rng.uniform(-np.pi, np.pi)
        example['array_pos'] = array_pos  # (3)

        # speaker start positions
        spk_az_az_min = self.acoustic_params['speaker']['spk_az_dist'] / 180 * np.pi
        spk_start_min_wall_dist = \
            self.acoustic_params['speaker']['wall_dist'] + self.motion_params['repulsive_force']['wall_potential_B']
        spk_start_min_array_dist = \
            self.acoustic_params['speaker']['array_dist'][0] + self.motion_params['repulsive_force']['array_potential_B']
        spk_start_bbox = (
            spk_start_min_wall_dist * np.ones(2), room_sz[:2] - spk_start_min_wall_dist
        )  # (2, 2) = (low, high)
        while True:
            # draw random position
            spk_pos_start = np.concatenate(
                (
                    rng.uniform(*spk_start_bbox, (self.n_speaker, 2)),  # (SPEAKER, 2)
                    np.clip(
                        rng.normal(*self.acoustic_params['speaker']['height'], self.n_speaker),
                        a_min=0.2, a_max=room_sz[-1] - 0.2
                    )[:, None]  # (SPEAKER, 1) at least 20cm from floor / ceiling
                ), axis=-1
            )  # (SPEAKER, 3)

            # check distance to array condition
            spk_array_dist_start = np.linalg.norm(
                spk_pos_start[:, :2] - array_pos[:2], axis=-1
            )
            if spk_array_dist_start.min() < spk_start_min_array_dist:
                continue

            # check azimuth condition
            spk_az_start = utils.cart2sph(
                spk_pos_start - array_pos
            )[:, -1]  # (SPEAKER)
            spk_az_start_sorted = np.sort(spk_az_start)
            if self.n_speaker > 1 and np.cos(np.diff(spk_az_start_sorted, append=spk_az_start_sorted[0])).max() > np.cos(spk_az_az_min):
                continue

            # all checks complete
            break

        # parametrize motion model
        n_frames = example['audio_samples'] // self.stft_shift + 1  # match STFT implementation
        delta_t = self.stft_shift / self.sample_rate
        example['audio_frames'] = n_frames
        driving_dist_min = self.motion_params['driving_force']['driving_dist']
        driving_vel_abs = np.clip(
            rng.normal(*self.motion_params['driving_force']['vel'], size=self.n_speaker), a_min=0, a_max=np.inf
        )  # (SPEAKER)
        vel_abs_max = self.motion_params['driving_force']['vel_max']
        wall_dist_min = self.acoustic_params['speaker']['wall_dist']
        wall_potential_B = self.motion_params['repulsive_force']['wall_potential_B']
        wall_potential_A = 0.5 * driving_vel_abs**2 * np.exp(wall_dist_min / wall_potential_B)  # (SPEAKER)
        spk_potential_B = self.motion_params['repulsive_force']['spk_potential_B']
        spk_potential_A = self.motion_params['repulsive_force']['spk_potential_A']
        spk_stride_t = self.motion_params['repulsive_force']['spk_stride_t']
        array_dist_min = self.acoustic_params['speaker']['array_dist'][0]
        array_potential_B = self.motion_params['repulsive_force']['array_potential_B']
        array_potential_A = 0.5 * driving_vel_abs**2 * np.exp(
            2 * array_dist_min / array_potential_B
        )  # (SPEAKER)

        t = np.arange(n_frames) * delta_t
        # draw driving position
        spk_driving_bbox = (
            self.acoustic_params['speaker']['wall_dist'] * np.ones(2), room_sz[:2] - self.acoustic_params['speaker']['wall_dist']
        )  # (2, 2) = (low, high)
        def get_driving_pos(robot_xy) -> np.ndarray:  # (SPEAKER, 2)
            while True:
                # draw random position
                driving_pos = rng.uniform(*spk_driving_bbox, (self.n_speaker, 2))  # (SPEAKER, 2)

                # check for distance to array
                driving_pos_array_dist = np.linalg.norm(
                    driving_pos[:, :2] - robot_xy, axis=-1
                )
                if driving_pos_array_dist.min() > self.acoustic_params['speaker']['array_dist'][0]:
                    break
            return driving_pos

        # circular force
        def circular_force(
            pos_delta: np.ndarray,  # (..., 2)
            potential_A: float,
            potential_B: float,
        ) -> np.ndarray:  # (..., 2)
            pos_norm = np.linalg.norm(pos_delta, axis=-1, keepdims=True) + 1e-8  # (..., 1)

            return potential_A * np.exp(- pos_norm / potential_B) * (
                pos_delta / pos_norm
            ) / potential_B

        # elliptical force
        def elliptical_force(
            pos_delta: np.ndarray,  # (..., 2)
            vel_delta: np.ndarray,  # (..., 2)
            potential_A: float,
            potential_B: float,
            step_size: float = spk_stride_t,
        ) -> np.ndarray:  # (..., 2)
            pos_norm = np.linalg.norm(pos_delta, axis=-1, keepdims=True) + 1e-8  # (..., 1)
            step_delta = step_size * vel_delta  # (..., 2)
            step_norm = np.linalg.norm(step_delta, axis=-1, keepdims=True)  # (..., 1)
            pos_step_delta = pos_delta + step_delta  # (..., 2)
            pos_step_norm = np.linalg.norm(pos_step_delta, axis=-1, keepdims=True) + 1e-8  # (..., 1)

            semi_minor = np.sqrt(
                np.clip(
                    (pos_norm + pos_step_norm)**2 - step_norm**2, a_max=np.inf, a_min=1e-8
                )
            )

            return potential_A * np.exp(- semi_minor / potential_B) * (pos_norm + pos_step_norm) / semi_minor * (
                pos_delta / pos_norm + pos_step_delta / pos_step_norm
            ) / potential_B

        # Each attempt keeps the room, speaker starts and speaker random stream.
        # A different robot destination can change how the speakers yield.
        speaker_rng_state = deepcopy(rng.bit_generator.state)
        for attempt in range(64):
            robot_rng = np.random.default_rng([example['seed'], attempt, 7549])
            route = robot_route(
                array_pos, initial_heading, room_sz, t, robot_rng, self.acoustic_params['array'],
                self.robot_speed, self.turn_rate, self.arrival_radius,
            )
            if route is None:
                continue
            center, heading, robot_vel, robot_goal = route
            rng.bit_generator.state = speaker_rng_state
            robot_force = np.empty((n_frames, self.n_speaker, 2))

            # init arrays
            pos = np.concatenate(
                (spk_pos_start[None, :, :2], np.zeros((n_frames-1, self.n_speaker, 2))), axis=0
            )  # (FRAMES, SPEAKER, 2)
            vel = np.zeros((n_frames, self.n_speaker, 2))  # (FRAMES, SPEAKER, 2)
            driving_pos_start = get_driving_pos(center[0, :2])
            driving_pos = np.broadcast_to(driving_pos_start, (n_frames, self.n_speaker, 2)).copy()  # (FRAMES, SPEAKER, 2)
            driving_force = np.empty((n_frames, self.n_speaker, 2))  # (FRAMES, SPEAKER, 2)
            boundary_force = np.empty((n_frames, self.n_speaker, 2))  # (FRAMES, SPEAKER, 2)
            spk_spk_force = np.empty((n_frames, self.n_speaker, self.n_speaker, 2))  # (FRAMES, SPEAKER, SPEAKER, 2)

            # forward/solve motion model
            for frame in range(n_frames):
                # update/compute driving force
                driving_delta = driving_pos[frame] - pos[frame]  # (SPEAKER, 2)
                driving_dist = np.linalg.norm(driving_delta, axis=-1) # (SPEAKER)
                driving_pos_change = driving_dist < driving_dist_min
                if np.any(driving_pos_change):
                    driving_pos[frame:, driving_pos_change] = get_driving_pos(center[frame, :2])[driving_pos_change]  # (SPEAKER, 2)
                    driving_delta = driving_pos[frame] - pos[frame]  # (SPEAKER, 2)
                    driving_dist = np.linalg.norm(driving_delta, axis=-1) # (SPEAKER)
                driving_vel = driving_delta / (driving_dist[:, None] + 1e-8) * driving_vel_abs[:, None]  # (SPEAKER, 2)
                driving_force[frame] = (driving_vel - vel[frame]) / self.motion_params['driving_force']['vel_relax_t']

                # compute boundary forces
                boundary_force[frame] = circular_force(
                    pos_delta=pos[frame, :, None, :] * np.eye(2),  # (SPEAKER, 2, 2)
                    potential_A=wall_potential_A[:, None, None],  # (SPEAKER, 1, 1)
                    potential_B=wall_potential_B
                ).sum(-2) + circular_force(
                    pos_delta=pos[frame, :, None, :] * np.eye(2) - room_sz[:2] * np.eye(2),  # (SPEAKER, 2, 2)
                    potential_A=wall_potential_A[:, None, None],
                    potential_B=wall_potential_B
                ).sum(-2)
                robot_force[frame] = elliptical_force(
                    pos_delta=pos[frame] - center[frame, :2],  # (SPEAKER, 2)
                    vel_delta=vel[frame] - robot_vel[frame],  # (SPEAKER, 2)
                    potential_A=array_potential_A[:, None],  # (SPEAKER, 1)
                    potential_B=array_potential_B
                )  # (SPEAKER, 2)

                boundary_force[frame] += robot_force[frame]

                # compute repulsive force between speakers
                spk_spk_force[frame] = elliptical_force(
                    pos_delta=pos[frame, None] - pos[frame, :, None],  # (SPEAKER, SPEAKER, 2)
                    vel_delta=vel[frame, None] - vel[frame, :, None],
                    potential_A=spk_potential_A,
                    potential_B=spk_potential_B
                )  # (SPEAKER, SPEAKER, 2)
                spk_spk_force[frame, np.arange(self.n_speaker), np.arange(self.n_speaker), :] = 0.0  # set self-force to 0
                spk_force = spk_spk_force[frame].sum(-3)  # (SPEAKER, 2)

                if frame + 1 < n_frames:
                    # update position and velocity
                    vel[frame+1] = vel[frame] + delta_t * (driving_force[frame] + boundary_force[frame] + spk_force)  # (SPEAKER, 2)
                    pos[frame+1] = pos[frame] + delta_t * vel[frame]  # (SPEAKER, 2)

                    # hard constraints
                    pos[frame + 1] = np.clip(
                        pos[frame + 1], np.zeros(2) + 1e-3, room_sz[:2] - 1e-3
                    )  # (SPEAKER, 2)  enforce speakers remain in room
                    vel_abs = np.linalg.norm(vel[frame+1], axis=-1, keepdims=True)  # (SPEAKER, 1)
                    vel[frame+1] *= np.clip(vel_abs, a_min=0, a_max=vel_abs_max) / np.maximum(vel_abs, 1e-12)  # (SPEAKER, 2)  clamp to max velocity

            # Check the closest point on each relative-motion segment, including
            # approaches between frames. Retry the robot route if forces fell short.
            relative = pos - center[:, None, :2]
            if np.any(np.linalg.norm(relative, axis=-1) < array_dist_min):
                continue
            step = np.diff(relative, axis=0)
            fraction = np.clip(-(relative[:-1] * step).sum(-1) /
                               np.maximum((step * step).sum(-1), 1e-20), 0, 1)
            if np.any(np.linalg.norm(relative[:-1] + fraction[..., None] * step, axis=-1)
                      < array_dist_min):
                continue

            break
        else:
            raise ValueError(f"No clear waypoint route for example {example['idx']} after 64 attempts")

        # store arrays
        example['driving_pos'] = driving_pos.swapaxes(0, 1)  # (SPEAKER, FRAMES, 2)
        example['driving_force'] = driving_force.swapaxes(0, 1)  # (SPEAKER, FRAMES, 2)
        example['boundary_force'] = boundary_force.swapaxes(0, 1)  # (SPEAKER, FRAMES, 2)
        example['spk_spk_force'] = spk_spk_force.transpose(1, 2, 0, 3)  # (SPEAKER, SPEAKER, FRAMES, 2)
        example['spk_traj'] = np.concatenate(
            (pos, np.broadcast_to(spk_pos_start[None, :, [2]], [n_frames, self.n_speaker, 1])), axis=-1
        ).swapaxes(0, 1)  # (SPEAKER, FRAMES, 3)

        # interpolate speaker trajectories
        example['spk_pos'] = np.empty(shape=(self.n_speaker, example['audio_samples'], 3))  # (SPEAKER, SAMPLES, 3)
        for spk_idx in range(self.n_speaker):
            for coordinate_idx in range(3):
                example['spk_pos'][spk_idx, :, coordinate_idx] = np.interp(
                    np.arange(example['audio_samples']),
                    np.arange(n_frames) * self.stft_shift,
                    example['spk_traj'][spk_idx, :, coordinate_idx]
                )

        # Board +y is robot forward. Board yaw measures its +x axis in the room.
        board_yaw = heading - np.pi / 2
        mic_traj = center[:, None, :] + _rotate_z(mic_pos, board_yaw)
        example.update(
            frame_time_s=t, spk_xyz_rir=example['spk_traj'],
            array_traj=center, array_yaw_deg=np.rad2deg(board_yaw),
            robot_heading_deg=np.rad2deg(heading),
            robot_goal_xy=robot_goal, robot_velocity_xy=robot_vel,
            robot_repulsion=robot_force.swapaxes(0, 1),
            mic_offsets_body=mic_pos,
            mic_traj=mic_traj, mic_pos=mic_traj[0], mic_rot=np.rad2deg(board_yaw[0]),
        )
        direction = example['spk_traj'] - center[None, :, :]
        angles = np.rad2deg(utils.cart2sph(direction)[..., 1:])
        az = (angles[..., 1] - np.rad2deg(board_yaw)) % 360
        angles[..., 1] = az.astype(np.float32) % 360
        example['target_angle'] = angles

    def get_convolution(self, signal: np.ndarray, rir: np.ndarray) -> np.ndarray:
        if rir.shape[1] == 1:
            # One pose covers the entire clip. Use the original static FFT convolution.
            return LibriMix.get_convolution(self, signal, rir)
        return super().get_convolution(signal, rir)

    def get_simulation(self, example: dict):
        """Compute matched RIRs and, in audio mode, render speech at every microphone."""
        room = np.asarray(example["room_sz"])
        t60 = float(example["t60"])
        speakers = np.asarray(example["spk_traj"])  # [speaker, frame, xyz]
        microphones = np.asarray(example["mic_traj"])  # [frame, microphone, xyz]
        n_frames = int(example["audio_frames"])
        if (n_frames < 1 or speakers.shape != (self.n_speaker, n_frames, 3)
                or microphones.shape != (n_frames, self.n_channel, 3)):
            raise ValueError("spk_traj and mic_traj must share the scene's frame count")

        c = 343.0  # metres per second
        beta = gpuRIR.beta_SabineEstimation(room, t60)
        t_diff = gpuRIR.att2t_SabineEstimator(12, t60)
        t_max = gpuRIR.att2t_SabineEstimator(40, t60)
        n_images = gpuRIR.t2n(t_diff, room, c=c)

        # One direct-path buffer length covers every matched 3D path, including
        # the 100 extra samples used for gpuRIR's band-limited impulse.
        displacement = speakers[:, :, None, :] - microphones[None, :, :, :]
        max_distance = np.linalg.norm(displacement, axis=-1).max()
        direct_t_max = max_distance / c + 100 / self.sample_rate

        def render(images, duration, diffuse_start=None):
            for frame in range(n_frames):
                snapshot = gpuRIR.simulateRIR(
                    room, beta, speakers[:, frame, :], microphones[frame],
                    images, duration, self.sample_rate, Tdiff=diffuse_start, c=c,
                )  # [speaker, microphone, lag]
                if frame == 0:
                    # Use the actual sample count returned by this gpuRIR build.
                    bank = np.empty((self.n_speaker, n_frames, self.n_channel,
                                     snapshot.shape[-1]), dtype=snapshot.dtype)
                bank[:, frame] = snapshot
            return bank

        reverb_rir = render(n_images, t_max, t_diff)
        dry_rir = render([1, 1, 1], direct_t_max)
        if self.render_audio:
            clean = example["clean_td"]  # [speaker, sample]
            images = self.get_convolution(clean, reverb_rir).astype(np.float32, copy=False)
            direct = self.get_convolution(clean, dry_rir).astype(np.float32, copy=False)
            example.update(image_td=images, mix_td=images.sum(axis=0), dry_td=direct)
        if self.compute_rirs or not self.render_audio:
            example.update(reverb_rir=reverb_rir, dry_rir=dry_rir)

    def __getitem__(self, idx):
        example = self.init_example(idx)
        if self.render_audio or self.audio_samples is None:
            self.get_utterances(example)
            if not self.render_audio:
                del example["clean_td"]
        else:
            example["audio_samples"] = self.audio_samples
            example["audio_time"] = self.audio_samples / self.sample_rate
        self.get_scenario(example)
        if self.compute_rirs or self.render_audio:
            self.get_simulation(example)
        self.get_tensors(example)
        return example
