"""Animate a dev scene: python -m sfm.scripts.preview_waypoint_robot --row 0 --out scene.gif"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle
import numpy as np
import yaml

from sfm.data.movingMS_librimix import MovingLibriMix
from sfm.scripts.generate_moving_librimix import DEFAULT_LIBRISPEECH, DEFAULT_LIBRIMIX_META


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "movingMS_config.yaml"


def save_scene_gif(e, radius, path):
    """Render the room and the saved speaker DoAs on the same frame clock."""
    center = e["array_traj"].numpy()
    speakers = e["spk_traj"].numpy()
    t = e["frame_time_s"].numpy()
    angles = e["target_angle"].numpy()
    board_yaw = np.deg2rad(e["array_yaw_deg"].numpy())
    board_y = np.column_stack((-np.sin(board_yaw), np.cos(board_yaw)))
    duration = float(e["audio_time"])
    colors = plt.get_cmap("tab10").colors
    fig = plt.figure(figsize=(11, 5.3))
    grid = fig.add_gridspec(2, 2, width_ratios=(1.05, 1), height_ratios=(2, 1))
    ax = fig.add_subplot(grid[:, 0])
    az_ax = fig.add_subplot(grid[0, 1])
    el_ax = fig.add_subplot(grid[1, 1], sharex=az_ax)
    fig.subplots_adjust(left=.07, right=.98, bottom=.19, top=.85, wspace=.36, hspace=.25)
    fig.suptitle("Robot motion and speaker directions at the array", fontsize=15)
    ax.set(xlim=(0, float(e["room_sz"][0])), ylim=(0, float(e["room_sz"][1])),
           xlabel="Room x (m)", ylabel="Room y (m)", aspect="equal")
    ax.grid(alpha=.18)
    blue = "#273742"
    robot, = ax.plot([], [], "o-", color=blue, markevery=[-1], label="Robot")
    goal, = ax.plot([], [], "*", color=blue, ms=14, label="Robot destination")
    sight, = ax.plot([], [], ":", color=blue, alpha=.5)
    heading = ax.quiver([0], [0], [1], [0], color="#a22066", angles="xy",
                        scale_units="xy", scale=1, width=.013, zorder=5)
    label = ax.annotate("+y (90°)", xy=(0, 0), xytext=(5, 4), textcoords="offset points",
                        color="#a22066", weight="bold", fontsize=9, zorder=6)
    ring = Circle(center[0,:2], radius, fc="none", ec=blue, ls="--", alpha=.55)
    ax.add_patch(ring)
    tracks, goals, arrows = [], [], []
    markers = []
    for i in range(len(speakers)):
        color = colors[i % len(colors)]
        tracks.append(ax.plot([], [], "o-", color=color, markevery=[-1], label=f"Speaker {i+1}")[0])
        goals.append(ax.plot([], [], "x", color=color, ms=9)[0])
        arrows.append(ax.quiver([0], [0], [0], [0], color=color, angles="xy", scale_units="xy", scale=1))
        az = angles[i, :, 1]
        wraps = np.flatnonzero(np.abs(np.diff(az)) > 180) + 1
        az_ax.plot(np.insert(t, wraps, np.nan), np.insert(az, wraps, np.nan), color=color)
        el_ax.plot(t, angles[i, :, 0], color=color)
        markers.append([panel.plot([], [], "o", color=color, mec="white", zorder=4)[0]
                        for panel in (az_ax, el_ax)])
    az_ax.set(title="Board-local speaker DoA", ylabel="Azimuth (°)",
              ylim=(-6, 366), yticks=[0, 90, 180, 270, 360], xlim=(0, duration))
    az_ax.axhline(90, color="#a22066", ls=":", lw=1)
    az_ax.tick_params(labelbottom=False)
    el_ax.set(xlabel="Time (s)", ylabel="Elevation (°)")
    cursors = [panel.axvline(0, color="0.35", lw=1) for panel in (az_ax, el_ax)]
    for panel in (az_ax, el_ax):
        panel.grid(alpha=.18)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .045),
               ncol=len(speakers)+2, frameon=False)
    fig.text(.5,.025,"Crosses mark speaker goals. Coloured arrows show robot repulsion (length compressed). "
             "The dashed circle marks clearance.", fontsize=8, ha="center")
    def draw(k):
        p = center[k,:2]
        g = e["robot_goal_xy"][k].numpy()
        robot.set_data(*center[:k+1,:2].T)
        goal.set_data([g[0]], [g[1]])
        sight.set_data(*np.stack((p,g)).T)
        ring.center = p
        arrow = .55 * board_y[k]
        heading.set_offsets(p[None])
        heading.set_UVC(*arrow)
        label.xy = p + arrow
        for cursor in cursors:
            cursor.set_xdata([t[k], t[k]])
        for i, track in enumerate(tracks):
            xy = speakers[i,k,:2]
            track.set_data(*speakers[i,:k+1,:2].T)
            goals[i].set_data(*e["driving_pos"][i,k].numpy()[:,None])
            force = e["robot_repulsion"][i,k].numpy()
            vec = .55 * force / (1 + np.linalg.norm(force))
            arrows[i].set_offsets(xy[None]); arrows[i].set_UVC(*vec)
            markers[i][0].set_data([t[k]], [angles[i, k, 1]])
            markers[i][1].set_data([t[k]], [angles[i, k, 0]])
        dist = np.linalg.norm(speakers[:,k,:2]-p, axis=-1).min()
        ax.set_title(f"{t[k]:.2f} s     Nearest speaker: {dist:.2f} m", fontsize=11)
    frames = np.unique(np.rint(np.linspace(0, len(t)-1, max(2, round(duration*10)))).astype(int))
    anim = FuncAnimation(fig, draw, frames=frames)
    try:
        anim.save(path, writer=PillowWriter(fps=10), dpi=100)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Choose a new output path: {args.out}")
    os.environ.setdefault("LIBRISPEECH", str(DEFAULT_LIBRISPEECH))
    os.environ.setdefault("LIBRIMIX_META", str(DEFAULT_LIBRIMIX_META) + "/")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dataset = MovingLibriMix(dataset_name="dev", **config)
    save_scene_gif(dataset[args.row], dataset.acoustic_params["speaker"]["array_dist"][0], args.out)


if __name__ == "__main__":
    main()
