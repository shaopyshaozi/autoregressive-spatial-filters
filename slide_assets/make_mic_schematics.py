"""Create GIFs from the repository's social force trajectory implementations.

The array and speaker coordinates and DoA labels come from get_scenario in the
stationary and moving-array datasets. No speech or room acoustics are rendered.
Run from the repository root with ``python slide_assets/make_mic_schematics.py``.
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from social_force_scenes import make_scene


OUT = Path(__file__).resolve().parent
W, H = 960, 540
SCALE = 2
ROOM = (50, 119, 710, 482)
PANEL = (733, 119, 925, 482)
SCENE = None

INK = "#233044"
MUTED = "#64748b"
GRID = "#e5ebf0"
TARGET = "#087eae"
OTHER = "#dc743a"
ARRAY = "#6554a4"
ARRAY_LIGHT = "#eae6f5"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    names = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ]
    for name in names:
        try:
            return ImageFont.truetype(name, size * SCALE)
        except OSError:
            pass
    return ImageFont.load_default()


F_TITLE = font(28, True)
F_SUB = font(15)
F_LABEL = font(14, True)
F_SMALL = font(12)
F_BIG = font(36, True)


def xy(x: float, y: float) -> tuple[float, float]:
    left, top, right, bottom = ROOM
    room_x, room_y = SCENE["room_sz"][:2]
    return ((left + (right - left) * x / room_x) * SCALE,
            (bottom - (bottom - top) * y / room_y) * SCALE)


def scene_index(t: float) -> int:
    return min(round(t * (SCENE["audio_frames"] - 1)), SCENE["audio_frames"] - 1)


def target_pos(t: float) -> tuple[float, float]:
    return tuple(SCENE["spk_traj"][0, scene_index(t), :2])


def other_pos(t: float) -> tuple[float, float]:
    return tuple(SCENE["spk_traj"][1, scene_index(t), :2])


def array_pose(t: float, moving: bool) -> tuple[float, float, float]:
    if moving:
        index = scene_index(t)
        x, y = SCENE["array_traj"][index, :2]
        heading = math.radians(float(SCENE["robot_heading_deg"][index]))
    else:
        x, y = SCENE["array_pos"][:2]
        heading = math.radians(float(SCENE["mic_rot"])) + math.pi / 2
    return float(x), float(y), heading


def arrow(draw: ImageDraw.ImageDraw, start, end, fill: str, width: int = 3,
          head: float = 10) -> None:
    draw.line([start, end], fill=fill, width=width * SCALE)
    a = math.atan2(end[1] - start[1], end[0] - start[0])
    h = head * SCALE
    points = [end,
              (end[0] - h * math.cos(a - 0.48), end[1] - h * math.sin(a - 0.48)),
              (end[0] - h * math.cos(a + 0.48), end[1] - h * math.sin(a + 0.48))]
    draw.polygon(points, fill=fill)


def dotted_line(draw: ImageDraw.ImageDraw, start, end, fill: str,
                width: int = 2, dash: int = 8, gap: int = 6) -> None:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if length == 0:
        return
    unit = (dx / length, dy / length)
    p = 0.0
    while p < length:
        q = min(p + dash * SCALE, length)
        draw.line([(start[0] + unit[0] * p, start[1] + unit[1] * p),
                   (start[0] + unit[0] * q, start[1] + unit[1] * q)],
                  fill=fill, width=width * SCALE)
        p += (dash + gap) * SCALE


def track(draw: ImageDraw.ImageDraw, fn, t: float, color: str) -> None:
    full = [xy(*fn(k / 100)) for k in range(101)]
    seen = [xy(*fn(t * k / 80)) for k in range(81)]
    draw.line(full, fill="#dce3e9", width=2 * SCALE, joint="curve")
    draw.line(seen, fill=color, width=4 * SCALE, joint="curve")
    sx, sy = full[0]
    r = 4 * SCALE
    draw.ellipse((sx-r, sy-r, sx+r, sy+r), fill=color, outline="white", width=SCALE)


def speaker(draw: ImageDraw.ImageDraw, pos, color: str, letter: str) -> None:
    x, y = xy(*pos)
    r = 14 * SCALE
    draw.ellipse((x-r, y-r, x+r, y+r), fill=color, outline="white", width=3*SCALE)
    box = draw.textbbox((0, 0), letter, font=F_LABEL)
    draw.text((x-(box[2]-box[0])/2, y-(box[3]-box[1])/2-2*SCALE),
              letter, font=F_LABEL, fill="white")


def mic_array(draw: ImageDraw.ImageDraw, x: float, y: float,
              heading: float, moving: bool) -> None:
    cx, cy = xy(x, y)
    r = 19 * SCALE
    draw.ellipse((cx-r-5*SCALE, cy-r-5*SCALE,
                  cx+r+5*SCALE, cy+r+5*SCALE), fill=ARRAY_LIGHT)
    draw.ellipse((cx-r, cy-r, cx+r, cy+r), fill="white", outline=ARRAY, width=3*SCALE)
    for a in (math.pi/4, 3*math.pi/4, 5*math.pi/4, 7*math.pi/4):
        mx = cx + 11*SCALE*math.cos(a + heading - math.pi/2)
        my = cy - 11*SCALE*math.sin(a + heading - math.pi/2)
        q = 3.5*SCALE
        draw.ellipse((mx-q, my-q, mx+q, my+q), fill=ARRAY)
    arrow(draw, (cx, cy),
          (cx + 48*SCALE*math.cos(heading), cy - 48*SCALE*math.sin(heading)),
          ARRAY, 3, 10)
    label = "ROBOT + ARRAY" if moving else "FIXED ARRAY"
    bx = cx - 56*SCALE
    by = cy + 28*SCALE
    draw.rounded_rectangle((bx, by, bx + 112*SCALE, by + 24*SCALE),
                           radius=7*SCALE, fill="white", outline="#d7dbe7", width=SCALE)
    draw.text((bx + 7*SCALE, by + 4*SCALE), label, font=F_SMALL, fill=ARRAY)


def draw_background(draw: ImageDraw.ImageDraw, moving: bool) -> None:
    draw.rectangle((0, 0, W*SCALE, H*SCALE), fill="white")
    title = "Moving speakers + moving microphone" if moving else "Moving speakers + stationary microphone"
    draw.text((49*SCALE, 20*SCALE), title, font=F_TITLE, fill=INK)
    draw.text((50*SCALE, 59*SCALE), "Speaker trajectories generated by the social force model", font=F_SUB, fill=MUTED)
    for x, color, label in ((51, TARGET, "Target speaker"),
                            (219, OTHER, "Other speaker"),
                            (390, ARRAY, "Microphone array")):
        draw.ellipse((x*SCALE, 91*SCALE, (x+12)*SCALE, 103*SCALE), fill=color)
        draw.text(((x+18)*SCALE, 87*SCALE), label, font=F_SMALL, fill=INK)

    box = tuple(v*SCALE for v in ROOM)
    draw.rounded_rectangle(box, radius=14*SCALE, fill="#f9fbfc",
                           outline="#a9b8c7", width=2*SCALE)
    for k in range(1, 5):
        gx = ROOM[0] + k * (ROOM[2]-ROOM[0]) / 5
        draw.line((gx*SCALE, ROOM[1]*SCALE, gx*SCALE, ROOM[3]*SCALE),
                  fill=GRID, width=SCALE)
    for k in range(1, 4):
        gy = ROOM[1] + k * (ROOM[3]-ROOM[1]) / 4
        draw.line((ROOM[0]*SCALE, gy*SCALE, ROOM[2]*SCALE, gy*SCALE),
                  fill=GRID, width=SCALE)
    draw.text((68*SCALE, 131*SCALE), "TOP-DOWN ROOM VIEW", font=F_SMALL, fill=MUTED)
    draw.rounded_rectangle(tuple(v*SCALE for v in PANEL), radius=14*SCALE,
                           fill="#f7f8fb", outline="#dce3eb", width=2*SCALE)
    draw.text((751*SCALE, 143*SCALE), "TARGET DoA", font=F_LABEL, fill=INK)
    draw.text((751*SCALE, 180*SCALE), "Relative to array", font=F_SMALL, fill=MUTED)
    draw.text((50*SCALE, 505*SCALE),
              "Model-generated trajectories  •  coloured trails show motion so far",
              font=F_SMALL, fill=MUTED)


def draw_doa(draw: ImageDraw.ImageDraw, azimuth: float, moving: bool) -> None:
    draw.text((750*SCALE, 208*SCALE), f"{round(azimuth)%360:03d}°",
              font=F_BIG, fill=TARGET)
    cx, cy = 829*SCALE, 348*SCALE
    r = 68*SCALE
    draw.ellipse((cx-r, cy-r, cx+r, cy+r), fill="white", outline="#c8d4df", width=2*SCALE)
    draw.line((cx-r-8*SCALE, cy, cx+r+8*SCALE, cy), fill=GRID, width=SCALE)
    draw.line((cx, cy-r-8*SCALE, cx, cy+r+8*SCALE), fill=GRID, width=SCALE)
    draw.text((cx+76*SCALE, cy-8*SCALE), "0°", font=F_SMALL, fill=MUTED)
    draw.text((cx-10*SCALE, cy-94*SCALE), "90°", font=F_SMALL, fill=MUTED)
    a = math.radians(azimuth)
    arrow(draw, (cx, cy), (cx+57*SCALE*math.cos(a), cy-57*SCALE*math.sin(a)),
          TARGET, 4, 11)
    q = 4*SCALE
    draw.ellipse((cx-q, cy-q, cx+q, cy+q), fill=ARRAY)
    caption = "Array moves and turns" if moving else "Array position stays fixed"
    draw.text((749*SCALE, 442*SCALE), caption, font=F_SMALL, fill=ARRAY)


def make_frame(t: float, moving: bool) -> Image.Image:
    image = Image.new("RGB", (W*SCALE, H*SCALE), "white")
    draw = ImageDraw.Draw(image)
    draw_background(draw, moving)
    track(draw, target_pos, t, TARGET)
    track(draw, other_pos, t, OTHER)
    if moving:
        track(draw, lambda u: array_pose(u, True)[:2], t, ARRAY)

    mx, my, heading = array_pose(t, moving)
    tx, ty = target_pos(t)
    mic_px = xy(mx, my)
    target_px = xy(tx, ty)
    dotted_line(draw, mic_px, target_px, TARGET, width=2)
    mic_array(draw, mx, my, heading, moving)
    speaker(draw, other_pos(t), OTHER, "B")
    speaker(draw, (tx, ty), TARGET, "A")
    azimuth = float(SCENE["target_angle"][0, scene_index(t), 1])
    draw_doa(draw, azimuth, moving)
    return image.resize((W, H), Image.Resampling.LANCZOS)


def export(moving: bool) -> None:
    global SCENE
    SCENE = make_scene(moving, seed=31, duration_s=9.0)
    assert SCENE["spk_traj"].shape == (2, SCENE["audio_frames"], 3)
    if moving:
        assert SCENE["array_traj"].shape == (SCENE["audio_frames"], 3)
        assert SCENE["mic_traj"].shape == (SCENE["audio_frames"], 4, 3)
    else:
        assert SCENE["mic_pos"].shape == (4, 3)
    name = "moving_microphone" if moving else "stationary_microphone"
    times = [0.0]*5 + [k/71 for k in range(72)] + [1.0]*9
    frames = [make_frame(t, moving) for t in times]
    frames[41].save(OUT / f"{name}_preview.png")
    frames[0].save(OUT / f"{name}.gif", save_all=True,
                   append_images=frames[1:], duration=85, loop=0,
                   optimize=True, disposal=2)
    print(OUT / f"{name}.gif")


if __name__ == "__main__":
    export(False)
    export(True)
