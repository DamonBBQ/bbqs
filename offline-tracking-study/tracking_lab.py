"""Compare two ways to link detections in a synthetic offline sequence."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 300, 156
FRAME_COUNT = 62
OBJECT_COLOR = (84, 220, 167)
OCCLUDER = (118, 0, 182, HEIGHT - 1)
METHODS = {"last_observation": "Last observation", "motion_prediction": "Motion prediction"}
ID_COLORS = ("#7fc9ff", "#ffc36d", "#daacff", "#ff9292")

Point = tuple[int, int]
Box = tuple[int, int, int, int]


@dataclass
class Track:
    center: Point
    last_frame: int
    velocity: tuple[float, float] = (0.0, 0.0)

    def update(self, center: Point, frame: int) -> None:
        elapsed = frame - self.last_frame
        self.velocity = (
            (center[0] - self.center[0]) / elapsed,
            (center[1] - self.center[1]) / elapsed,
        )
        self.center = center
        self.last_frame = frame


def synthetic_frame(frame: int, occluded: bool) -> tuple[Image.Image, dict[str, Point | None]]:
    image = Image.new("RGB", (WIDTH, HEIGHT), "#122230")
    paint = ImageDraw.Draw(image)
    for x in range(0, WIDTH, 25):
        paint.line((x, 0, x, HEIGHT), fill="#203645")
    for y in range(0, HEIGHT, 25):
        paint.line((0, y, WIDTH, y), fill="#203645")
    if occluded:
        paint.rectangle(OCCLUDER, fill="#2a3f50", outline="#456275")

    positions = {"A": (28 + 4 * frame, 66), "B": (272 - 4 * frame, 91)}
    visible = {}
    for name, (x, y) in positions.items():
        # Hide a disc as a unit when its center enters the simulated occluder.
        if occluded and OCCLUDER[0] <= x <= OCCLUDER[2]:
            visible[name] = None
        else:
            visible[name] = (x, y)
            paint.ellipse((x - 8, y - 8, x + 8, y + 8), fill=OBJECT_COLOR)
    return image, visible


def detect_discs(image: Image.Image) -> list[Box]:
    """Return one box per connected component of the generated disc color."""
    pixels = image.load()
    remaining = {
        (x, y) for y in range(image.height) for x in range(image.width)
        if pixels[x, y] == OBJECT_COLOR
    }
    boxes = []
    while remaining:
        x, y = remaining.pop()
        left = right = x
        top = bottom = y
        stack = [(x, y)]
        while stack:
            x, y = stack.pop()
            left, right = min(left, x), max(right, x)
            top, bottom = min(top, y), max(bottom, y)
            for adjacent in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if adjacent in remaining:
                    remaining.remove(adjacent)
                    stack.append(adjacent)
        boxes.append((left, top, right, bottom))
    return sorted(boxes)


def associate(
    centers: list[Point],
    frame: int,
    tracks: dict[int, Track],
    next_id: int,
    use_motion: bool,
) -> tuple[dict[int, int], int]:
    candidates = []
    for track_id, track in tracks.items():
        elapsed = frame - track.last_frame
        x, y = track.center
        if use_motion:
            x += elapsed * track.velocity[0]
            y += elapsed * track.velocity[1]
        for index, (cx, cy) in enumerate(centers):
            distance = math.hypot(x - cx, y - cy)
            if distance <= 34:
                candidates.append((distance, track_id, index))

    ids = {}
    used_tracks = set()
    for _, track_id, index in sorted(candidates):
        if index not in ids and track_id not in used_tracks:
            ids[index] = track_id
            used_tracks.add(track_id)
            tracks[track_id].update(centers[index], frame)

    for index, center in enumerate(centers):
        if index not in ids:
            ids[index] = next_id
            tracks[next_id] = Track(center, frame)
            next_id += 1
    return ids, next_id


def render_frame(
    image: Image.Image,
    frame: int,
    occluded: bool,
    boxes: list[Box],
    panel_ids: dict[str, dict[int, int]],
    font: ImageFont.FreeTypeFont,
) -> Image.Image:
    canvas = Image.new("RGB", (2 * WIDTH + 36, HEIGHT + 74), "#09131d")
    draw = ImageDraw.Draw(canvas)
    scenario = "Occlusion" if occluded else "Clear view"
    draw.text((12, 10), f"{scenario}  /  Frame {frame + 1:02d} of {FRAME_COUNT}",
              font=font, fill="#c2d9e7")
    for column, (method, label) in enumerate(METHODS.items()):
        origin_x = 12 + column * (WIDTH + 12)
        origin_y = 60
        draw.text((origin_x, 36), label, font=font, fill="white")
        canvas.paste(image, (origin_x, origin_y))
        for index, (x1, y1, x2, y2) in enumerate(boxes):
            track_id = panel_ids[method][index]
            color = ID_COLORS[(track_id - 1) % len(ID_COLORS)]
            left, top = origin_x + x1, origin_y + y1
            right, bottom = origin_x + x2, origin_y + y2
            draw.rectangle((left - 3, top - 3, right + 3, bottom + 3), outline=color, width=2)
            draw.text((left - 3, top - 20), f"ID {track_id}", font=font, fill=color)
    return canvas


def run(output: Path, occluded: bool) -> dict:
    font = ImageFont.load_default(size=14)
    tracks: dict[str, dict[int, Track]] = {method: {} for method in METHODS}
    next_ids = dict.fromkeys(METHODS, 1)
    previous_ids: dict[str, dict[str, int]] = {method: {} for method in METHODS}
    switches = dict.fromkeys(METHODS, 0)
    true_positives = false_positives = misses = 0
    observations = []
    animation = []
    for frame in range(FRAME_COUNT):
        image, truth = synthetic_frame(frame, occluded)
        boxes = detect_discs(image)
        centers = [((left + right) // 2, (top + bottom) // 2)
                   for left, top, right, bottom in boxes]
        detection_index = {center: index for index, center in enumerate(centers)}
        expected = {center for center in truth.values() if center is not None}
        true_positives += len(expected & detection_index.keys())
        false_positives += len(detection_index.keys() - expected)
        misses += len(expected - detection_index.keys())

        panel_ids = {}
        for method in METHODS:
            # An ID stays eligible through a short gap in observations.
            tracks[method] = {key: track for key, track in tracks[method].items()
                              if frame - track.last_frame <= 20}
            ids, next_ids[method] = associate(centers, frame, tracks[method],
                                              next_ids[method], method == "motion_prediction")
            panel_ids[method] = ids
            for name, center in truth.items():
                index = detection_index.get(center)
                track_id = ids.get(index)
                changed = False
                if track_id is not None:
                    changed = previous_ids[method].get(name, track_id) != track_id
                    switches[method] += int(changed)
                    previous_ids[method][name] = track_id
                observations.append((frame, method, name, int(center is not None),
                                     int(track_id is not None), track_id, int(changed)))
        animation.append(render_frame(image, frame, occluded, boxes, panel_ids, font))

    summary = {
        "scenario": "occlusion" if occluded else "clear",
        "frames": FRAME_COUNT,
        "detection": {"true_positives": true_positives,
                      "false_positives": false_positives, "misses": misses},
        "id_switches": switches,
    }
    output.mkdir(parents=True, exist_ok=True)
    animation[0].save(output / "comparison.gif", save_all=True, append_images=animation[1:],
                      duration=110, loop=0)
    with (output / "observations.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("frame", "method", "object", "visible", "detected", "track_id", "id_switch"))
        writer.writerows(observations)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="用合成画面比较两种离线目标跟踪方法。")
    parser.add_argument("--output", type=Path, default=Path("results"), help="保存 GIF、CSV 和摘要的目录")
    parser.add_argument("--clear", action="store_true", help="生成无遮挡对照组")
    args = parser.parse_args()
    print(json.dumps(run(args.output, occluded=not args.clear), indent=2))


if __name__ == "__main__":
    main()
