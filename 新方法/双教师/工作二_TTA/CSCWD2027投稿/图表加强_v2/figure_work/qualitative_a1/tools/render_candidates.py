#!/usr/bin/env python3
"""CPU point-cloud z-buffer previews; every semantic panel shares geometry."""
import json
import math
import os
import sys
from pathlib import Path

if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError("CUDA_VISIBLE_DEVICES must be empty")
if hasattr(os, "sched_getaffinity"):
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt

OUT = Path(sys.argv[1]).resolve()
DATA = Path("/chencen005/server_management/datasets/public")
COLORS = {"whiteboard": "#78ad3b", "window frame": "#8368a9", "blinds": "#249b6f",
          "sink": "#388d9a", "shelf": "#b08968", "office chair": "#d6616b", "chair": "#648fbd"}
OTHER = "#d5d7da"
CASES = [("scpp", "21d970d8de", "whiteboard", ["whiteboard", "window frame"]),
         ("scpp", "21d970d8de", "blinds", ["blinds", "window frame"]),
         ("scpp", "1ada7a0617", "blinds", ["blinds", "window frame"]),
         ("scpp", "3864514494", "sink", ["sink", "shelf"]),
         ("scpp", "3db0a1c8f3", "sink", ["sink", "shelf"]),
         ("sc200", "scene0575_02", "office chair", ["office chair", "chair"]),
         ("sc200", "scene0653_00", "office chair", ["office chair", "chair"])]
VIEWS = [(-70, 25), (20, 25), (110, 25), (200, 25)]
FONT = str(OUT / "tools" / "arial.ttf")


def color(hexstr):
    return np.asarray([int(hexstr[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.uint8)


def load_case(dataset, scene, category):
    stat = json.loads((OUT / (dataset + "_all_scene_statistics.json")).read_text())
    region_data = json.loads((OUT / "candidate_regions.json").read_text())
    regions = [r for r in region_data if (r["dataset"], r["scene"], r["target"]) == (dataset, scene, category)]
    roi = max(regions, key=lambda r: r["component_fixed_points"])
    data = DATA / ("ScanNetpp" if dataset == "scpp" else "ScanNet200") / "val" / scene
    coords = np.load(data / "coord.npy", allow_pickle=False)
    rgb = np.load(data / "color.npy", allow_pickle=False)
    raw = np.load(data / ("segment.npy" if dataset == "scpp" else "segment200.npy"), allow_pickle=False)
    if raw.ndim == 2:
        raw = raw[:, 0]
    lookup = np.full(max(stat["raw_class_ids"]) + 1, -1, dtype=np.int16)
    lookup[stat["raw_class_ids"]] = np.arange(len(stat["classes"]))
    labels = np.full(len(raw), -1, dtype=np.int16)
    valid = (raw >= 0) & (raw < len(lookup))
    labels[valid] = lookup[raw[valid]]
    with np.load(Path(stat["query_run"]) / "predictions" / (scene + ".npz"), allow_pickle=False) as z:
        pred = z["pred"]
        point_id = z["point_id"]
    assert len(coords) == len(rgb) == len(labels) == len(point_id)
    assert pred.shape == (3, len(point_id))
    assert point_id.dtype == np.int64 and np.array_equal(point_id, np.arange(len(point_id), dtype=np.int64))
    box = np.asarray(roi["roi_bounds_m"])
    inside = np.all((coords >= box[0]) & (coords <= box[1]), axis=1)
    return roi, stat, coords[inside], rgb[inside], labels[inside], pred[:, inside]


def project_index(xyz, width, height, azimuth, elevation, radius=2.2):
    a, e = math.radians(azimuth), math.radians(elevation)
    right = np.array([-math.sin(a), math.cos(a), 0.0])
    up = np.array([-math.sin(e) * math.cos(a), -math.sin(e) * math.sin(a), math.cos(e)])
    view = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    center = (xyz.min(axis=0) + xyz.max(axis=0)) / 2
    centered = xyz.astype(np.float64) - center
    xy = np.stack((centered @ right, centered @ up), axis=1)
    depth = centered @ view
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    middle = (lo + hi) * 0.5
    span = np.maximum(hi - lo, 1e-9)
    scale = min((width - 12) / span[0], (height - 12) / span[1])
    px = np.rint((xy[:, 0] - middle[0]) * scale + (width - 1) / 2).astype(np.int32)
    py = np.rint((middle[1] - xy[:, 1]) * scale + (height - 1) / 2).astype(np.int32)
    valid = (px >= 0) & (px < width) & (py >= 0) & (py < height)
    original = np.flatnonzero(valid)
    flat = py[valid].astype(np.int64) * width + px[valid]
    order = np.lexsort((-depth[valid], flat))
    ordered = flat[order]
    first = np.r_[True, ordered[1:] != ordered[:-1]]
    visible = original[order[first]]
    grid = np.full(height * width, -1, dtype=np.int32)
    grid[ordered[first]] = visible
    grid = grid.reshape(height, width)
    distance, nearest = distance_transform_edt(grid < 0, return_indices=True)
    spread = grid[tuple(nearest)]
    spread[distance > radius] = -1
    return spread, {"azimuth_deg": azimuth, "elevation_deg": elevation, "projection": "orthographic",
                    "radius_pixels": radius, "projected_points": int(valid.sum()),
                    "visible_pixel_seeds": int(first.sum()), "center_xyz": center.tolist(),
                    "pixels_per_metre": float(scale), "width": width, "height": height}


def render(xyz, rgb, labels, pred, stat, focus, azimuth, elevation, size=(480, 270)):
    width, height = size
    index, params = project_index(xyz, width, height, azimuth, elevation, radius=2.2 * width / 480)
    nonempty = index >= 0
    pix = index[nonempty]
    sem = []
    for values in (labels, pred[0], pred[2]):
        col = np.broadcast_to(color(OTHER), (len(values), 3)).copy()
        for name in focus:
            col[(values == stat["classes"].index(name)) & (labels >= 0)] = color(COLORS[name])
        sem.append(col)
    result = []
    for colors in (rgb, *sem):
        image = np.full((height, width, 3), 255, dtype=np.uint8)
        image[nonempty] = colors[pix]
        result.append(Image.fromarray(image, "RGB"))
    return result, params


def preview():
    directory = OUT / "previews"
    directory.mkdir(exist_ok=True)
    fnt = ImageFont.truetype(FONT, 22)
    small = ImageFont.truetype(FONT, 18)
    for dataset, scene, category, focus in CASES:
        roi, stat, xyz, rgb, labels, pred = load_case(dataset, scene, category)
        w, h = 480, 270
        canvas = Image.new("RGB", (w * 4, 60 + len(VIEWS) * (h + 30)), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 5), f"{dataset} / {scene} / {category}   |   GT correct {roi['target_source_correct']} -> {roi['target_raw_correct']} / {roi['target_points']}", fill="black", font=fnt)
        for j, title in enumerate(("RGB", "GT", "HOP3D reproduction", "+ Support-guided readout")):
            draw.text((j * w + 8, 34), title, fill="black", font=small)
        for i, (az, el) in enumerate(VIEWS):
            images, params = render(xyz, rgb, labels, pred, stat, focus, az, el)
            y = 60 + i * (h + 30)
            for j, im in enumerate(images):
                canvas.paste(im, (j * w, y))
            draw.text((8, y + h), f"az {az} / el {el}", fill="black", font=small)
        name = dataset + "_" + scene + "_" + category.replace(" ", "_") + ".png"
        canvas.save(directory / name, dpi=(300, 300))
        print(json.dumps({"preview": name, "roi_points": len(xyz)}), flush=True)


if __name__ == "__main__":
    preview()
