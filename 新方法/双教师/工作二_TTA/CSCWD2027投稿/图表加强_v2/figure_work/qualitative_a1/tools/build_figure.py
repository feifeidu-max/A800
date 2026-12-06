#!/usr/bin/env python3
"""Build a reproducible, lossless three-case qualitative figure on CPU."""
import base64
import hashlib
import importlib.util
import json
import os
import sys
import zlib
from pathlib import Path
from xml.etree import ElementTree as ET

if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError("CUDA_VISIBLE_DEVICES must be empty")
if hasattr(os, "sched_getaffinity"):
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(sys.argv[1]).resolve()
module_path = OUT / "tools" / "render_candidates.py"
spec = importlib.util.spec_from_file_location("this_visual_renderer", module_path)
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)

CASES = [
    {"dataset": "scpp", "scene": "21d970d8de", "target": "whiteboard", "focus": ["whiteboard", "window frame"], "az": 20, "el": 25},
    {"dataset": "scpp", "scene": "3864514494", "target": "sink", "focus": ["sink", "shelf"], "az": -70, "el": 25},
    {"dataset": "sc200", "scene": "scene0575_02", "target": "office chair", "focus": ["office chair", "chair"], "az": 200, "el": 25},
]
WIDTH, HEIGHT = 2100, 1000
PANEL_WIDTH, PANEL_HEIGHT = 1050, 556
DISPLAY_WIDTH, DISPLAY_HEIGHT = 525, 278
HEADER = 48
ROW_HEIGHT = 316
ROW_LABEL = 32
BRANCHES = ["rgb", "gt", "source", "raw"]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def centered(draw, xy, text, font):
    box = draw.textbbox((0, 0), text, font=font)
    draw.text((xy[0] - (box[2] - box[0]) / 2, xy[1]), text, font=font, fill="#202326")


def target_metrics(target, pred, class_id):
    valid = target >= 0
    tp = int(np.count_nonzero(valid & (target == class_id) & (pred == class_id)))
    fp = int(np.count_nonzero(valid & (target != class_id) & (pred == class_id)))
    fn = int(np.count_nonzero(valid & (target == class_id) & (pred != class_id)))
    return {"tp": tp, "fp": fp, "fn": fn, "iou": tp / (tp + fp + fn) if tp + fp + fn else None}


def roi_counts(target, pred, classes, c):
    valid = target >= 0
    s_correct = valid & (pred[0] == target)
    r_correct = valid & (pred[2] == target)
    novel = target >= 12
    matrices = []
    for index in (0, 2):
        flat = target[valid].astype(np.int64) * len(classes) + pred[index, valid]
        matrices.append(np.bincount(flat, minlength=len(classes) ** 2).reshape(len(classes), len(classes)))
    return {
        "raw_points": len(target), "evaluated_points": int(valid.sum()), "ignored_points": int((~valid).sum()),
        "source_correct": int(s_correct.sum()), "raw_correct": int(r_correct.sum()),
        "fixed": int((valid & ~s_correct & r_correct).sum()),
        "introduced_errors": int((s_correct & ~r_correct).sum()),
        "novel_source_correct": int((s_correct & novel).sum()), "novel_raw_correct": int((r_correct & novel).sum()),
        "novel_fixed": int((novel & ~s_correct & r_correct).sum()),
        "novel_introduced_errors": int((novel & s_correct & ~r_correct).sum()),
        "target_points": int((target == c).sum()),
        "target_source": target_metrics(target, pred[0], c), "target_raw": target_metrics(target, pred[2], c),
        "source_confusion_rows_gt_columns_prediction": matrices[0].tolist(),
        "raw_confusion_rows_gt_columns_prediction": matrices[1].tolist(),
    }


def verify(case, stat):
    scene, dataset = case["scene"], case["dataset"]
    scene_stats = next(s for s in stat["scenes"] if s["scene"] == scene)
    evaluation = Path(stat["evaluation_run"])
    geometry = json.loads((evaluation / "input_identity.json").read_text())["query_geometry"][scene]
    gt_info = json.loads((evaluation / "gt_identity.json").read_text())[scene]
    seal = json.loads((Path(stat["query_run"]) / "seal.json").read_text())
    data = renderer.DATA / ("ScanNetpp" if dataset == "scpp" else "ScanNet200") / "val" / scene
    paths = {"prediction": Path(stat["query_run"]) / "predictions" / (scene + ".npz"),
             "coord": data / "coord.npy", "color": data / "color.npy",
             "raw_gt": data / ("segment.npy" if dataset == "scpp" else "segment200.npy")}
    hashes = {key: sha(path) for key, path in paths.items()}
    assert hashes["prediction"] == scene_stats["prediction_sha256"] == seal["files"]["predictions/" + scene + ".npz"]
    assert hashes["raw_gt"] == scene_stats["gt_sha256"] == gt_info["sha256"]
    assert hashes["coord"] == geometry["coord"]["sha256"]
    assert hashes["color"] == geometry["color"]["sha256"]
    return scene_stats, {key: {"path": str(path.resolve()), "sha256": hashes[key]} for key, path in paths.items()}


def write_pdf(path, image):
    compressed = zlib.compress(image.tobytes(), level=9)
    content = b"q\n504 0 0 240 0 0 cm\n/Im0 Do\nQ\n"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 504 240] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>",
        (b"<< /Type /XObject /Subtype /Image /Width 2100 /Height 1000 /ColorSpace /DeviceRGB "
         b"/BitsPerComponent 8 /Filter /FlateDecode /Length " + str(len(compressed)).encode() + b" >>\nstream\n" + compressed + b"\nendstream"),
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"endstream",
    ]
    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for number, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(str(number).encode() + b" 0 obj\n" + obj + b"\nendobj\n")
    xref = len(pdf)
    pdf.extend(b"xref\n0 " + str(len(offsets)).encode() + b"\n0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(("%010d 00000 n \n" % offset).encode())
    pdf.extend(b"trailer\n<< /Size " + str(len(offsets)).encode() + b" /Root 1 0 R >>\nstartxref\n" + str(xref).encode() + b"\n%%EOF\n")
    path.write_bytes(pdf)


def main():
    panels = OUT / "panels"
    panels.mkdir(exist_ok=True)
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.truetype(renderer.FONT, 34)
    legend_font = ImageFont.truetype(renderer.FONT, 29)
    titles = ["RGB", "Ground truth", "HOP3D reproduction", "+ Support-guided readout"]
    for j, title in enumerate(titles):
        centered(draw, ((j + 0.5) * DISPLAY_WIDTH, 7), title, title_font)
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    ns = "{http://www.w3.org/2000/svg}"
    svg = ET.Element(ns + "svg", {"width": "504pt", "height": "240pt", "viewBox": "0 0 2100 1000"})
    ET.SubElement(svg, ns + "rect", {"width": "2100", "height": "1000", "fill": "white"})
    for j, title in enumerate(titles):
        t = ET.SubElement(svg, ns + "text", {"x": str((j + 0.5) * DISPLAY_WIDTH), "y": "37", "font-family": "Arial, sans-serif", "font-size": "34", "text-anchor": "middle", "fill": "#202326"})
        t.text = title
    selections = []
    for i, case in enumerate(CASES):
        roi, stat, xyz, rgb, target, pred = renderer.load_case(case["dataset"], case["scene"], case["target"])
        scene_stats, identity = verify(case, stat)
        class_id = stat["classes"].index(case["target"])
        counts = roi_counts(target, pred, stat["classes"], class_id)
        assert counts["raw_points"] == roi["roi_raw_points"]
        assert counts["target_points"] == roi["target_points"]
        assert counts["target_source"]["tp"] == roi["target_source_correct"]
        assert counts["target_raw"]["tp"] == roi["target_raw_correct"]
        assert counts["fixed"] == roi["roi_fixed_all_classes"]
        assert counts["introduced_errors"] == roi["roi_introduced_all_classes"]
        images, camera = renderer.render(xyz, rgb, target, pred, stat, case["focus"], case["az"], case["el"], (PANEL_WIDTH, PANEL_HEIGHT))
        row_y = HEADER + i * ROW_HEIGHT
        label = "(" + chr(ord("a") + i) + ") " + ("ScanNet++" if case["dataset"] == "scpp" else "ScanNet200")
        draw.text((16, row_y), label, fill="#202326", font=legend_font)
        stext = ET.SubElement(svg, ns + "text", {"x": "16", "y": str(row_y + 27), "font-family": "Arial, sans-serif", "font-size": "29", "fill": "#202326"})
        stext.text = label
        for x, name, col in [(285, case["focus"][0], renderer.COLORS[case["focus"][0]]),
                             (720, case["focus"][1], renderer.COLORS[case["focus"][1]]),
                             (1155, "Other / ignored", renderer.OTHER)]:
            draw.rectangle((x, row_y + 7, x + 20, row_y + 27), fill=col)
            draw.text((x + 29, row_y), name, fill="#202326", font=legend_font)
            ET.SubElement(svg, ns + "rect", {"x": str(x), "y": str(row_y + 7), "width": "20", "height": "20", "fill": col})
            label_svg = ET.SubElement(svg, ns + "text", {"x": str(x + 29), "y": str(row_y + 27), "font-family": "Arial, sans-serif", "font-size": "29", "fill": "#202326"})
            label_svg.text = name
        panel_files = []
        for j, panel in enumerate(images):
            path = panels / ("%s_%s_%s.png" % (chr(ord("a") + i), case["scene"], BRANCHES[j]))
            panel.save(path, dpi=(600, 600), optimize=True)
            panel_files.append(str(path.relative_to(OUT)))
            displayed = panel.resize((DISPLAY_WIDTH, DISPLAY_HEIGHT), Image.Resampling.LANCZOS)
            image.paste(displayed, (j * DISPLAY_WIDTH, row_y + ROW_LABEL))
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            ET.SubElement(svg, ns + "image", {"x": str(j * DISPLAY_WIDTH), "y": str(row_y + ROW_LABEL),
                          "width": str(DISPLAY_WIDTH), "height": str(DISPLAY_HEIGHT),
                          "href": "data:image/png;base64," + encoded})
        selections.append({
            "panel_id": chr(ord("a") + i), "dataset": case["dataset"], "scene": case["scene"],
            "shot": 5, "registration": 1, "query_seed": stat["query_seed"],
            "target_class": case["target"], "target_class_id": class_id,
            "target_raw_class_id": stat["raw_class_ids"][class_id], "classes": stat["classes"],
            "raw_class_ids": stat["raw_class_ids"], "displayed_classes": case["focus"],
            "class_colors": {name: renderer.COLORS[name] for name in case["focus"]},
            "input_files": identity, "query_seal_sha256": stat["query_seal_sha256"],
            "point_id_identity": "int64 point_id equals arange(raw_points), verified; same raw row in coord/color/GT/prediction",
            "label_mapping": "GT 2-D: column 0; map fixed RAW_CLASS_IDS to base-first IDs; unmapped to -1",
            "scene_counts_full_raw_points": scene_stats,
            "roi_bounds_xyz_m_inclusive": roi["roi_bounds_m"], "roi_counts_full_raw_points": counts,
            "roi_selection": "post-hoc connected fixed-target voxel component, 1st-99th percentile bounds plus 0.7m XY and 0.55m Z",
            "camera": camera, "panel_files": panel_files,
        })
        print(json.dumps({"case": case["scene"], "target": case["target"], "ROI": counts["target_source"],
                          "raw": counts["target_raw"], "roi_fixed": counts["fixed"],
                          "roi_introduced_errors": counts["introduced_errors"]}), flush=True)
    image.save(OUT / "qualitative.png", dpi=(300, 300), optimize=True)
    write_pdf(OUT / "qualitative.pdf", image)
    ET.ElementTree(svg).write(OUT / "qualitative.svg", encoding="utf-8", xml_declaration=True)
    documentation = {
        "title": "Post-hoc qualitative comparison, 5-shot registration 1",
        "selection_and_limitations": "Chosen after inspecting GT and existing source/raw predictions for clearly visible gains; not representative performance or method selection. No inference or parameter changes were performed.",
        "same_point_rule": "The same inclusive 3D ROI, all raw points, orthographic camera, per-pixel depth test and nearest-seed splat are used for all columns. No label-dependent point deletion; occlusion is geometry-only.",
        "color_rule": "RGB displays recorded colors. Semantic panels color each focus label consistently on all valid-GT points; all other predicted/GT classes and all ignored GT points are light gray. Ignored GT is gray identically in all semantic columns.",
        "color_palette": renderer.COLORS, "other_and_ignored": renderer.OTHER,
        "counts_rule": "All statistics are based on all raw points in full scenes or inclusive 3D ROIs; ignored GT excluded from accuracy/confusion. Not based on rasterized or sampled points.",
        "geometry_rule": "Positive z is up; orthographic camera azimuth/elevation given per case; closest geometry wins; nearest occupied seed expanded within a fixed screen-space radius; no random subsampling.",
        "dimensions": {"composite_pixels": [WIDTH, HEIGHT], "dpi": 300, "pdf_points": [504, 240],
                       "panel_pixels": [PANEL_WIDTH, PANEL_HEIGHT], "panel_dpi": 600},
        "cases": selections,
    }
    (OUT / "case_selection.json").write_text(json.dumps(documentation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    captions = (
        "English caption\n"
        "Qualitative comparison on held-out ScanNet++ and ScanNet200 validation scenes (5-shot, registration 1). "
        "Columns show RGB, ground truth, HOP3D reproduction, and the same model with support-guided readout. "
        "Rows highlight (a) a whiteboard, (b) a sink, and (c) office chairs; class colors are indicated in each row. "
        "Other classes and points with ignored ground-truth labels are gray in every semantic panel. "
        "Each row uses the same spatial crop, 3D point set, camera, and visibility rule for all columns. "
        "Examples were selected post hoc to illustrate improvements and are not representative of every scene or class.\n\n"
        "中文图注\n"
        "ScanNet++ 和 ScanNet200 验证场景上的定性对比（5-shot，注册 1）。各列依次为 RGB、真实标签、HOP3D 复现结果以及加入支持引导读出后的结果。"
        "各行分别突出（a）白板、（b）水槽和（c）办公椅，类别颜色见各行图例。其他类别及真实标签被忽略的点在所有语义面板中均显示为灰色。"
        "每行的四列使用相同空间裁剪、三维点集、相机与可见性规则。案例依据真实标签事后挑选，用于展示局部改进，不代表所有场景或类别均有提升。\n")
    (OUT / "captions.txt").write_text(captions, encoding="utf-8")
    selected_files = [OUT / "qualitative.png", OUT / "qualitative.pdf", OUT / "qualitative.svg", OUT / "case_selection.json",
                      OUT / "captions.txt", OUT / "candidate_regions.json", OUT / "scpp_all_scene_statistics.json",
                      OUT / "sc200_all_scene_statistics.json"]
    selected_files += sorted(panels.glob("*.png"))
    selected_files += [OUT / "tools" / name for name in ("scan_statistics.py", "explore_regions.py", "render_candidates.py", "build_figure.py", "arial.ttf")]
    (OUT / "SHA256SUMS").write_text("".join(sha(p) + "  " + p.relative_to(OUT).as_posix() + "\n" for p in selected_files), encoding="utf-8")
    print(json.dumps({"complete": True, "png": str(OUT / "qualitative.png"), "dimensions": [WIDTH, HEIGHT]}), flush=True)


if __name__ == "__main__":
    main()
