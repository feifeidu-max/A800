"""Rebuild Fig. 2 (Native vs. FedFold-3D) as an editable SVG at print size."""
from __future__ import annotations

import argparse
import json
import re
from html import escape
from pathlib import Path

W, H = 432.0, 203.0

SLATE = "#334155"
STEEL = "#2B5B84"
STEEL_MID = "#5C86AB"
STEEL_LIGHT = "#9DB9CF"
ICE = "#F2F7FB"
BLUE_TINT = "#F3F8FC"
RED = "#B0534D"          # muted brick red (not vivid)
RED_DEEP = "#8F3B36"
BLUSH = "#FBF1F0"
ROSE_TINT = "#FCEDEA"
ROSE_BORDER = "#C08B86"
TERRA = "#C4703A"
TERRA_DEEP = "#8E4A1F"
TERRA_TINT = "#FBF0E7"
MINT = "#EAF6F1"
TEAL = "#2A8C82"
TEAL_DEEP = "#1F6357"
GRAY = "#4E5D6C"
GRAY_TINT = "#F5F6F8"
GRAY_BORDER = "#ADB6C0"
GREEN = "#2F8F5B"
AMBER = "#E8C88F"
WHITE = "#FFFFFF"

PREFIX = {"container": "c", "node": "n", "edge": "e", "lane": "l", "step": "s", "annotation": "a"}

OUT: list[str] = []
NODES: list[dict] = []
EDGES: list[dict] = []
CONTAINERS: list[dict] = []


def snap(sw: float) -> float:
    """Keep at most three printed stroke widths."""
    if sw <= 0.45:
        return 0.4
    if sw <= 0.68:
        return 0.6
    return 0.9


def f(v: float) -> str:
    return f"{v:.3f}".rstrip("0").rstrip(".")


def put(s: str) -> None:
    OUT.append(s)


def rect(x, y, w, h, fill=WHITE, stroke=STEEL_LIGHT, r=2.0, sw=0.5):
    put(f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="{f(r)}" fill="{fill}" stroke="{stroke}" stroke-width="{f(snap(sw))}"/>')


def txt(x, y, s, size=6.8, bold=False, anchor="middle", fill=SLATE):
    w = ' font-weight="700"' if bold else ''
    put(f'<text x="{f(x)}" y="{f(y)}" font-size="{f(size)}" fill="{fill}" text-anchor="{anchor}"{w}>{escape(s)}</text>')


def path(d, stroke=SLATE, sw=0.6, fill="none", marker=None, dash=None):
    d2 = re.sub(r"-?(?:\d*\.\d+|\d+)", lambda m: f(float(m.group())), d)
    extra = f' marker-end="url(#{marker})"' if marker else ''
    if dash:
        extra += f' stroke-dasharray="{dash}"'
    put(f'<path d="{d2}" stroke="{stroke}" stroke-width="{f(snap(sw))}" fill="{fill}" stroke-linecap="round" stroke-linejoin="round"{extra}/>')


def line(x1, y1, x2, y2, stroke=SLATE, sw=0.6, dash=None, arrow=None):
    path(f"M{x1} {y1} L{x2} {y2}", stroke, sw, dash=dash, marker=arrow)


def sym_start(name):
    put(f'<g data-symbol="{name}">')


def sym_end():
    put('</g>')


def wrap(identifier, kind, role, fn, parent=None, anchor=None):
    attrs = f' data-kind="{kind}" data-role="{role}"'
    if parent:
        attrs += f' data-parent="{parent}"'
    if anchor:
        attrs += f' data-anchor="{anchor}"'
    put(f'<g id="{PREFIX[kind]}:{identifier}"{attrs}>')
    fn()
    put('</g>')


# ---------------------------------------------------------------- icons
def matrix_grid(x, y, w, h, cols=6, rows=8, fill="#D8E7F6", stroke="#7FA3C0"):
    sym_start("feature-matrix")
    cw, ch = w / cols, h / rows
    for i in range(rows):
        for j in range(cols):
            rect(x + j * cw, y + i * ch, cw, ch, fill, stroke, 0, 0.4)
    sym_end()


def iso_cube(cx, cy, half_w, half_h, depth, stroke, fill_a, fill_b, grid=True):
    top = [(cx, cy - half_h - depth), (cx + half_w, cy - half_h), (cx, cy - half_h + depth), (cx - half_w, cy - half_h)]
    left = [(cx - half_w, cy - half_h), (cx, cy - half_h + depth), (cx, cy + half_h + depth), (cx - half_w, cy + half_h)]
    right = [(cx, cy - half_h + depth), (cx + half_w, cy - half_h), (cx + half_w, cy + half_h), (cx, cy + half_h + depth)]
    for poly, fill in ((top, fill_a), (left, fill_b), (right, fill_a)):
        pts = " ".join(f"{f(px)},{f(py)}" for px, py in poly)
        put(f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="0.4"/>')
    if grid and half_w > 5:
        for k in (0.34, 0.67):
            line(cx - half_w + 2 * half_w * k, cy - half_h + depth * k, cx + half_w * (1 - 2 * k) + half_w * (2 * k), cy - half_h + depth - depth * k, stroke, 0.4)
        for k in (0.33, 0.66):
            line(cx - half_w, cy - half_h + 2 * half_h * k, cx, cy - half_h + depth + 2 * half_h * k, stroke, 0.4)
            line(cx, cy - half_h + depth + 2 * half_h * k, cx + half_w, cy - half_h + 2 * half_h * k, stroke, 0.4)


def hourglass(x, y, w, h):
    sym_start("hourglass")
    line(x - 1.5, y, x + w + 1.5, y, "#8C6A3F", 0.6)
    line(x - 1.5, y + h, x + w + 1.5, y + h, "#8C6A3F", 0.6)
    path(f"M{x} {y + 0.8} H{x + w} L{x + w / 2 + 0.6} {y + h / 2} H{x + w / 2 - 0.6} Z", "#8C6A3F", 0.4, AMBER)
    path(f"M{x} {y + h - 0.8} H{x + w} L{x + w / 2 + 0.6} {y + h / 2} H{x + w / 2 - 0.6} Z", "#8C6A3F", 0.4, "#F3DFB8")
    sym_end()


def x_badge(cx, cy, r):
    sym_start("error-badge")
    put(f'<circle cx="{f(cx)}" cy="{f(cy)}" r="{f(r)}" fill="{RED}"/>')
    line(cx - r * 0.46, cy - r * 0.46, cx + r * 0.46, cy + r * 0.46, WHITE, 0.9)
    line(cx + r * 0.46, cy - r * 0.46, cx - r * 0.46, cy + r * 0.46, WHITE, 0.9)
    sym_end()


def check_badge(cx, cy, r):
    sym_start("check-badge")
    put(f'<circle cx="{f(cx)}" cy="{f(cy)}" r="{f(r)}" fill="{GREEN}"/>')
    path(f"M{cx - r * 0.42} {cy + 0.1} L{cx - r * 0.1} {cy + r * 0.42} L{cx + r * 0.48} {cy - r * 0.38}", WHITE, 0.9)
    sym_end()


def dram_stick(x, y):
    sym_start("dram-stick")
    rect(x, y + 11, 50, 6, GREEN, "#256B4B", 1.0, 0.4)
    for row in (0, 5.2):
        for k in range(5):
            rect(x + 2 + k * 9.4, y + row, 7.4, 4.4, "#F3D9D6", RED, 0.4, 0.4)
    sym_end()


# ---------------------------------------------------------------- spec helpers
def node(identifier, label, role="existing", parent=None, symbol=""):
    entry = {"id": identifier, "label": label, "kind": "module", "role": role}
    if parent:
        entry["parent"] = parent
    if symbol:
        entry["symbol"] = symbol
    NODES.append(entry)


def container(identifier, label, role="existing", parent=None):
    entry = {"id": identifier, "label": label, "kind": "solid", "role": role}
    if parent:
        entry["parent"] = parent
    CONTAINERS.append(entry)


def edge(identifier, a, b, label="", weight="normal"):
    EDGES.append({"id": identifier, "from": a, "to": b, "label": label, "kind": "data", "style": "solid", "weight": weight})


# ---------------------------------------------------------------- figure
def build(out_dir: Path):
    OUT.clear(); NODES.clear(); EDGES.clear(); CONTAINERS.clear()

    put(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {f(W)} {f(H)}" width="{f(W)}pt" height="{f(H)}pt" '
        f'font-family="Inter, Roboto, Arimo, sans-serif" font-size="6.8" data-spec="hcis-fig2" data-spec-version="3">')
    put('<title>Native prototype plus SGCA versus FedFold-3D algebraic folding and in-flight GPU streaming</title>')
    put('<desc>Panel (a): native prototype tensor expansion on the GPU, host PCIe feature readback, and the offline SGCA head. '
        'Panel (b): FedFold-3D folds the prototype head into a 2D matrix, streams fixed chunks with dual GEMM on the GPU, '
        'and fuses with argmax before any PCIe transfer. Bottom banner: key metrics.</desc>')
    put('<defs>'
        '<marker id="arrow" viewBox="0 0 6 6" markerWidth="4.0" markerHeight="4.0" refX="5.5" refY="3" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 .35 L5.6 3 L0 5.65 Z" fill="#334155"/></marker>'
        '<marker id="arrow-steel" viewBox="0 0 6 6" markerWidth="3.4" markerHeight="3.4" refX="5.5" refY="3" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 .4 L5.6 3 L0 5.6 Z" fill="#2B5B84"/></marker>'
        '</defs>')

    # ======================= PANEL (a)
    def panel_a():
        rect(3, 3, 426, 89, BLUSH, RED, 4, 0.8)
    wrap("panel-a", "container", "existing", panel_a)
    container("panel-a", "(a) Native prototype + SGCA")
    wrap("title-a", "annotation", "existing",
         lambda: txt(8, 11.8, "(a) Native prototype + SGCA: memory & PCIe cliff", 8.2, True, "start", SLATE),
         anchor="panel-a")

    def gpu_a():
        rect(7, 17, 187, 70, BLUE_TINT, STEEL_LIGHT, 4, 0.5)
        rect(79, 16.4, 43, 9.4, STEEL, STEEL, 2, 0.4)
        txt(100.5, 23.1, "GPU VRAM", 6.8, True, "middle", WHITE)
    wrap("gpu-a", "container", "existing", gpu_a, parent="panel-a")
    container("gpu-a", "GPU VRAM", parent="panel-a")

    def host_a():
        rect(216, 17, 209, 70, GRAY_TINT, GRAY_BORDER, 4, 0.5)
        rect(293, 16.4, 55, 9.4, GRAY, GRAY, 2, 0.4)
        txt(320.5, 23.1, "Host CPU RAM", 6.8, True, "middle", WHITE)
    wrap("host-a", "container", "existing", host_a, parent="panel-a")
    container("host-a", "Host CPU RAM", parent="panel-a")

    line(205.5, 17, 205.5, 39.5, "#46566B", 0.6, "3 2.2")
    line(205.5, 66.5, 205.5, 87, "#46566B", 0.6, "3 2.2")

    # stage 1
    def backbone_a():
        rect(10, 26, 68, 58, WHITE, STEEL_MID, 2.5, 0.6)
        txt(44, 33.5, "Backbone features", 6.8, True, "middle", STEEL)
        matrix_grid(32, 35.5, 24, 23.5)
        txt(44, 66, "H in R^(N×D)", 6.8)
        txt(44, 75.5, "up to 3.4M pts", 6.8)
    wrap("backbone-a", "node", "existing", backbone_a, parent="gpu-a")
    node("backbone-a", "Backbone features", parent="gpu-a", symbol="feature matrix")

    # stage 2
    def tensor_a():
        rect(105, 26, 74, 58, ROSE_TINT, RED, 2.5, 0.6)
        txt(142, 33.5, "3D prototype tensor", 6.8, True, "middle", RED_DEEP)
        iso_cube(123, 47, 12.5, 6.5, 3.6, RED, "#F7E0DD", "#F2D4D0")
        sym_start("vram-gauge")
        rect(143, 43, 25, 7, WHITE, RED, 1, 0.4)
        rect(144, 44, 21.5, 5, RED, RED, 0.4, 0.4)
        line(168, 41.5, 168, 51.5, RED_DEEP, 0.9)
        path("M165.4 40.2 l2.2 2.2 M167.6 40.2 l-2.2 2.2", RED_DEEP, 0.4)
        sym_end()
        txt(142, 66, "O(N·C·D) alloc", 6.8)
        txt(142, 76.5, "19.61 GiB · OOM", 7.4, True, "middle", RED_DEEP)
    wrap("tensor-a", "node", "baseline", tensor_a, parent="gpu-a")
    node("tensor-a", "3D prototype tensor", role="baseline", parent="gpu-a", symbol="isometric wireframe cube")

    # PCIe pipe (edge)
    def pcie_pipe():
        path("M187 49 H232 L250 55.5 L232 62 H187 Q181 62 181 55.5 Q181 49 187 49 Z", RED, 0.4, RED)
        put(f'<polygon points="243,51.5 251,55.5 243,59.5" fill="{RED}"/>')
        txt(207, 58.2, "PCIe bus", 6.8, True, "middle", WHITE)
        txt(207, 46, "D2H dump", 6.8, True, "middle", RED_DEEP)
    wrap("pcie-dump", "edge", "data", pcie_pipe)
    edge("pcie-dump", "tensor-a", "readback-a", "D2H dump")

    # stage 3
    def readback_a():
        rect(250, 26, 74, 58, ROSE_TINT, ROSE_BORDER, 2.5, 0.55)
        txt(287, 33.5, "Host PCIe readback", 6.8, True, "middle", RED_DEEP)
        dram_stick(260, 40)
        txt(316, 49.5, "...", 6.8, True, "middle", RED_DEEP)
        txt(287, 66, "256-D feature dump", 6.8)
        txt(287, 76.5, "336.3 GB (SC++)", 7.4, True, "middle", RED_DEEP)
    wrap("readback-a", "node", "baseline", readback_a, parent="host-a")
    node("readback-a", "Host PCIe readback", role="baseline", parent="host-a", symbol="DRAM stick")

    # stage 4
    def sgca_head():
        rect(351, 26, 70, 58, ROSE_TINT, ROSE_BORDER, 2.5, 0.55)
        txt(386, 33.5, "Offline SGCA head", 6.8, True, "middle", RED_DEEP)
        hourglass(365, 37, 16, 21)
        x_badge(395, 44, 5.0)
        txt(386, 66, "99.20 s (10 rooms)", 6.8)
        txt(386, 76.5, "0/312 @ 4 GiB", 7.4, True, "middle", RED_DEEP)
    wrap("sgca-head", "node", "baseline", sgca_head, parent="host-a")
    node("sgca-head", "Offline SGCA head", role="baseline", parent="host-a", symbol="hourglass")

    # arrows (a)
    def ar_expand():
        line(78, 55, 102, 55, SLATE, 0.9, arrow="arrow")
        txt(91.5, 51.2, "expand", 6.8)
    wrap("expand", "edge", "data", ar_expand)
    edge("expand", "backbone-a", "tensor-a", "expand")

    def ar_pass():
        line(324, 55, 348, 55, SLATE, 0.9, arrow="arrow")
        txt(337.5, 51.2, "2nd pass", 6.8)
    wrap("second-pass", "edge", "data", ar_pass)
    edge("second-pass", "readback-a", "sgca-head", "2nd pass")

    # ======================= PANEL (b)
    def panel_b():
        rect(3, 96, 426, 80, ICE, STEEL, 4, 0.8)
    wrap("panel-b", "container", "novel", panel_b)
    container("panel-b", "(b) FedFold-3D", role="novel")
    wrap("title-b", "annotation", "novel",
         lambda: txt(8, 104.8, "(b) FedFold-3D: algebraic folding & in-flight GPU streaming (Ours)", 8.2, True, "start", SLATE),
         anchor="panel-b")

    def ongpu():
        rect(7, 111, 271, 60, "#FCFEFF", "#7FA3C0", 4, 0.6)
        rect(74, 106.8, 136, 9.4, STEEL, STEEL, 2, 0.4)
        txt(142, 113.6, "On-GPU in-flight boundary  ·  0 GB PCIe", 6.8, True, "middle", WHITE)
    wrap("on-gpu", "container", "novel", ongpu, parent="panel-b")
    container("on-gpu", "On-GPU in-flight boundary", role="novel", parent="panel-b")


    def backbone_b():
        rect(10, 120, 68, 48, WHITE, STEEL_MID, 2.5, 0.6)
        txt(44, 127, "Backbone features", 6.8, True, "middle", STEEL)
        matrix_grid(33, 130, 22, 18, cols=5, rows=6)
        for k in (0.25, 0.5, 0.75):
            line(30.5, 130 + 18 * k, 57.5, 130 + 18 * k, STEEL_MID, 0.4, "1.8 1.4")
        txt(44, 156, "H in R^(N×D)", 6.8)
        txt(44, 164.5, "chunk B = 16,384", 6.8)
    wrap("backbone-b", "node", "existing", backbone_b, parent="on-gpu")
    node("backbone-b", "Backbone features", parent="on-gpu", symbol="sliced feature matrix")

    def folding_b():
        rect(103, 120, 62, 48, TERRA_TINT, TERRA, 2.5, 0.6)
        txt(134, 127, "Algebraic folding", 6.8, True, "middle", TERRA_DEEP)
        iso_cube(111, 137, 6.6, 3.4, 2.0, TERRA, "#F6DFCF", "#F1D3BD")
        line(117.5, 137.5, 123.3, 137.5, SLATE, 0.6, arrow="arrow")
        rect(125, 131.5, 16, 12, "#D8E7F6", STEEL_MID, 0.6, 0.4)
        for k in (1, 2):
            line(125 + 16 * k / 3, 131.5, 125 + 16 * k / 3, 143.5, STEEL_MID, 0.4)
            line(125, 131.5 + 12 * k / 3, 141, 131.5 + 12 * k / 3, STEEL_MID, 0.4)
        txt(134, 156, "W_fold (D×C)", 6.8)
        txt(134, 164.5, "ΔHM = -5.1e-6 pp", 6.8)
    wrap("folding-b", "node", "novel", folding_b, parent="on-gpu")
    node("folding-b", "Algebraic folding", role="novel", parent="on-gpu", symbol="cube collapsing into a matrix")

    def gemm_b():
        rect(199, 120, 74, 48, TERRA_TINT, TERRA, 2.5, 0.6)
        txt(236, 127, "In-flight dual GEMM", 6.8, True, "middle", TERRA_DEEP)
        rect(204, 135, 12, 5, "#8FB8E6", "#6E93B5", 0.8, 0.4)
        path("M216 137.5 H220 M220 137.5 V131.5 H223 M220 137.5 V146.5 H223", SLATE, 0.4)
        rect(223, 127.5, 26, 8, WHITE, STEEL_MID, 1, 0.4)
        txt(236, 133.2, "src", 6.8, True)
        rect(223, 142.5, 26, 8, WHITE, STEEL_MID, 1, 0.4)
        txt(236, 148.2, "fed", 6.8, True)
        line(249, 131.5, 253.2, 131.5, SLATE, 0.4)
        line(249, 146.5, 253.2, 146.5, SLATE, 0.4)
        rect(253.5, 129.5, 11, 4, "#8FB8E6", "#6E93B5", 0.7, 0.4)
        rect(253.5, 144.5, 11, 4, "#8FB8E6", "#6E93B5", 0.7, 0.4)
        txt(236, 156, "O(B·C) on GPU", 6.8)
        txt(236, 164.5, "1.67 GiB | 0 GB host", 6.8, True, "middle", TERRA_DEEP)
    wrap("gemm-b", "node", "novel", gemm_b, parent="on-gpu")
    node("gemm-b", "In-flight dual GEMM", role="novel", parent="on-gpu", symbol="strip split into two GEMM blocks")

    def ar_stream():
        line(78, 144, 100, 144, SLATE, 0.9, arrow="arrow")
        txt(90.5, 140.2, "stream", 6.8)
    wrap("stream", "edge", "data", ar_stream)
    edge("stream", "backbone-b", "folding-b", "stream")

    def ar_gemm():
        line(165, 144, 196, 144, SLATE, 0.9, arrow="arrow")
        txt(182, 140.2, "2D GEMM", 6.8)
    wrap("gemm", "edge", "data", ar_gemm)
    edge("gemm", "folding-b", "gemm-b", "2D GEMM")

    def fusion_b():
        rect(296, 113, 129, 55, "#EAF2F8", STEEL, 2.5, 0.7)
        txt(360, 121.5, "In-flight fusion", 6.8, True, "middle", STEEL)
        check_badge(407, 120.5, 5.0)
        line(296, 134, 305, 134, SLATE, 0.4)
        line(296, 143, 305, 143, SLATE, 0.4)
        txt(303, 131.6, "w₁", 6.8)
        txt(303, 140.6, "w₂", 6.8)
        put(f'<circle cx="{f(313.5)}" cy="{f(138.5)}" r="5.6" fill="{WHITE}" stroke="{STEEL}" stroke-width="0.6"/>')
        txt(313.5, 141, "Σ", 6.8, True, "middle", STEEL)
        line(319.1, 138.5, 324, 138.5, SLATE, 0.4)
        put(f'<polygon points="325,131.5 352,133.5 352,143.5 325,145.5" fill="{WHITE}" stroke="#6E93B5" stroke-width="0.5"/>')
        txt(338.5, 141.2, "argmax", 6.8)
        line(352, 138.5, 356.5, 138.5, SLATE, 0.4)
        for i, c in enumerate((STEEL_MID, TERRA, GREEN)):
            put(f'<circle cx="{f(361 + i * 5)}" cy="138.5" r="1.8" fill="{c}" stroke="none"/>')
        txt(369, 149.5, "uint8 (1 B)", 6.8)
        txt(360, 156.5, "41.59 s (-58.1%)", 7.4, True, "middle", STEEL)
        txt(360, 164.5, "312/312 @ 4 GiB", 6.8)
    wrap("fusion-b", "node", "novel", fusion_b, parent="panel-b")
    node("fusion-b", "In-flight fusion", role="novel", parent="panel-b", symbol="weighted adder and argmax")

    def ar_fuse():
        line(273, 138.5, 295, 138.5, STEEL, 0.5, arrow="arrow-steel")
        for i, c in enumerate((STEEL_MID, TERRA, GREEN)):
            put(f'<circle cx="{f(280 + i * 6)}" cy="{f(135.4)}" r="1.15" fill="{c}" stroke="none"/>')
        txt(284, 132, "fuse", 6.8)
    wrap("fuse", "edge", "data", ar_fuse)
    edge("fuse", "gemm-b", "fusion-b", "fuse")

    # ======================= KPI banner
    def kpi():
        rect(3, 180, 426, 19, MINT, TEAL, 8, 0.6)
        for x in (148, 237, 338):
            line(x, 184, x, 195, "#9CC9BE", 0.5)
        txt(77.5, 191.4, "Peak VRAM: 19.61 → 1.67 GiB (11.7×)", 7.4, True, "middle", TEAL_DEEP)
        txt(192.5, 191.4, "Host I/O: 336.3 → 0 GB", 7.4, True, "middle", TEAL_DEEP)
        txt(287.5, 191.4, "SC++ stream: 1.54× faster", 7.4, True, "middle", TEAL_DEEP)
        txt(383, 191.4, "Flips: 2 / 49.54M pts", 7.4, True, "middle", TEAL_DEEP)
    wrap("kpi-banner", "container", "novel", kpi)
    container("kpi-banner", "Key metrics", role="novel")

    put('</svg>')
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fig2.svg").write_text("\n".join(OUT), encoding="utf-8")

    spec = {
        "meta": {
            "id": "hcis-fig2", "title": "Native prototype plus SGCA versus FedFold-3D folding and streaming",
            "family": "ai", "venue": "icml", "kind": "architecture", "figure_kind": "comparison",
            "ai": {"kinds": ["side-by-side-contrast", "stage-pipeline"], "subfield": "science-engineering",
                   "arrangement": "bands", "grouping": ["framed-boxes", "tinted-regions"],
                   "samples": "none", "materials": ["schematic vector diagrams only"]},
            "column": "double", "width_pt": W, "max_height_pt": H, "template": "baseline-vs-ours",
            "direction": "left-right", "palette": "custom", "font": "inter", "language": "en", "version": 3,
            "caption_draft": "(a) Native prototype + SGCA: prototype tensor expansion on the GPU, host PCIe readback and the offline SGCA head. "
                             "(b) FedFold-3D: algebraic folding, chunked on-GPU dual-head streaming and in-flight fusion. "
                             "Peak VRAM 19.61 to 1.67 GiB, 336.3 GB host I/O removed, 58.1% lower latency.",
            "notes": "Richer redraw of the previous box-only Fig. 2 following the supplied reference; the top-panel red is deliberately desaturated (brick red).",
            "open_questions": [],
        },
        "containers": CONTAINERS,
        "nodes": NODES,
        "edges": EDGES,
        "lanes": [],
        "annotations": [
            {"id": "title-a", "text": "(a) Native prototype + SGCA", "anchor": "panel-a"},
            {"id": "title-b", "text": "(b) FedFold-3D", "anchor": "panel-b"},
        ],
        "legend": {"mode": "none"},
        "style_overrides": {
            "palette_roles": {"canvas": "#FFFFFF", "module": ICE, "module-alt": [BLUSH, TERRA_TINT],
                              "stroke": STEEL, "text": SLATE, "accent": TEAL},
            "font_size_pt": {"title": 8.2, "label": 6.8, "small": 6.8},
        },
        "notes": "All numbers match the manuscript Table 1 and Fig. 2 caption. Icons are schematic.",
    }
    (out_dir / "spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out_dir/'fig2.svg'}; nodes={len(NODES)} edges={len(EDGES)} bytes={(out_dir/'fig2.svg').stat().st_size}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1])
    build(ap.parse_args().out_dir)
