"""Editable, deterministic SVG point clouds of an axonometric room.

The public entry point is ``draw_scene``.  It returns an SVG group, not a
complete document, so it can be placed directly inside an existing SVG.
Coordinates are in the same units as the caller's rectangle.  A local random
number generator keeps output reproducible without changing global RNG state.
"""

import math
import random


# Every semantic class keeps its exact requested colour; per-point opacity and
# radius provide a little of the irregularity of a real point-cloud scan.
_SEMANTIC = {
    "floor": "#A6A7A5",
    "left_wall": "#9EA3A1",
    "left_accent": "#128F87",
    "window_frame": "#969D9C",
    "right_wall": "#AAA9A7",
    "panel": "#9460BD",
    "table": "#3E82D4",
    "chair": "#ED922C",
}
_RGB = {
    "floor": "#A9A49C",
    "left_wall": "#A3A9A5",
    "left_accent": "#83A39B",
    "window_frame": "#929994",
    "right_wall": "#B2AAA2",
    "panel": "#A69C93",
    "table": "#8D7C68",
    "chair": "#A27A58",
}


def _project(a, b, z):
    """Project a point in the room onto the unit drawing rectangle.

    a and b point outward from the back corner along the two walls; z is up.
    The reference uses a gentle, asymmetric axonometric projection.
    """
    return (0.42 - 0.40 * a + 0.56 * b,
            0.53 + 0.25 * a + 0.18 * b - 0.49 * z)


def _in_polygon(point, polygon):
    """Test a point against one of the convex projected furniture faces."""
    x, y = point
    positive = negative = False
    for index, (x1, y1) in enumerate(polygon):
        x2, y2 = polygon[(index + 1) % len(polygon)]
        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        positive |= cross > 1e-12
        negative |= cross < -1e-12
        if positive and negative:
            return False
    return True


def _fmt(number):
    # Scientific notation is legal in SVG and avoids rounding tiny circles to 0.
    return format(number, ".8g")


def draw_scene(x, y, w, h, mode="semantic", detail="full", seed=11):
    """Return an editable SVG ``<g>`` containing a point-cloud room.

    ``x, y, w, h`` define the available rectangle.  The room is aspect-fitted
    inside it with at least a 2% margin on every side.  ``mode`` is ``semantic``
    or ``rgb``; both use identical point positions for a given seed and detail.
    ``detail`` is ``full`` or ``small``; the latter is a reproducible subset of
    the former, with slightly larger points for small cards.  ``seed`` is passed
    to ``random.Random`` and does not affect the process-wide random state.

    A window is left as a transparent opening, so a white SVG background makes
    the two panes white.  Individual circles are editable, and named ``data-part``
    groups allow a caller to recolour or rearrange each part of the scene.
    """
    if mode not in ("semantic", "rgb"):
        raise ValueError("mode must be 'semantic' or 'rgb'")
    if detail not in ("full", "small"):
        raise ValueError("detail must be 'full' or 'small'")
    try:
        x, y, w, h = (float(value) for value in (x, y, w, h))
    except (TypeError, ValueError) as exc:
        raise ValueError("x, y, w and h must be finite numbers") from exc
    if not all(math.isfinite(value) for value in (x, y, w, h)) or w <= 0 or h <= 0:
        raise ValueError("x and y must be finite; w and h must be finite and positive")

    # Fit an approximately 1.8:1 scene without ever stretching the circles.
    scene_h = min(0.96 * h, 0.96 * w / 1.8)
    scene_w = 1.8 * scene_h
    left = x + (w - scene_w) / 2.0
    top = y + (h - scene_h) / 2.0
    rng = random.Random(seed)
    colors = _SEMANTIC if mode == "semantic" else _RGB
    groups = []

    # These are faces rather than filled polygons: they only suppress wall/floor
    # samples hidden behind foreground furniture.  Nothing non-vector is used.
    table_a0, table_a1, table_b0, table_b1, table_z = 0.29, 0.66, 0.23, 0.60, 0.31
    chair_a0, chair_a1, chair_b0, chair_b1, chair_z = 0.32, 0.54, 0.70, 0.89, 0.20
    table_face = [_project(table_a0, table_b0, table_z),
                  _project(table_a1, table_b0, table_z),
                  _project(table_a1, table_b1, table_z),
                  _project(table_a0, table_b1, table_z)]
    seat_face = [_project(chair_a0, chair_b0, chair_z),
                 _project(chair_a1, chair_b0, chair_z),
                 _project(chair_a1, chair_b1, chair_z),
                 _project(chair_a0, chair_b1, chair_z)]
    chair_back = [_project(chair_a0, chair_b1, chair_z),
                  _project(chair_a1, chair_b1, chair_z),
                  _project(chair_a1, chair_b1, 0.62),
                  _project(chair_a0, chair_b1, 0.62)]
    foreground_faces = (table_face, seat_face, chair_back)

    def hidden(point, faces=foreground_faces):
        return any(_in_polygon(point, face) for face in faces)

    def new_group(part, color_key):
        points = []
        groups.append((part, colors[color_key], points))
        return points

    def dot(points, point, weight=1.0, opacity=0.72):
        # Draw all random values before thinning, so small is a true subset.
        radius = scene_h * weight * (0.00385 + 0.00174 * rng.random())
        alpha = min(1.0, max(0.0, opacity * (0.96 + 0.30 * rng.random())))
        choice = rng.random()
        if detail == "small" and choice >= 0.32:
            return
        if detail == "small":
            radius *= 1.50
            alpha = min(1.0, alpha * 1.12)
        px, py = point
        points.append((left + px * scene_w, top + py * scene_h, radius, alpha))

    def surface(points, nu, nv, point_at, accept=None, density=0.91,
                weight=1.0, opacity=0.72):
        """Jittered stratified sampling keeps points fine but not mechanical."""
        for i in range(nu):
            for j in range(nv):
                u = (i + 0.12 + 0.76 * rng.random()) / nu
                v = (j + 0.12 + 0.76 * rng.random()) / nv
                if rng.random() > density:
                    continue
                point, coords = point_at(u, v)
                if accept is not None and not accept(point, coords):
                    continue
                dot(points, point, weight, opacity)

    def line(points, start, end, count, weight=1.0, opacity=0.75):
        for index in range(count):
            t = (index + 0.15 + 0.70 * rng.random()) / count
            point = (start[0] + t * (end[0] - start[0]),
                     start[1] + t * (end[1] - start[1]))
            dot(points, point, weight, opacity)

    # The floor is a loose scan, not a filled parallelogram.  Furniture faces
    # remove points behind them while the open space below the table stays airy.
    floor = new_group("floor", "floor")
    surface(floor, 39, 24,
            lambda u, v: (_project(u, v, 0), (u, v)),
            accept=lambda point, coords: not hidden(point),
            density=0.88, weight=1.04, opacity=0.62)

    left_wall = new_group("left-wall", "left_wall")
    left_accent = new_group("left-wall-accent", "left_accent")
    # Generate both categories in a single pass, so the boundary looks natural.
    for i in range(42):
        for j in range(27):
            a = (i + 0.12 + 0.76 * rng.random()) / 42
            z = (j + 0.12 + 0.76 * rng.random()) / 27
            if rng.random() > 0.91:
                continue
            # Two white panes and a narrow point-cloud mullion between them.
            in_window = 0.30 < a < 0.73 and 0.34 < z < 0.84
            if in_window and not (0.500 < a < 0.535):
                continue
            point = _project(a, 0, z)
            if hidden(point):
                continue
            accent = a > 0.74 or (a > 0.65 and z < 0.31)
            dot(left_accent if accent else left_wall, point,
                weight=1.08 if accent else 1.04,
                opacity=0.85 if accent else 0.69)

    window_frame = new_group("window-frame", "window_frame")
    for a in (0.30, 0.517, 0.73):
        line(window_frame, _project(a, 0, 0.34), _project(a, 0, 0.84), 20,
             weight=1.04, opacity=0.74)
    for z in (0.34, 0.84):
        line(window_frame, _project(0.30, 0, z), _project(0.73, 0, z), 24,
             weight=1.04, opacity=0.74)

    right_wall = new_group("right-wall", "right_wall")
    surface(right_wall, 47, 27,
            lambda u, v: (_project(0, u, v), (u, v)),
            accept=lambda point, coords: not hidden(point) and not
                (0.80 < coords[0] < 0.97 and 0.075 < coords[1] < 0.77),
            density=0.89, weight=1.04, opacity=0.64)

    # The panel sits just in front of the right wall and remains a point surface.
    panel = new_group("vertical-panel", "panel")
    surface(panel, 14, 23,
            lambda u, v: (_project(0.014, 0.805 + 0.16 * u, 0.08 + 0.68 * v), None),
            density=0.94, weight=1.10, opacity=0.84)

    table_legs = new_group("table-legs", "table")
    chair_occluders = (seat_face, chair_back)
    for a in (table_a0 + 0.015, table_a1 - 0.015):
        for b in (table_b0 + 0.015, table_b1 - 0.015):
            # Two narrow faces give each leg a point-cloud thickness.
            surface(table_legs, 3, 17,
                    lambda u, v, a=a, b=b: (
                        _project(a + 0.024 * (u - 0.5), b, table_z * v), None),
                    accept=lambda point, coords: not hidden(point, (table_face,) + chair_occluders),
                    density=0.91, weight=1.12, opacity=0.89)
            surface(table_legs, 2, 16,
                    lambda u, v, a=a, b=b: (
                        _project(a, b + 0.024 * (u - 0.5), table_z * v), None),
                    accept=lambda point, coords: not hidden(point, (table_face,) + chair_occluders),
                    density=0.90, weight=1.08, opacity=0.83)

    table_top = new_group("table-top", "table")
    surface(table_top, 28, 19,
            lambda u, v: (_project(table_a0 + (table_a1 - table_a0) * u,
                                   table_b0 + (table_b1 - table_b0) * v, table_z), None),
            accept=lambda point, coords: not hidden(point, chair_occluders),
            density=0.91, weight=1.12, opacity=0.85)
    for start, end in zip(table_face, table_face[1:] + table_face[:1]):
        line(table_top, start, end, 24, weight=1.10, opacity=0.87)

    chair_legs = new_group("chair-legs", "chair")
    for a in (chair_a0 + 0.012, chair_a1 - 0.012):
        for b in (chair_b0 + 0.012, chair_b1 - 0.012):
            surface(chair_legs, 3, 13,
                    lambda u, v, a=a, b=b: (
                        _project(a + 0.018 * (u - 0.5), b, chair_z * v), None),
                    density=0.92, weight=1.12, opacity=0.90)

    back = new_group("chair-back", "chair")
    surface(back, 15, 19,
            lambda u, v: (_project(chair_a0 + (chair_a1 - chair_a0) * u,
                                   chair_b1, chair_z + 0.42 * v), None),
            density=0.91, weight=1.10, opacity=0.86)
    for start, end in zip(chair_back, chair_back[1:] + chair_back[:1]):
        line(back, start, end, 16, weight=1.11, opacity=0.87)

    seat = new_group("chair-seat", "chair")
    surface(seat, 16, 13,
            lambda u, v: (_project(chair_a0 + (chair_a1 - chair_a0) * u,
                                   chair_b0 + (chair_b1 - chair_b0) * v, chair_z), None),
            density=0.91, weight=1.12, opacity=0.89)
    for start, end in zip(seat_face, seat_face[1:] + seat_face[:1]):
        line(seat, start, end, 14, weight=1.12, opacity=0.90)

    result = ['<g data-scene="point-cloud" data-mode="%s" data-detail="%s">' % (mode, detail)]
    for part, color, points in groups:
        result.append('<g data-part="%s" fill="%s">' % (part, color))
        result.extend('<circle cx="%s" cy="%s" r="%s" fill-opacity="%s"/>' %
                      (_fmt(px), _fmt(py), _fmt(radius), _fmt(alpha))
                      for px, py, radius, alpha in points)
        result.append('</g>')
    result.append('</g>')
    return "\n".join(result)
