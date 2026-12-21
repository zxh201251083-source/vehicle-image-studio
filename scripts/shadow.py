"""Render or adapt transparent, black ground shadows. Coordinates use pixel edges.

Export template(view) as the starting point for an optional custom RGBA mask.
Keep its canvas, wheel anchors and side margins; only opacity is used. Bounding
boxes are half open. The caller composites the returned layer BELOW the vehicle.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image


def _spec(view):
    if view not in ("main", "side"):
        raise ValueError("view must be 'main' or 'side'")
    path = Path(__file__).resolve().parents[1] / "assets" / f"{view}-shadow.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _ground(x, points):
    """A smooth grade through all contacts; no hard corner at the middle tire."""
    px, py = points.T
    slopes = np.diff(py) / np.diff(px)
    if len(points) == 2:
        return py[0] + (x - px[0]) * slopes[0]
    a, b = slopes
    mid = 2 * a * b / (a + b) if a * b > 0 else 0.0
    # Cubic Hermite segments. Outside the tires continue along the end tangent.
    y = np.where(x < px[0], py[0] + a * (x - px[0]), py[-1] + b * (x - px[-1]))
    for i, (start, end) in enumerate(((a, mid), (mid, b))):
        dx = px[i + 1] - px[i]
        t = (x - px[i]) / dx
        bend = (1 - t) * (start - slopes[i]) - t * (end - slopes[i])
        line = py[i] + t * dx * slopes[i]
        y = np.where((t >= 0) & (t <= 1), line + t * (1 - t) * dx * bend, y)
    return y


def _black(alpha):
    layer = Image.new("RGBA", (alpha.shape[1], alpha.shape[0]))
    layer.putalpha(Image.fromarray(alpha))
    return layer


def _profile(x, knots):
    """Smooth cubic envelope; harmonic tangents prevent overshooting a peak."""
    table = np.asarray(knots, dtype=float)
    u, values = table[:, 0], table[:, 1:]
    du = np.diff(u)[:, None]
    slopes = np.diff(values, axis=0) / du
    a, b = slopes[:-1], slopes[1:]
    mid = np.divide(2*a*b, a+b, out=np.zeros_like(a), where=a*b > 0)
    m = np.vstack([slopes[0], mid, slopes[-1]])
    i = np.clip(np.searchsorted(u, x)-1, 0, len(u)-2)
    t = np.clip((x-u[i])[:, None] / du[i], 0, 1)
    curve = (1-t)*(m[i]-slopes[i]) - t*(m[i+1]-slopes[i])
    return (values[i] + t*du[i]*(slopes[i] + (1-t)*curve)).T


def template(view):
    """Project a tapered underbody, then deepen the tire contact patches."""
    spec = _spec(view)
    w, h = spec["canvas"]
    x = np.arange(w) + 0.5
    y = np.arange(h)[:, None] + 0.5 - _ground(x, np.array(spec["contacts"]))
    # Heights relative to the wheel line. Independent soft edges make the
    # far boundary diffuse while keeping the near rim tight on the ground.
    top, bottom, peak, far, near = _profile(x, spec["profile"])
    mask = peak / (1 + np.exp(np.clip((top-y)/far, -40, 40)))
    mask /= 1 + np.exp(np.clip((y-bottom)/near, -40, 40))
    # A superellipse keeps a dense center and rounds each end into the body.
    for cx, cy, rx, ry, strength, slope in spec["contacts_soft"]:
        radius = ((x-cx)/rx)**2 + ((y-cy-slope*(x-cx))/ry)**2
        contact = strength * np.exp(-0.48 * radius**2)
        mask += (1 - mask) * contact
    left, right = spec["extent"]
    fl, fr = spec["fade"]
    t = np.clip(np.minimum((x-left)/fl, (right-x)/fr), 0, 1)
    mask *= t*t*(3-2*t)
    if view == "side":
        # Keep a continuous, sub-visible feather at both mapping anchors.
        rim = np.clip(2*np.minimum(x-left, right-x), 0, 1)
        mask = np.maximum(mask, .015*rim*np.exp(-.5*((y+2)/1.25)**2))
    return _black(np.rint(255*mask).astype(np.uint8))


def _alpha(image, size, name):
    if not isinstance(image, Image.Image) or image.mode != "RGBA" or image.size != size:
        raise ValueError(f"{name} must be {size[0]}x{size[1]} RGBA")
    return np.asarray(image.getchannel("A"))


def _bounds(mask):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError("empty alpha mask")
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _warp(alpha, src, dst, width_ratio, extent, target):
    """One inverse map and one bilinear sample, including the gaps between tires."""
    h, w = alpha.shape
    x = np.arange(w) + 0.5
    if target is not None:
        # Side view: match both ends of the car as well as both tires.
        knots = [target[0], *dst[:, 0], target[1]]
        sx = np.interp(x, knots, [extent[0], *src[:, 0], extent[1]])
    else:
        # Main view: fit both wheel spans independently; overhangs follow body size.
        sx = np.interp(x, dst[:, 0], src[:, 0])
        sx += (x - np.clip(x, dst[0, 0], dst[-1, 0])) / width_ratio
    dy = np.arange(h)[:, None] + 0.5 - _ground(x, dst)
    sy = _ground(sx, src) + dy / width_ratio
    u = np.clip(sx - 0.5, 0, w - 1)
    v = np.clip(sy - 0.5, 0, h - 1)
    i, j = u.astype(int), v.astype(int)
    next_i, next_j = np.minimum(i + 1, w - 1), np.minimum(j + 1, h - 1)
    fx, fy = u - i, v - j
    upper = (1 - fx) * alpha[j, i] + fx * alpha[j, next_i]
    lower = (1 - fx) * alpha[next_j, i] + fx * alpha[next_j, next_i]
    out = np.rint((1 - fy) * upper + fy * lower).astype(np.uint8)
    out[(sy < 0) | (sy >= h) | (sx < 0) | (sx >= w)] = 0
    if target is not None:
        out[:, (x < target[0]) | (x >= target[1])] = 0
    return out


def _check(alpha, points, width, target):
    mask = alpha > 0
    left, top, right, bottom = _bounds(mask)
    if mask[[0, -1]][:, [0, -1]].any():
        raise ValueError("shadow corners must be transparent")
    if target is not None:
        if (left, right) != tuple(target) or abs(right - left - 250 * width / 249) > 1:
            raise ValueError("side shadow must run from tail - 2 to nose - 1")
    elif right - points[-1, 0] > 0.1 * width + 1:
        raise ValueError("shadow extends too far behind the last tire")

    # Require a single continuous vertical run per column, overlapping its
    # neighbor: this rejects floating fragments as well as full-width cuts.
    occupied = mask[:, left:right]
    runs = occupied[0] + (occupied[1:] & ~occupied[:-1]).sum(axis=0)
    if (runs != 1).any() or not (occupied[:, :-1] & occupied[:, 1:]).any(axis=0).all():
        raise ValueError("disconnected shadow")
    xs = np.arange(int(points[0, 0]), int(points[-1, 0]) + 1)
    rows = np.floor(_ground(xs + 0.5, points)).astype(int)
    if rows.min() < 0 or rows.max() + 1 >= alpha.shape[0]:
        raise ValueError("wheel contact outside canvas")
    band = np.maximum(alpha[rows, xs], alpha[rows + 1, xs])
    if band.min() < 8:
        raise ValueError("gap in ground shadow between wheels")
    contact_alpha = [int(band[int(x) - xs[0]]) for x in points[:, 0]]
    if min(contact_alpha) < 32:
        raise ValueError("shadow too faint at tire contact")
    return {"bounds": [left, top, right, bottom], "contact_alpha": contact_alpha,
            "min_bridge_alpha": int(band.min())}


def apply_shadow(view, vehicle, contacts, custom=None):
    """Return (shadow_only_rgba, JSON-safe report); inputs are never modified."""
    spec = _spec(view)
    size = tuple(spec["canvas"])
    body = _alpha(vehicle, size, "vehicle") >= 16
    left, top, right, bottom = _bounds(body)
    width = right - left
    src = np.asarray(spec["contacts"], dtype=float)
    try:
        dst = np.asarray(contacts, dtype=float)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("expected numeric [x, y] contact pairs") from exc
    if dst.shape != src.shape or not np.isfinite(dst).all():
        raise ValueError(f"expected {len(src)} finite [x, y] contacts")
    if np.any(np.diff(dst[:, 0]) < 1):
        raise ValueError("contacts must be in increasing x order")
    for x, y in dst:
        if not (left <= x < right and top <= y <= bottom and y < size[1] - 1):
            raise ValueError("contact outside vehicle or canvas")
        if not body[max(0, int(y)-3):int(y)+2, max(0, int(x)-2):int(x)+3].any():
            raise ValueError("contact does not touch vehicle")

    target = None
    if view == "side":
        target = (left - 2, right - 1)
        if target[0] < 0 or dst[-1, 0] >= target[1]:
            raise ValueError("insufficient margin for side shadow")
    master = template(view) if custom is None else custom
    alpha = _alpha(master, size, "shadow template")
    if custom is not None:
        _check(alpha, src, spec["reference_width"], spec["extent"] if target else None)
    result = _warp(alpha, src, dst, width / spec["reference_width"], spec["extent"], target)
    report = _check(result, dst, width, target)
    # Per-column thickness is independent of the camera's pitch. A tilted
    # ground line should not make the permitted local softness any wider.
    visible = result >= 26
    bounds = _bounds(visible)
    thick = int(visible.sum(axis=0).max())
    if custom is None:
        nominal = (49 if view == "main" else 11) * width / spec["reference_width"]
        if abs(thick - nominal) > max(2, nominal * .10):
            raise ValueError("shadow thickness outside calibrated range")
    report.update(visible_bounds_10pct=bounds, max_thickness_10pct=thick)
    report.update(view=view, custom=custom is not None, contacts=dst.tolist())
    return _black(result), report
