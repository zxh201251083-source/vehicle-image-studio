"""依据车身上的四条可见边定位旧牌，返回独立 RGBA 图层与量测数据。"""

import numpy as np
from PIL import Image


_SIZE = (720, 420)
_STEP = 0.125
_AA = 8
_GUARD = 1.125
_UNIT = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])


class _MissingEdge(ValueError):
    """普通采样缺失；几何或残差失败不能转入低反差复测。"""


def _quad(value):
    try:
        q = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("请提供四个 [x, y] 角点") from exc
    if q.shape != (4, 2) or not np.isfinite(q).all() or (q < 0).any() or (q > _SIZE).any():
        raise ValueError("车牌角点必须位于画布内")
    dx, dy = (np.roll(q, -1, axis=0) - q).T
    turns = dx * np.roll(dy, -1) - dy * np.roll(dx, -1)
    if not (dx[0] > 0 > dx[2] and dy[1] > 0 > dy[3] and
            dx[0] - dx[2] > abs(dy[0] - dy[2]) and (turns > 0).all()):
        raise ValueError("按左上、右上、右下、左下给出凸四边形")
    if (turns / np.hypot(dx, dy)).min() < 5:
        raise ValueError("车牌边过短或角点过于接近共线")
    return q


def _bilinear(pixels, x, y):
    """使用像素边界坐标；左上像素中心为 (0.5, 0.5)。"""
    x = np.clip(x - .5, 0, pixels.shape[1] - 1)
    y = np.clip(y - .5, 0, pixels.shape[0] - 1)
    i, j = x.astype(int), y.astype(int)
    k = np.minimum(i + 1, pixels.shape[1] - 1)
    l = np.minimum(j + 1, pixels.shape[0] - 1)
    fx, fy = (x - i)[..., None], (y - j)[..., None]
    top = pixels[j, i] * (1 - fx) + pixels[j, k] * fx
    bottom = pixels[l, i] * (1 - fx) + pixels[l, k] * fx
    return top * (1 - fy) + bottom * fy


def _scan(pixels, start, end, radius, *, linear=False):
    """沿法向扫描，保留各剖面最多三个彼此分开的局部色差峰。"""
    length = np.linalg.norm(end - start)
    tangent = (end - start) / length
    normal = np.array([-tangent[1], tangent[0]])
    center = (start + end) / 2
    span = length / 2 - min(6, length * .18)
    along = np.linspace(-span, span, int(np.clip(length / 2, 9, 36)))
    offsets = np.arange(-radius - 1, radius + 1 + _STEP, _STEP)
    xy = center + along[:, None, None] * tangent + offsets[:, None] * normal
    rgba = _bilinear(pixels, xy[..., 0], xy[..., 1])
    if linear:
        # 仅重测亮部剖面，不调整输入图、Alpha 或输出的牌面颜色。
        rgb = rgba[..., :3] / 255
        rgba[..., :3] = 255 * np.where(rgb <= .04045, rgb / 12.92,
                                      ((rgb + .055) / 1.055) ** 2.4)
    # 宽窗口测量两侧色差，窄窗口将平台状响应的峰定位在交界线上。
    diff = rgba[:, 16:, :3] - rgba[:, :-16, :3]
    contrast = np.abs(diff).max(axis=2)
    sharpness = np.abs(rgba[:, 12:-4, :3] - rgba[:, 4:-12, :3]).max(axis=2)
    solid = np.minimum(rgba[:, 16:, 3], rgba[:, :-16, 3]) >= 240
    score = np.where(solid & (contrast >= 12), sharpness + contrast * .5, 0)
    peaks = np.zeros_like(score)
    peaks[:, 1:-1] = np.where(
        (score[:, 1:-1] >= score[:, 2:]) & (score[:, 1:-1] > score[:, :-2]),
        score[:, 1:-1], 0)
    grid = offsets[8:-8]
    rows = np.arange(len(along))
    positions, strengths, colors = [], [], []
    for _ in range(3):
        index = peaks.argmax(axis=1)
        distance = np.abs(grid - grid[index, None])
        weights = score * (distance <= 1)
        position = (weights @ grid) / np.maximum(weights.sum(axis=1), 1)
        positions.append(np.round(position / _STEP) * _STEP)
        strengths.append(peaks[rows, index])
        colors.append(diff[rows, index])
        peaks[distance < 1.5] = 0
    return (center, tangent, normal, along, np.stack(positions, axis=1),
            np.stack(strengths, axis=1), np.stack(colors, axis=1))


def _line(pixels, a, b, refine, *, linear=False):
    """用两端剖面产生候选直线，再用覆盖各段的同向色差证据最小二乘精拟合。"""
    center, tangent, normal, t, offset, strength, color = _scan(
        pixels, a, b, 2 if refine else 9, linear=linear)
    valid = strength > 0
    first, left = np.nonzero(valid & (t[:, None] < t[0] / 3))
    last, right = np.nonzero(valid & (t[:, None] > t[-1] / 3))
    if not first.size or not last.size:
        raise _MissingEdge("牌边两端缺少有效色差证据")
    # 同一剖面无论有多少候选，最多给一票。距离较近且连续的峰优先。
    start = offset[first, left, None]
    slopes = (offset[last, right] - start) / (t[last] - t[first, None])
    intercepts = start - slopes * t[first, None]
    pred = intercepts[..., None] + slopes[..., None] * t
    error = np.abs(pred[..., None] - offset)
    confidence = np.minimum(strength / 100, 1)
    votes = np.where(valid & (error <= 1), 1 + confidence * .35 - error * .35, 0)
    merit = votes.max(axis=-1).mean(axis=-1) - .025 * np.abs(intercepts)
    best = np.unravel_index(merit.argmax(), merit.shape)
    line = pred[best]
    rows = np.arange(len(t))
    for _ in range(3):
        distance = np.where(valid, np.abs(offset - line[:, None]), np.inf)
        picks = distance.argmin(axis=1)
        observed = offset[rows, picks]
        use = distance[rows, picks] <= 1.125
        if use.sum() < len(t) * (.75 if refine else .6):
            raise _MissingEdge("可见牌边不足，无法可靠定位")
        x, y = t[use], observed[use]
        slope, bias = np.polyfit(x, y, 1)
        line = slope * t + bias
    vector = normal - slope * tangent
    length = np.linalg.norm(vector)
    residual = np.abs(line[use] - y) / length
    colors = color[rows, picks][use]
    if refine:
        if residual.max() > 1 or residual.mean() > .50:
            raise ValueError("牌边像素残差超限")
        if np.linalg.norm((colors / np.linalg.norm(colors, axis=1)[:, None]).mean(axis=0)) < .55:
            raise ValueError("牌边色差方向不一致")
    return vector / length, (center @ vector + bias) / length, {
        "contrast_space": "linear-srgb" if linear else "srgb",
        "samples": int(use.sum()),
        "profiles": len(t),
        "contrast": float(np.abs(colors).max(axis=1).min()),
        "mean_residual_px": float(residual.mean()),
        "max_residual_px": float(residual.max()),
    }


def _verify_bright_edge(pixels, a, b, record):
    """在原始 sRGB 剖面独立确认暗亮阶跃；拒绝斜坡、相邻边线和弱证据。"""
    center, tangent, normal, t, offset, strength, _ = _scan(
        pixels, a, b, 5, linear=True)
    parallel = np.any((strength > 0) & (np.abs(offset) > 1.5), axis=1)
    if (parallel.mean() >= .5 or record["samples"] < .9 * record["profiles"]
            or record["mean_residual_px"] > .25):
        raise ValueError("浅色牌边证据不足或存在平行干扰，请重标或换素材")
    points = center + t[:, None, None] * tangent + np.array([-3, -1, 1, 3])[:, None] * normal
    rgba = _bilinear(pixels, points[..., 0], points[..., 1])
    rgb = rgba[..., :3]
    delta = rgb[:, 2] - rgb[:, 1]
    signal = np.linalg.norm(delta, axis=1)
    drift = np.linalg.norm(rgb[:, 3] - rgb[:, 0], axis=1)
    direction = min(1., np.linalg.norm(np.mean(delta / np.maximum(1, signal[:, None]), axis=0)))
    valid = ((signal >= 12) & (signal >= .65 * drift)
             & (rgb.min(axis=(1, 2)) >= 180) & (rgba[..., 3].min(axis=1) >= 240))
    if valid.mean() < .85 or direction < .90:
        raise ValueError("原始亮部剖面未能确认浅色牌边")
    record.update(raw_min_channel_contrast=float(np.abs(delta).max(axis=1).min()),
                  raw_rgb_support=float(valid.mean()), raw_direction=float(direction))


def _check_competing_edge(pixels, rough, fitted, i):
    """防止大窗口落在保险杠强边上，却跳过原标注附近的浅色牌边。"""
    a, b = rough[i], rough[(i+1) % 4]
    tangent = (b-a)/np.linalg.norm(b-a)
    normal = np.array([-tangent[1], tangent[0]])
    shift = (fitted[[i, (i+1) % 4]] - [a, b]) @ normal
    if abs(shift.mean()) <= 2:
        return
    try:
        n, distance, record = _line(pixels, a, b, True, linear=True)
    except ValueError:
        return
    if (record["samples"] < .9 * record["profiles"]
            or record["mean_residual_px"] > .25):
        return
    candidate = np.array([a, b])
    candidate += (distance - candidate @ n)[:, None] * n
    if np.min(np.abs(fitted[[i, (i+1) % 4]] @ n - distance)) <= 1.5:
        return
    # 独立复测近边，不能把搜索到的远边作为支持近边的色差信号。
    xy = candidate[0] + np.linspace(.2, .8, 13)[:, None]*(candidate[1]-candidate[0])
    points = xy[:, None] + np.array([-1., 1.])[:, None]*n
    pairs = _bilinear(pixels, points[..., 0], points[..., 1])
    delta = pairs[:, 1, :3] - pairs[:, 0, :3]
    solid = pairs[..., 3].min(axis=1) >= 240
    bright = pairs[..., :3].min(axis=(1, 2)) >= 180
    if (solid & bright & (np.linalg.norm(delta, axis=1) >= 12)).mean() >= .85:
        raise ValueError("粗标附近另有浅色平行边，无法确定牌面边界，请重标或换素材")


def _fit(pixels, rough, *, weak=None):
    """普通四边拟合；缺票时至多重试一次，对缺票的单边启用亮部测量。"""
    q = rough
    for refine in (False, True):
        lines = []
        for i, a in enumerate(q):
            try:
                # 补测仅限粗标精确的四边；避免被更远、更亮的保险杠或饰条吸附。
                lines.append(_line(pixels, a, q[(i + 1) % 4], refine or weak is not None,
                                   linear=i == weak))
            except _MissingEdge as error:
                if weak is not None:
                    raise ValueError("仅支持一条弱边，请确认牌面四角或换素材") from error
                return _fit(pixels, rough, weak=i)
        normals, distances, records = zip(*lines)
        corners = []
        for i in range(4):
            mat = np.array([normals[i - 1], normals[i]])
            if abs(np.linalg.det(mat)) < .25:
                raise ValueError("相邻牌边交点不稳定")
            corners.append(np.linalg.solve(mat, [distances[i - 1], distances[i]]))
        q = _quad(corners)
        shift = float(np.linalg.norm(q - rough, axis=1).max())
        if weak is not None and shift > 2:
            raise ValueError("浅色牌角点移动超过 2 像素，请重标旧牌")
        if shift > 8:
            raise ValueError("角点移动超过 8 像素，请重标旧牌")
    if weak is not None:
        _verify_bright_edge(pixels, q[weak], q[(weak+1) % 4], records[weak])
    elif shift > 2:
        for i in range(4):
            _check_competing_edge(pixels, rough, q, i)
    return q, shift, list(records)


def _homography(quad):
    # 单位正视矩形的原点在中心。之后只改变正视空间的边界，不另拟合外圈。
    rows = []
    for (u, v), (x, y) in zip(_UNIT, quad):
        rows.extend([[u, v, 1, 0, 0, 0, -u*x, -v*x],
                     [0, 0, 0, u, v, 1, -u*y, -v*y]])
    try:
        h = np.append(np.linalg.solve(rows, quad.ravel()), 1).reshape(3, 3)
        return h, np.linalg.inv(h)
    except np.linalg.LinAlgError as exc:
        raise ValueError("无法解算车牌透视") from exc


def _project(h, points):
    mapped = points @ h[:, :2].T + h[:, 2]
    if not np.isfinite(mapped).all() or (mapped[..., 2] <= 1e-7).any():
        raise ValueError("牌面越过透视消失线")
    return mapped[..., :2] / mapped[..., 2, None]


def _dimensions(quad):
    lengths = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
    return (lengths[0] + lengths[2]) / 2, (lengths[1] + lengths[3]) / 2


def _expand(h, goal):
    # 遇到明显近大远小的旧牌，正视平面缩放倍数与图上实测宽度并不成正比。
    low = high = 1.
    for _ in range(30):
        high *= 1.15
        if _dimensions(_project(h, _UNIT * high))[0] >= goal:
            break
    else:
        raise ValueError("旧牌尺寸异常")
    for _ in range(28):
        mid = (low + high) / 2
        if _dimensions(_project(h, _UNIT * mid))[0] < goal:
            low = mid
        else:
            high = mid
    return high, _quad(_project(h, _UNIT * high))


def _contour(uv, dims, scale):
    """正视空间的微圆角白色轮廓；负值表示落在遮盖内。"""
    radius = min(4.5, min(dims) * scale * .16)
    outside = np.maximum((np.abs(uv) - scale / 2) * dims + radius, 0)
    return np.hypot(outside[..., 0], outside[..., 1]) - radius, float(radius)


def _cover(forward, inverse, old, dims, goal):
    # 栅格化旧牌的角可能比拟合直线突出半像素以上。保护四角周围的
    # 1.125px 邻域；凸轮廓包住所有端点即包住它们之间的整条边。
    scale, quad = _expand(forward, goal)
    guard = _project(inverse, old[:, None, :] + _UNIT * (2 * _GUARD))
    for _ in range(40):
        distances, _ = _contour(guard, dims, scale)
        if distances.max() <= -.5 / _AA:
            return scale, quad
        scale += .005
        quad = _quad(_project(forward, _UNIT * scale))
    raise ValueError("安全遮盖所需范围过大，请核对车牌角点")


def _artwork(artwork, mode):
    aspect = 3.
    if mode not in ("blank", "custom", "logo"):
        raise ValueError("牌面模式只能为 blank、custom 或 logo")
    if mode == "blank":
        if artwork is not None:
            raise ValueError("空白牌不需要素材")
        return None, None, aspect
    if not isinstance(artwork, Image.Image) or not 0 < artwork.width * artwork.height <= 10_000_000:
        raise ValueError("需要非空且不超过一千万像素的正视素材")
    face = Image.new("RGBA", artwork.size, "white")
    face.alpha_composite(artwork.convert("RGBA"))
    rgb = np.asarray(face.convert("RGB"))
    ink = np.any(rgb < 255, axis=2)
    if mode == "custom":
        # 不允许将带框的装饰牌直接套进白底。四周均须有留白。
        h, w = ink.shape
        px, py = max(1, round(w * .025)), max(1, round(h * .025))
        if (ink[:py].any() or ink[-py:].any() or ink[:, :px].any() or ink[:, -px:].any()
                or ink.mean(axis=0).max() > .85 or ink.mean(axis=1).max() > .90):
            raise ValueError("自定义牌面的四边必须纯白，不得带边框或装饰线")
        return rgb, np.ones(2), w / h
    if not ink.any():
        raise ValueError("标志在白底上不可见")
    rows = np.flatnonzero(ink.any(axis=1))
    cols = np.flatnonzero(ink.any(axis=0))
    rgb = rgb[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    # 标志在正视平面等比居中，限制宽高并留出白边。
    ratio = rgb.shape[1] / rgb.shape[0] / aspect
    fraction = min(.8 / ratio, .72)
    return rgb, np.array([ratio * fraction, fraction]), aspect


def _edge_check(alpha, quad):
    """在成品的四条直边上复测 50% 覆盖等值线，而非仅验证矩阵自洽。"""
    errors = []
    for a, b in zip(quad, np.roll(quad, -1, axis=0)):
        dx, dy = (b - a) / np.linalg.norm(b - a)
        normal = np.array([-dy, dx])
        starts = a + np.linspace(.22, .78, 11)[:, None] * (b - a)
        shifts = np.arange(-1, 1 + _STEP, _STEP)
        samples = starts[:, None] + shifts[:, None] * normal
        ramp = _bilinear(alpha[..., None], samples[..., 0], samples[..., 1])[..., 0]
        if (ramp[:, 0] >= 127.5).any() or (ramp[:, -1] <= 127.5).any():
            raise ValueError("投影边缘无法复测")
        index = np.argmax(ramp >= 127.5, axis=1)
        row = np.arange(len(index))
        lo, hi = ramp[row, index-1], ramp[row, index]
        errors.append(float(np.max(np.abs(shifts[index-1] + _STEP * (127.5 - lo) / (hi - lo)))))
    if max(errors) > .25:
        raise ValueError("实测牌面边缘偏差超过 0.25 像素")
    return errors


def _render(box, inv, dims, face_scale, cover_scale, art, fraction):
    """仅在局部目标区域采样。全部颜色与遮盖轮廓共享同一逆映射。"""
    l, t, r, b = box
    w, h = r - l, b - t
    if w * h > 32_000:
        raise ValueError("投影区域过大，请检查车牌位置")
    # 每个子格取一个样本，固定分层采样序列，避免规则栅格与水平边缘锁相。
    gen = np.random.default_rng(0)
    shape = (h * _AA, w * _AA)
    x = l + (np.arange(shape[1]) + gen.random(shape)) / _AA
    y = t + (np.arange(shape[0])[:, None] + gen.random(shape)) / _AA
    uv = _project(inv, np.stack((x, y), axis=-1))
    distance, radius = _contour(uv, dims, cover_scale)
    coverage = np.clip(.5 - distance * _AA, 0, 1)
    rgba = np.full((*shape, 4), 255, dtype=np.uint8)
    if art is not None:
        coords = uv / (fraction * face_scale) + .5
        inside = ((coords >= 0) & (coords < 1)).all(axis=-1)
        sx, sy = coords[inside].T
        rgba[inside, :3] = np.rint(_bilinear(art, sx * art.shape[1], sy * art.shape[0]))
    rgba[..., 3] = np.rint(coverage * 255)
    # RGBa 表示预乘颜色。只回采一次；局部取值范围限制抑制 Lanczos 边缘振铃。
    small = Image.fromarray(rgba).convert("RGBa").resize((w, h), Image.Resampling.LANCZOS)
    result = np.array(small.convert("RGBA"))
    block = rgba[..., 3].reshape(h, _AA, w, _AA)
    result[..., 3] = np.clip(result[..., 3], block.min(axis=(1, 3)), block.max(axis=(1, 3)))
    result[result[..., 3] == 0] = 0
    return result, float(radius)


def apply_plate(fitted, rough, artwork=None, mode="blank"):
    """返回 (720×420 透明底车牌图层, JSON 量测字典)。不改动传入图像。

    fitted 是最终画布上的 RGBA 车辆，rough 为该画布左上、右上、右下、
    左下四个粗标点。按像素边界坐标计量，实际角点由车身图中的四边拟合。
    blank 不传素材；logo 等比居中；custom 使用完整、无装饰、四周纯白的牌面。
    """
    if not isinstance(fitted, Image.Image) or fitted.mode != "RGBA" or fitted.size != _SIZE:
        raise ValueError("需要 720×420 RGBA 车辆图")
    rough = _quad(rough)
    pixels = np.asarray(fitted)
    body = pixels[..., 3] >= 240
    columns = np.flatnonzero(body.any(axis=0))
    if not columns.size:
        raise ValueError("未找到实心车身")
    car_width = int(columns[-1] - columns[0] + 1)
    old, shift, edges = _fit(pixels, rough)
    dims = _dimensions(old)
    old_width = float(dims[0])
    art, fraction, aspect = _artwork(artwork, mode)
    forward, inverse = _homography(old)
    target = max(np.clip(car_width * .141, 72, 94), old_width * 1.04)
    face_scale, plate = _expand(forward, target)
    width = float(_dimensions(plate)[0])
    flat_size = np.array([old_width, old_width / aspect])
    cover_scale, cover = _cover(forward, inverse, old, flat_size,
                                max(old_width * 1.10, width * 1.02))
    lower = np.maximum(np.floor(cover.min(axis=0)) - 3, 0)
    upper = np.minimum(np.ceil(cover.max(axis=0)) + 3, _SIZE)
    box = [int(x) for x in (*lower, *upper)]
    tile, radius = _render(box, inverse, flat_size, face_scale, cover_scale, art, fraction)
    l, t, r, b = box
    alpha = tile[..., 3]
    if ((alpha > 0) & ~body[t:b, l:r]).any():
        raise ValueError("牌面超出实心车身")
    y, x = np.mgrid[t:b, l:r]
    centers = np.stack([x, y], axis=-1) + .5
    core = (np.abs(_project(inverse, centers)) <= .5).all(axis=2)
    missed = int((core & (alpha != 255)).sum())
    if missed or not core.any():
        raise ValueError("旧牌未被完全覆盖，请检查牌位与透视")
    errors = _edge_check(alpha, cover - lower)
    partial = alpha[(alpha > 0) & (alpha < 255)]
    levels = len(np.unique(partial))
    if len(partial) < 100 or levels < 32:
        raise ValueError(f"边缘抗锯齿不足：{len(partial)} 个半透明像素，{levels} 级")
    overlay = Image.new("RGBA", _SIZE)
    overlay.paste(Image.fromarray(tile), (l, t))
    round_trip = _project(forward, _project(inverse, cover))
    return overlay, {
        "mode": mode,
        "rough_quad": rough.tolist(),
        "fitted_quad": old.tolist(),
        "plate_quad": plate.tolist(),
        "cover_quad": cover.tolist(),
        "bbox": list(overlay.getbbox()),
        "car_width_px": car_width,
        "old_width_px": old_width,
        "plate_width_px": width,
        "cover_width_px": float(_dimensions(cover)[0]),
        "max_corner_shift_px": shift,
        "edge_step_px": _STEP,
        "edges": edges,
        "homography": forward.tolist(),
        "face_scale": float(face_scale),
        "cover_scale": float(cover_scale),
        "face_aspect_ratio": aspect,
        "artwork_fraction": None if fraction is None else fraction.tolist(),
        "corner_radius_px": radius,
        "corner_guard_px": _GUARD,
        "projection_error_px": max(errors),
        "edge_projection_errors_px": errors,
        "roundtrip_error_px": float(np.linalg.norm(round_trip - cover, axis=1).max()),
        "core_pixels": int(core.sum()),
        "uncovered_core_pixels": missed,
        "supersampling": _AA,
        "partial_alpha_pixels": len(partial),
        "partial_alpha_levels": levels,
    }
