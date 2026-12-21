"""按人工标注修正近侧前、后轮。几何变换不识别车轮，也不判断透视是否正确。"""

import math

import numpy as np
from PIL import Image


def _number(n):
    return type(n) in (int, float) and (type(n) is int or math.isfinite(n))


def _validate_geometry(size, boxes, contacts):
    width, height = size
    if not isinstance(contacts, (list, tuple)) or len(contacts) != 3:
        raise ValueError("需按远侧前轮、近侧前轮、近侧后轮提供三个接地点")
    for p in contacts:
        if (not isinstance(p, (list, tuple)) or len(p) != 2 or not all(map(_number, p))
                or not (0 <= p[0] < width and 0 <= p[1] <= height)):
            raise ValueError("接地点必须为原图范围内的有限坐标")
    if not isinstance(boxes, list) or len(boxes) != 2:
        raise ValueError("需按近侧前轮、近侧后轮提供两个轮胎外框")
    for box, (x, y) in zip(boxes, contacts[1:]):
        if not isinstance(box, list) or len(box) != 4 or any(type(n) is not int for n in box):
            raise ValueError("轮胎外框必须是 [左, 上, 右, 下] 四个整数")
        left, top, right, bottom = box
        w, h = right - left, bottom - top
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("轮胎外框超出原图")
        if not (12 <= w <= 0.45 * width and 12 <= h <= 0.8 * height and 0.2 <= w/h <= 1.5):
            raise ValueError("轮胎外框尺寸或宽高比异常，请仅框选完整轮胎")
        if abs(x - (left + right)/2) > 0.25*w or abs(y - bottom) > max(2, 0.06*h):
            raise ValueError("轮胎外框底部与对应接地点不符，请核对前后轮顺序及坐标")
    a, b = boxes
    if max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3]):
        raise ValueError("前后轮外框不能重叠")


def _warp(patch, x, dx, weight, scale):
    """水平逆映射，中心轴不动。仅在水平方向采样，无纵向插值。"""
    source_x = np.clip(x + dx * (1/scale - 1) * weight, 0, patch.shape[1] - 1)
    lo = np.floor(source_x).astype(np.intp)
    hi = np.minimum(lo + 1, patch.shape[1] - 1)
    frac = (source_x - lo)[..., None]
    rows = np.arange(patch.shape[0])[:, None]
    a, b = patch[rows, lo], patch[rows, hi]
    # 不把抠图空洞的底色带入轮毂。
    valid = (a[..., 3] >= 250) & (b[..., 3] >= 250)
    # 单次四点三次插值保留细辐条；限制在相邻颜色间，避免高反差边缘过冲。
    # 外侧采样碰到镂空时只使用中心两点，禁止引入透明区的 RGB。
    left = patch[rows, np.maximum(lo-1, 0)]
    right = patch[rows, np.minimum(hi+1, patch.shape[1]-1)]
    f = frac.astype(np.float32)
    u, v = a[..., :3].astype(np.float32), b[..., :3].astype(np.float32)
    linear = u*(1-f) + v*f
    bend = (1-f)*(2*u - left[..., :3] - v) + f*(2*v - u - right[..., :3])
    cubic = linear + .5*f*(1-f)*bend
    cubic = np.clip(cubic, np.minimum(u,v), np.maximum(u,v))
    supported = (left[..., 3] >= 250) & (right[..., 3] >= 250)
    return np.where(supported[..., None], cubic, linear), valid


def _correct_patch(patch, box, contacts, scale, edit):
    h, w = patch.shape[:2]
    y, x = np.ogrid[:h, :w]
    dx, dy = x + 0.5 - w/2, y + 0.5 - h/2
    radius = np.hypot(dx / (w/2), dy / (h/2))
    # 保持内侧 60% 半径等比例，减轻辐条弯折；最外 10% 的胎壁完全锁定。
    u = np.clip((0.90 - radius) / (0.90 - 0.60), 0, 1)
    weight = u*u*(3 - 2*u)
    eligible = (weight > 0) & (patch[..., 3] >= 250)
    for cx, cy in contacts:
        eligible &= (x + box[0] - cx)**2 + (y + box[1] - cy)**2 > 4
    area = int(eligible.sum())
    if area < np.count_nonzero(weight > 0) / 3:
        raise ValueError("轮区有效像素过少，请检查轮框和透明度")

    rgb = patch[..., :3]
    if edit is None:
        colors, valid = _warp(patch, x, dx, weight, scale)
    else:
        mix = weight[..., None]
        colors = rgb * (1 - mix) + edit[..., :3] * mix
        valid = edit[..., 3] >= 250
    result = np.where((eligible & valid)[..., None], np.rint(colors), rgb).astype(np.uint8)
    delta = np.abs(result.astype(np.int16) - rgb)
    peak = delta.max(axis=2)
    count = int(np.count_nonzero((peak > 0) & eligible))
    substantial = int(np.count_nonzero((peak >= 3) & eligible))
    if substantial < max(4, 0.005 * area):
        raise ValueError("轮区没有实质变化：每轮至少 4 像素且占有效区 0.5%，单通道差值至少 3")
    return result, {
        "box": list(box),
        "scale_x": scale,
        "eligible_pixels": area,
        "changed_pixels": count,
        "changed_ratio": count / area,
        "substantial_pixels": substantial,
        "substantial_ratio": substantial / area,
        "mean_abs_delta": float(delta[eligible].mean()),
    }


def correct_wheels(original, settings, contacts, edited=None):
    """返回 (新 RGBA 图, 变化报告)，不读写文件。

    boxes 以原图像素标注，右、下边界不含。提供人工测量的两个 scale_x，
    或传入同尺寸 RGBA 修正图 edited（二选一）。比例小于 1 收窄，大于 1 加宽。
    报告仅验证局部性和像素变化，轮毂样式与透视须另行目检。
    """
    if not isinstance(original, Image.Image) or original.mode != "RGBA":
        raise ValueError("原图必须为 RGBA")
    if not isinstance(settings, dict):
        raise ValueError("车轮设置必须是对象")
    boxes = settings.get("boxes")
    _validate_geometry(original.size, boxes, contacts)
    if edited is None:
        scales = settings.get("scale_x")
        if "edited" in settings or not isinstance(scales, list) or len(scales) != 2:
            raise ValueError("请提供两个 scale_x 或一张已加载的修正图，二选一")
        if any(not _number(s) or not (0.8 <= s <= 0.99 or 1.01 <= s <= 1.2) for s in scales):
            raise ValueError("每轮 scale_x 需在 0.80–0.99 或 1.01–1.20 之间")
    else:
        if "scale_x" in settings:
            raise ValueError("修正图与 scale_x 不能同时使用")
        if not isinstance(edited, Image.Image) or edited.size != original.size or edited.mode != "RGBA":
            raise ValueError("修正图必须与原图同尺寸且为 RGBA")
        scales = [None, None]

    before = np.asarray(original)
    after = before.copy()
    report = {"method": "edited" if edited is not None else "scale_x"}
    for name, box, scale in zip(("front", "rear"), boxes, scales):
        left, top, right, bottom = box
        patch = before[top:bottom, left:right]
        edit = np.asarray(edited.crop(box)) if edited is not None else None
        try:
            rgb, stats = _correct_patch(patch, box, contacts, scale, edit)
        except ValueError as exc:
            wheel = "前轮" if name == "front" else "后轮"
            raise ValueError(f"{wheel}：{exc}") from exc
        after[top:bottom, left:right, :3] = rgb
        report[name] = stats
        report[name + "_changes"] = stats["changed_pixels"]

    total = int(np.count_nonzero(np.any(before != after, axis=2)))
    report["outside_changes"] = total - report["front_changes"] - report["rear_changes"]
    if report["outside_changes"] or not np.array_equal(before[..., 3], after[..., 3]):
        raise ValueError("轮区外像素或原图透明度发生变化")
    return Image.fromarray(after), report
