"""双视图生产：预检、几何校准、装配、独立复验。所有输出使用新目录。"""
import argparse
import hashlib
import io
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from . import plate, shadow, wheels
else:
    import plate, shadow, wheels


ASSETS = Path(__file__).resolve().parents[1] / "assets"
SIZES = {"main": (720, 420), "side": (267, 120)}
TARGETS = {"main": (28, 7, 693, 367), "side": (9, 0, 258, 101)}
GEOMETRY = (
    "主图向左且前脸露出正确", "主图侧面露出正确", "机位与俯仰", "车尾高度",
    "两轮透视统一", "车型身份保持", "前轮椭圆", "后轮椭圆", "胎面可见量",
    "轮毂样式", "轮心与接地点", "轮眉与离地间隙", "侧图向右且严格正侧",
)
FINAL = (
    "完整年款车型配置", "前脸和灯组", "车侧和门数", "标识和饰件", "轮毂",
    "整车比例", "主图颜色", "侧图颜色", "双图同款", "车窗玻璃和内饰",
    "深浅底边缘", "角度及车轮复查", "牌位透视覆盖与边缘或明确无牌",
    "主图三点连续贴影", "侧图贴轮及总长",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, data):
    with path.open("xb") as output:
        output.write(encode(data))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def preflight():
    from importlib.util import find_spec
    check(find_spec("openpyxl") is not None, "请按 requirements.txt 安装表格依赖")
    table = read(ASSETS / "manifest.json")
    check(set(table) == {v+s for v in SIZES for s in (".png", ".svg", "-shadow.json")},
          "标定资源目录不完整")
    for name, expected in table.items():
        check(sha((ASSETS/name).read_bytes()) == expected, "标定资源变化：" + name)
    for view, size in SIZES.items():
        with Image.open(ASSETS/(view+".png")) as pic:
            check(pic.size == size and pic.mode == "RGBA", "标定图规格不符")
            shadow.apply_shadow(view, pic, read(ASSETS/(view+"-shadow.json"))["contacts"])
    return table


def load_png(root, name, records, key, artwork=False):
    check(isinstance(name, str) and name and not Path(name).is_absolute(), "请用相对路径")
    path = (root / name).resolve(strict=True)
    check(path.is_relative_to(root) and path.suffix.lower() == ".png", "仅可引用本任务目录内 PNG")
    data = path.read_bytes()
    records[key] = sha(data)
    with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
        check(image.width*image.height <= 16_000_000 and not image.is_animated,
              "仅支持 1600 万像素以内的静态 PNG")
        check(artwork or image.mode == "RGBA", "车辆、轮区和阴影须为 RGBA")
        return image.convert("RGBA")


def check_alpha(image):
    a = np.asarray(image.getchannel("A"))
    check(a.max() >= 240 and not a[[0,-1]][:, [0,-1]].any(), "缺少实体或画布四角非透明")
    check((a == 0).mean() > .03, "透明区域不足，请检查背景")
    return {"transparent": int((a == 0).sum()), "partial": int(((a > 0) & (a < 255)).sum())}


def _level_side(vehicle, box, points, scale_y):
    """仅修正侧图轻微横滚；在原分辨率旋转整车，轮底坐标跟随同一变换。"""
    dx, dy = points[1] - points[0]
    angle = np.arctan2(dy, dx)
    degrees = float(np.degrees(angle))
    check(abs(degrees) <= 1.5, "侧图倾斜超过 1.5°，请复核胎底或更换正侧图")
    if abs(dy * scale_y) <= .5:
        return vehicle, points, 0.

    # 车体外保留透明采样区。expand 使车顶和两端不会被旋转裁掉。
    l, t, r, b = box
    tile = vehicle.crop((l-2, t-2, r+2, b+2))
    leveled = tile.rotate(degrees, resample=Image.Resampling.BICUBIC, expand=True)
    c, s = np.cos(angle), np.sin(angle)
    centered = points - [l-2, t-2] - np.array(tile.size) / 2
    corrected = centered @ [[c, -s], [s, c]] + np.array(leveled.size) / 2
    return leveled, corrected, degrees


def fit(view, vehicle, raw_points, *, level_info=None):
    check_alpha(vehicle)
    a = np.asarray(vehicle.getchannel("A"))
    box = vehicle.getchannel("A").getbbox()
    l, t, r, b = box
    p = np.asarray(raw_points, dtype=float)
    count = 3 if view == "main" else 2
    check(p.shape == (count, 2) and np.isfinite(p).all() and
          np.all(np.diff(p[:, 0]) > 0), "接地点须从左到右逐个测量")
    for x, y in p:
        check(l < x < r and t + .6*(b-t) < y <= b, "接地点不在车身下缘")
        rows = np.flatnonzero(a[:,int(x)] >= 100)
        check(rows.size and abs(rows[-1]+1-y) <= max(2, .012*(b-t)), "接地点偏离胎底")
    left, top, right, bottom = TARGETS[view]
    scale = min((right-left)/(r-l), (bottom-top)/(b-t))
    if view == "side":
        check((r-l)*scale > .36*SIZES[view][0] and (b-t)*scale > .2*SIZES[view][1],
              "素材比例异常")
        vehicle, p, degrees = _level_side(vehicle, box, p, round((b-t)*scale)/(b-t))
        if level_info is not None:
            level_info["rotation_ccw_deg"] = degrees
        box = vehicle.getchannel("A").getbbox()
        l, t, r, b = box
        scale = min((right-left)/(r-l), (bottom-top)/(b-t))
    w, h = round((r-l)*scale), round((b-t)*scale)
    # 高车优先保留车顶留白，取最近的偶数宽度，左右边距各占整数像素。
    if view == "main" and w < right-left:
        w = 2 * round((r-l)*scale / 2)
    check(w > .36*SIZES[view][0] and h > .2*SIZES[view][1], "素材比例异常")
    x0, y0 = (left + right - w)//2, bottom - h
    pts = (p - [l,t]) * [w/(r-l), h/(b-t)] + [x0,y0]
    # 只排除明显不合格的角度，不能从接地点反推灯组或相机位置。
    if view == "side":
        check(abs(pts[0,1]-pts[1,1]) <= .5 + 1e-9, "正侧图前后轮未放平")
    else:
        check(-.015 <= (pts[1,1]-pts[0,1])/w <= .06 and
              -.005 <= (pts[1,1]-pts[2,1])/w <= .082,
              "主图俯仰过大，请对照标定图调整机位")
    canvas = Image.new("RGBA", SIZES[view])
    canvas.paste(vehicle.crop(box).resize((w,h),Image.Resampling.LANCZOS), (x0,y0))
    return canvas, pts.tolist()


def sheet(images):
    gap = 8
    rgb = Image.new("RGB", (sum(i.width for i in images) + gap*(len(images)-1),
                            max(i.height for i in images)), "#e7eff3")
    x = 0
    for image in images:
        rgb.paste(image, (x,0), image.getchannel("A"))
        x += image.width + gap
    return rgb


def save_previews(image, out, tag):
    for name, color in (("light","#ffffff"), ("dark","#202328")):
        preview = Image.new("RGBA", image.size, color)
        preview.alpha_composite(image)
        preview.convert("RGB").save(out / f"{tag}-{name}.png")


def file_map(root):
    check(root.is_dir() and not root.is_symlink(), "审阅目录异常")
    files = {}
    for entry in root.iterdir():
        if entry.name in (".DS_Store","Thumbs.db"):
            continue
        check(not entry.is_symlink() and entry.is_file(), "审阅目录含非预期文件")
        if entry.name != "review.json":
            files[entry.name] = sha(entry.read_bytes())
    return files


def create_review(out, stage, fields):
    form = {"stage":stage, "files":file_map(out), "checks":dict.fromkeys(fields),
            "reviewer":"", "observations":""}
    save_json(out/"review.json", form)


def confirm(out, expected, stage, fields):
    form = read(out/"review.json")
    paths = file_map(out)
    check(paths == expected == form["files"] and form["stage"] == stage,
          "素材、报告或审阅图已变化，请重做当前阶段")
    check(set(form["checks"]) == set(fields) and all(form["checks"][k] is True for k in fields),
          "存在未通过的视觉检查项")
    for field in ("reviewer", "observations"):
        check(isinstance(form[field], str) and form[field].strip(), "需记录复核者与具体观察依据")
    return sha(encode(form))


def prepare(config, out):
    root = config.resolve().parent
    spec = read(config)
    assets = preflight()
    model, color = spec["model"], spec["color"]
    for text in (model, color):
        check(isinstance(text, str) and text.strip() and
              not re.search(r'[<>:"/\\|?*\x00-\x1f]', text), "车型和颜色须为有效文件名文本")
    check(len((model+color).encode()) <= 207, "文件名过长")
    check(not re.search(r"[,，、;；+＋&或]", color), "每次只制作一种指定车色")
    source = spec["source"]
    check(source["model"] == model and source["color"] == color, "来源与目标车型或颜色不符")
    for k in ("main","side","evidence"):
        check(isinstance(source[k], str) and source[k].strip(), "须提供双视图出处和核对依据")
    check(source["angle"] in ("matched","rebuilt"), "请标明主图是否重建")
    if source["angle"] == "rebuilt":
        refs = source["references"]
        check(isinstance(refs,list) and all(isinstance(r,str) and r.strip() for r in refs)
              and len({r.strip() for r in refs}) >= 2, "重建机位至少需要两个同款不同视角依据")
    inputs = {}
    geom = {"model":model, "color":color, "assets":assets, "inputs":inputs, "source":source}
    out.mkdir(parents=True, exist_ok=False)
    for view in SIZES:
        part = spec[view]
        check("canvas" not in part or part["canvas"] == list(SIZES[view]), "标准尺寸不可覆盖")
        car = load_png(root, part["input"], inputs, view)
        check_alpha(car)
        if view == "main":
            w = part["wheels"]
            extra = load_png(root,w["edited"],inputs,"edited") if "edited" in w else None
            car.save(out/"before.png")
            updated, stats = wheels.correct_wheels(car,w,part["contacts"],extra)
            check(stats["outside_changes"] == 0 and min(stats["front_changes"],stats["rear_changes"])>0,
                  "双轮实际修改未通过")
            updated.save(out/"after.png")
            crops = [pic.crop(box) for box in w["boxes"] for pic in (car,updated)]
            sheet(crops).save(out/"wheels.png")
            car = updated
            save_json(out/"wheel-report.json", stats)
        else:
            check(not {"plate","wheels"}.intersection(part), "侧图不接受主图专用设置")
        level = {}
        fitted, points = fit(view, car, part["contacts"], level_info=level)
        fitted.save(out/(view+"-fit.png"))
        save_previews(fitted,out,view)
        with Image.open(ASSETS/(view+".png")) as ref:
            sheet([ref,fitted]).save(out/(view+"-angle.png"))
        geom[view] = {**level, "contacts":points, "input_contacts":part["contacts"],
                      "bounds":fitted.getchannel("A").getbbox()}
    check(inputs["main"] != inputs["side"], "两个机位不能使用同一张图片")
    save_json(out/"geometry.json",geom)
    create_review(out,"geometry",GEOMETRY)


def plate_detail(vehicle, final, overlay, report, out):
    l,t,r,b = overlay.getchannel("A").getbbox()
    box = (max(0,l-8), max(0,t-7), min(720,r+8), min(420,b+7))
    region = vehicle.crop(box)
    size = (region.width*4,region.height*4)
    zoom = region.resize(size,Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(zoom)
    for key, color in (("fitted_quad","#ff4343"),("plate_quad","#2791ff"),("cover_quad","#00d684")):
        corners = [((x-box[0])*4,(y-box[1])*4) for x,y in report[key]]
        draw.line(corners+corners[:1], fill=color, width=1)
    zoom.save(out/"plate-plane.png")
    final.crop(box).resize(size,Image.Resampling.NEAREST).save(out/"plate-edges.png")


def check_projection(layer, info):
    unit = np.array([[-1,-1],[1,-1],[1,1],[-1,1]]) / 2
    h = np.asarray(info["homography"])
    deviations = []
    for key, factor in (("fitted_quad",1), ("plate_quad",info["face_scale"]),
                        ("cover_quad",info["cover_scale"])):
        projected = np.column_stack([unit*factor, np.ones(4)]) @ h.T
        points = projected[:, :2] / projected[:, 2:]
        deviations.extend(np.linalg.norm(points-info[key], axis=1))
    alpha = np.asarray(layer.getchannel("A"))
    border = alpha[(alpha>0) & (alpha<255)]
    check(len(border) == info["partial_alpha_pixels"] >= 100 and
          len(np.unique(border)) == info["partial_alpha_levels"] >= 32 and
          info["supersampling"] == 8, "车牌边缘覆盖不足")
    check(len(info["edges"]) == 4 and info["edge_step_px"] == .125 and
          all(e["contrast"] >= 12 and e["mean_residual_px"] <= .5 and
              e["max_residual_px"] <= 1 for e in info["edges"]), "牌位边缘依据不足")
    check(max(deviations) <= .25 and info["projection_error_px"] <= .25 and
          info["uncovered_core_pixels"] == 0 and info["max_corner_shift_px"] <= 8,
          "牌面共面或遮盖未通过")
    info.update(max_corner_error_px=float(max(deviations)), resampling="premultiplied-lanczos",
                evidence="detected_original_plate_boundary")


def assemble(config, prep, out):
    # 复算配置、原始素材和标定图，不信任旧报告里的通过标记。
    with TemporaryDirectory() as tmp:
        fresh = Path(tmp)/"fresh"
        prepare(config, fresh)
        ref = confirm(prep, file_map(fresh), "geometry", GEOMETRY)
        geometry = read(fresh/"geometry.json")
        fitted = {}
        for view in SIZES:
            with Image.open(fresh/(view+"-fit.png")) as pic:
                fitted[view] = pic.copy()
    spec = read(config)
    root = config.resolve().parent
    files = geometry["inputs"].copy()
    summary = {"geometry_review":ref, "config":sha(encode(spec)), "inputs":files,
               "model":geometry["model"], "color":geometry["color"], "source":geometry["source"]}
    out.mkdir(parents=True, exist_ok=False)
    for view, image in fitted.items():
        part = spec[view]
        custom = load_png(root,part["shadow"],files,view+"-shadow") if "shadow" in part else None
        mask, stats = shadow.apply_shadow(view, image, geometry[view]["contacts"],custom)
        stats["mapping"] = ("continuous_three_contact" if view == "main" else
                            "continuous_4_anchor_piecewise_linear")
        mask.save(out/(view+"-shadow.png"))
        result = Image.alpha_composite(mask, image)
        if view == "main":
            cfg = part["plate"]
            if cfg["mode"] == "absent":
                check(set(cfg) == {"mode","reason"} and isinstance(cfg["reason"],str)
                      and cfg["reason"].strip(), "无牌仅限明确要求且输入已无牌的任务，请注明依据")
                summary["plate"] = {"mode":"absent", "reason":cfg["reason"], "checked_by":"visual_only"}
            else:
                artwork = load_png(root,cfg["artwork"],files,"artwork",True) if "artwork" in cfg else None
                overlay, report = plate.apply_plate(image,cfg["quad"],artwork,cfg["mode"])
                check_projection(overlay,report)
                overlay.save(out/"plate-overlay.png")
                result = Image.alpha_composite(result, overlay)
                plate_detail(image,result,overlay,report,out)
                report["fitted_sha256"] = sha((prep/"main-fit.png").read_bytes())
                report["overlay_sha256"] = sha((out/"plate-overlay.png").read_bytes())
                save_json(out/"plate-report.json", report)
                summary["plate"] = {"mode":cfg["mode"],"report_sha256":sha(encode(report))}
        summary[view] = {"alpha":check_alpha(result),"size":result.size,"shadow":stats}
        result.save(out/(view+".png"))
        save_previews(result,out,view)
        with Image.open(out/(view+".png")) as test:
            check(test.mode == "RGBA" and test.size == SIZES[view] and test.tobytes() == result.tobytes(),
                  "PNG 回读不一致")
    save_json(out/"report.json",summary)
    create_review(out,"delivery",FINAL)


def deliver(config, prep, draft, out):
    with TemporaryDirectory() as tmp:
        fresh = Path(tmp)/"replay"
        assemble(config, prep, fresh)
        ref = confirm(draft, file_map(fresh), "delivery", FINAL)
        report = read(fresh/"report.json")
        name = report["model"]+"_"+report["color"]
        out.mkdir(parents=True, exist_ok=False)
        for view, suffix in (("main","主图"), ("side","侧视图")):
            target = out/(name+"_"+suffix+".png")
            shutil.copyfile(fresh/(view+".png"),target)
            check(sha(target.read_bytes()) == sha((draft/(view+".png")).read_bytes()),
                  "交付文件与审核图不一致")
        for stage, folder in (("geometry",prep), ("delivery",draft)):
            shutil.copyfile(folder/"review.json",out/(stage+"-review.json"))
        report.update(files=file_map(out), delivery_review=ref, reproducible=True,
                      visual_checks="reviewer_attested", valid=True)
        save_json(out/"acceptance.json",report)


def main():
    parser = argparse.ArgumentParser(description="按两次审阅顺序制作车辆透明图")
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("preflight")
    for i, cmd in enumerate(("templates","prepare","assemble","deliver")):
        p = stages.add_parser(cmd)
        if i:
            p.add_argument("config",type=Path)
        if i >= 2:
            p.add_argument("--prep",type=Path,required=True)
        if i >= 3:
            p.add_argument("--draft",type=Path,required=True)
        p.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    try:
        if args.stage == "preflight":
            preflight()
        elif args.stage == "templates":
            preflight()
            args.out.mkdir(parents=True,exist_ok=False)
            for view in SIZES:
                shadow.template(view).save(args.out/(view+"-shadow.png"))
        elif args.stage == "prepare":
            prepare(args.config,args.out)
        elif args.stage == "assemble":
            assemble(args.config,args.prep,args.out)
        else:
            deliver(args.config,args.prep,args.draft,args.out)
    except FileExistsError:
        parser.error("为保护历史结果，请指定尚不存在的输出目录")
    except (OSError, Image.DecompressionBombError):
        parser.error("检查素材文件、格式、资源与目录权限")
    except (TypeError, KeyError, IndexError, AttributeError, ValueError, OverflowError) as exc:
        parser.error(f"检查配置或素材：{exc}")
    print({"prepare":"已生成角度及双轮待审图", "assemble":"已装配，待复核，尚未交付",
           "deliver":"复算与审核记录一致，已输出对图", "templates":"已导出两张通用阴影模板",
           "preflight":"标定图、模板与核心运行依赖正常"}[args.stage])


if __name__ == "__main__":
    main()
