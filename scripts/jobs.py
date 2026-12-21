"""从 CSV 或 XLSX 提取车型任务。表号、行号从 1 开始，0 表示整个文件或整张表。"""

import argparse
import csv
import json
import re
import sys
from contextlib import closing
from pathlib import Path


FIELDS = ("model", "color", "year", "trim")
HEADERS = {
    "车型": "model", "颜色": "color", "年款": "year",
    "配置": "trim", "是否作图": "include",
}
HEADERS.update({key: key for key in HEADERS.values()})
HEADERS.update({"车型名称":"model", "车款":"model", "车身颜色":"color",
                "外观颜色":"color", "指定颜色":"color", "是否需要作图":"include",
                "需要作图":"include", "是否制图":"include", "年代款":"year"})
YES = {"是", "yes", "y", "true", "1"}
NO = {"否", "no", "n", "false", "0", "无需", "不需要"}
MISSING = {"", "-", "—", "/", "待定", "未知", "n/a", "null"}
MULTIPLE = re.compile(r"[,，、;；/／|｜+＋&＆\r\n]|或|\b(?:or|and)\b", re.I)


def sheets(path):
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield csv.reader(stream, strict=True)
    else:
        from openpyxl import load_workbook

        with closing(load_workbook(path, read_only=True, data_only=False, keep_links=False)) as book:
            for sheet in book.worksheets:
                yield sheet.iter_rows()


def cell_text(cell):
    """只取字面值。用 None 区分公式或错误单元格与真正的空白。"""
    if isinstance(cell, str):  # CSV
        text = cell.strip()
    else:  # XLSX
        if cell.data_type in {"f", "e"}:
            return None
        text = "" if cell.value is None else str(cell.value).strip()
    return None if text.startswith("=") else text


def read_jobs(path):
    jobs, issues, seen = [], [], set()
    skipped = 0
    for sheet, rows in enumerate(sheets(path), 1):
        columns = {}
        column_count = 0
        for number, cells in enumerate(rows, 1):
            row = [cell_text(cell) for cell in cells]
            if all(value == "" for value in row):
                continue
            names = [HEADERS.get((value or "").casefold()) for value in row]
            if {"model", "color"}.issubset(names):
                # 新分区或分页可能交换列顺序，不能沿用上一段的列号。
                columns = {key: i for i, key in enumerate(names) if key}
                column_count = len(row)
                if len(columns) != sum(bool(key) for key in names):
                    issues.append({"sheet": sheet, "row": number, "reason": "表头重复"})
                    break
                continue
            if not columns:
                continue
            if any(value != "" for value in row[column_count:]):
                issues.append({"sheet": sheet, "row": number, "reason": "数据超出表头，请核对分隔符"})
                continue

            data = {key: row[i] if i < len(row) else "" for key, i in columns.items()}
            flag = (data.get("include", "yes") or "").casefold()
            if flag in NO:
                skipped += 1
                continue
            if None in data.values():
                reason = "含公式或错误值"
            elif flag not in YES:
                reason = "是否作图标记为空或无法识别"
            elif any(data[key].casefold() in MISSING for key in ("model", "color")):
                reason = "缺少车型或颜色"
            elif MULTIPLE.search(data["color"]):
                reason = "请确认单一颜色"
            else:
                job = {key: data.get(key, "") for key in FIELDS}
                identity = tuple(value.casefold() for value in job.values())
                if identity in seen:
                    skipped += 1
                else:
                    seen.add(identity)
                    jobs.append(job)
                continue
            issues.append({"sheet": sheet, "row": number, "reason": reason})

        if not columns:
            issues.append({"sheet": sheet, "row": 0, "reason": "未找到车型和颜色表头"})
    if not (jobs or issues or skipped):
        issues.append({"sheet": 0, "row": 0, "reason": "没有数据行"})
    return {"jobs": jobs, "issues": issues, "skipped": skipped}


def main():
    parser = argparse.ArgumentParser(description="读取车型清单，生成新的 JSON 文件。")
    parser.add_argument("input", type=Path, help="UTF-8 CSV 或 XLSX 文件")
    parser.add_argument("--out", type=Path, required=True, help="尚不存在的 JSON 文件")
    args = parser.parse_args()
    if args.input.suffix.lower() not in {".csv", ".xlsx"} or args.out.suffix.lower() != ".json":
        print("输入须为 .csv 或 .xlsx，输出须为 .json。", file=sys.stderr)
        return 1
    try:
        result = read_jobs(args.input)
    except ImportError:
        print("读取 XLSX 需要 openpyxl。", file=sys.stderr)
        return 1
    except Exception as exc:  # 不把第三方库报错中的文件路径或表格内容写入日志
        print(f"无法读取清单（{type(exc).__name__}）。", file=sys.stderr)
        return 1
    try:
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except FileExistsError:
        print("输出文件已存在，拒绝覆盖。", file=sys.stderr)
        return 1
    except OSError:
        print("无法创建或写入输出文件，请检查目录和权限。", file=sys.stderr)
        return 1
    return 2 if result["issues"] else 0


if __name__ == "__main__":
    sys.exit(main())
