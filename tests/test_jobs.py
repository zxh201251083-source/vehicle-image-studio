"""仅使用临时生成的虚构清单，按命令行接口验证结果。"""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from openpyxl import Workbook


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "jobs.py"


class JobsTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.source = self.folder / "input.csv"
        self.output = self.folder / "output.json"

    def run_cli(self, code):
        process = subprocess.run(
            [sys.executable, "-B", SCRIPT, self.source, "--out", self.output],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(process.returncode, code, process.stderr)
        self.assertNotIn(str(self.folder), process.stderr + process.stdout)
        if code != 1:
            text = self.output.read_text(encoding="utf-8")
            self.assertNotIn(str(self.folder), text)
            return json.loads(text)

    def save_book(self, *tables):
        book = Workbook()
        self.source = self.folder / "input.xlsx"
        for index, table in enumerate(tables):
            sheet = book.create_sheet() if index else book.active
            for row in table:
                sheet.append(row)
        book.save(self.source)
        book.close()

    def test_csv_bom_title_and_defaults(self):
        self.source.write_text(
            "清单\n\n COLOR ,Model,备注\n蓝, 样本甲 ,=1+2\n蓝,样本甲\n",
            encoding="utf-8-sig",
        )
        self.assertEqual(self.run_cli(0), {
            "jobs": [{"model": "样本甲", "color": "蓝", "year": "", "trim": ""}],
            "issues": [], "skipped": 1,
        })

    def test_flags_missing_values_and_ambiguous_colors(self):
        self.source.write_text(
            "车型,颜色,是否作图\n样本甲,蓝,是\n样本乙,白,否\n样本乙,红,0\n"
            "样本丙,白,\n样本丙,白,不确定\n,白,1\n样本丙,,yes\n"
            "样本丙,白/红,true\n样本丙,\"白,蓝\",y\n=1+2,蓝,是\n",
            encoding="utf-8",
        )
        result = self.run_cli(2)
        self.assertEqual([job["model"] for job in result["jobs"]], ["样本甲"])
        self.assertEqual(result["skipped"], 2)
        self.assertEqual([i["row"] for i in result["issues"]], list(range(5, 12)))

    def test_xlsx_multi_sheet_dedup_and_formulas(self):
        self.save_book(
            [["说明"], ["车型", "颜色", "年款", "配置", "是否作图"],
             ["样本甲", "白", 2000, "甲", True], ["样本乙", "白", 2000, "甲", False]],
            [["model", "color", "year", "trim"], ["样本甲", "白", "2000", "甲"],
             ["样本甲", "白", 2000, "乙"], ["样本乙", "白", "=1+1"], ["样本乙", "#N/A"]],
        )
        result = self.run_cli(2)
        self.assertEqual([job["trim"] for job in result["jobs"]], ["甲", "乙"])
        self.assertEqual(result["jobs"][0]["year"], "2000")
        self.assertEqual(result["skipped"], 2)
        self.assertEqual([(i["sheet"], i["row"]) for i in result["issues"]], [(2, 4), (2, 5)])

    def test_unrecognized_and_duplicate_headers(self):
        self.save_book([["说明"], ["车型"]], [["车型", "model", "颜色"]])
        result = self.run_cli(2)
        self.assertFalse(result["jobs"])
        self.assertEqual([i["sheet"] for i in result["issues"]], [1, 2])

    def test_repeated_header_and_missing_placeholders(self):
        self.source.write_text(
            "车型,颜色\n样本甲,白\n车型,颜色\n样本乙,待定\n—,蓝\n", encoding="utf-8",
        )
        result = self.run_cli(2)
        self.assertEqual(len(result["jobs"]), 1)
        self.assertEqual([i["row"] for i in result["issues"]], [4, 5])

    def test_swapped_header_and_unquoted_comma(self):
        self.source.write_text(
            "车型,颜色\n样本甲,白,蓝\n颜色,车型\n蓝,样本乙\n", encoding="utf-8",
        )
        result = self.run_cli(2)
        self.assertEqual([j["model"] for j in result["jobs"]], ["样本乙"])
        self.assertEqual(result["jobs"][0]["color"], "蓝")
        self.assertEqual([i["row"] for i in result["issues"]], [2])

    def test_refuse_overwrite(self):
        self.source.write_text("model,color\n样本甲,白\n", encoding="utf-8")
        original = self.source.read_bytes()
        self.output.write_bytes(b"existing")
        self.run_cli(1)
        self.assertEqual(self.output.read_bytes(), b"existing")
        self.output = self.source
        self.run_cli(1)
        self.assertEqual(self.source.read_bytes(), original)

    def test_corrupt_input(self):
        self.source = self.folder / "input.xlsx"
        self.source.write_bytes(b"invalid")
        self.run_cli(1)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
