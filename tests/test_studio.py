"""仅限虚构线稿的端到端回归。自动测试里的审阅桩不用于真实生产。"""
import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from scripts import jobs, studio


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        self.file, self.prep, self.draft, self.out = (root/s for s in ("pair.json","prep","draft","out"))
        self.config = studio.read(studio.ASSETS.parent/"examples"/"pair.json")
        self.write_config()
        for view in studio.SIZES:
            shutil.copyfile(studio.ASSETS/(view+".png"), root/self.config[view]["input"])

    def write_config(self):
        self.file.write_bytes(studio.encode(self.config))

    def mock_review(self, folder):
        review = studio.read(folder/"review.json")
        review["reviewer"] = "synthetic fixture"
        review["observations"] = "模拟核验，仅用于测试交付分支"
        review["checks"] = dict.fromkeys(review["checks"], True)
        (folder/"review.json").write_bytes(studio.encode(review))

    def stage(self):
        studio.prepare(self.file,self.prep)
        self.mock_review(self.prep)
        studio.assemble(self.file,self.prep,self.draft)

    def test_example_matches_table(self):
        data = jobs.read_jobs(studio.ASSETS.parent/"examples"/"batch.csv")
        self.assertEqual((len(data["jobs"]),data["skipped"],data["issues"]),(1,1,[]))
        first = data["jobs"][0]
        self.assertEqual(self.config["model"], " ".join(first[x] for x in ("year","model","trim")))
        self.assertEqual(self.config["color"],first["color"])

    def test_replay_and_sizes(self):
        self.stage()
        self.mock_review(self.draft)
        studio.deliver(self.file,self.prep,self.draft,self.out)
        result = studio.read(self.out/"acceptance.json")
        self.assertTrue(result["valid"])
        self.assertEqual(len(list(self.out.glob("*.png"))),2)
        for view, suffix in (("main","主图"),("side","侧视图")):
            target = next(self.out.glob("*"+suffix+".png"))
            self.assertEqual(target.read_bytes(), (self.draft/(view+".png")).read_bytes())
            with Image.open(target) as pic:
                self.assertEqual(pic.size, studio.SIZES[view])
                self.assertEqual(pic.mode, "RGBA")
                self.assertEqual(pic.getpixel((0,0))[3],0)
        self.assertEqual(studio.read(self.prep/"wheel-report.json")["outside_changes"],0)
        self.assertNotIn(str(self.root),json.dumps(result))
        with self.assertRaises(FileExistsError):
            studio.prepare(self.file,self.prep)

    def test_side_level_rotates_body_and_contact_points(self):
        for dy in (-3, 3):
            points = [[64, 98], [212, 98+dy]]
            body = Image.new("RGBA", (267,120))
            body.paste("blue", (9,21,258,88))
            for x,y in points:
                body.paste("navy", (x-7,80,x+7,y))
            body.save(self.root / "profile.png")
            self.config["side"]["contacts"] = points
            self.write_config()
            folder = self.root / f"level{dy}"
            studio.prepare(self.file,folder)
            side = studio.read(folder/"geometry.json")["side"]
            self.assertEqual(side["input_contacts"], points)
            self.assertAlmostEqual(side["rotation_ccw_deg"], dy/3 * 1.16124, places=5)
            self.assertAlmostEqual(side["contacts"][0][1], side["contacts"][1][1])
            with Image.open(folder/"side-fit.png") as fitted:
                alpha = fitted.getchannel("A")
                for x,y in side["contacts"]:
                    edge = max(j+1 for j in range(fitted.height) if alpha.getpixel((int(x), j)) >= 100)
                    self.assertLess(abs(edge-y), 1)
                studio.shadow.apply_shadow("side",fitted,side["contacts"])

    def test_side_level_guards(self):
        with Image.open(self.root/"profile.png") as vehicle:
            meta = {}
            _, points = studio.fit("side",vehicle,[[64,99],[212,98.6]],level_info=meta)
            self.assertEqual(meta["rotation_ccw_deg"], 0)
            self.assertNotEqual(points[0][1], points[1][1])
            with self.assertRaisesRegex(ValueError, "偏离胎底"):
                studio.fit("side",vehicle,[[64,96],[212,99]])
            high_roll = vehicle.copy()
            high_roll.paste("navy", (205,90,219,103))
            with self.assertRaisesRegex(ValueError, "1.5°"):
                studio.fit("side",high_roll,[[64,99],[212,103]])

    def test_reject_pending_or_changed(self):
        studio.prepare(self.file,self.prep)
        with self.assertRaises(ValueError):
            studio.assemble(self.file,self.prep,self.draft)
        self.mock_review(self.prep)
        studio.assemble(self.file,self.prep,self.draft)
        with self.assertRaises(ValueError):
            studio.deliver(self.file,self.prep,self.draft,self.out)
        self.mock_review(self.draft)
        (self.draft/"plate-overlay.png").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            studio.deliver(self.file,self.prep,self.draft,self.out)
        self.assertFalse(self.out.exists())

    def test_changed_geometry_and_input(self):
        studio.prepare(self.file,self.prep)
        self.mock_review(self.prep)
        self.config["main"]["wheels"]["scale_x"][0] = .88
        self.write_config()
        with self.assertRaises(ValueError):
            studio.assemble(self.file,self.prep,self.draft)
        self.config["main"]["wheels"]["scale_x"][0] = .94
        self.write_config()
        with (self.root/"profile.png").open("ab") as f:
            f.write(b"modified")
        with self.assertRaises(ValueError):
            studio.assemble(self.file,self.prep,self.draft)

    def test_wrong_vehicle_color_or_rebuild(self):
        for key, value in (("color","白"), ("model","示例旅行车"), ("angle","rebuilt")):
            spec = studio.read(self.file)
            spec["source"][key] = value
            spec["source"]["references"] = ["A","A"]
            test_path = self.root/(key+".json")
            studio.save_json(test_path,spec)
            with self.assertRaises(ValueError):
                studio.prepare(test_path,self.prep)

    def test_missing_wheels_or_wrong_template(self):
        del self.config["main"]["wheels"]
        self.write_config()
        with self.assertRaises((KeyError,ValueError)):
            studio.prepare(self.file,self.prep)
        self.config["main"]["canvas"] = [1200,720]
        self.write_config()
        with self.assertRaises(ValueError):
            studio.prepare(self.file,self.root/"new")

    def test_custom_and_path_containment(self):
        for name in ("../outside.png",str(self.root/"front.png")):
            with self.assertRaises((ValueError,OSError)):
                studio.load_png(self.root,name,{},"img")
        self.config["main"]["plate"].update(mode="logo",artwork="art.png")
        art = Image.new("RGBA",(90,30))
        art.paste("navy",(10,8,23,22))
        art.save(self.root/"art.png")
        for view in studio.SIZES:
            fname = view+"-shadow.png"
            studio.shadow.template(view).save(self.root/fname)
            self.config[view]["shadow"] = fname
        self.write_config()
        self.stage()
        report = studio.read(self.draft/"report.json")
        self.assertEqual(report["plate"]["mode"],"logo")
        self.assertTrue(report["side"]["shadow"]["custom"])
        self.assertEqual(report["main"]["size"],[720,420])


if __name__ == "__main__":
    unittest.main()
