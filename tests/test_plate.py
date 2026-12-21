"""使用内存色块复核四边定位、透视与遮盖。"""

import json
import unittest

import numpy as np
from PIL import Image, ImageDraw

from scripts.plate import apply_plate


def _body(width=620):
    image = Image.new("RGBA", (720, 420))
    left = (720 - width) // 2
    image.paste((80, 80, 80, 255), (left, 120, left + width, 400))
    return image


class PlateTests(unittest.TestCase):
    def setUp(self):
        self.car = _body()
        self.car.paste((20, 60, 200, 255), (250, 300, 330, 324))
        self.rect = np.array([[250, 300], [330, 300], [330, 324], [250, 324]])

    def test_horizontal_measurements(self):
        original = np.array(self.car)
        overlay, report = apply_plate(self.car, self.rect + [3, -2])
        self.assertEqual(overlay.mode, "RGBA")
        self.assertEqual(overlay.size, self.car.size)
        np.testing.assert_array_equal(self.car, original)
        json.dumps(report, allow_nan=False)
        np.testing.assert_allclose(report["fitted_quad"], self.rect, atol=.125)
        self.assertAlmostEqual(report["max_corner_shift_px"], np.hypot(3, 2), places=4)
        self.assertAlmostEqual(report["plate_width_px"], 620 * .141, places=5)
        self.assertGreaterEqual(report["cover_width_px"], 1.10 * 80)
        self.assertGreaterEqual(report["cover_width_px"], 1.02 * report["plate_width_px"])
        self.assertEqual(report["supersampling"], 8)
        self.assertEqual(report["edge_step_px"], .125)
        self.assertEqual(report["core_pixels"], 80 * 24)
        self.assertEqual(report["uncovered_core_pixels"], 0)
        self.assertLessEqual(report["projection_error_px"], .25)
        rgba = np.array(overlay)
        alpha = rgba[..., 3]
        self.assertTrue((rgba[300:324, 250:330] == 255).all())
        self.assertTrue((rgba[alpha > 0, :3] == 255).all())
        self.assertEqual(alpha[280, 270], 0)
        partial = alpha[(alpha > 0) & (alpha < 255)]
        self.assertGreaterEqual(len(partial), 100)
        self.assertGreaterEqual(len(np.unique(partial)), 32)
        self.assertEqual(report["partial_alpha_pixels"], len(partial))
        self.assertEqual(report["partial_alpha_levels"], len(np.unique(partial)))
        repeat, info = apply_plate(self.car, self.rect + [3, -2])
        np.testing.assert_array_equal(repeat, overlay)
        self.assertEqual(report, info)

    def test_trapezoid_and_artwork_orientation(self):
        car = _body()
        corners = [(250, 299), (327, 291), (334, 317), (245, 322)]
        ImageDraw.Draw(car).polygon(corners, fill=(10, 25, 250))
        art = Image.new("RGB", (180, 60), "white")
        art.paste((200, 10, 10), (14, 10, 75, 50))
        art.paste((10, 200, 10), (105, 10, 166, 50))
        before = np.array(art)
        rough = np.array(corners) + [[1, -2], [-1, 2], [1, 2], [-1, -3]]
        overlay, report = apply_plate(car, rough, art, "custom")
        np.testing.assert_array_equal(before, art)
        self.assertEqual(overlay.getpixel((268, 310)), (200, 10, 10, 255))
        self.assertEqual(overlay.getpixel((311, 307)), (10, 200, 10, 255))
        self.assertTrue((np.array(overlay)[np.array(car)[..., 2] == 250, 3] == 255).all())
        self.assertEqual(len(report["edges"]), 4)
        for edge in report["edges"]:
            self.assertGreaterEqual(edge["contrast"], 12)
            self.assertLessEqual(edge["mean_residual_px"], .50)
            self.assertLessEqual(edge["max_residual_px"], 1)
        matrix = np.array(report["homography"])
        for name, scale in (("fitted_quad", 1), ("cover_quad", report["cover_scale"]),
                            ("plate_quad", report["face_scale"])):
            ref = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * scale / 2
            mapped = np.column_stack((ref, np.ones(4))) @ matrix.T
            np.testing.assert_allclose(mapped[:, :2] / mapped[:, 2:], report[name], atol=1e-7)
        self.assertLessEqual(max(report["edge_projection_errors_px"]), .25)

    def test_rasterized_corners_outside_the_fitted_lines(self):
        for corners in ([(248, 303), (330, 300), (329, 321), (248, 322)],
                        [(248, 298), (333, 303), (331, 323), (252, 322)]):
            car = _body(640)
            ImageDraw.Draw(car).polygon(corners, fill=(50, 60, 230))
            marked = np.array(corners) + [[2, -1], [-1, 2], [-2, -2], [1, 1]]
            overlay, report = apply_plate(car, marked)
            old_pixels = np.array(car)[..., 2] == 230
            self.assertTrue((np.array(overlay)[old_pixels] == 255).all())
            self.assertGreater(report["corner_guard_px"], 1)

    def test_centered_logo_uses_front_view_aspect_and_white_matte(self):
        art = Image.new("RGBA", (100, 100))
        art.paste((255, 0, 0, 128), (10, 70, 70, 90))
        overlay, report = apply_plate(self.car, self.rect, art, "logo")
        self.assertEqual(report["face_aspect_ratio"], 3)
        w, h = report["artwork_fraction"]
        self.assertAlmostEqual(w / h * 3, 60 / 20)
        self.assertEqual(overlay.getpixel((290, 312)), (255, 127, 127, 255))
        ys, xs = np.nonzero((np.array(overlay)[..., 1] < 200) &
                            (np.array(overlay)[..., 3] == 255))
        self.assertAlmostEqual(xs.mean() + .5, 290, delta=.2)
        self.assertAlmostEqual(ys.mean() + .5, 312, delta=.2)

    def test_car_width_limits_and_large_old_plate(self):
        for car_width, old_width, expected in [(440, 60, 72), (700, 72, 94), (660, 100, 104)]:
            car = _body(car_width)
            car.paste("white", (250, 300, 250 + old_width, 324))
            q = self.rect.copy()
            q[1:3, 0] = 250 + old_width
            _, report = apply_plate(car, q)
            self.assertAlmostEqual(report["plate_width_px"], expected, places=5)
            self.assertGreaterEqual(report["cover_width_px"], old_width * 1.1)

    def test_missing_or_low_contrast_edges_and_excess_shift_fail(self):
        weak = _body()
        weak.paste((91, 77, 75, 255), (250, 300, 330, 324))
        incomplete = _body()
        incomplete.paste("blue", (250, 300, 390, 324))
        hole = self.car.copy()
        hole.putpixel((263, 310), (0, 0, 0, 0))
        for image, points in ((_body(), self.rect), (weak, self.rect),
                              (incomplete, self.rect), (hole, self.rect),
                              (self.car, self.rect + [6, 6])):
            with self.subTest(points=points), self.assertRaises(ValueError):
                apply_plate(image, points)

    def test_single_bright_edge_on_white_bumper(self):
        car = _body()
        car.paste((240, 240, 240, 255), (250, 300, 330, 324))
        car.paste((232, 232, 232, 255), (236, 292, 250, 332))
        # 附近更亮的平行饰条不可取代旧牌上边缘。
        car.paste("white", (250, 296, 330, 298))
        original = np.array(car)
        overlay, report = apply_plate(car, self.rect + [1, 0])
        np.testing.assert_array_equal(car, original)
        np.testing.assert_allclose(report["fitted_quad"], self.rect, atol=.125)
        self.assertTrue((np.array(overlay)[300:324, 250:330, 3] == 255).all())
        edges = report["edges"]
        self.assertEqual([e["contrast_space"] for e in edges], ["srgb"] * 3 + ["linear-srgb"])
        self.assertGreaterEqual(edges[3]["contrast"], 12)
        self.assertEqual(edges[3]["raw_min_channel_contrast"], 8)
        self.assertEqual(edges[3]["raw_rgb_support"], 1)
        self.assertLessEqual(report["projection_error_px"], .25)

    def test_weak_edge_without_independent_evidence_is_rejected(self):
        car = _body()
        car.paste((240, 240, 240, 255), (250, 300, 330, 324))
        car.paste((232, 232, 232, 255), (236, 292, 250, 332))
        for case, color, bounds in [
            ("missing", 240, (236, 292, 250, 332)),
            ("two_weak", 232, (330, 292, 344, 332)),
            ("parallel", 241, (236, 292, 247, 332)),
            ("weak_rgb", 234, (236, 292, 250, 332)),
        ]:
            probe = car.copy()
            probe.paste((color, color, color, 255), bounds)
            with self.subTest(case=case), self.assertRaises(ValueError):
                apply_plate(probe, self.rect)
        with self.assertRaises(ValueError):
            apply_plate(car, self.rect + [3, 0])

    def test_parallel_trim_cannot_replace_faint_edge(self):
        for gap in range(3, 9):
            car = _body()
            car.paste((240, 240, 240, 255), (250, 300, 330, 324))
            car.paste((232, 232, 232, 255), (250-gap, 292, 250, 332))
            with self.subTest(gap=gap), self.assertRaisesRegex(ValueError, "平行"):
                apply_plate(car, self.rect)

    def test_invalid_input_or_artwork(self):
        for q in (None, [], self.rect[:3], self.rect[::-1], self.rect + [600, 0],
                  self.rect + [np.nan, 0], np.roll(self.rect, 1, axis=0)):
            with self.subTest(q=q), self.assertRaises(ValueError):
                apply_plate(self.car, q)
        for image in (self.car.convert("RGB"), self.car.crop((0, 0, 719, 420))):
            with self.assertRaises(ValueError):
                apply_plate(image, self.rect)
        framed = Image.new("RGB", (120, 40), "white")
        ImageDraw.Draw(framed).rectangle((4, 2, 115, 37), outline="black")
        for mode, art in (("other", None), ("logo", None), ("custom", None),
                          ("blank", framed), ("custom", framed),
                          ("custom", Image.new("RGB", (60, 20), "red")),
                          ("logo", Image.new("RGBA", (12, 16)))):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                apply_plate(self.car, self.rect, art, mode)
