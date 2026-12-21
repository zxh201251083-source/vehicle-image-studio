"""Exercise the mapping with synthetic opaque rectangles, not product photos."""

import json
import unittest

import numpy as np
from PIL import Image

from scripts.shadow import apply_shadow, template


MAIN = ((28, 4, 693, 367), [[116, 363], [372, 367], [624, 347]])
SIDE = ((9, 0, 258, 101), [[64, 101], [212, 101]])


def fixture(view, box):
    size = (720, 420) if view == "main" else (267, 120)
    vehicle = Image.new("RGBA", size)
    vehicle.paste((240, 170, 100, 255), box)
    vehicle.putpixel((1, 1), (100, 100, 100, 15))  # Ignore sub-threshold fringe.
    return vehicle


class ShadowTests(unittest.TestCase):
    def render(self, view, box, points, custom=None):
        vehicle = fixture(view, box)
        before = vehicle.tobytes()
        layer, report = apply_shadow(view, vehicle, points, custom)
        self.assertEqual(before, vehicle.tobytes())
        self.assertEqual(layer.size, vehicle.size)
        self.assertEqual(layer.mode, "RGBA")
        self.assertEqual(report, json.loads(json.dumps(report, allow_nan=False)))
        self.assertEqual(report["custom"], custom is not None)
        self.assertEqual(report["contacts"], points)
        self.assertEqual(report["bounds"], list(layer.getbbox()))
        pixels = np.asarray(layer)
        self.assertFalse(pixels[:, :, :3].any())
        self.assertFalse(pixels[::layer.height-1, ::layer.width-1, 3].any())
        for x, y in points:
            self.assertGreater(pixels[int(y), int(x), 3], 64)
        left, _, right, _ = report["bounds"]
        if view == "side":
            self.assertEqual((left, right), (box[0] - 2, box[2] - 1))
            self.assertLessEqual(abs(right - left - (box[2] - box[0]) * 250 / 249), 1)
        else:
            self.assertLess(right - points[-1][0], (box[2] - box[0]) / 10 + 1)
        return layer

    def test_standard_and_narrow(self):
        self.render("main", *MAIN)
        self.render("side", *SIDE)
        self.render("main", (134, 4, 586, 367), [[190, 348], [411, 365], [536, 336]])
        self.render("side", (55, 0, 212, 101), [[91, 98], [174, 100]])

    def test_identity_and_custom_rgb_ignored(self):
        cases = [
            ("main", MAIN[0], [[116, 360], [372, 364], [624, 344]]),
            ("side", SIDE[0], [[64, 99], [212, 99]]),
        ]
        for view, box, points in cases:
            expected = template(view)
            mask = Image.new("RGBA", expected.size, "red")
            mask.putalpha(expected.getchannel("A"))
            before = mask.tobytes()
            self.assertEqual(self.render(view, box, points, mask).tobytes(), expected.tobytes())
            self.assertEqual(before, mask.tobytes())

    def test_taper_and_softness_at_catalog_scale(self):
        for points in ([[115, 359], [380, 366.5], [643, 338.5]],
                       [[98, 356], [350, 366.5], [628, 341]]):
            main = np.asarray(self.render("main", MAIN[0], points))[..., 3]
            far, near, rear = [int(p[0]) for p in points]
            depth = (main >= 26).sum(axis=0)
            self.assertTrue(46 <= depth[near] <= 51)
            self.assertLess(depth[far], .6*depth[near])
            self.assertLess(depth[rear], .6*depth[near])
            self.assertTrue((depth[far:rear] > 10).all())
            self.assertTrue(59 <= np.ptp(np.where(main >= 26)[0])+1 <= 65)
        for box, points in [SIDE, ((15, 0, 251, 101), [[59,100.8],[217,100.5]])]:
            side = np.asarray(self.render("side", box, points))[..., 3]
            depth = (side >= 26).sum(axis=0)
            self.assertTrue(10 <= depth.max() <= 12)
            self.assertLess(depth[133], depth[int(points[0][0])])
            self.assertLess(depth[133], depth[int(points[1][0])])

    def test_independent_wheel_spans(self):
        mask = template("main")
        for x, y in ((116, 360), (372, 364), (624, 344)):
            mask.paste((50, 100, 200, 255), (x - 3, y - 3, x + 3, y + 3))
        points = [[142, 344], [461, 365], [599, 329]]
        layer = self.render("main", MAIN[0], points, mask)
        for x, y in points:
            self.assertEqual(layer.getpixel((x, y)), (0, 0, 0, 255))

    def test_invalid_geometry(self):
        body = fixture("side", SIDE[0])
        for points in ([], SIDE[1][::-1], [[65, 99], [65, 99]], [[65, 99], [213, 115]],
                       [[float("nan"), 99], [213, 99]]):
            with self.assertRaises(ValueError):
                apply_shadow("side", body, points)
        with self.assertRaises(ValueError):
            apply_shadow("side", fixture("side", (1, 0, 250, 101)), SIDE[1])
        with self.assertRaises(ValueError):
            apply_shadow("side", body, SIDE[1], Image.new("RGB", body.size))
        with self.assertRaises(ValueError):
            apply_shadow("side", body, SIDE[1], template("main"))
        with self.assertRaises(ValueError):
            template("other")

    def test_bad_custom_masks(self):
        for box in ((130, 0, 131, 120), (111, 96, 123, 103), (60, 95, 68, 104),
                    (0, 0, 13, 120)):
            mask = template("side")
            mask.paste((0, 0, 0, 0), box)
            with self.assertRaises(ValueError):
                apply_shadow("side", fixture("side", SIDE[0]), SIDE[1], mask)
        for pt in ((0, 0), (707, 345), (300, 75)):
            mask = template("main")
            mask.putpixel(pt, (0, 0, 0, 255))
            with self.assertRaises(ValueError):
                apply_shadow("main", fixture("main", MAIN[0]), MAIN[1], mask)


if __name__ == "__main__":
    unittest.main()
