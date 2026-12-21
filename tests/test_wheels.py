"""仅用合成矩阵验证轮区变换和边界约束。"""

import json
import unittest

import numpy as np
from PIL import Image

from scripts.wheels import correct_wheels


class WheelTests(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((140, 260))
        self.data = np.stack((x % 256, y, (x // 4 % 2) * 180, x * 0 + 255), axis=-1).astype("uint8")
        self.data[50:57, 45:50, 3] = 0
        self.data[63:66, 198:204, 3] = 128
        self.original = Image.fromarray(self.data)
        self.boxes = [[30, 30, 91, 109], [160, 40, 221, 119]]
        self.contacts = [[70, 74], [60, 109], [190, 118.5]]
        self.geometry = {"boxes": self.boxes, "scale_x": [0.8, 1.2]}
        self.merge = {"boxes": self.boxes, "edited": "wheels.png"}

    def assert_local_changes(self, result, report):
        json.dumps(report, allow_nan=False)
        self.assertEqual(result.mode, "RGBA")
        self.assertEqual(result.size, self.original.size)
        np.testing.assert_array_equal(np.asarray(self.original), self.data)
        out = np.asarray(result)
        np.testing.assert_array_equal(out[..., 3], self.data[..., 3])
        changed = np.any(out != self.data, axis=2)
        self.assertFalse(changed[self.data[..., 3] < 255].any())
        y, x = np.indices(changed.shape)
        for cx, cy in self.contacts:
            self.assertFalse(changed[(x - cx)**2 + (y - cy)**2 <= 4].any())
        inside = np.zeros_like(changed)
        for name, (l, t, r, b) in zip(("front", "rear"), self.boxes):
            inner = ((2*x + 1-l-r)/(r-l))**2 + ((2*y + 1-t-b)/(b-t))**2 < 0.9**2
            inside |= inner
            count = int((changed & inner).sum())
            stats = report[name]
            self.assertEqual(stats["changed_pixels"], count)
            self.assertEqual(report[name + "_changes"], count)
            self.assertEqual(stats["changed_ratio"], count / stats["eligible_pixels"])
            self.assertGreaterEqual(stats["substantial_ratio"], 0.005)
            self.assertGreater(stats["mean_abs_delta"], 0)
        self.assertFalse(changed[~inside].any())
        self.assertEqual(report["outside_changes"], 0)

    def test_measured_warp_with_fixed_centers_and_horizontal_sampling(self):
        out, report = correct_wheels(self.original, self.geometry, self.contacts)
        self.assert_local_changes(out, report)
        self.assertEqual(report["method"], "scale_x")
        np.testing.assert_array_equal(np.asarray(out)[..., 1], self.data[..., 1])
        for cx, cy, shift in [(60, 69, 8), (190, 79, 12)]:
            self.assertEqual(out.getpixel((cx, cy)), self.original.getpixel((cx, cy)))
            for sign in (1, -1):
                self.assertEqual(out.getpixel((cx + sign*shift, cy)),
                                 self.original.getpixel((cx + sign*10, cy)))
            # 单调的水平色阶在衰减带内也不得翻折。
            row = np.asarray(out)[cy, cx-30:cx+31, 0].astype(int)
            self.assertTrue((np.diff(row) >= 0).all())

    def test_even_boxes_front_on_right(self):
        self.boxes = [[160, 40, 220, 118], [30, 30, 90, 108]]
        self.contacts = [[225, 109], [190, 118], [60, 108]]
        settings = {"boxes": self.boxes, "scale_x": [0.88, 0.86]}
        result, report = correct_wheels(self.original, settings, self.contacts)
        self.assert_local_changes(result, report)
        self.assertEqual(report["front"]["scale_x"], 0.88)
        self.assertEqual(report["rear"]["scale_x"], 0.86)

    def test_edited_preserves_alpha_holes_and_fades_at_rim(self):
        edited = Image.new("RGBA", self.original.size, (255, 255, 255, 255))
        edited.putpixel((61, 69), (255, 0, 255, 0))
        out, report = correct_wheels(self.original, self.merge, self.contacts, edited)
        self.assert_local_changes(out, report)
        self.assertEqual(report["method"], "edited")
        self.assertEqual(out.getpixel((60, 69)), (255, 255, 255, 255))
        self.assertEqual(out.getpixel((61, 69)), self.original.getpixel((61, 69)))
        self.assertTrue(82 < out.getpixel((82, 69))[0] < 255)

    def test_reject_single_wheel_trivial_changes_and_flat_warp(self):
        edited = self.original.copy()
        edited.paste((255, 255, 255, 255), self.boxes[0])
        edited.putpixel((190, 79), (0, 0, 0, 255))
        with self.assertRaisesRegex(ValueError, "后轮"):
            correct_wheels(self.original, self.merge, self.contacts, edited)
        noise = self.data.copy()
        noise[..., 1] += 1
        with self.assertRaisesRegex(ValueError, "实质"):
            correct_wheels(self.original, self.merge, self.contacts, Image.fromarray(noise))
        with self.assertRaisesRegex(ValueError, "实质"):
            correct_wheels(Image.new("RGBA", self.original.size, "white"), self.geometry, self.contacts)

    def test_reject_invalid_inputs(self):
        for scales in ([1, 0.9], [0.799, 0.88], [0.88, 1.201], [0.99, float("nan")],
                       [False, 0.8], [0.8], [0.85, 1.005]):
            with self.subTest(scales=scales), self.assertRaises(ValueError):
                correct_wheels(self.original, dict(self.geometry, scale_x=scales), self.contacts)
        for boxes in (self.boxes[::-1], [[30, 30, 91, 90], self.boxes[1]],
                      [[-1, 30, 91, 109], self.boxes[1]], [[20, 30, 30, 109], self.boxes[1]]):
            with self.subTest(boxes=boxes), self.assertRaises(ValueError):
                correct_wheels(self.original, dict(self.geometry, boxes=boxes), self.contacts)
        with self.assertRaisesRegex(ValueError, "重叠"):
            correct_wheels(self.original, dict(self.geometry, boxes=self.boxes[:1]*2),
                           [self.contacts[0], self.contacts[1], self.contacts[1]])
        with self.assertRaises(ValueError):
            correct_wheels(self.original, self.geometry, self.contacts[:2])
        for invalid in (None, self.original.convert("RGB"), Image.new("RGBA", (20, 20))):
            with self.assertRaises(ValueError):
                correct_wheels(self.original, self.merge, self.contacts, invalid)
        with self.assertRaises(ValueError):
            correct_wheels(self.original, self.geometry, self.contacts, self.original)
