#!/usr/bin/env python3
"""Unit tests for crater_detector_node geometry, keep-out inflation, and synthetic mode."""

import math
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lunabot_msgs.msg import Crater  # noqa: E402
from std_msgs.msg import Header  # noqa: E402

from crater_detector_node import (  # noqa: E402
    build_occupancy_grid,
    estimate_crater_from_bbox,
    keep_out_radius,
    make_synthetic_rgbd_and_info,
    optical_to_base_approx,
)


class TestCraterDetector(unittest.TestCase):
    def test_keep_out_radius_matches_mpc_formula(self):
        r_full = keep_out_radius(0.5, 1.0, robot_radius=0.45, crater_margin=0.15, low_confidence_margin=0.25)
        self.assertAlmostEqual(r_full, 1.10, places=6)

        r_low = keep_out_radius(0.5, 0.2, robot_radius=0.45, crater_margin=0.15, low_confidence_margin=0.25)
        self.assertAlmostEqual(r_low, 1.10 + 0.8 * 0.25, places=6)

    def test_synthetic_projection_recovers_crater_geometry(self):
        _, depth_m, k_mat, dets = make_synthetic_rgbd_and_info(
            crater_specs=[(0.6, 0.0, 3.0, 0.45)]
        )
        self.assertEqual(len(dets), 1)
        est = estimate_crater_from_bbox(dets[0], depth_m, k_mat)
        self.assertIsNotNone(est)
        cam_x, cam_y, cam_z, rim_r, conf = est
        self.assertAlmostEqual(cam_x, 0.6, delta=0.05)
        self.assertAlmostEqual(cam_y, 0.0, delta=0.05)
        self.assertAlmostEqual(cam_z, 3.0, delta=0.05)
        self.assertAlmostEqual(rim_r, 0.45, delta=0.05)
        self.assertGreater(conf, 0.5)

        bx, by, _ = optical_to_base_approx(cam_x, cam_y, cam_z)
        self.assertAlmostEqual(bx, 3.0, delta=0.05)
        self.assertAlmostEqual(by, -0.6, delta=0.05)

    def test_occupancy_grid_inflates_keep_out(self):
        c = Crater(x=0.0, y=0.0, radius=0.4, confidence=1.0)
        header = Header()
        header.frame_id = "map"
        grid = build_occupancy_grid(
            [c],
            header,
            resolution=0.1,
            width_m=4.0,
            height_m=4.0,
            origin_x=-2.0,
            origin_y=-2.0,
        )
        arr = np.asarray(grid.data, dtype=np.int8).reshape((grid.info.height, grid.info.width))
        # Center cell (20, 20) is inside crater rim -> lethal 100
        self.assertEqual(int(arr[20, 20]), 100)
        # Cell at 0.7m (beyond rim 0.4m, inside keepOut 1.0m) -> inflated [50, 99]
        self.assertGreaterEqual(int(arr[20, 27]), 50)
        self.assertLess(int(arr[20, 27]), 100)
        # Far corner (0, 0) -> free 0
        self.assertEqual(int(arr[0, 0]), 0)


if __name__ == "__main__":
    unittest.main()
