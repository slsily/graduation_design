"""Real GJK distance regressions, using CARLA geometry without a server."""
import os
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault('NUMBA_CACHE_DIR', str(Path(__file__).resolve().parents[1] / '.cache/numba'))

import carla
import numpy as np
import torch
from distance3d import colliders, gjk

from frea.gym_carla.envs import utils
from frea.scenario.scenario_policy.rl.pcpo_proxy import feasibility_margin


def vehicle(x, y=0., z=0., yaw=0., size=(2., 2., 2.)):
    return SimpleNamespace(
        bounding_box=carla.BoundingBox(carla.Location(), carla.Vector3D(*(v / 2 for v in size))),
        transform=carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(yaw=yaw)),
    )


def distance(first, second):
    with patch.object(utils.CarlaDataProvider, 'get_transform', side_effect=lambda actor: actor.transform):
        return utils.get_min_distance_across_bboxes(first, second)


class BoundingBoxDistanceTests(unittest.TestCase):
    def test_far_distance_no_longer_overflows_rollout_or_proxy(self):
        first, second = vehicle(0.), vehicle(400.)
        a, size_a = utils.compute_box2origin(first.bounding_box, first.transform)
        b, size_b = utils.compute_box2origin(second.bounding_box, second.transform)
        sentinel = gjk.gjk(colliders.Box(a, size_a), colliders.Box(b, size_b))[0]
        self.assertGreater(sentinel, np.finfo(np.float32).max)
        actual = distance(first, second)
        self.assertAlmostEqual(actual, 398.)
        batch_distance = torch.tensor([actual], dtype=torch.float32)
        self.assertTrue(torch.isfinite(batch_distance).all())
        margin = feasibility_margin(torch.tensor([-.5]), batch_distance,
                                    d_min_m=.1, v_ref=.5, d_ref_m=1.)
        torch.testing.assert_close(margin, torch.tensor([1.]))

    def test_close_contact_overlap_and_far_geometry(self):
        for center, expected in ((0., 0.), (2., 0.), (2.05, .05), (2.2, .2), (10., 8.), (400., 398.)):
            with self.subTest(center=center):
                actual = distance(vehicle(0.), vehicle(center))
                self.assertAlmostEqual(actual, expected, places=5)
                self.assertEqual(actual > .1, expected > .1)
        self.assertAlmostEqual(distance(vehicle(0.), vehicle(0., z=400.)), 398.)
        self.assertAlmostEqual(distance(vehicle(0.), vehicle(400., yaw=45.)),
                               400. - 1. - np.sqrt(2.), places=5)

    def test_zero_width_box_with_failed_observation_planar_dimensions(self):
        # The snapshot lacks world z, bbox offsets, pitch and roll. This checks
        # the saved xy/yaw/size pattern, not an exact reconstruction of the scene.
        first = vehicle(0., size=(4.9017, 2.1283, 2.))
        second = vehicle(-15.4985, -12.6761, yaw=np.degrees(-.6679), size=(1.8047, 0., 2.))
        actual = distance(first, second)
        self.assertTrue(np.isfinite(actual))
        self.assertGreater(actual, 0.)
        self.assertAlmostEqual(actual, distance(second, first), places=5)

    def test_invalid_solver_output_is_not_replaced_with_safe_distance(self):
        for invalid in (float('inf'), float('nan'), -1., np.finfo(np.float64).max):
            with self.subTest(invalid=invalid), patch.object(utils.gjk, 'gjk', return_value=(invalid, None, None, None)):
                with self.assertRaisesRegex(ValueError, 'Invalid bounding-box distance'):
                    distance(vehicle(0.), vehicle(10.))


if __name__ == '__main__':
    unittest.main()
