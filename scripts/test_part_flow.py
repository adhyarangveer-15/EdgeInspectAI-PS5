"""Regression tests for an empty station whose belt and background have different finishes."""
import unittest

import numpy as np

from part_flow import ambient_levels, expected_empty


def station(upper, belt, lower):
    frame = np.full((360,720,3), belt, dtype=np.uint8)
    frame[:60] = upper
    frame[300:] = lower
    return frame


class StationLightingTest(unittest.TestCase):
    def test_empty_belt_tracks_affine_lighting_changes(self):
        initial = station(150, 70, 30)
        reference = np.full((64,64),70,dtype=np.float32)
        ambient = ambient_levels(initial,60,240)
        for gain, offset in ((1,0),(.6,0),(1,40),(.8,16)):
            with self.subTest(gain=gain,offset=offset):
                frame = np.uint8(initial*gain+offset)
                expected = expected_empty(reference,ambient,ambient_levels(frame,60,240))
                np.testing.assert_allclose(expected,frame[180,360,0],atol=1)

    def test_part_in_the_inspection_region_cannot_redefine_the_background(self):
        initial = station(150,70,30)
        current = initial.copy()
        current[60:300,245:475] = 210
        ambient = ambient_levels(initial,60,240)
        expected = expected_empty(np.array([70.]),ambient,ambient_levels(current,60,240))
        self.assertAlmostEqual(float(expected[0]),70.)

    def test_uniform_surround_uses_its_own_change(self):
        ambient = ambient_levels(station(150,70,150),60,240)
        after = ambient_levels(station(175,95,175),60,240)
        np.testing.assert_allclose(expected_empty(np.array([70.]),ambient,after),95.)


if __name__ == "__main__":
    unittest.main()
