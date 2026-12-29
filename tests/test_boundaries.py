import unittest

import numpy as np

from platon.TP_profile import Profile
from platon.constants import M_jup, R_jup, R_sun
from platon.transit_depth_calculator import TransitDepthCalculator

ARGS = (R_sun, M_jup, R_jup)


def profile(num_layers, max_P=1e8, T=1200., slope=0.):
    P = np.logspace(-4, np.log10(max_P), num_layers)
    return Profile(P, T + slope * np.log10(P))


class TestTransitBoundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calc = TransitDepthCalculator(include_opacities=["H2O"], downsample=200)

    @classmethod
    def tearDownClass(cls):
        del cls.calc

    def test_depths_converge_with_layers(self):
        coarse, fine = [self.calc.compute_depths(profile(n), *ARGS)[1]
                        for n in (100, 1500)]
        np.testing.assert_allclose(coarse, fine, rtol=0, atol=4e-6)

    def test_depth_is_continuous_in_cloudtop_pressure(self):
        # On a 100-layer grid, the visible levels are 0.12 dex apart
        for cloud_fraction in (1, 0.5):
            depths = np.array([self.calc.compute_depths(
                profile(100), *ARGS, cloudtop_pressure=10**log_P,
                cloud_fraction=cloud_fraction)[1]
                for log_P in np.arange(2, 2.25, 0.02)])
            steps = -np.diff(depths[:, 0])
            self.assertTrue(np.all(steps > 0))
            self.assertLess(steps.max(), 1.5 * steps.min())


if __name__ == '__main__':
    unittest.main()
