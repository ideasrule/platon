import unittest

import numpy as np

from platon import _forward_model as fm
from platon.TP_profile import Profile
from platon.constants import AU, M_earth, M_jup, R_earth, R_jup, R_sun
from platon.eclipse_depth_calculator import EclipseDepthCalculator
from platon.transit_depth_calculator import TransitDepthCalculator

ARGS = (R_sun, M_jup, R_jup)
H2_ONLY = dict(logZ=None, CO_ratio=None, gases=["H2"], vmrs=[1.])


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

    def test_mie_density_refers_to_cloud_top(self):
        for P in (3e4, 1e5):
            self.assertEqual(self.calc.atm.get_mie_ref_pressure(
                np.logspace(-4, 8, 100), P), P)
        # Crossing a decade of the opacity pressure grid (1e4 Pa) must not jump
        kw = dict(ri=1.5 - 0.01j, number_density=1e9, frac_scale_height=0.5,
                  part_size=1e-7)
        d_below = self.calc.compute_depths(
            profile(100), *ARGS, cloudtop_pressure=9.9e3, **kw)[1]
        d_mid = self.calc.compute_depths(
            profile(100), *ARGS, cloudtop_pressure=1.01e4, **kw)[1]
        d_high = self.calc.compute_depths(
            profile(100), *ARGS, cloudtop_pressure=3e4, **kw)[1]
        self.assertTrue(np.all(d_below > d_mid))
        self.assertTrue(np.all(d_mid > d_high))
        np.testing.assert_allclose(d_below, d_mid, rtol=0, atol=5e-6)


class TestEclipseBottom(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calc = EclipseDepthCalculator(include_opacities=["CO2"], downsample=200)

    @classmethod
    def tearDownClass(cls):
        del cls.calc

    def compute(self, p, **kwargs):
        return self.calc.compute_depths(
            p, *ARGS, 5700, add_scattering=False,
            add_collisional_absorption=False, full_output=True,
            **H2_ONLY, **kwargs)[2]

    def test_transparent_atmosphere_shows_the_cloud_top(self):
        p = profile(100, slope=100.)
        info = self.compute(p, cloudtop_pressure=1e2)
        planck = np.pi * fm.planck_np(info["unbinned_wavelengths"], 1400.)
        np.testing.assert_allclose(info["planet_spectrum"], planck, rtol=1e-3)
        radii = info["photosphere_radii"]
        fine = self.compute(profile(3000, slope=100.), cloudtop_pressure=1e2)
        np.testing.assert_allclose(radii, fine["radii"][-1], rtol=1e-4)

    def test_truncated_isothermal_profile_is_a_blackbody(self):
        info = self.compute(profile(100, max_P=1e5))
        planck = np.pi * fm.planck_np(info["unbinned_wavelengths"], 1200.)
        np.testing.assert_allclose(info["planet_spectrum"], planck, rtol=1e-3)

    def test_surface_pressure_is_continuous(self):
        p = profile(100, T=700.)
        surface_type = next(iter(self.calc.redist_factors))
        depths = np.array([self.calc.compute_depths(
            p, 0.3 * R_sun, 2 * M_earth, 1.3 * R_earth, 3500,
            logZ=None, CO_ratio=None, gases=["CO2", "N2"],
            vmrs=[1e-4, 0.9999], add_scattering=False,
            add_collisional_absorption=False,
            surface_type=surface_type, semimajor_axis=0.015 * AU,
            surface_temp=1300., surface_pressure=10**log_P)[1]
            for log_P in np.arange(3.0, 3.25, 0.04)])
        # Pick the strongest CO2 band where absorption varies with column mass
        idx = int(np.argmax(np.abs(depths[0] - depths[-1])))
        steps = -np.diff(depths[:, idx])
        self.assertTrue(np.all(steps > 0))
        self.assertLess(steps.max(), 2.0 * steps.min())

    def test_photosphere_radius_matches_shell_bottom(self):
        p = profile(100, T=1500.)
        info = self.calc.compute_depths(
            p, *ARGS, 5700, logZ=None, CO_ratio=None,
            gases=["CO2"], vmrs=[1.], add_scattering=False,
            add_collisional_absorption=False, full_output=True)[2]
        taus = info["taus"]
        # Where tau crosses 1, taus[:, j] is optical depth at radii[j + 1]
        opaque = np.max(taus, axis=1) >= 1
        self.assertTrue(np.any(opaque))
        j = np.argmin(np.abs(np.log(taus[opaque])), axis=1)
        np.testing.assert_allclose(
            info["photosphere_radii"][opaque], info["radii"][j + 1], rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
