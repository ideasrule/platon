import unittest

import numpy as np

from platon.TP_profile import Profile
from platon.combined_retriever import CombinedRetriever
from platon.constants import M_jup, R_jup, R_sun
from platon.errors import AtmosphereError
from platon.transit_depth_calculator import TransitDepthCalculator

ARGS = (R_sun, M_jup, R_jup)


def _profile(num_layers=100, min_P=1e-4, max_P=1e8, T=1200.):
    P = np.logspace(np.log10(min_P), np.log10(max_P), num_layers)
    return Profile(P, np.full(num_layers, T))


class TestRetrieverInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calc = TransitDepthCalculator(include_opacities=[], downsample=200)

    @classmethod
    def tearDownClass(cls):
        del cls.calc

    def test_gaussian_prior_outside_grid(self):
        depths = np.full(self.calc.atm.N_lambda, 0.01)
        cases = [
            ("logZ", 2.0, 1.0, 3.5),
            ("CO_ratio", 1.5, 0.5, 2.5),
            ("log_cloudtop_P", 7.0, 1.0, 9.0),
        ]
        for name, guess, std, out_val in cases:
            with self.subTest(param=name):
                fit_info = CombinedRetriever.get_default_fit_info(
                    *ARGS, 1200, **{name: guess})
                fit_info.add_gaussian_fit_param(name, std)
                ln_like = CombinedRetriever()._ln_like(
                    [out_val], self.calc, None, fit_info,
                    depths, depths, None, None)
                self.assertEqual(ln_like, -np.inf)

    def test_unknown_include_opacities_rejected(self):
        with self.assertRaises(ValueError):
            TransitDepthCalculator(include_opacities=["H20"], downsample=200)

    def test_warns_about_unloaded_opacities(self):
        abundances = {"H2": np.ones(100), "CH4": np.full(100, 1e-3)}
        with self.assertWarnsRegex(UserWarning, "CH4"):
            self.calc.compute_depths(_profile(), *ARGS, logZ=None,
                                     CO_ratio=None, custom_abundances=abundances)

    def test_out_of_grid_profile_and_spot_temperature(self):
        with self.assertRaises(ValueError):
            self.calc.compute_depths(_profile(min_P=1e-6), *ARGS)
        with self.assertRaises(ValueError):
            self.calc.compute_depths(_profile(max_P=1e9), *ARGS)
        with self.assertRaises(AtmosphereError):
            self.calc.compute_depths(_profile(), *ARGS, T_star=3000,
                                     T_het=1500, het_cov_frac=0.1)
        with self.assertRaises(AtmosphereError):
            self.calc.compute_depths(_profile(), *ARGS, T_star=3000,
                                     T_het2=1500, het2_cov_frac=0.1)
        # In a retrieval, out-of-grid T_het returns -inf via AtmosphereError
        depths = np.full(self.calc.atm.N_lambda, 0.01)
        fit_info = CombinedRetriever.get_default_fit_info(
            *ARGS, 1200, T_star=3000, T_het=2500, het_cov_frac=0.1)
        fit_info.add_gaussian_fit_param("T_het", 500)
        ln_like = CombinedRetriever()._ln_like(
            [1500.0], self.calc, None, fit_info, depths, depths, None, None)
        self.assertEqual(ln_like, -np.inf)


if __name__ == '__main__':
    unittest.main()
