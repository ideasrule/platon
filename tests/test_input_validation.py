import unittest

import numpy as np

from platon.combined_retriever import CombinedRetriever
from platon.constants import M_jup, R_jup, R_sun
from platon.transit_depth_calculator import TransitDepthCalculator

ARGS = (R_sun, M_jup, R_jup)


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


if __name__ == '__main__':
    unittest.main()
