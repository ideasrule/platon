import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from platon import __path__ as platon_path
from platon._atmosphere_solver import _load_stellar_grid
from platon.TP_profile import Profile
from platon.combined_retriever import CombinedRetriever
from platon.constants import M_jup, R_jup, R_sun
from platon.eclipse_depth_calculator import EclipseDepthCalculator
from platon.transit_depth_calculator import TransitDepthCalculator


class TestStellarGrid(unittest.TestCase):
    def test_interpolation_in_logg_feh_and_wavelength(self):
        temps, loggs, fehs = np.array([3000., 4000.]), np.array([4., 5.]), np.array([-1., 0., .5])
        waves = np.array([1., 2., 4.]) * 1e-6
        # Linear in every axis, so linear interpolation is exact
        T, g, z, w = np.meshgrid(temps, loggs, fehs, waves, indexing="ij")
        spectra = 1e10 * (T + 100 * g + 1000 * z) + 1e15 * w
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "grid.npz"
            np.savez(path, temperatures=temps, loggs=loggs, fehs=fehs,
                     wavelengths=waves, spectra=spectra)
            out_temps, out = _load_stellar_grid(path, 4.3, -.2, np.array([1.5e-6, 3e-6]))
        expected = 1e10 * (temps[:, None] + 430 - 200) + 1e15 * np.array([1.5e-6, 3e-6])
        np.testing.assert_array_equal(out_temps, temps)
        np.testing.assert_allclose(out, expected, rtol=1e-6)


    def test_per_visit_heterogeneities(self):
        from platon.combined_retriever import CombinedRetriever
        fit_info = CombinedRetriever.get_default_fit_info(
            7e8, 1.9e27, 7e7, T=1000, T_star=4000, T_het=3000, het_cov_frac=0.05,
            transit_visits={"v1": (0, 2), "v2": (2, 5)})
        params = fit_info._interpret_param_array([])
        # Nothing per-visit: plain scalars
        self.assertEqual(CombinedRetriever._visit_hets(params, 5),
                         dict(T_het=3000, het_cov_frac=0.05, T_het2=None, het2_cov_frac=None))
        fit_info.add_uniform_fit_param("v2.het_cov_frac", 0, 0.5)
        fit_info.add_uniform_fit_param("v1.T_het2", 4000, 6000)
        hets = CombinedRetriever._visit_hets(fit_info._interpret_param_array([0.3, 5000]), 5)
        np.testing.assert_array_equal(hets["het_cov_frac"], [0.05, 0.05, 0.3, 0.3, 0.3])
        np.testing.assert_array_equal(hets["T_het2"], [5000, 5000, 4000, 4000, 4000])
        self.assertEqual(hets["T_het"], 3000)

    def test_newera_is_downloaded_if_missing(self):
        with patch("pathlib.Path.exists", return_value=False), \
             patch("urllib.request.urlretrieve", side_effect=IOError("tried")), \
             self.assertRaisesRegex(IOError, "tried"):
            TransitDepthCalculator(include_opacities=[], downsample=200,
                                   stellar_grid="newera")

    def test_transit_bins_are_photon_weighted(self):
        calc = TransitDepthCalculator(include_opacities=["H2O"], downsample=200)
        calc.change_wavelength_bins([[0.6e-6, 1.0e-6]])
        profile = Profile.isothermal(1200)
        for cloud_fraction in (1.0, 0.5):
            with self.subTest(cloud_fraction=cloud_fraction):
                _, depths, info = calc.compute_depths(
                    profile, R_sun, M_jup, R_jup, T_star=5700,
                    cloudtop_pressure=1e3, cloud_fraction=cloud_fraction,
                    full_output=True)
                expected = np.average(
                    info["unbinned_depths"],
                    weights=info["unbinned_stellar_spectrum"] *
                    info["unbinned_wavelengths"])
                self.assertAlmostEqual(depths[0], expected, delta=1e-8)
                # Also verify the fast (depths-only) path, including the fused
                # dual-terminator kernel for 0 < cloud_fraction < 1
                _, fast_depths, _ = calc.compute_depths(
                    profile, R_sun, M_jup, R_jup, T_star=5700,
                    cloudtop_pressure=1e3, cloud_fraction=cloud_fraction,
                    full_output=False)
                self.assertAlmostEqual(fast_depths[0], expected, delta=1e-8)

    def test_eclipse_stellar_grid_and_retriever(self):
        data_dir = Path(platon_path[0]) / "data"
        with open(data_dir / "stellar_spectra.pkl", "rb") as f:
            default = pickle.load(f, encoding="latin1")
        # Double the stellar flux so eclipse depths must be halved
        spectra = 2.0 * np.asarray(default["spectra"])[:, None, None, :] * \
            np.ones((1, 2, 2, 1))
        waves = np.load(data_dir / "low_res_lambdas.npy")
        args = (R_sun, M_jup, R_jup)
        profile = Profile.isothermal(1500)
        bins = np.array([[1.0e-6, 1.5e-6], [1.5e-6, 2.0e-6]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "grid.npz"
            np.savez(path, temperatures=default["temperatures"], loggs=[4., 5.],
                     fehs=[-1., 0.], wavelengths=waves, spectra=spectra)

            base = EclipseDepthCalculator(include_opacities=[], downsample=200)
            custom = EclipseDepthCalculator(
                include_opacities=[], downsample=200,
                stellar_grid=path, logg_star=4.3, feh_star=-0.2)
            base.change_wavelength_bins(bins)
            custom.change_wavelength_bins(bins)
            _, d_base, _ = base.compute_depths(profile, *args, 3500)
            _, d_custom, _ = custom.compute_depths(profile, *args, 3500)
            np.testing.assert_allclose(d_custom, 0.5 * d_base, rtol=1e-5)

            # CombinedRetriever must pass stellar_grid options to eclipse_calc
            retriever = CombinedRetriever()
            fit_base = CombinedRetriever.get_default_fit_info(
                *args, 1500, T_star=3500)
            fit_base.add_uniform_fit_param("T", 1000, 2000)
            fit_custom = CombinedRetriever.get_default_fit_info(
                *args, 1500, T_star=3500, stellar_grid=path,
                logg_star=4.3, feh_star=-0.2)
            fit_custom.add_uniform_fit_param("T", 1000, 2000)
            measured = d_custom
            errors = np.full_like(measured, 1e-5)
            data_tuple = (None, None, None, bins, measured, errors)
            ln_base = retriever._make_ln_like(
                data_tuple, fit_base, True, [], None, None)([1500.])
            ln_custom = retriever._make_ln_like(
                data_tuple, fit_custom, True, [], None, None)([1500.])
            self.assertGreater(ln_custom, ln_base + 1.0)


if __name__ == '__main__':
    unittest.main()
