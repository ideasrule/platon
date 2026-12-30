import unittest
import os
import shutil
import pdb
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import scipy.special
from scipy.ndimage import uniform_filter

import platon
from platon.abundance_getter import AbundanceGetter
from platon.transit_depth_calculator import TransitDepthCalculator
from platon.TP_profile import Profile
from platon import  __path__
from platon.errors import AtmosphereError
from platon.constants import M_jup, R_sun, R_jup, G, AMU, k_B


def isothermal_profile(T):
    return Profile.isothermal(T)


class TestTransitDepthCalculator(unittest.TestCase):
    def get_frac_dev(self, logZ, CO_ratio, custom_abundances):
        Rp = 7.14e7
        Mp = 2.0e27
        Rs = 7e8
        T = 1200
        depth_calculator = TransitDepthCalculator()
        wavelengths, transit_depths, _ = depth_calculator.compute_depths(
            isothermal_profile(T), Rs, Mp, Rp, logZ=logZ, CO_ratio=CO_ratio,
            custom_abundances=custom_abundances, cloudtop_pressure=1e4)

        # This ExoTransmit run is done without SH, since it's not present in
        # GGchem
        ref_wavelengths, ref_depths = np.loadtxt("tests/testing_data/hot_jupiter_spectra.dat", unpack=True, skiprows=2)
        ref_depths /= 100
        frac_dev = np.abs(ref_depths - transit_depths) / ref_depths

        '''plt.plot(wavelengths, transit_depths, label="platon")
        plt.plot(ref_wavelengths, ref_depths, label="ExoTransmit")
        plt.legend()

        plt.figure()
        plt.plot(np.log10(frac_dev))
        plt.show()'''

        return frac_dev

    @unittest.skip
    def test_custom_file(self):
        custom_abundances = AbundanceGetter.from_file("tests/testing_data/abund_1Xsolar_cond.dat")
        for key in ["HCl", "HF", "MgH", "SH", "SiH", "C2H2", "C2H4", "C2H6", "H2CO", "OCS"]:
            del custom_abundances[key]
        
        frac_dev = self.get_frac_dev(None, None, custom_abundances)

        self.assertLess(np.percentile(frac_dev, 95), 0.03)
        self.assertLess(np.max(frac_dev),  0.07)

    @unittest.skip
    def test_ggchem(self):
        frac_dev = self.get_frac_dev(0, 0.53, None)

        #Some, but very few, individual lines are highly discrepant
        self.assertLess(np.percentile(frac_dev, 95), 0.03)
        self.assertLess(np.max(frac_dev), 0.1)

    def test_unbound_atmosphere(self):
        Rp = 6.378e6
        Mp = 5.97e20 # Note how low this is--10^-4 Earth masses!
        Rs = 6.97e8
        T = 300
        depth_calculator = TransitDepthCalculator()
        with self.assertRaises(AtmosphereError):
            wavelengths, transit_depths, _ = depth_calculator.compute_depths(
                isothermal_profile(T), Rs, Mp, Rp, logZ=0.2, CO_ratio=1.1,
                T_star=6100)

    def test_bin_wavelengths(self):
        Rp = 7.14e7
        Mp = 7.49e26
        Rs = 7e8
        T = 1200
        depth_calculator = TransitDepthCalculator()
        bins = np.array([[0.4,0.6], [1,1.1], [1.2,1.4], [3.2,4], [5,6]])
        bins *= 1e-6
        depth_calculator.change_wavelength_bins(bins)

        wavelengths, transit_depths, _ = depth_calculator.compute_depths(
            isothermal_profile(T), Rs, Mp, Rp, logZ=0.2, CO_ratio=1.1,
            T_star=6100)
        self.assertEqual(len(wavelengths), len(bins))
        self.assertEqual(len(transit_depths), len(bins))

        wavelengths, transit_depths, _ = depth_calculator.compute_depths(
            isothermal_profile(T), Rs, Mp, Rp, logZ=0.2, CO_ratio=1.1,
            T_star=12000)
        self.assertEqual(len(wavelengths), len(bins))
        self.assertEqual(len(transit_depths), len(bins))

    def test_t_p_profile(self):
        Rp = 7.14e7
        Mp = 7.49e26
        Rs = 7e8
        T = 1200
        depth_calculator = TransitDepthCalculator()

        # A scalar temperature is not allowed; a Profile is required
        with self.assertRaises(TypeError):
            depth_calculator.compute_depths(T, Rs, Mp, Rp)

        _, iso_depths, _ = depth_calculator.compute_depths(
            isothermal_profile(T), Rs, Mp, Rp)

        # A non-isothermal profile must give a different spectrum
        profile = Profile.parametric(1300, 1e-3, 0.3, 0.5, 1e4, 2000)
        _, profile_depths, _ = depth_calculator.compute_depths(
            profile, Rs, Mp, Rp)
        self.assertFalse(np.allclose(profile_depths, iso_depths))
        self.assertTrue(np.all(np.isfinite(profile_depths)))

    def test_cloud_fraction(self):
        Rp = 7.14e7
        Mp = 7.49e26
        Rs = 7e8
        profile = isothermal_profile(1200)
        calculator = TransitDepthCalculator()

        _, cloudy, _ = calculator.compute_depths(
            profile, Rs, Mp, Rp, cloudtop_pressure=1e3, scattering_factor=10)
        _, clear, _ = calculator.compute_depths(profile, Rs, Mp, Rp)
        _, blended, _ = calculator.compute_depths(
            profile, Rs, Mp, Rp, cloudtop_pressure=1e3, scattering_factor=10,
            cloud_fraction=0.4)
        self.assertTrue(np.allclose(blended, 0.4 * cloudy + 0.6 * clear))
        # The blend must be a genuine mixture, not either extreme
        self.assertFalse(np.allclose(blended, cloudy))
        self.assertFalse(np.allclose(blended, clear))

        # cloud_fraction=1 is the pure cloudy spectrum, 0 the pure clear one
        _, ones, _ = calculator.compute_depths(
            profile, Rs, Mp, Rp, cloudtop_pressure=1e3, scattering_factor=10,
            cloud_fraction=1)
        self.assertTrue(np.allclose(ones, cloudy))
        _, zeros, _ = calculator.compute_depths(
            profile, Rs, Mp, Rp, cloudtop_pressure=1e3, scattering_factor=10,
            cloud_fraction=0)
        self.assertTrue(np.allclose(zeros, clear))

        # The clear component of a Mie-scattering atmosphere has no Mie
        _, mie_cloudy, _ = calculator.compute_depths(
            profile, Rs, Mp, Rp, cloudtop_pressure=1e3, ri=1.33 - 0.1j,
            number_density=1e9)
        _, mie_blended, _ = calculator.compute_depths(
            profile, Rs, Mp, Rp, cloudtop_pressure=1e3, ri=1.33 - 0.1j,
            number_density=1e9, cloud_fraction=0.5)
        self.assertTrue(np.allclose(
            mie_blended, 0.5 * mie_cloudy + 0.5 * clear))

        # full_output depths must also be blended
        _, full_blended, info = calculator.compute_depths(
            profile, Rs, Mp, Rp, cloudtop_pressure=1e3, scattering_factor=10,
            cloud_fraction=0.4, full_output=True)
        self.assertTrue(np.allclose(full_blended, blended))

        with self.assertRaises(ValueError):
            calculator.compute_depths(profile, Rs, Mp, Rp, cloud_fraction=1.1)
        with self.assertRaises(ValueError):
            calculator.compute_depths(profile, Rs, Mp, Rp, cloud_fraction=-0.1)

    def test_partial_cloud_weak_scattering(self):
        calculator = TransitDepthCalculator(include_opacities=[], downsample=100)
        profile = isothermal_profile(1000)
        # A low-gravity, pure-H2 atmosphere makes cancellation of Rayleigh
        # optical depths visible even in the final blended spectrum.
        for factor, slope in [(0., 4.), (1e-8, 4.), (1e-6, 4.), (1e-6, 0.)]:
            with self.subTest(factor=factor, slope=slope):
                kwargs = dict(
                    logZ=None, CO_ratio=None, gases=["H2"], vmrs=[1.],
                    add_gas_absorption=False, add_collisional_absorption=False,
                    cloud_fraction=0.5, scattering_factor=factor,
                    scattering_slope=slope)
                _, fused, _ = calculator.compute_depths(
                    profile, R_sun, 0.1 * M_jup, R_jup, **kwargs)
                _, separate, info = calculator.compute_depths(
                    profile, R_sun, 0.1 * M_jup, R_jup,
                    full_output=True, **kwargs)
                self.assertTrue(np.all(np.isfinite(fused)))
                if factor > 0:
                    # The reference path must not silently underflow weak
                    # scattering to zero before multiplying by the density.
                    self.assertTrue(np.all(info["tau_los"] > 0))
                # Absolute depth tolerance of 0.01 ppm: allow FP32 rounding,
                # but catch the tens of ppm lost by subtracting Rayleigh.
                np.testing.assert_allclose(fused, separate, rtol=0, atol=1e-8)

    def test_partial_cloud_shared_absorption(self):
        calculator = TransitDepthCalculator(
            include_opacities=["H2O", "CO"], downsample=100)
        # A varying temperature exercises sorted opacity layers. Include gas,
        # CIA, and H- absorption, plus stellar weighting and spot corrections.
        profile = Profile.parametric(1300, 1e-3, 0.3, 0.5, 1e4, 2000)
        bins = np.array([[0.4, 0.6], [1., 1.4], [3.2, 4.], [5., 6.]]) * 1e-6
        scattering_cases = [
            dict(scattering_factor=1e-6),
            dict(scattering_factor=10, scattering_slope=2),
            dict(add_scattering=False),
            dict(ri=1.33 - 0.1j, number_density=1e9),
        ]
        for wavelength_bins in [None, bins]:
            calculator.change_wavelength_bins(wavelength_bins)
            for scattering in scattering_cases:
                with self.subTest(binned=wavelength_bins is not None,
                                  scattering=scattering):
                    kwargs = dict(
                        cloud_fraction=0.4, cloudtop_pressure=1e3,
                        add_H_minus_absorption=True,
                        T_star=5700, T_het=5000, het_cov_frac=0.1,
                        **scattering)
                    wavelengths, fused, _ = calculator.compute_depths(
                        profile, R_sun, M_jup, R_jup, **kwargs)
                    full_wavelengths, separate, _ = calculator.compute_depths(
                        profile, R_sun, M_jup, R_jup,
                        full_output=True, **kwargs)
                    np.testing.assert_array_equal(wavelengths, full_wavelengths)
                    np.testing.assert_allclose(fused, separate, rtol=0, atol=1e-8)

    def test_power_law_haze(self):
        Rs = R_sun     
        Mp = M_jup     
        Rp = R_jup      
        T = 1200
        abundances = AbundanceGetter().get(0, 0.53)
        for key in abundances:
            abundances[key] *= 0
        abundances["H2"] += 1
        depth_calculator = TransitDepthCalculator()
        wavelengths, transit_depths, info_dict = depth_calculator.compute_depths(
            isothermal_profile(T), Rs, Mp, Rp,
            logZ=None, CO_ratio=None, cloudtop_pressure=np.inf,
            custom_abundances = abundances,
            add_gas_absorption=False, add_collisional_absorption=False, full_output=True)
                
        g = G * Mp / Rp**2
        H = k_B * T / (2 * AMU * g)
        gamma = 0.57721
        polarizability = 0.8059e-30
        sigma = 128. * np.pi**5/3 * polarizability**2 / depth_calculator.atm.get_lambda_grid()**4
        kappa = sigma / (2 * AMU)

        P_surface = 1e8
        R_surface = info_dict["radii"][-1]
        tau_surface = P_surface/g * np.sqrt(2*np.pi*R_surface/H) * kappa
        analytic_R = R_surface + H*(gamma + np.log(tau_surface) + scipy.special.expn(1, tau_surface))
        analytic_depths = analytic_R**2 / Rs**2
        ratios = analytic_depths / transit_depths
        relative_diffs = np.abs(ratios - 1)
        # The analytic formula assumes constant gravity, which makes its depths
        # up to ~10 ppm (0.1%) larger than a converged numerical integral
        self.assertTrue(np.all(relative_diffs < 0.0015))

        
    def test_stellar_grid_file(self):
        # A grid built from the default spectra, constant in logg and [Fe/H],
        # must reproduce the default contaminated depths
        import pickle, tempfile
        data = Path(__path__[0]) / "data"
        with open(data / "stellar_spectra.pkl", "rb") as f:
            default = pickle.load(f, encoding="latin1")
        spectra = np.asarray(default["spectra"])[:, None, None, :] * np.ones((1, 2, 2, 1))
        args = (isothermal_profile(1000), R_sun, M_jup, R_jup)
        stellar = dict(T_star=5000, T_het=4000, het_cov_frac=0.1)
        _, expected, _ = TransitDepthCalculator().compute_depths(*args, **stellar)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "grid.npz"
            np.savez(path, temperatures=default["temperatures"], loggs=[4, 5],
                     fehs=[-1, 0], wavelengths=np.load(data / "low_res_lambdas.npy"),
                     spectra=spectra)
            calculator = TransitDepthCalculator(stellar_grid=path, logg_star=4.3, feh_star=-0.2)
            _, depths, _ = calculator.compute_depths(*args, **stellar)
        np.testing.assert_allclose(depths, expected, rtol=1e-6)

    def test_per_bin_heterogeneities(self):
        # Per-bin (per-visit) values equal separate calls for each visit
        calculator = TransitDepthCalculator()
        calculator.change_wavelength_bins(1e-6 * np.array([[1, 1.2], [1.2, 1.5], [3, 3.5], [4, 4.5]]))
        args = (isothermal_profile(1000), R_sun, M_jup, R_jup)
        visit1 = dict(T_het=4000, het_cov_frac=0.1, T_het2=5500, het2_cov_frac=0.05)
        visit2 = dict(T_het=4200, het_cov_frac=0.2, T_het2=5500, het2_cov_frac=0)
        _, depths1, _ = calculator.compute_depths(*args, T_star=5000, **visit1)
        _, depths2, _ = calculator.compute_depths(*args, T_star=5000, **visit2)
        per_bin = {name: np.r_[[visit1[name]] * 2, [visit2[name]] * 2] for name in visit1}
        _, depths, _ = calculator.compute_depths(*args, T_star=5000, **per_bin)
        np.testing.assert_allclose(depths, np.r_[depths1[:2], depths2[2:]])
        self.assertFalse(np.allclose(depths1, depths2))

    def test_eq_abundance_override(self):
        """gases/vmrs with equilibrium chemistry fix only those gases."""
        calc = TransitDepthCalculator(
            include_opacities=["CH4", "H2O", "CO2", "CS2"], downsample=20)
        profile = Profile.isothermal(900)
        args = (profile, R_sun, M_jup, R_jup)
        _, eq_depths, eq_info = calc.compute_depths(*args, full_output=True)
        _, depths, info = calc.compute_depths(
            *args, gases=["CS2", "CH4"], vmrs=[1e-5, 1e-9], full_output=True)

        abunds = info["atm_abundances"]
        self.assertTrue(np.allclose(abunds["CS2"], 1e-5, rtol=1e-4))
        self.assertTrue(np.allclose(abunds["CH4"], 1e-9, rtol=1e-4))
        # CH4 is far from constant in equilibrium, so this was an override
        eq_CH4 = eq_info["atm_abundances"]["CH4"]
        self.assertGreater(eq_CH4.max() / eq_CH4.min(), 10)
        for name, eq_abund in eq_info["atm_abundances"].items():
            if name not in ("CH4", "CS2"):
                self.assertTrue(np.array_equal(abunds[name], eq_abund), name)
        self.assertGreater(np.max(np.abs(depths - eq_depths)), 1e-5)

        # Same atmosphere, specified layer by layer
        custom = dict(eq_info["atm_abundances"])
        custom["CH4"] = np.full(len(profile.pressures), 1e-9)
        custom["CS2"] = np.full(len(profile.pressures), 1e-5)
        _, custom_depths, _ = calc.compute_depths(
            *args, logZ=None, CO_ratio=None, custom_abundances=custom)
        self.assertTrue(np.allclose(depths, custom_depths, rtol=1e-4))

        # Quenching leaves the fixed abundances alone
        _, _, quench_info = calc.compute_depths(
            *args, gases=["CS2", "CH4"], vmrs=[1e-5, 1e-9], P_quench=1e3,
            full_output=True)
        self.assertTrue(np.allclose(
            quench_info["atm_abundances"]["CH4"], 1e-9, rtol=1e-4))

        # A different abundance of the same gases must not recompile
        cache_size = platon._forward_model.transit_depths_core._cache_size()
        calc.compute_depths(*args, gases=["CS2", "CH4"], vmrs=[1e-5, 1e-9])
        calc.compute_depths(*args, gases=["CS2", "CH4"], vmrs=[1e-7, 1e-4])
        self.assertLessEqual(
            platon._forward_model.transit_depths_core._cache_size(),
            cache_size + 1)

        with self.assertRaises(ValueError):
            calc.compute_depths(*args, gases=["CS2"])
        with self.assertRaises(ValueError):
            calc.compute_depths(*args, gases=["CS2"], vmrs=[1e-5, 1e-6])
        with self.assertRaises(ValueError):   # opacity not loaded
            calc.compute_depths(*args, gases=["SO2"], vmrs=[1e-5])
        with self.assertRaises(ValueError):
            calc.compute_depths(*args, gases=["Xx"], vmrs=[1e-5])
        with self.assertRaises(TypeError):
            calc.compute_depths(*args, CH4_mult=0.1)

    def test_bounds_checking(self):
        Rp = 7.14e7
        Mp = 7.49e26
        Rs = 7e8
        T = 1200
        logZ = 0
        CO_ratio = 1.1
        calculator = TransitDepthCalculator()
        min_temperature = calculator.atm.min_temperature
        max_temperature = calculator.atm.max_temperature
        
        with self.assertRaises(AtmosphereError):
            calculator.compute_depths(isothermal_profile(min_temperature - 1), Rs, Mp, Rp, logZ=logZ, CO_ratio=CO_ratio)
        with self.assertRaises(AtmosphereError):
            calculator.compute_depths(isothermal_profile(max_temperature + 1), Rs, Mp, Rp, logZ=logZ, CO_ratio=CO_ratio)
        with self.assertRaises(ValueError):
            calculator.compute_depths(isothermal_profile(T), Rs, Mp, Rp, logZ=-2.1, CO_ratio=CO_ratio)
        with self.assertRaises(ValueError):
            calculator.compute_depths(isothermal_profile(T), Rs, Mp, Rp, logZ=3.1, CO_ratio=CO_ratio)
        with self.assertRaises(ValueError):
            calculator.compute_depths(isothermal_profile(T), Rs, Mp, Rp, logZ=logZ, CO_ratio=1e-4)

        with self.assertRaises(ValueError):
            calculator.compute_depths(isothermal_profile(T), Rs, Mp, Rp, logZ=logZ, CO_ratio=11)

        with self.assertRaises(ValueError):
            calculator.compute_depths(isothermal_profile(T), Rs, Mp, Rp, logZ=logZ, CO_ratio=CO_ratio, cloudtop_pressure=1e-4)

        with self.assertRaises(ValueError):
            calculator.compute_depths(isothermal_profile(T), Rs, Mp, Rp, logZ=logZ, CO_ratio=CO_ratio, cloudtop_pressure=1.1e8)

        # Infinity should be fine
        calculator.compute_depths(isothermal_profile(T), Rs, Mp, Rp, logZ=logZ, CO_ratio=CO_ratio, cloudtop_pressure=np.inf)
       
            
        
if __name__ == '__main__':
    unittest.main()
