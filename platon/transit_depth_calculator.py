import numpy as np

from . import _forward_model as fm
from ._forward_prep import prepare_forward_inputs, atm_info_dict
from .errors import AtmosphereError
from ._atmosphere_solver import AtmosphereSolver, DEFAULT_OPACITIES
from .TP_profile import Profile
from .terminator import TwoSectorTerminator


class TransitDepthCalculator:
    def __init__(self, include_condensation=True, ref_pressure=1e5,
                 include_opacities=DEFAULT_OPACITIES,
                 downsample=1, stellar_grid=None, logg_star=4.5, feh_star=0.):
        '''
        All physical parameters are in SI.

        Parameters
        ----------
        include_condensation : bool
            Whether to use equilibrium abundances that take condensation into
            account.
        ref_pressure : float
            The planetary radius is defined as the radius at this pressure
        include_opacities : list of str
            Species whose line opacities are loaded.  Absorption by any other
            species (e.g. C2H2, PH3, FeH, SiO, OH, Fe, Ca) is not accounted
            for, even if it is abundant in equilibrium.
        downsample : int
            Use only every downsample-th wavelength of the opacity data.
        stellar_grid : str, optional
            "newera" for the NewEra grid (Hauschildt et al. 2025), included
            in PLATON's data files, or a file in the format
            described in _atmosphere_solver._load_stellar_grid.  Used instead
            of the built-in temperature-only spectra for T_star, T_het and
            T_het2, interpolated to logg_star (cgs) and feh_star.
        '''
        self.atm = AtmosphereSolver(include_condensation, ref_pressure,
                                    include_opacities, downsample,
                                    stellar_grid, logg_star, feh_star)

    def change_wavelength_bins(self, bins, throughputs=None):
        """Specify wavelength bins, instead of using the full wavelength grid
        in self.lambda_grid.  This makes the code much faster, as
        `compute_depths` will only compute depths at wavelengths that fall
        within a bin.

        Parameters
        ----------
        bins : array_like, shape (N,2)
            Wavelength bins, where bins[i][0] is the start wavelength and
            bins[i][1] is the end wavelength for bin i. If bins is None, resets
            the calculator to its unbinned state.
        throughputs : list of length N, optional
            Throughput (e.g. a photometric filter's response curve) for each
            bin, multiplying the weights of the bin average; only wavelengths
            within the bin contribute.  Each entry is None (uniform
            throughput) or an interpolator function, such as
            scipy.interpolate.interp1d, that takes an array of wavelengths
            in meters and returns the throughputs.  The interpolator must
            cover the whole bin: for a curve narrower than its bin, use e.g.
            interp1d(..., bounds_error=False, fill_value=0).
        """
        self.atm.change_wavelength_bins(bins, throughputs)

    def _validate_params(self, T, logZ, CO_ratio, cloudtop_pressure):
        self.atm._validate_params(T, logZ, CO_ratio, cloudtop_pressure)

    def compute_depths(self, t_p_profile, star_radius, planet_mass,
                       planet_radius, logZ=0, CO_ratio=0.53,
                       gases=None, vmrs=None,
                       add_gas_absorption=True, add_H_minus_absorption=True,
                       add_scattering=True, scattering_factor=1,
                       scattering_slope=4, scattering_ref_wavelength=1e-6,
                       add_collisional_absorption=True,
                       cloudtop_pressure=np.inf, cloud_fraction=1,
                       custom_abundances=None,
                       T_star=None, T_het=None, het_cov_frac=None,
                       ri=None, frac_scale_height=1, number_density=0,
                       part_size=1e-6, part_size_std=0.5, P_quench=1e-99,
                       full_output=False, min_abundance=1e-99,
                       min_cross_sec=1e-99, stellar_blackbody=False,
                       zero_opacities=[], T_het2=None, het2_cov_frac=None):
        '''
        Computes transit depths at a range of wavelengths.  To choose bins,
        call change_wavelength_bins().

        Parameters
        ----------
        t_p_profile : Profile or TwoSectorTerminator
            A Profile object describing the T/P profile, or a cold and hot
            TwoSectorTerminator. For an isothermal Profile, use
            Profile.isothermal.
        star_radius : float
            Radius of the star
        planet_mass : float
            Mass of the planet, in kg
        planet_radius : float
            Radius of the planet at 100,000 Pa. Must be in metres.
        logZ : float
            Base-10 logarithm of the metallicity, in solar units
        CO_ratio : float, optional
            C/O atomic ratio in the atmosphere.  The solar value is 0.53.
        gases : list of str, optional
            Gases with vertically constant abundances.  If logZ and CO_ratio
            are None, these are the only gases in the atmosphere.  Otherwise,
            they override the equilibrium abundances of these gases, while
            every other species stays at its equilibrium abundance (which
            is not renormalized, so this is meant for trace gases).  For
            example, gases=["CS2", "CH4"] with vmrs=[1e-6, 1e-8] enhances
            CS2 (a photochemical product) and depletes CH4.
        vmrs : list of float, optional
            Volume mixing ratio of each gas in `gases`
        add_gas_absorption: float, optional
            Whether gas absorption is accounted for
        add_H_minus_absorption: bool, optional
            Whether H- bound-free and free-free absorption is added in.  It
            is skipped if gases/custom_abundances do not include both el
            and H.
        add_scattering : bool, optional
            whether Rayleigh scattering is taken into account
        scattering_factor : float, optional
            if `add_scattering` is True, make scattering this many
            times as strong. If `scattering_slope` is 4, corresponding to
            Rayleigh scattering, the absorption coefficients are simply
            multiplied by `scattering_factor`. If slope is not 4,
            `scattering_factor` is defined such that the absorption coefficient
            is that many times as strong as Rayleigh scattering at
            `scattering_ref_wavelength`.
        scattering_slope : float, optional
            Wavelength dependence of scattering, with 4 being Rayleigh.
        scattering_ref_wavelength : float, optional
            Scattering is `scattering_factor` as strong as Rayleigh at this
            wavelength, expressed in metres.
        add_collisional_absorption : float, optional
            Whether collisionally induced absorption is taken into account
        cloudtop_pressure : float, optional
            Pressure level (in Pa) below which light cannot penetrate.
            Use np.inf for a cloudless atmosphere.
        cloud_fraction : float, optional
            Fraction of the terminator covered by clouds, between 0 and 1.
            If less than 1, the transit depths are computed as
            cloud_fraction * cloudy_depths + (1 - cloud_fraction) *
            clear_depths, where the clear spectrum has no cloud deck,
            parametric haze, or Mie scattering (but keeps Rayleigh
            scattering).  With full_output, all depths are blended, while
            the other info_dict quantities describe the cloudy atmosphere.
        custom_abundances : str or dict of np.ndarray, optional
            If specified, overrides `logZ` and `CO_ratio`.  The recommended
            format is a dictionary mapping species names to abundance
            profiles: 1D arrays with one element per atmospheric layer
            (ordered by increasing pressure, matching t_p_profile.pressures),
            so that custom_abundances['Na'][i]
            is the fractional number abundance of Na at the i-th layer.
            Alternatively, can specify a filename, in which case the
            abundances are read from a file in the format of the EOS/ files
            (identical to ExoTransmit's EOS files); or, in the legacy
            format, a dictionary mapping species names to (N_T, N_P) arrays
            on the temperature/pressure grid, so that
            custom_abundances['Na'][3,4] would mean the fractional number
            abundance of Na at a temperature of self.T_grid[3] and pressure
            of self.P_grid[4].  Grid-format abundances are interpolated
            onto the atmospheric layers.
        T_star : float, optional
            Effective temperature of the star.  If you specify this and
            use wavelength binning, the wavelength binning becomes
            more accurate.
        T_het, het_cov_frac : float or array, optional
            Temperature and covering fraction of an unocculted stellar
            heterogeneity, cooler (spots) or hotter (faculae) than the
            photosphere, for the transit light source effect.  With
            wavelength bins set, they may be arrays with one value per bin
            (e.g. for visits at different stellar activity levels).
        T_het2, het2_cov_frac : float or array, optional
            A second heterogeneity, as above.
        ri : complex, optional
            Complex refractive index n - ik (where k > 0) of the particles
            responsible for Mie scattering.  If provided, Mie scattering will
            be computed.  In that case, scattering_factor and scattering_slope
            must be set to 1 and 4 (the default values) respectively.
        frac_scale_height : float, optional
            The number density of Mie scattering particles is proportional to
            P^(1/frac_scale_height).  This is similar to, but a bit different
            from, saying that the scale height of the particles is
            frac_scale_height times that of the gas.
        number_density: float, optional
            The number density (in m^-3) of Mie scattering particles
        part_size : float, optional
            The mean radius of Mie scattering particles.  The distribution is
            assumed to be log-normal, with a standard deviation of part_size_std
        part_size_std : float, optional
            The geometric standard deviation of particle radii. We recommend
            leaving this at the default value of 0.5.
        P_quench : float, optional
            Quench pressure in Pa.
        stellar_blackbody : bool, optional
            Whether to use a blackbody for the stellar spectrum instead of a
            PHOENIX model
        zero_opacities : list of strings
            List of molecules to zero opacities for
        full_output : bool, optional
            If True, returns info_dict as a third return value.

        Raises
        ------
        ValueError
            Raised when invalid parameters are passed to the method

        Returns
        -------
        wavelengths : array of float
            Central wavelengths, in metres
        transit_depths : array of float
            Transit depths at `wavelengths`
        info_dict : dict
            Returned if full_output is True, containing intermediate quantities
            calculated by the method.  These are: absorption_coeff_atm, tau_los,
            contrib, unbinned_stellar_spectrum, binned_stellar_spectrum, radii, P_profile, T_profile, mu_profile,
            atm_abundances, unbinned_depths, unbinned_wavelengths,
            unbinned_correction_factors.  unbinned_depths are already
            corrected for stellar spots (multiplied by
            unbinned_correction_factors).
       '''
        hets = [T_star if T_het is None else T_het, 0 if het_cov_frac is None else het_cov_frac,
                T_star if T_het2 is None else T_het2, 0 if het2_cov_frac is None else het2_cov_frac]
        if any(np.ndim(x) for x in hets):
            # Per-bin heterogeneities: one calculation per distinct set
            kwargs, code = dict(locals()), self.compute_depths.__code__
            kwargs = {name: kwargs[name] for name in code.co_varnames[1:code.co_argcount]}
            rows = np.column_stack(np.broadcast_arrays(*hets))
            depths = np.zeros(len(rows))
            for i, row in enumerate(np.unique(rows, axis=0)):
                wavelengths, visit_depths, visit_info = self.compute_depths(**dict(
                    kwargs, T_het=row[0], het_cov_frac=row[1], T_het2=row[2], het2_cov_frac=row[3]))
                visit = np.all(rows == row, axis=1)
                depths[visit] = visit_depths[visit]
                info = visit_info if i == 0 else info
            return wavelengths, depths, info

        if isinstance(t_p_profile, TwoSectorTerminator):
            if cloud_fraction != 1:
                raise ValueError(
                    "cloud_fraction must be 1 for a TwoSectorTerminator; "
                    "use cold_fraction for its area weighting")
            common = dict(
                logZ=logZ, CO_ratio=CO_ratio,
                gases=gases, vmrs=vmrs,
                add_gas_absorption=add_gas_absorption,
                add_H_minus_absorption=add_H_minus_absorption,
                add_scattering=add_scattering,
                scattering_ref_wavelength=scattering_ref_wavelength,
                add_collisional_absorption=add_collisional_absorption,
                cloud_fraction=1, custom_abundances=custom_abundances,
                T_star=T_star, T_het=T_het, het_cov_frac=het_cov_frac,
                T_het2=T_het2, het2_cov_frac=het2_cov_frac, ri=ri,
                frac_scale_height=frac_scale_height,
                number_density=number_density, part_size=part_size,
                part_size_std=part_size_std, P_quench=P_quench,
                full_output=full_output, min_abundance=min_abundance,
                min_cross_sec=min_cross_sec,
                stellar_blackbody=stellar_blackbody,
                zero_opacities=zero_opacities)

            def run_sector(sector):
                return self.compute_depths(
                    sector.profile, star_radius, planet_mass, planet_radius,
                    scattering_factor=sector.scattering_factor,
                    scattering_slope=sector.scattering_slope,
                    cloudtop_pressure=sector.cloudtop_pressure,
                    **common)

            fraction = t_p_profile.cold_fraction
            if not full_output and fraction in (0, 1):
                return run_sector(
                    t_p_profile.cold if fraction == 1 else t_p_profile.hot)

            cold_wavelengths, cold_depths, cold_info = run_sector(
                t_p_profile.cold)
            _, hot_depths, hot_info = run_sector(t_p_profile.hot)
            depths = fraction * cold_depths + (1 - fraction) * hot_depths
            if not full_output:
                return cold_wavelengths, depths, None

            info = {
                name: cold_info[name]
                for name in (
                    "unbinned_wavelengths", "unbinned_stellar_spectrum",
                    "unbinned_correction_factors", "binned_stellar_spectrum")
                if name in cold_info
            }
            info["unbinned_depths"] = \
                fraction * cold_info["unbinned_depths"] + \
                (1 - fraction) * hot_info["unbinned_depths"]
            info["cold_fraction"] = fraction
            info["sectors"] = {"cold": cold_info, "hot": hot_info}
            return cold_wavelengths, depths, info

        if not isinstance(t_p_profile, Profile):
            raise TypeError("t_p_profile must be a Profile object from "
                            "platon.TP_profile or a TwoSectorTerminator")
        if cloud_fraction < 0 or cloud_fraction > 1:
            raise ValueError("cloud_fraction must be between 0 and 1")
        T_profile = np.asarray(t_p_profile.temperatures, dtype=np.float64)
        P_profile = np.asarray(t_p_profile.pressures, dtype=np.float64)

        prep_kwargs = dict(
            star_radius=star_radius, planet_mass=planet_mass,
            planet_radius=planet_radius, P_profile=P_profile,
            T_profile=T_profile, logZ=logZ, CO_ratio=CO_ratio,
            gases=gases, vmrs=vmrs,
            add_gas_absorption=add_gas_absorption,
            add_H_minus_absorption=add_H_minus_absorption,
            add_scattering=add_scattering,
            scattering_factor=scattering_factor,
            scattering_slope=scattering_slope,
            scattering_ref_wavelength=scattering_ref_wavelength,
            add_collisional_absorption=add_collisional_absorption,
            cloudtop_pressure=cloudtop_pressure,
            custom_abundances=custom_abundances, T_star=T_star, T_het=T_het,
            het_cov_frac=het_cov_frac, T_het2=T_het2, het2_cov_frac=het2_cov_frac, ri=ri,
            frac_scale_height=frac_scale_height,
            number_density=number_density, part_size=part_size,
            part_size_std=part_size_std, P_quench=P_quench,
            min_abundance=min_abundance, min_cross_sec=min_cross_sec,
            zero_opacities=zero_opacities,
            stellar_blackbody=stellar_blackbody,
            bot_pressure=cloudtop_pressure)
        if cloud_fraction < 1:
            # Clear terminator: no cloud deck, parametric haze, or Mie
            # scattering; Rayleigh scattering remains
            prep_kwargs_clear = dict(
                prep_kwargs, cloudtop_pressure=np.inf, bot_pressure=np.inf,
                scattering_factor=1, scattering_slope=4, ri=None,
                number_density=0)
            if cloud_fraction == 0:
                prep_kwargs = prep_kwargs_clear

        cfg, inputs, host = prepare_forward_inputs(self.atm, **prep_kwargs)

        if full_output:
            out = fm.transit_core(cfg, self.atm.device_data(), inputs)
            clear_out = None
            if 0 < cloud_fraction < 1:
                clear = prepare_forward_inputs(self.atm, **prep_kwargs_clear)
                clear_out = fm.transit_core(clear[0], self.atm.device_data(),
                                            clear[1])
            binned = np.array(out.binned_depths, dtype=np.float64)
            unbound = bool(out.atm.unbound)
            if clear_out is not None:
                binned = cloud_fraction * binned + (1 - cloud_fraction) * \
                    np.array(clear_out.binned_depths, dtype=np.float64)
                unbound = unbound or bool(clear_out.atm.unbound)
        elif 0 < cloud_fraction < 1 and min_cross_sec == 1e-99:
            # Fused core: shares abundances, hydrostatics, absorption opacity,
            # and the tau matmul, then adds each terminator's scattering.
            cloudy, clear_binned, unbound = fm.split_transit_dual_result(
                np.asarray(fm.transit_depths_dual_core(
                    cfg, self.atm.device_data(), inputs)))
            binned = cloud_fraction * np.array(cloudy, dtype=np.float64) + \
                (1 - cloud_fraction) * np.array(clear_binned,
                                                dtype=np.float64)
        elif 0 < cloud_fraction < 1:
            # Non-default min_cross_sec: its floor applies per terminator,
            # which the fused core cannot reproduce; run both separately
            clear = prepare_forward_inputs(self.atm, **prep_kwargs_clear)
            res = fm.transit_depths_core(cfg, self.atm.device_data(), inputs)
            clear_res = fm.transit_depths_core(
                clear[0], self.atm.device_data(), clear[1])
            binned, unbound = fm.split_transit_result(np.asarray(res))
            clear_binned, clear_unbound = fm.split_transit_result(
                np.asarray(clear_res))
            binned = cloud_fraction * np.array(binned, dtype=np.float64) + \
                (1 - cloud_fraction) * np.array(clear_binned,
                                                dtype=np.float64)
            unbound = unbound or clear_unbound
        else:
            binned, unbound = fm.split_transit_result(np.asarray(
                fm.transit_depths_core(cfg, self.atm.device_data(), inputs)))
            binned = np.array(binned, dtype=np.float64)

        if unbound:
            raise AtmosphereError("Atmosphere unbound: height > hill radius")

        binned_depths = binned
        if self.atm.wavelength_bins is None:
            binned_wavelengths = np.array(self.atm.lambda_grid)
        else:
            binned_wavelengths = np.array(
                self.atm._bin_info["bin_wavelengths"])

        if not full_output:
            return binned_wavelengths, binned_depths, None

        n = host["n_above"]
        atm_info = atm_info_dict(self.atm, out, host)
        stellar = np.array(out.stellar_spectrum, dtype=np.float64)
        corr = np.array(out.correction_factors, dtype=np.float64)
        depths_uncorr = np.array(out.depths, dtype=np.float64)
        if clear_out is not None:
            depths_uncorr = cloud_fraction * depths_uncorr + \
                (1 - cloud_fraction) * np.array(clear_out.depths,
                                                dtype=np.float64)
        atm_info["tau_los"] = np.array(out.tau_los)[:, :n - 1]
        atm_info["contrib"] = atm_info["tau_los"] * np.exp(-atm_info["tau_los"])
        atm_info["contrib"] /= np.sum(atm_info["contrib"], axis=1)[:,np.newaxis]
        
        atm_info["unbinned_wavelengths"] = np.array(self.atm.lambda_grid)
        atm_info["unbinned_stellar_spectrum"] = stellar
        atm_info["unbinned_correction_factors"] = corr
        atm_info["unbinned_depths"] = depths_uncorr * corr
        if self.atm.wavelength_bins is None:
            atm_info["binned_stellar_spectrum"] = stellar
        else:
            atm_info["binned_stellar_spectrum"] = np.array(
                [np.median(stellar[l:r])
                 for (l, r) in self.atm._bin_info["bin_ranges"]])

        return binned_wavelengths, binned_depths, atm_info
