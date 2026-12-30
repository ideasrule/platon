import copy
import multiprocessing

import numpy as np
import scipy.special
import emcee
from dynesty import NestedSampler
import dynesty.utils

from .psis import psisloo
from .transit_depth_calculator import TransitDepthCalculator
from .eclipse_depth_calculator import EclipseDepthCalculator
from ._atmosphere_solver import DEFAULT_OPACITIES, get_species_names
from .fit_info import FitInfo

from .constants import M_jup, R_jup, R_earth, M_earth, R_sun
from ._params import _UniformParam
from .errors import AtmosphereError
from ._output_writer import write_param_estimates_file
from .TP_profile import Profile
from .terminator import TwoSectorTerminator, label_by_temperature
from .retrieval_result import RetrievalResult


# Stellar heterogeneity parameters, which can differ between transit visits
_HET_PARAMS = ("T_het", "het_cov_frac", "T_het2", "het2_cov_frac")


def _limit_worker_threads():
    '''Pool initializer: one BLAS thread per worker, to avoid
    oversubscribing the CPU when many workers train networks at once.'''
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)


def _eq_gases(fit_info):
    '''Gases whose abundances are set by log_<gas> parameters (e.g. log_CS2)
    in an equilibrium retrieval, overriding their equilibrium abundances.
    Raises ValueError if a fit parameter that was never given a default
    value is not one of these.'''
    gases = []
    params = fit_info.all_params
    free_retrieval = any(name in params and params[name].best_guess
                         for name in ("fit_vmr", "fit_clr"))
    if not free_retrieval:
        species = get_species_names()
        gases = [name[4:] for name, param in params.items()
                 if name.startswith("log_") and name[4:] in species
                 and param.best_guess is not None]
    unknown = [name for name in getattr(fit_info, "undeclared_params", [])
               if name[4:] not in gases]
    if unknown:
        raise ValueError(
            "Unknown fit parameters: {}.  Only log_<gas>, in an equilibrium "
            "retrieval, can be fit without a default value in "
            "get_default_fit_info".format(unknown))
    return gases


def _include_opacities(fit_info, eq_gases=()):
    '''The calculators' default opacities, plus those of any other gas being
    fit (e.g. CS2), so that retrievals can use every gas PLATON has
    cross sections for'''
    default = list(DEFAULT_OPACITIES)
    extra = [g for g in list(getattr(fit_info, "gases", [])) + list(eq_gases)
             if g not in default and g not in ["H2", "He", "H2-He", "N2", "O2", "el", "H"]]
    return default + extra

class CombinedRetriever:
    def pretty_print(self, fit_info):
        if not hasattr(self, "last_ln_like"):
            return

        # The prior is only evaluated here, not on every likelihood call
        ln_prob = fit_info._ln_prior(self.last_params) + self.last_ln_like
        line = "ln_prob={:.2e}\t".format(ln_prob)
        units = {"Rs": (R_sun, "R_sun"), "Mp": (M_jup, "M_jup"),
                 "Rp": (R_jup, "R_jup")}
        ppm_names = self._offset_names(fit_info) | {"error_excess"}

        for name, value in zip(fit_info.fit_param_names, self.last_params):
            unit = ""
            if name in units:
                divisor, unit = units[name]
                value /= divisor

            if name == "T" or name.endswith(".T"):
                format_str = "{:4.0f}"
                unit = "K"
            elif abs(value) < 1e4: format_str = "{:.2f}"
            else: format_str = "{:.2e}"

            if name in ppm_names:
                unit = "ppm"
                value *= 1e6

            line += ("{}=" + format_str + " " + unit + "\t").format(name, value)

        return line

    def _validate_params(self, fit_info, calculator):
        # This assumes that the valid parameter space is rectangular, so that
        # the bounds for each parameter can be treated separately. Unfortunately
        # there is no good way to validate Gaussian parameters, which have
        # infinite range.
        fit_info = copy.deepcopy(fit_info)
        terminator_param = fit_info.all_params.get("transit_terminator")
        terminator = None if terminator_param is None else \
            terminator_param.best_guess

        if terminator is not None:
            cloud_fraction = fit_info.all_params["cloud_fraction"].best_guess
            if cloud_fraction != 1 or \
               "cloud_fraction" in fit_info.fit_param_names:
                raise ValueError(
                    "cloud_fraction must be fixed at 1 for a "
                    "TwoSectorTerminator")

        if fit_info.all_params["n"].best_guess is None:
            # Not using Mie scattering
            if fit_info.all_params["log_number_density"].best_guess != -np.inf:
                raise ValueError("log number density must be -inf if not using Mie scattering")
        else:
            if fit_info.all_params["log_scatt_factor"].best_guess != 0:
                raise ValueError("log scattering factor must be 0 if using Mie scattering")

        uniform_params = [(name, fit_info.all_params[name])
                          for name in fit_info.fit_param_names
                          if isinstance(fit_info.all_params[name], _UniformParam)]

        for name, param in uniform_params:
            if param.best_guess < param.low_lim \
               or param.best_guess > param.high_lim:
                raise ValueError(
                    "Value {} for {} not between low and high limits {}-{}".format(
                        param.best_guess, name, param.low_lim, param.high_lim))
            if param.low_lim >= param.high_lim:
                raise ValueError(
                    "low_lim for {} is higher than high_lim".format(name))

        if terminator is None:
            for name, param in uniform_params:
                for lim in [param.low_lim, param.high_lim]:
                    param.best_guess = lim
                    calculator._validate_params(
                        fit_info._get("T"),
                        fit_info._get("logZ"),
                        fit_info._get("CO_ratio"),
                        10**fit_info._get("log_cloudtop_P"))
            return

        best = [fit_info.all_params[name].best_guess
                for name in fit_info.fit_param_names]
        params = fit_info._interpret_param_array(best)
        sectors = terminator.sectors_from_params(params)
        for sector in sectors:
            calculator._validate_params(
                sector.profile.temperatures, params["logZ"],
                params["CO_ratio"], sector.cloudtop_pressure)
        for name, param in uniform_params:
            if name not in (
                    "logZ", "CO_ratio", "sector1.log_cloudtop_P",
                    "sector2.log_cloudtop_P"):
                continue
            for limit in (param.low_lim, param.high_lim):
                for label, sector in zip(("sector1", "sector2"), sectors):
                    logZ = limit if name == "logZ" else params["logZ"]
                    ratio = limit if name == "CO_ratio" else \
                        params["CO_ratio"]
                    cloudtop = 10**limit if \
                        name == f"{label}.log_cloudtop_P" else \
                        sector.cloudtop_pressure
                    calculator._validate_params(
                        sector.profile.temperatures, logZ, ratio, cloudtop)

    @staticmethod
    def _offset_names(fit_info):
        """Names of the per-instrument offset parameters in fit_info."""
        names = set()
        for key in ("transit_offsets", "eclipse_offsets"):
            param = fit_info.all_params.get(key)
            if param is not None and param.best_guess is not None:
                names.update(param.best_guess.keys())
        return names

    @staticmethod
    def _apply_offsets(depths, params_dict, kind):
        """Adds each named offset in params_dict[kind + "_offsets"] (kind is
        "transit" or "eclipse") to its index range of the calculated depths,
        in place."""
        offsets = params_dict.get(kind + "_offsets")
        if offsets is not None:
            for name, (start, end) in offsets.items():
                depths[start:end] += params_dict[name]

    @staticmethod
    def _visit_hets(params, n_points):
        """T_het, het_cov_frac, T_het2, het2_cov_frac, as arrays with one value per point
        if any visit in transit_visits has its own value."""
        hets = {name: params[name] for name in _HET_PARAMS}
        visits = params.get("transit_visits") or {}
        for name in hets:
            own = [(r, params[v + "." + name]) for v, r in visits.items()
                   if params[v + "." + name] is not None]
            if own:
                shared = hets[name] if hets[name] is not None else \
                    params["T_star"] if name.startswith("T") else 0
                hets[name] = np.full(n_points, shared, float)
                for (start, end), value in own:
                    hets[name][start:end] = value
        return hets

    @staticmethod
    def convert_clr_to_vmr(clrs):
        clr_bkg = -np.sum(clrs)
        clrs_with_bkg = np.append(clrs, clr_bkg)
        geometric_mean = 1 / np.sum(np.exp(clrs_with_bkg))
        vmrs_with_bkg = np.exp(clrs_with_bkg + np.log(geometric_mean))
        assert(np.around(np.sum(vmrs_with_bkg), decimals=5) == 1)
        return vmrs_with_bkg

    @staticmethod
    def _gaussian_ln_like(model, measured, errors, error_excess):
        """Log likelihood of each measured depth, with error_excess added in
        quadrature to its error."""
        variance = errors**2 + error_excess**2
        return -0.5 * ((model - measured)**2 / variance +
                       np.log(2 * np.pi * variance))

    @staticmethod
    def _check_profile(profile):
        """Raises AtmosphereError if any temperature of a Profile or
        TwoSectorTerminator is NaN."""
        if np.any(np.isnan(CombinedRetriever._profile_to_array(profile)[1:])):
            raise AtmosphereError("Invalid T/P profile")

    def _ln_like(self, params, transit_calc, eclipse_calc, fit_info, measured_transit_depths,
                 measured_transit_errors, measured_eclipse_depths,
                 measured_eclipse_errors, ret_best_fit=False,
                 lnlike_per_point=False,
                 zero_opacities=[], eq_gases=()):
        '''Returns -inf if params are invalid.  Otherwise, returns the total
        log likelihood; or the log likelihood of every data point if
        lnlike_per_point; or (transit depths, transit info dict, eclipse
        depths, eclipse info dict, pointwise log likelihoods) if
        ret_best_fit.'''
        if not fit_info._within_limits(params):
            return -np.inf

        params_dict = fit_info._interpret_param_array(params)
        logZ = params_dict["logZ"]
        CO_ratio = params_dict["CO_ratio"]
        cloud_fraction = params_dict.get("cloud_fraction", 1)
        transit_terminator = params_dict.get("transit_terminator")

        if not 0 <= cloud_fraction <= 1:
            return -np.inf
        if transit_terminator is not None:
            if cloud_fraction != 1 or not 0 <= params_dict["sector1.fraction"] <= 1:
                return -np.inf
        if params_dict["Rs"] <= 0 or params_dict["Mp"] <= 0:
            return -np.inf

        # Priors with infinite range (e.g. Gaussian) can be outside the grids
        cloudtop_Ps = (10.0**params_dict["sector1.log_cloudtop_P"],
                       10.0**params_dict["sector2.log_cloudtop_P"]) \
            if transit_terminator is not None \
            else (10.0**params_dict["log_cloudtop_P"],)
        try:
            if transit_calc is not None:
                for cloudtop_P in cloudtop_Ps:
                    transit_calc.atm._validate_params(
                        transit_calc.atm.max_temperature, logZ, CO_ratio,
                        cloudtop_P)
            if eclipse_calc is not None:
                eclipse_calc.atm._validate_params(
                    eclipse_calc.atm.max_temperature, logZ, CO_ratio,
                    10.0**params_dict["log_cloudtop_P"])
        except ValueError:
            return -np.inf

        gases = None
        vmrs = None
        if params_dict["fit_vmr"] or params_dict["fit_clr"]:
            assert(logZ is None and CO_ratio is None)
            gases = fit_info.gases
            if params_dict["fit_vmr"]:
                vmrs = [10.**params_dict[f'log_{gas}'] for gas in gases[:-1]]
                vmrs.append(1 - np.sum(vmrs))
                if vmrs[-1] < 0: return -np.inf
            else:
                clrs = [params_dict[f'clr_{gas}'] for gas in gases[:-1]]
                vmrs = self.convert_clr_to_vmr(clrs)
                if np.min(vmrs) < fit_info.clr_low_lim: return -np.inf
        elif eq_gases:
            # Equilibrium chemistry, except for these gases
            gases = list(eq_gases)
            vmrs = [10.**params_dict[f'log_{gas}'] for gas in gases]

        if params_dict.get("n") is not None and "log_k" in params_dict:
            ri = params_dict["n"] - 1j * 10**params_dict["log_k"]
        else:
            ri = None

        # Arguments shared by the transit and eclipse depth calculators
        depth_kwargs = dict(
            star_radius=params_dict["Rs"], planet_mass=params_dict["Mp"],
            planet_radius=params_dict["Rp"], T_star=params_dict["T_star"],
            logZ=logZ, CO_ratio=CO_ratio, gases=gases, vmrs=vmrs,
            scattering_factor=10.0**params_dict["log_scatt_factor"],
            scattering_slope=params_dict["scatt_slope"],
            cloudtop_pressure=10.0**params_dict["log_cloudtop_P"],
            frac_scale_height=params_dict["frac_scale_height"],
            number_density=10.0**params_dict["log_number_density"],
            part_size=10.**params_dict["log_part_size"], ri=ri,
            P_quench=10.**params_dict["log_P_quench"],
            full_output=ret_best_fit, zero_opacities=zero_opacities)
        error_excess = params_dict["error_excess"]

        ln_likelihood = np.array([])
        transit_depths = transit_info = eclipse_depths = eclipse_info = None

        try:
            if measured_transit_depths is not None:
                if transit_terminator is None:
                    transit_profile_type = params_dict.get(
                        "transit_profile_type", "isothermal")
                    if transit_profile_type == "isothermal" and \
                       params_dict.get("T_transit") is None and params_dict["T"] is None:
                        raise ValueError(
                            "Must fit for T if using transit depths")
                    transit_profile = Profile.from_params_dict(
                        transit_profile_type, params_dict, suffix="_transit")
                else:
                    transit_profile = transit_terminator.from_params(
                        params_dict)
                self._check_profile(transit_profile)

                _, transit_depths, transit_info = transit_calc.compute_depths(
                    transit_profile, cloud_fraction=cloud_fraction,
                    **self._visit_hets(params_dict, len(measured_transit_depths)),
                    **depth_kwargs)
                self._apply_offsets(transit_depths, params_dict, "transit")
                ln_likelihood = np.append(ln_likelihood, self._gaussian_ln_like(
                    transit_depths, measured_transit_depths,
                    measured_transit_errors, error_excess))

            if measured_eclipse_depths is not None:
                if params_dict["profile_type"] == "isothermal" and params_dict["T"] is None:
                    raise ValueError(
                        "Must fit for T when profile_type is isothermal")
                eclipse_profile = Profile.from_params_dict(
                    params_dict["profile_type"], params_dict)
                self._check_profile(eclipse_profile)

                _, eclipse_depths, eclipse_info = eclipse_calc.compute_depths(
                    eclipse_profile, T_het=params_dict["T_het"],
                    het_cov_frac=params_dict["het_cov_frac"], **depth_kwargs)
                self._apply_offsets(eclipse_depths, params_dict, "eclipse")
                ln_likelihood = np.append(ln_likelihood, self._gaussian_ln_like(
                    eclipse_depths, measured_eclipse_depths,
                    measured_eclipse_errors, error_excess))

        except AtmosphereError:
            return -np.inf

        if not ret_best_fit and np.any(np.isnan(ln_likelihood)):
            # A numerical failure in the forward model must not reach the
            # sampler: nautilus trains its networks on log likelihoods and
            # crashes on NaN, and other samplers would silently misbehave.
            if lnlike_per_point:
                return np.full_like(ln_likelihood, -np.inf)
            return -np.inf

        self.last_params = params
        self.last_ln_like = ln_likelihood.sum()

        if ret_best_fit:
            # Attach the full (untruncated) T/P profiles so that downstream
            # code (RetrievalResult.random_TP_profiles, Plotter) has them
            if transit_info is not None:
                transit_info["full_TP_profile"] = \
                    self._profile_to_array(transit_profile)
            if eclipse_info is not None:
                eclipse_info["full_TP_profile"] = \
                    self._profile_to_array(eclipse_profile)
            return transit_depths, transit_info, eclipse_depths, eclipse_info, ln_likelihood

        if lnlike_per_point:
            return ln_likelihood

        return self.last_ln_like

    @staticmethod
    def _profile_to_array(profile):
        """Converts a Profile to a (2, N) array [P, T], or a TwoSectorTerminator
        to a (3, N) array [P, T_cold, T_hot].  Pressures are in Pa,
        temperatures in K."""
        if isinstance(profile, TwoSectorTerminator):
            cold = profile.cold.profile
            hot = profile.hot.profile
            return np.array([
                np.asarray(cold.pressures, dtype=np.float64),
                np.asarray(cold.temperatures, dtype=np.float64),
                np.asarray(hot.temperatures, dtype=np.float64)])
        return np.array([
            np.asarray(profile.pressures, dtype=np.float64),
            np.asarray(profile.temperatures, dtype=np.float64)])

    def _make_ln_like(self, data, fit_info, include_condensation,
                      zero_opacities, transit_throughputs, eclipse_throughputs):
        '''Creates the depth calculators for data, which is (transit_bins,
        transit_depths, transit_errors, eclipse_bins, eclipse_depths,
        eclipse_errors), and returns ln_like(params, **kwargs), which calls
        _ln_like on that data.'''
        transit_bins, transit_depths, transit_errors, \
            eclipse_bins, eclipse_depths, eclipse_errors = data
        transit_calc = None
        eclipse_calc = None
        eq_gases = _eq_gases(fit_info)
        include_opacities = _include_opacities(fit_info, eq_gases)
        if transit_bins is not None:
            transit_calc = TransitDepthCalculator(
                include_condensation=include_condensation,
                include_opacities=include_opacities,
                **fit_info._stellar_grid_options())
            transit_calc.change_wavelength_bins(transit_bins,
                                                transit_throughputs)
            self._validate_params(fit_info, transit_calc)
        if eclipse_bins is not None:
            eclipse_calc = EclipseDepthCalculator(
                include_condensation=include_condensation,
                include_opacities=include_opacities)
            eclipse_calc.change_wavelength_bins(eclipse_bins,
                                                eclipse_throughputs)

        def ln_like(params, **kwargs):
            return self._ln_like(
                params, transit_calc, eclipse_calc, fit_info,
                transit_depths, transit_errors, eclipse_depths, eclipse_errors,
                zero_opacities=zero_opacities, eq_gases=eq_gases, **kwargs)
        return ln_like

    def _verbose_ln_like(self, ln_like, fit_info):
        '''Wraps ln_like so that it prints the evaluated parameters on about
        1 in 100 calls'''
        def wrapped(params):
            result = ln_like(params)
            if np.random.randint(100) == 0:
                print("\nEvaluated params: {}".format(self.pretty_print(fit_info)))
            return result
        return wrapped

    @staticmethod
    def _ln_probs(fit_info, samples, ln_likes):
        '''Log posterior probability (up to a constant) of each sample'''
        return ln_likes + np.array([fit_info._ln_prior(p) for p in samples])

    def _make_result(self, ln_like, fit_info, data, retrieval_type,
                     sampler_result, samples, ln_probs, equal_samples,
                     num_final_samples):
        '''Writes the parameter estimates to a file, then packages the
        sampler's output, the best fit (the sample with the highest ln_prob),
        and the spectra of num_final_samples posterior samples into a
        RetrievalResult.  equal_samples, the equally weighted posterior
        samples, are shuffled in place and stored in the RetrievalResult.'''
        best_params_arr = samples[np.argmax(ln_probs)]
        np.random.shuffle(equal_samples)

        # Two-sector parameters are reported as cold/hot by temperature
        labels, labelled = label_by_temperature(
            fit_info, np.vstack([equal_samples, best_params_arr]))
        divisors, new_labels = self._get_divisors_labels(
            np.median(labelled[:-1], axis=0), labels)
        write_param_estimates_file(
            labelled[:-1] / divisors,
            labelled[-1] / divisors,
            np.max(ln_probs),
            new_labels)

        best_fit_transit_depths, best_fit_transit_info, best_fit_eclipse_depths, \
            best_fit_eclipse_info, _ = ln_like(best_params_arr, ret_best_fit=True)
        retrieval_result = RetrievalResult(
            sampler_result, retrieval_type, best_params_arr, *data,
            best_fit_transit_depths, best_fit_transit_info,
            best_fit_eclipse_depths, best_fit_eclipse_info,
            fit_info, divisors, new_labels)
        retrieval_result.equal_samples = equal_samples
        self._add_random_samples(
            retrieval_result, ln_like, equal_samples[:num_final_samples])
        return retrieval_result

    @staticmethod
    def _add_random_samples(retrieval_result, ln_like, samples):
        """Stores the spectra, T/P profiles, and pointwise log likelihoods of
        the given posterior samples in the random_* lists of
        retrieval_result, then calculates the LOO-CV scores.

        Transit T/P profiles are (2, N) arrays [P, T], or (3, N) arrays
        [P, T_cold, T_hot] for 1.5-D terminator retrievals."""
        retrieval_result.random_transit_depths = []
        retrieval_result.random_eclipse_depths = []
        retrieval_result.random_transit_TP_profiles = []
        retrieval_result.random_eclipse_TP_profiles = []
        # random_TP_profiles holds the dayside (eclipse) profiles when
        # eclipse data are fit, and the terminator (transit) profiles
        # otherwise.  It is kept for backwards compatibility.
        retrieval_result.random_TP_profiles = []
        retrieval_result.pointwise_lnlikes = []

        for params in samples:
            ret = ln_like(params, ret_best_fit=True)
            if np.isscalar(ret):
                # Invalid parameters
                continue
            _, transit_info, _, eclipse_info, pointwise_lnlike = ret
            if transit_info is not None:
                retrieval_result.random_transit_depths.append(
                    transit_info["unbinned_depths"])
                retrieval_result.random_transit_TP_profiles.append(
                    transit_info["full_TP_profile"])
            if eclipse_info is not None:
                retrieval_result.random_eclipse_depths.append(
                    eclipse_info["unbinned_eclipse_depths"])
                retrieval_result.random_eclipse_TP_profiles.append(
                    eclipse_info["full_TP_profile"])
            TP_info = eclipse_info if eclipse_info is not None else transit_info
            if TP_info is not None:
                retrieval_result.random_TP_profiles.append(
                    TP_info["full_TP_profile"])
            retrieval_result.pointwise_lnlikes.append(pointwise_lnlike)

        retrieval_result.loo_total, retrieval_result.loos, \
            retrieval_result.loo_ks = psisloo(
                np.array(retrieval_result.pointwise_lnlikes))

    def run_emcee(self, transit_bins, transit_depths, transit_errors,
                  eclipse_bins, eclipse_depths, eclipse_errors,
                  fit_info, nwalkers=50,
                  nsteps=1000, include_condensation=True,
                  num_final_samples=100, zero_opacities=[],
                  transit_throughputs=None, eclipse_throughputs=None):
        '''Runs affine-invariant MCMC to retrieve atmospheric parameters.

        Parameters
        ----------
        transit_bins : array_like, shape (N,2)
            Wavelength bins, where wavelength_bins[i][0] is the start
            wavelength and wavelength_bins[i][1] is the end wavelength for
            bin i.
        transit_depths : array_like, length N
            Measured transit depths for the specified wavelength bins
        transit_errors : array_like, length N
            Errors on the aforementioned transit depths
        eclipse_bins : array_like, shape (N,2)
            Wavelength bins, where wavelength_bins[i][0] is the start
            wavelength and wavelength_bins[i][1] is the end wavelength for
            bin i.
        eclipse_depths : array_like, length N
            Measured eclipse depths for the specified wavelength bins
        eclipse_errors : array_like, length N
            Errors on the aforementioned eclipse depths
        fit_info : :class:`.FitInfo` object
            Tells the method what parameters to
            freely vary, and in what range those parameters can vary. Also
            sets default values for the fixed parameters.
        nwalkers : int, optional
            Number of walkers to use
        nsteps : int, optional
            Number of steps that the walkers should walk for
        include_condensation : bool, optional
            When determining atmospheric abundances, whether to include
            condensation.
        zero_opacities : list of strings
            List of molecules to zero opacities for
        transit_throughputs, eclipse_throughputs : list, optional
            Throughput of each transit/eclipse bin (e.g. a photometric
            filter's response curve); see
            :func:`~platon.transit_depth_calculator.TransitDepthCalculator.change_wavelength_bins`

        Returns
        -------
        result : RetrievalResult object
        '''
        data = (transit_bins, transit_depths, transit_errors,
                eclipse_bins, eclipse_depths, eclipse_errors)
        ln_like = self._make_ln_like(
            data, fit_info, include_condensation, zero_opacities,
            transit_throughputs, eclipse_throughputs)

        sampler = emcee.EnsembleSampler(
            nwalkers, fit_info._get_num_fit_params(),
            lambda params: ln_like(params) + fit_info._ln_prior(params))
        initial_positions = fit_info._generate_rand_param_arrays(nwalkers)
        for i, _ in enumerate(sampler.sample(
                initial_positions, iterations=nsteps)):
            if (i + 1) % 10 == 0:
                print("Step {}: {}".format(i + 1, self.pretty_print(fit_info)))

        sampler_result = {
            "acceptance_fraction": sampler.acceptance_fraction,
            "chain": sampler.chain,
            "flatchain": sampler.flatchain,
            "lnprobability": sampler.lnprobability,
            "flatlnprobability": sampler.flatlnprobability}
        # Copied because _make_result shuffles it in place
        equal_samples = np.copy(sampler.flatchain)
        return self._make_result(
            ln_like, fit_info, data, "emcee", sampler_result,
            sampler.flatchain, sampler.flatlnprobability, equal_samples,
            num_final_samples)

    @staticmethod
    def _get_divisors_labels(medians, labels):
        divisors = np.ones(len(labels))
        new_labels = list(labels)

        for i, l in enumerate(labels):
            if l == "Rs":
                divisors[i] = R_sun
                new_labels[i] = "R_star/R_sun"
            if l == "Rp":
                if medians[i] > 0.5 * R_jup:
                    divisors[i] = R_jup
                    new_labels[i] = "R_p/R_j"
                else:
                    divisors[i] = R_earth
                    new_labels[i] = "R_p/R_e"
            if l == "Mp":
                if medians[i] > 0.1 * M_jup:
                    divisors[i] = M_jup
                    new_labels[i] = "M_p/M_j"
                else:
                    divisors[i] = M_earth
                    new_labels[i] = "M_p/M_e"

        return divisors, new_labels

    def run_dynesty(self, transit_bins, transit_depths, transit_errors,
                      eclipse_bins, eclipse_depths, eclipse_errors,
                      fit_info,
                      include_condensation=True,
                      maxiter=None, maxcall=None, nlive=250,
                      num_final_samples=100, zero_opacities=[],
                      transit_throughputs=None, eclipse_throughputs=None,
                      **dynesty_kwargs):
        '''Runs nested sampling to retrieve atmospheric parameters.

        Parameters
        ----------
        transit_bins : array_like, shape (N,2)
            Wavelength bins, where wavelength_bins[i][0] is the start
            wavelength and wavelength_bins[i][1] is the end wavelength for
            bin i.
        transit_depths : array_like, length N
            Measured transit depths for the specified wavelength bins
        transit_errors : array_like, length N
            Errors on the aforementioned transit depths
        eclipse_bins : array_like, shape (N,2)
            Wavelength bins, where wavelength_bins[i][0] is the start
            wavelength and wavelength_bins[i][1] is the end wavelength for
            bin i.
        eclipse_depths : array_like, length N
            Measured eclipse depths for the specified wavelength bins
        eclipse_errors : array_like, length N
            Errors on the aforementioned eclipse depths
        fit_info : :class:`.FitInfo` object
            Tells us what parameters to
            freely vary, and in what range those parameters can vary. Also
            sets default values for the fixed parameters.
        include_condensation : bool, optional
            When determining atmospheric abundances, whether to include
            condensation.
        nlive : int
            Number of live points to use for nested sampling
        zero_opacities : list of strings
            List of molecules to zero opacities for
        transit_throughputs, eclipse_throughputs : list, optional
            Throughput of each transit/eclipse bin (e.g. a photometric
            filter's response curve); see
            :func:`~platon.transit_depth_calculator.TransitDepthCalculator.change_wavelength_bins`
        **dynesty_kwargs : keyword arguments to pass to dynesty's NestedSampler

        Returns
        -------
        result : RetrievalResult object
        '''
        data = (transit_bins, transit_depths, transit_errors,
                eclipse_bins, eclipse_depths, eclipse_errors)
        ln_like = self._make_ln_like(
            data, fit_info, include_condensation, zero_opacities,
            transit_throughputs, eclipse_throughputs)

        sampler = NestedSampler(
            self._verbose_ln_like(ln_like, fit_info),
            fit_info._from_unit_interval_array, fit_info._get_num_fit_params(),
            bound='multi', nlive=nlive, **dynesty_kwargs)
        sampler.run_nested(maxiter=maxiter, maxcall=maxcall)

        result = sampler.results.asdict()
        result["logp"] = self._ln_probs(fit_info, result["samples"], result["logl"])
        result["weights"] = scipy.special.softmax(result["logwt"])
        equal_samples = dynesty.utils.resample_equal(
            result["samples"], result["weights"])
        return self._make_result(
            ln_like, fit_info, data, "dynesty", result,
            result["samples"], result["logp"], equal_samples, num_final_samples)

    def run_multinest(self, transit_bins, transit_depths, transit_errors,
                      eclipse_bins, eclipse_depths, eclipse_errors,
                      fit_info,
                      include_condensation=True,
                      maxiter=None, maxcall=None, nlive=250,
                      num_final_samples=100, zero_opacities=[],
                      multinest_kwargs={},
                      transit_throughputs=None, eclipse_throughputs=None):
        """multinest_kwargs are forwarded to pymultinest.solve/run (e.g.
        sampling_efficiency, const_efficiency_mode, evidence_tolerance,
        multimodal, outputfiles_basename). maxiter sets MultiNest's max_iter
        (0 means unlimited). maxcall is unsupported and must be None.
        """
        if maxcall is not None:
            raise ValueError(
                "MultiNest does not support maxcall; use maxiter instead")
        if maxiter is not None:
            if not isinstance(maxiter, (int, np.integer)) or maxiter < 0:
                raise ValueError("maxiter must be a non-negative integer")
            if "max_iter" in multinest_kwargs and \
               multinest_kwargs["max_iter"] != maxiter:
                raise ValueError("maxiter conflicts with multinest_kwargs['max_iter']")
        import pymultinest

        data = (transit_bins, transit_depths, transit_errors,
                eclipse_bins, eclipse_depths, eclipse_errors)
        ln_like = self._make_ln_like(
            data, fit_info, include_condensation, zero_opacities,
            transit_throughputs, eclipse_throughputs)

        num_dim = fit_info._get_num_fit_params()
        solve_kwargs = dict(
            verbose=True, resume=False, n_live_points=nlive,
            outputfiles_basename="multinest_" + str(np.random.randint(1000)))
        solve_kwargs.update(multinest_kwargs)
        if maxiter is not None:
            solve_kwargs["max_iter"] = int(maxiter)
        result = pymultinest.solve(
            LogLikelihood=self._verbose_ln_like(ln_like, fit_info),
            Prior=fit_info._from_unit_interval_array,
            n_dims=num_dim, **solve_kwargs)

        analyzer = pymultinest.Analyzer(
            outputfiles_basename=solve_kwargs["outputfiles_basename"],
            n_params=num_dim)
        # Columns are weight, -2 * ln_like, then the parameters
        weighted_samples = analyzer.get_data()
        result["logz"] = np.atleast_1d(result["logZ"])
        result["samples"] = weighted_samples[:, 2:]
        result["logl"] = -0.5 * weighted_samples[:, 1]
        result["logp"] = self._ln_probs(fit_info, result["samples"], result["logl"])
        equal_samples = analyzer.get_equal_weighted_posterior()[:, :-1]
        return self._make_result(
            ln_like, fit_info, data, "pymultinest", result,
            result["samples"], result["logp"], equal_samples, num_final_samples)

    def run_nautilus(self, transit_bins, transit_depths, transit_errors,
                     eclipse_bins, eclipse_depths, eclipse_errors,
                     fit_info, include_condensation=True,
                     n_live=5000, n_eff=5000, n_networks=16,
                     discard_exploration=True, verbose=True,
                     num_final_samples=100, zero_opacities=(),
                     transit_throughputs=None, eclipse_throughputs=None,
                     n_train_workers=16, **nautilus_kwargs):
        """Run nested sampling with Nautilus, a neural network based method."""
        from nautilus import Sampler
        data = (transit_bins, transit_depths, transit_errors,
                eclipse_bins, eclipse_depths, eclipse_errors)
        ln_like = self._make_ln_like(
            data, fit_info, include_condensation, zero_opacities,
            transit_throughputs, eclipse_throughputs)

        train_pool = multiprocessing.get_context("fork").Pool(
            n_train_workers, initializer=_limit_worker_threads)
        nautilus_kwargs["pool"] = (None, train_pool)

        sampler = Sampler(
            fit_info._from_unit_interval_array, ln_like,
            n_dim=fit_info._get_num_fit_params(),
            n_live=n_live, n_networks=n_networks, **nautilus_kwargs)
        success = sampler.run(
            n_eff=n_eff, discard_exploration=discard_exploration,
            verbose=verbose)
        train_pool.close()
        train_pool.join()

        samples, log_weights, logl = map(np.asarray, sampler.posterior())
        result = {
            "samples": samples,
            "weights": scipy.special.softmax(log_weights),
            "logw": log_weights,
            "logl": logl,
            "logp": self._ln_probs(fit_info, samples, logl),
            "logz": np.atleast_1d(sampler.log_z),
            "n_eff": sampler.n_eff,
            "success": success,
        }
        equal_samples = dynesty.utils.resample_equal(samples, result["weights"])
        return self._make_result(
            ln_like, fit_info, data, "nautilus", result,
            samples, result["logp"], equal_samples, num_final_samples)

    @staticmethod
    def get_default_fit_info(Rs, Mp, Rp, T=None, logZ=0, CO_ratio=0.53,
                             free_retrieval=False,
                             log_cloudtop_P=np.inf, cloud_fraction=1,
                             log_scatt_factor=0,
                             scatt_slope=4, error_excess=0, T_star=None,
                             T_het=None, het_cov_frac=None, T_het2=None, het2_cov_frac=None,
                             frac_scale_height=1,
                             log_number_density=-np.inf, log_part_size=-6,
                             n=None, log_k=-np.inf,
                             log_P_quench=-99,
                             transit_offsets=None, eclipse_offsets=None,
                             fit_vmr=False, fit_clr=False,
                             profile_type = 'isothermal',
                             transit_profile_type = 'isothermal',
                             transit_terminator=None,
                             stellar_grid=None, logg_star=4.5, feh_star=0.,
                             transit_visits=None,
                             **profile_kwargs):
        '''Get a :class:`.FitInfo` object filled with best guess values.  A few
        parameters are required, but others can be set to default values if you
        do not want to specify them.  All parameters are in SI.  For 
        information on the parameters not described below, see the documentation
        for :func:`~platon.transit_depth_calculator.TransitDepthCalculator.compute_depths` and :func:`~platon.eclipse_depth_calculator.EclipseDepthCalculator.compute_depths`

        In an equilibrium retrieval (logZ and CO_ratio not None), the
        abundance of any individual gas can be set with a parameter named
        log_<gas>, the log10 of its volume mixing ratio at all pressures,
        while every other species stays in chemical equilibrium.  Either
        pass it here to fix it (e.g. log_SO2=-5.5), or fit for it without
        passing it here (e.g.
        fit_info.add_uniform_fit_param("log_CS2", -12, -2)).  The other
        equilibrium abundances are not renormalized, so this is meant for
        trace gases.

        Parameters
        ----------
        cloud_fraction : float
            Fraction of the terminator covered by clouds, between 0 and 1.
            Only affects transit depths; see
            :func:`~platon.transit_depth_calculator.TransitDepthCalculator.compute_depths`
        n : float
            Real component of the refractive index of haze particles. Set to
            None to disable Mie scattering
        log_k : float
            log10 of the imaginary component of the refractive index of haze
            particles.  Set to -np.inf for k=0
        error_excess : float
            Extra error, in units of transit/eclipse depth, added in
            quadrature to every measured error: the likelihood uses
            sqrt(error**2 + error_excess**2).  Fit for it (e.g. with a
            uniform prior from 0 to 1e-4) to account for underestimated
            errors or scatter the model cannot explain.
        transit_offsets : dict, optional
            Per-instrument offsets for transit data, as a dict mapping each
            offset parameter name to the (start, end) indices of the data it
            applies to, e.g. {"offset_niriss": (0, 1010),
            "offset_nrs1": (1010, 2397)}.  Each name becomes a parameter
            with a default value of 0, which can be fit for like any other
            (e.g. fit_info.add_uniform_fit_param("offset_niriss", -2e-4, 2e-4)).
            A positive offset means the observed depths are decreased
            before comparing to the model.  Each range must satisfy
            0 <= start < end, and ranges may not overlap.  Leave one
            instrument without an offset to serve as the reference.
        eclipse_offsets : dict, optional
            Same as above, but for eclipse depths.  A name may appear in
            both transit_offsets and eclipse_offsets to share one offset.
        profile_type : string
            "isothermal", "parametric" (Madhusudhan & Seager 2009),
            "radiative_solution" (Line et al 2013), or "guillot" (Guillot
            2010) T/P profile parameterizations.  This profile applies to the dayside, and is
            used for eclipse depths.
        transit_profile_type : string
            Same options as profile_type.  This profile applies to the
            terminator, and is used for transit depths.  Its parameters are
            the profile_kwargs suffixed with "_transit" (e.g. T0_transit,
            T3_transit); any parameter without a "_transit" version falls
            back to the unsuffixed (dayside) value.  For "isothermal", the
            temperature is T_transit, falling back to T.
        T_het, het_cov_frac, T_het2, het2_cov_frac : float, optional
            Temperatures and covering fractions of up to two unocculted
            stellar heterogeneities (see TransitDepthCalculator).  Eclipse
            depths use only the first.
        stellar_grid, logg_star, feh_star : optional
            Stellar spectra file and the (fixed) stellar log g and [Fe/H] it
            is interpolated to; see TransitDepthCalculator.
        transit_visits : dict, optional
            Visit names mapped to the (start, end) indices of their transit
            data, e.g. {"visit1": (0, 120), "visit2": (120, 176)}.  Each
            visit gets parameters such as "visit1.het_cov_frac" (also T_het, T_het2,
            het2_cov_frac), which default to None, meaning the shared value; fit
            them to let the heterogeneities differ between visits.
        transit_terminator : TwoSectorTerminator, optional
            A cold and hot terminator template for a 1.5-D transit retrieval.
            Its named sector values are added to the returned FitInfo.  For
            Guillot sectors, the shared T_star, Rs, a, Mp, Rp, log_k_th, and
            T_int are taken from the template; any of these also passed here
            must agree with it.
        profile_kwargs : kwargs
            T/P profile arguments.  For "isothermal": T.  For "parametric":
            T0, log_P1, alpha1, alpha2, log_P3, T3.  For "radiative_solution":
            T_star, Rs, a, Mp, Rp, beta, log_k_th, log_gamma, log_gamma2,
            alpha, and T_int (optional).  We recommend that T_star, Rs, a, and
            Mp be fixed, and that T_int be omitted (which sets it to 100 K).
            For "guillot": the same as "radiative_solution", without
            log_gamma2 and alpha.
            

        Returns
        -------
        fit_info : :class:`.FitInfo` object
            This object is used to indicate which parameters to fit for, which
            to fix, and what values all parameters should take.'''
        if "log_CH4_mult" in profile_kwargs:
            raise ValueError(
                "log_CH4_mult has been removed; use log_CH4 to set the CH4 "
                "abundance instead")
        all_variables = locals().copy()
        del all_variables["profile_kwargs"]
        all_variables.update(profile_kwargs)
        if transit_terminator is not None:
            if not isinstance(transit_terminator, TwoSectorTerminator):
                raise TypeError(
                    "transit_terminator must be a TwoSectorTerminator")
            for name, value in \
                    transit_terminator.retrieval_defaults().items():
                current = all_variables.get(name)
                if name != "transit_terminator" and current is not None \
                   and not np.isclose(current, value):
                    raise ValueError(
                        "{}={} conflicts with the transit_terminator's "
                        "{}={}".format(name, current, name, value))
                all_variables[name] = value

        offset_names = set()
        for kind, offsets in (("transit", transit_offsets),
                              ("eclipse", eclipse_offsets)):
            if offsets is None:
                continue
            for name, index_range in offsets.items():
                if name in all_variables and name not in offset_names:
                    raise ValueError(
                        "Offset name {} conflicts with an existing "
                        "parameter".format(name))
                if len(index_range) != 2 or \
                   not 0 <= index_range[0] < index_range[1]:
                    raise ValueError(
                        "Range for offset {} must be (start, end) with "
                        "0 <= start < end".format(name))
                all_variables[name] = 0
                offset_names.add(name)

            sorted_ranges = sorted(offsets.items(), key=lambda kv: kv[1][0])
            for (name1, range1), (name2, range2) in zip(
                    sorted_ranges, sorted_ranges[1:]):
                if range1[1] > range2[0]:
                    raise ValueError(
                        "{} offsets {} {} and {} {} overlap".format(
                            kind, name1, tuple(range1), name2, tuple(range2)))
        
        for visit in transit_visits or {}:
            for name in _HET_PARAMS:
                all_variables["{}.{}".format(visit, name)] = None

        fit_info = FitInfo(all_variables)
        return fit_info
