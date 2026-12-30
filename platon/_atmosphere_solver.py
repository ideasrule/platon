import functools
import os
from pathlib import Path

import numpy as np
import scipy.interpolate
import scipy.ndimage
import scipy.special
import jax.numpy as jnp

from . import _forward_model as fm
from ._forward_model import DeviceData, planck_np
from ._interpolator_3D import interp1d_np, regular_grid_interp_np
from ._hist import get_num_bins
from ._loader import load_dict_from_pickle, load_numpy
from .abundance_getter import AbundanceGetter
from ._species_data_reader import read_species_data
from .constants import k_B
from ._get_data import get_data_if_needed
from ._mie_cache import MieCache
from . import _mie_jax
from . import _mie_multi_x
from .errors import AtmosphereError

# Data caches shared between calculator instances, so that constructing many
# calculators doesn't repeatedly read gigabytes from disk or duplicate arrays
# on the GPU.  All cached arrays are immutable.  The device cache is a small
# LRU: each binned entry can hold gigabytes of GPU memory, so old bin sets
# must be evicted (live calculators keep their own references and are
# unaffected by eviction; only cross-instance sharing is lost).
_RAW_CACHE = {}
_LOG_ABUND_CACHE = {}
_DEVICE_CACHE = {}
_DEVICE_CACHE_MAX_ENTRIES = 8

# Species whose opacities the calculators load by default
DEFAULT_OPACITIES = ("CH4", "CO2", "CO", "H2O", "H2S", "HCN", "K", "Na", "NH3",
                     "SO2", "TiO", "VO", "OCS", "CS2")


_EVAL_POOL = None
_EVAL_WORKERS = 8

# The Mie hot path (spline integral over the size distribution, and Qext on
# GPU backends) runs in JAX; see _mie_jax.  Set PLATON_MIE_JAX=0 to use the
# reference numpy implementation instead.  A forked child always uses the
# numpy path: the JAX runtime it inherits from its parent is not fork-safe.
_MIE_JAX = os.environ.get("PLATON_MIE_JAX", "1") != "0"
_IN_FORKED_CHILD = False


def _reset_eval_pool():
    """Forked children inherit a ThreadPoolExecutor whose worker threads do
    not exist in the child, so any use would deadlock; drop it and let the
    child lazily create its own (relevant for fork-based retrieval pools).
    Likewise, children keep the Mie calculation off JAX."""
    global _EVAL_POOL, _IN_FORKED_CHILD
    _EVAL_POOL = None
    _IN_FORKED_CHILD = True


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_eval_pool)


def _mie_lognormal_integral(log_lam, log_r, knots, values, weights):
    """out[i] = sum_j weights[j] * S(log_r[j] - log_lam[i]), where S is the
    not-a-knot cubic through (knots, values) with uniformly spaced knots
    (the same spline make_interp_spline/CubicSpline build).  The interval
    index is computed arithmetically and the piecewise cubics evaluated with
    vectorized Horner steps, chunked across a thread pool (the numpy kernels
    release the GIL) -- ~30x faster than scipy's per-point evaluator, and the
    (L, R) matrix is never materialized whole."""
    global _EVAL_POOL
    spl = scipy.interpolate.CubicSpline(knots, values)
    n_int = len(knots) - 1
    scale = n_int / (knots[-1] - knots[0])
    c0, c1, c2, c3 = spl.c

    def eval_chunk(lam_c, out):
        x = log_r[np.newaxis, :] - lam_c[:, np.newaxis]
        scaled = x - knots[0]
        scaled *= scale
        idx = scaled.astype(np.int32)
        np.clip(idx, 0, n_int - 1, out=idx)
        t = np.subtract(x, knots[idx], out=scaled)
        r = c0[idx]
        r *= t
        r += c1[idx]
        r *= t
        r += c2[idx]
        r *= t
        r += c3[idx]
        out[:] = r @ weights

    L = log_lam.shape[0]
    out = np.empty(L)
    if L < 4 * _EVAL_WORKERS:
        eval_chunk(log_lam, out)
        return out
    if _EVAL_POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _EVAL_POOL = ThreadPoolExecutor(max_workers=_EVAL_WORKERS)
    bounds = np.linspace(0, L, _EVAL_WORKERS + 1).astype(int)
    list(_EVAL_POOL.map(
        lambda i: eval_chunk(log_lam[bounds[i]:bounds[i + 1]],
                             out[bounds[i]:bounds[i + 1]]),
        range(_EVAL_WORKERS)))
    return out


def _interp_rows_to(lambda_target, lambda_source, data):
    """Interpolate data (..., len(lambda_source)) onto lambda_target."""
    return np.array([np.interp(lambda_target, lambda_source, row)
                     for row in data])


def _load_stellar_grid(path, logg, feh, wavelengths):
    """Read a stellar grid such as NewEra: an npz file with temperatures (K),
    loggs (cgs), fehs, wavelengths (m, covering PLATON's range), and spectra
    of shape (temperatures, loggs, fehs, wavelengths) in W m^-2 m^-1.
    Returns the temperatures and the spectra interpolated linearly to logg,
    feh, and wavelengths."""
    with np.load(path) as grid:
        spectra = scipy.interpolate.interp1d(grid["fehs"], grid["spectra"], axis=2)(feh)
        spectra = scipy.interpolate.interp1d(grid["loggs"], spectra, axis=1)(logg)
        return (np.asarray(grid["temperatures"], np.float64),
                _interp_rows_to(wavelengths, grid["wavelengths"], spectra).astype(np.float32))


def _compute_h_minus_k(T_grid, wavelengths_m):
    """John (1988) H- bound-free + free-free absorption k(T, lambda), in
    m^4/N, for all temperatures at once: returns (len(T_grid), L).  Runs in
    float64 on the host (precomputed once per data load); the
    wavelength-dependent factors are computed once and shared by all T."""
    T = np.asarray(T_grid, dtype=np.float64)[:, np.newaxis]
    wavelengths = 1e6 * np.asarray(wavelengths_m, dtype=np.float64)
    alpha = 14391
    lambda_0 = 1.6419

    k_bf = np.zeros((len(T), len(wavelengths)))
    cond = wavelengths < lambda_0
    C = [152.519, 49.534, -118.858, 92.536, -34.194, 4.982]
    f_lambda = np.sum([C[i - 1] * (1 / wavelengths[cond] - 1 / lambda_0)**((i - 1) / 2)
                       for i in range(1, 7)], axis=0)
    sigma = 1e-18 * wavelengths[cond]**3 * \
        (1 / wavelengths[cond] - 1 / lambda_0)**1.5 * f_lambda
    k_bf[:, cond] = 0.75 * T**-2.5 * np.exp(alpha / lambda_0 / T) * \
        (1 - np.exp(-alpha / wavelengths[cond] / T)) * sigma

    k_ff = np.zeros((len(T), len(wavelengths)))
    mid = np.logical_and(wavelengths > 0.1823, wavelengths < 0.3645)
    red = wavelengths > 0.3645

    ff_matrix_red = np.array([
        [0, 0, 0, 0, 0, 0],
        [2483.346, 285.827, -2054.291, 2827.776, -1341.537, 208.952],
        [-3449.889, -1158.382, 8746.523, -11485.632, 5303.609, -812.939],
        [2200.04, 2427.719, -13651.105, 16755.524, -7510.494, 1132.738],
        [-696.271, -1841.4, 8624.97, -10051.53, 4400.067, -655.02],
        [88.283, 444.517, -1863.864, 2095.288, -901.788, 132.985]])
    ff_matrix_mid = np.array([
        [518.1021, -734.8666, 1021.1775, -479.0721, 93.1373, -6.4285],
        [473.2636, 1443.4137, -1977.3395, 922.3575, -178.9275, 12.36],
        [-482.2089, -737.1616, 1096.8827, -521.1341, 101.7963, -7.0571],
        [115.5291, 169.6374, -245.649, 114.243, -21.9972, 1.5097],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0]])

    A_mid = np.array([wavelengths[mid]**i for i in (2, 0, -1, -2, -3, -4)]).T
    A_red = np.array([wavelengths[red]**i for i in (2, 0, -1, -2, -3, -4)]).T
    # (T, 6) temperature weights x (6, L) wavelength basis
    T_weights = np.hstack([1e-29 * (5040 / T)**((n + 1) / 2) for n in range(1, 7)])
    k_ff[:, mid] = T_weights @ ff_matrix_mid @ A_mid.T
    k_ff[:, red] = T_weights @ ff_matrix_red @ A_red.T

    # 1e-3 to convert from cm^4/dyne to m^4/N
    return (k_bf + k_ff) * 1e-3


@functools.lru_cache(maxsize=None)
def get_species_names():
    """Names of every species PLATON has a mass for: the same list as
    master_names, which does not depend on the opacities loaded.  This is
    for callers that need the names before a calculator exists (e.g. to
    choose its include_opacities)."""
    get_data_if_needed()
    basedir = Path(__file__).resolve().parent
    return tuple(read_species_data(
        basedir / "data/Absorption", basedir / "data/species_info", ())[1])


def _get_available_opacities():
    """Names of the species that can be used in include_opacities"""
    basedir = Path(__file__).resolve().parent
    return {name for name in get_species_names() if
            (basedir / "data/Absorption/absorb_coeffs_{}.npy".format(name)).is_file()}


def _load_raw(include_opacities, downsample):
    """Load all wavelength-dependent data at full resolution (CPU, float32)."""
    # sorted: the same opacity set in a different order must share one entry
    key = (tuple(sorted(include_opacities)), downsample)
    if key in _RAW_CACHE:
        return _RAW_CACHE[key]

    basedir = Path(__file__).resolve().parent
    absorption_files, mass_data, polarizability_data = read_species_data(
        basedir / "data/Absorption", basedir / "data/species_info",
        include_opacities)

    lambda_full = load_numpy("data/wavelengths.npy")[::downsample]
    low_res_lambdas = load_numpy("data/low_res_lambdas.npy")

    master_names = list(mass_data.keys())
    master_index = {name: i for i, name in enumerate(master_names)}
    masses = np.array([mass_data[name] for name in master_names], np.float32)
    pol_sqr = np.array(
        [(polarizability_data.get(name, 0.0) * fm.POL_SCALE)**2
         for name in master_names], np.float32)

    P_grid = load_numpy("data/pressures.npy").astype(np.float64)
    T_grid = load_numpy("data/temperatures.npy").astype(np.float64)

    # Load each opacity file straight into a preallocated float32 stack
    # (float32 is the working precision of the JAX pipeline; avoids a
    # second multi-GB copy from np.stack), then convert in place to log
    # cross sections: the per-layer pipeline interpolates each species'
    # ln(sigma) onto the atmospheric layers.  The data files store
    # absorption coefficients at unit abundance, i.e. sigma * n(T, P).
    opac_names = list(absorption_files.keys())
    NT_g, NP_g = len(T_grid), len(P_grid)
    ln_n_grid = np.log(P_grid[None, :] / (k_B * T_grid[:, None])
                       ).astype(np.float32)              # (NT, NP)
    ln_xsec_stack = np.empty((len(opac_names), NT_g, NP_g, len(lambda_full)),
                             np.float32)
    for i, name in enumerate(opac_names):
        raw = np.load(absorption_files[name], mmap_mode="r")
        ln_xsec_stack[i] = raw[:, :, ::downsample]
        with np.errstate(divide="ignore"):
            np.log(ln_xsec_stack[i], out=ln_xsec_stack[i])
        ln_xsec_stack[i] -= ln_n_grid[:, :, None]
        np.maximum(ln_xsec_stack[i], fm.LN_MIN_XSEC, out=ln_xsec_stack[i])
    opac_master_idx = np.array(
        [master_index[name] for name in opac_names], np.int32)

    collisional = load_dict_from_pickle("data/collisional_absorption.pkl")
    cia_pairs = [(s1, s2) for (s1, s2) in collisional
                 if s1 in master_index and s2 in master_index]
    if len(cia_pairs) > 0:
        with np.errstate(divide="ignore"):
            ln_cia_stack = np.stack(
                [np.log(_interp_rows_to(lambda_full, low_res_lambdas,
                                        collisional[pair])
                        * fm.CIA_DATA_SCALE).astype(np.float32)
                 for pair in cia_pairs])
        np.maximum(ln_cia_stack, fm.LN_MIN_XSEC, out=ln_cia_stack)
    else:
        ln_cia_stack = np.zeros((0, NT_g, len(lambda_full)), np.float32)
    cia_idx1 = np.array([master_index[s1] for s1, _ in cia_pairs], np.int32)
    cia_idx2 = np.array([master_index[s2] for _, s2 in cia_pairs], np.int32)

    with np.errstate(divide="ignore"):
        ln_hminus_k = np.log(_compute_h_minus_k(T_grid, lambda_full) / k_B)
    np.maximum(ln_hminus_k, fm.LN_MIN_XSEC, out=ln_hminus_k)
    ln_hminus_k = ln_hminus_k.astype(np.float32)

    stellar_dict = load_dict_from_pickle("data/stellar_spectra.pkl")
    stellar_temps = np.asarray(stellar_dict["temperatures"], np.float64)
    stellar_spectra = _interp_rows_to(
        lambda_full, low_res_lambdas,
        np.asarray(stellar_dict["spectra"])).astype(np.float32)

    exp3_x = np.logspace(-6, 3, 1000)
    exp3_y = scipy.special.expn(3, exp3_x)

    # Lookup table for tau^2 E1(tau) - tau e^-tau + e^-tau (float64 host
    # computation; jax's exp1 is unreliable in FP32)
    bterm_x = np.logspace(-6, 2.5, 10000)
    bterm_y = bterm_x**2 * scipy.special.exp1(bterm_x) - \
        bterm_x * np.exp(-bterm_x) + np.exp(-bterm_x)

    raw = dict(
        key=key,
        lambda_full=lambda_full,
        low_res_lambdas=low_res_lambdas,
        master_names=master_names, master_index=master_index,
        masses=masses, pol_sqr=pol_sqr,
        opac_names=opac_names, ln_xsec_stack=ln_xsec_stack,
        opac_master_idx=opac_master_idx,
        ln_cia_stack=ln_cia_stack,
        cia_idx1=cia_idx1, cia_idx2=cia_idx2,
        P_grid=P_grid, T_grid=T_grid,
        ln_hminus_k=ln_hminus_k,
        stellar_temps=stellar_temps, stellar_spectra=stellar_spectra,
        exp3_x=exp3_x.astype(np.float32), exp3_y=exp3_y.astype(np.float32),
        bterm_x=bterm_x.astype(np.float32), bterm_y=bterm_y.astype(np.float32),
    )
    _RAW_CACHE[key] = raw
    return raw


def _get_log_abund_grid(include_condensation, abundance_getter, master_index):
    """(NZ, NC, NT, NP, M) float32 log10 abundance grid on the full master
    species list (species without equilibrium data filled with -99), so the
    per-call interpolation needs no scatter and its output feeds the layer
    interpolation directly.  Derived from the AbundanceGetter's grid (already
    loaded from disk)."""
    if include_condensation in _LOG_ABUND_CACHE:
        return _LOG_ABUND_CACHE[include_condensation]
    log_grid = abundance_getter.log_abundances.astype(np.float32)
    eq_master_idx = np.array(
        [master_index[s] for s in abundance_getter.included_species], np.int32)
    NZ, NC, _, NT, NP = log_grid.shape
    padded = np.full((NZ, NC, NT, NP, len(master_index)), fm.LOG_MIN_ABUND,
                     np.float32)
    padded[..., eq_master_idx] = np.moveaxis(log_grid, 2, -1)
    _LOG_ABUND_CACHE[include_condensation] = padded
    return padded


class AtmosphereSolver:
    def __init__(self, include_condensation=True, ref_pressure=1e5,
                 include_opacities=DEFAULT_OPACITIES, downsample=1,
                 stellar_grid=None, logg_star=4.5, feh_star=0.):
        get_data_if_needed()

        self.available_opacities = _get_available_opacities()
        unknown = set(include_opacities) - self.available_opacities
        if unknown:
            raise ValueError("No opacity data for {}; available: {}".format(
                sorted(unknown), sorted(self.available_opacities)))
        self.raw = _load_raw(include_opacities, downsample)
        if stellar_grid == "newera":
            stellar_grid = Path(__file__).resolve().parent / "data/newera_jwst.npz"
        if stellar_grid is not None:
            temps, spectra = _load_stellar_grid(
                stellar_grid, logg_star, feh_star, self.raw["lambda_full"])
            self.raw = dict(self.raw, stellar_temps=temps, stellar_spectra=spectra,
                            key=self.raw["key"] + (str(stellar_grid), logg_star, feh_star))
        self.include_condensation = include_condensation

        self.orig_lambda_grid = np.array(self.raw["lambda_full"])
        self.lambda_grid = np.array(self.raw["lambda_full"])

        self.P_grid = self.raw["P_grid"]
        self.T_grid = self.raw["T_grid"]
        self.N_lambda = len(self.lambda_grid)
        self.N_T = len(self.T_grid)
        self.N_P = len(self.P_grid)

        self.stellar_spectra_temps = self.raw["stellar_temps"]

        self.wavelength_bins = None

        self.abundance_getter = AbundanceGetter(include_condensation)
        self.min_temperature = max(self.T_grid.min(),
                                   self.abundance_getter.min_temperature)
        self.max_temperature = self.T_grid.max()

        self.ref_pressure = ref_pressure
        self._mie_cache = MieCache()
        self._filtered_cross_secs = {}   # (species, sigma) -> smoothed array
        self._mie_eff_xsec_cache = {}    # full-argument memo (per lambda grid)
        self._mie_nbins_cache = {}       # histogram bin counts (see below)
        self._mie_device_cache = {}      # per-lambda-grid device arrays (JAX path)
        self._log_lambda_grid = None     # lazy log(lambda_grid)

        self.all_cross_secs = load_dict_from_pickle("data/all_cross_secs.pkl")
        self.all_radii = load_numpy("data/mie_radii.npy")
        diffs = np.diff(np.log(self.all_radii))
        self.d_ln_radii = np.median(diffs)
        assert np.allclose(diffs, self.d_ln_radii)

        self.low_res_lambdas = self.raw["low_res_lambdas"]

        self.master_names = self.raw["master_names"]
        self.master_index = self.raw["master_index"]

        self._lambda_cond = None      # boolean mask into lambda_full
        self._bin_info = None
        self._device_data = None

    # ------------------------------------------------------------------
    # Wavelength binning
    # ------------------------------------------------------------------
    def get_lambda_grid(self):
        return np.array(self.lambda_grid)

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
        self._mie_eff_xsec_cache = {}    # results depend on lambda_grid
        self._mie_nbins_cache = {}
        self._mie_device_cache = {}
        self._log_lambda_grid = None
        if self.wavelength_bins is not None:
            # Reset to the unbinned state before applying the new bins
            self.lambda_grid = np.array(self.orig_lambda_grid)
            self.N_lambda = len(self.lambda_grid)
            self.wavelength_bins = None
            self._lambda_cond = None
            self._bin_info = None
            self._device_data = None

        if bins is None:
            if throughputs is not None:
                raise ValueError("throughputs requires wavelength bins")
            return
        bins = np.asarray(bins, dtype=np.float64)
        if throughputs is not None and len(throughputs) != len(bins):
            raise ValueError(
                "Got {} throughputs for {} wavelength bins".format(
                    len(throughputs), len(bins)))

        full = self.orig_lambda_grid
        for start, end in bins:
            if start < full.min() or start > full.max() \
               or end < full.min() or end > full.max():
                raise ValueError(
                    "Invalid wavelength bin: {}-{} meters".format(start, end))
            num_points = np.sum(np.logical_and(full > start, full < end))
            if num_points == 0:
                raise ValueError(
                    "Wavelength bin too narrow: {}-{} meters".format(start, end))
            if num_points <= 5:
                print("WARNING: only {} points in {}-{} m bin. Results will "
                      "be inaccurate".format(num_points, start, end))

        self.wavelength_bins = bins

        cond = np.any([np.logical_and(full > start, full < end)
                       for (start, end) in bins], axis=0)
        self._lambda_cond = cond
        self.lambda_grid = full[cond]
        self.N_lambda = len(self.lambda_grid)
        self._bin_info = self._compute_bin_info(bins, throughputs)
        self._device_data = None

    def _compute_bin_info(self, bins, throughputs=None):
        """Precompute per-bin index ranges, the averaging matrix, and bin
        center wavelengths.  On the sorted wavelength grid, searchsorted
        [l:r) selects exactly the points with start <= lambda < end."""
        lam = self.lambda_grid
        B = len(bins)
        bin_wavelengths = np.zeros(B)
        bin_ranges = []
        for i, (start, end) in enumerate(bins):
            l = np.searchsorted(lam, start)
            r = np.searchsorted(lam, end)
            bin_ranges.append((l, r))
        # Bin averaging as a (B, W) gather + masked row sum (W = widest bin):
        # far cheaper on device than a (B, L) 0/1 matrix-vector product
        W = max(r - l for l, r in bin_ranges)
        bin_idx = np.zeros((B, W), dtype=np.int32)
        bin_w = np.zeros((B, W), dtype=np.float32)
        for i, (l, r) in enumerate(bin_ranges):
            bin_idx[i, :r - l] = np.arange(l, r)
            w = np.ones(r - l)
            if throughputs is not None and throughputs[i] is not None:
                w = throughputs[i](lam[l:r])
                assert(not np.any(w < 0) and np.sum(w) > 0)

            bin_w[i, :r - l] = w
            bin_wavelengths[i] = np.average(lam[l:r], weights=w)
        return dict(bin_idx=bin_idx, bin_w=bin_w,
                    bin_wavelengths=bin_wavelengths, bin_ranges=bin_ranges)

    # ------------------------------------------------------------------
    # Device data
    # ------------------------------------------------------------------
    def device_data(self):
        if self._device_data is not None:
            return self._device_data

        bins_key = None if self.wavelength_bins is None \
            else (self.wavelength_bins.tobytes(),
                  self._bin_info["bin_w"].tobytes())
        key = (self.raw["key"], self.include_condensation, bins_key)
        if key in _DEVICE_CACHE:
            # Move to the end so the LRU eviction below treats it as fresh
            self._device_data = _DEVICE_CACHE.pop(key)
            _DEVICE_CACHE[key] = self._device_data
            return self._device_data

        raw = self.raw
        cond = self._lambda_cond
        if cond is None:
            cond = slice(None)

        log_abund_grid = _get_log_abund_grid(
            self.include_condensation, self.abundance_getter,
            self.master_index)

        lam = self.lambda_grid
        dd = DeviceData(
            lambda_grid=jnp.asarray(lam, dtype=jnp.float32),
            lambda_um=jnp.asarray(lam * 1e6, dtype=jnp.float32),
            T_grid=jnp.asarray(raw["T_grid"], dtype=jnp.float32),
            ln_P_grid=jnp.asarray(np.log(raw["P_grid"]), dtype=jnp.float32),
            log10_P_grid=jnp.asarray(np.log10(raw["P_grid"]), dtype=jnp.float32),
            inv_T_grid=jnp.asarray(1.0 / raw["T_grid"], dtype=jnp.float32),
            ln_xsec_stack=jnp.asarray(raw["ln_xsec_stack"][:, :, :, cond]),
            opac_master_idx=jnp.asarray(raw["opac_master_idx"]),
            masses=jnp.asarray(raw["masses"]),
            pol_sqr=jnp.asarray(raw["pol_sqr"]),
            log_abund_grid=jnp.asarray(log_abund_grid),
            logZ_grid=jnp.asarray(self.abundance_getter.logZs, dtype=jnp.float32),
            CO_grid=jnp.asarray(self.abundance_getter.CO_ratios, dtype=jnp.float32),
            ln_cia_stack=jnp.asarray(raw["ln_cia_stack"][:, :, cond]),
            cia_idx1=jnp.asarray(raw["cia_idx1"]),
            cia_idx2=jnp.asarray(raw["cia_idx2"]),
            ln_hminus_k=jnp.asarray(raw["ln_hminus_k"][:, cond]),
            stellar_temps=jnp.asarray(raw["stellar_temps"], dtype=jnp.float32),
            stellar_spectra=jnp.asarray(raw["stellar_spectra"][:, cond]),
            orig_lambda_grid=jnp.asarray(raw["lambda_full"], dtype=jnp.float32),
            orig_stellar_spectra=jnp.asarray(raw["stellar_spectra"]),
            exp3_x=jnp.asarray(raw["exp3_x"]),
            exp3_y=jnp.asarray(raw["exp3_y"]),
            bterm_x=jnp.asarray(raw["bterm_x"]),
            bterm_y=jnp.asarray(raw["bterm_y"]),
            bin_idx=None if self._bin_info is None
                else jnp.asarray(self._bin_info["bin_idx"]),
            bin_w=None if self._bin_info is None
                else jnp.asarray(self._bin_info["bin_w"]),
        )
        _DEVICE_CACHE[key] = dd
        while len(_DEVICE_CACHE) > _DEVICE_CACHE_MAX_ENTRIES:
            _DEVICE_CACHE.pop(next(iter(_DEVICE_CACHE)))
        self._device_data = dd
        return dd

    # ------------------------------------------------------------------
    # Host-side helpers
    # ------------------------------------------------------------------
    def get_above_info(self, P_profile, bot_pressure):
        """Node/shell masks for the region above the cloud deck / surface."""
        above_nodes = np.asarray(P_profile) < bot_pressure
        if not above_nodes.any():
            raise AtmosphereError("Entire atmosphere is below the clouds")
        n_above = int(above_nodes.sum())
        shell_mask = above_nodes[1:].astype(np.float32)
        return n_above, shell_mask

    def get_mie_ref_pressure(self, P_profile, bot_pressure):
        """First pressure-grid point at or below the deepest visible level
        (matching the legacy grid-truncation behavior), used as the reference
        for the Mie particle density profile."""
        P_above = np.asarray(P_profile)[np.asarray(P_profile) < bot_pressure]
        target = min(P_above.max(), bot_pressure)
        idx = np.searchsorted(self.P_grid, target)
        idx = min(idx, self.N_P - 1)
        return float(self.P_grid[idx])

    def custom_abundances_to_log_master(self, custom_abundances, T_profile,
                                        P_profile):
        """Convert a species -> abundance-profile dict to an (N_layers,
        n_master) log10 array.  Each species maps to a 1D array giving its
        abundance at every atmospheric layer.  The legacy grid format --
        (N_T, N_P) arrays on the temperature/pressure grid, e.g. from
        AbundanceGetter.from_file -- is also accepted, and interpolated onto
        the layers."""
        n_layers = len(P_profile)
        unknown = [key for key in custom_abundances
                   if key not in self.master_index]
        if unknown:
            raise ValueError(
                "custom_abundances contains unknown species: {}".format(unknown))
        result = np.full((n_layers, len(self.master_names)),
                         fm.LOG_MIN_ABUND, dtype=np.float32)
        log10_P_grid = np.log10(self.P_grid)
        log10_P_profile = np.log10(P_profile)
        for key, value in custom_abundances.items():
            if not isinstance(value, np.ndarray):
                raise ValueError(
                    "custom_abundances must map species names to arrays")
            with np.errstate(divide="ignore", invalid="ignore"):
                logv = np.log10(value.astype(np.float64))
            logv = np.nan_to_num(logv, nan=fm.LOG_MIN_ABUND,
                                 neginf=fm.LOG_MIN_ABUND)
            if value.shape == (n_layers,):
                result[:, self.master_index[key]] = logv
            elif value.shape == (self.N_T, self.N_P):
                result[:, self.master_index[key]] = regular_grid_interp_np(
                    self.T_grid, log10_P_grid, logv,
                    T_profile, log10_P_profile)
            else:
                raise ValueError(
                    "custom_abundances arrays must have shape (n_layers,) = "
                    "({},) or (N_T, N_P) = ({}, {}); got {} for {}".format(
                        n_layers, self.N_T, self.N_P, value.shape, key))
        return result

    def _validate_params(self, T_profile, logZ, CO_ratio, cloudtop_pressure):
        T_profile = np.atleast_1d(np.asarray(T_profile, dtype=np.float64))
        if T_profile.min() < self.min_temperature or \
           T_profile.max() > self.max_temperature:
            raise AtmosphereError("Invalid temperatures in T/P profile")

        if logZ is not None:
            minimum = float(self.abundance_getter.logZs.min())
            maximum = float(self.abundance_getter.logZs.max())
            if logZ < minimum or logZ > maximum:
                raise ValueError(
                    "logZ {} is out of bounds ({} to {})".format(
                        logZ, minimum, maximum))

        if CO_ratio is not None:
            minimum = float(self.abundance_getter.CO_ratios.min())
            maximum = float(self.abundance_getter.CO_ratios.max())
            if CO_ratio < minimum or CO_ratio > maximum:
                raise ValueError(
                    "C/O ratio {} is out of bounds ({} to {})".format(
                        CO_ratio, minimum, maximum))

        if not np.isinf(cloudtop_pressure):
            minimum = float(self.P_grid.min())
            maximum = float(self.P_grid.max())
            if cloudtop_pressure <= minimum or cloudtop_pressure > maximum:
                raise ValueError(
                    "Cloudtop pressure is {} Pa, but must be between {} and "
                    "{} Pa unless it is np.inf".format(
                        cloudtop_pressure, minimum, maximum))

    def get_stellar_spectrum(self, T_star, T_het, het_cov_frac,
                             blackbody=False, use_full_lambdas=False):
        """Host (numpy) stellar spectrum, for non-JIT use."""
        if use_full_lambdas:
            lambdas = self.orig_lambda_grid
            stellar_spectra = self.raw["stellar_spectra"]
        else:
            lambdas = self.lambda_grid
            cond = self._lambda_cond
            stellar_spectra = self.raw["stellar_spectra"] if cond is None \
                else self.raw["stellar_spectra"][:, cond]

        if het_cov_frac is None:
            het_cov_frac = 0

        if T_het is None:
            T_het = T_star

        temps = self.stellar_spectra_temps
        if T_star is None:
            unspotted_spectrum = np.ones(len(lambdas))
            spot_spectrum = np.ones(len(lambdas))
        elif T_star >= temps.min() and T_star <= temps.max() and not blackbody:
            unspotted_spectrum = interp1d_np(T_star, temps, stellar_spectra)
            spot_spectrum = interp1d_np(T_het, temps, stellar_spectra)
        else:
            unspotted_spectrum = np.pi * planck_np(lambdas, T_star)
            spot_spectrum = np.pi * planck_np(lambdas, T_het)

        stellar_spectrum = het_cov_frac * spot_spectrum + \
            (1 - het_cov_frac) * unspotted_spectrum
        correction_factors = unspotted_spectrum / stellar_spectrum
        return stellar_spectrum, correction_factors

    # ------------------------------------------------------------------
    # Mie scattering (host side; effective cross sections are passed into
    # the JIT core as an input array)
    # ------------------------------------------------------------------
    def get_mie_eff_cross_section(self, ri, part_size, sigma=0.5,
                                  max_zscore=5, num_integral_points=100):
        """Effective extinction cross section vs wavelength for a log-normal
        particle size distribution.  Computed on the host in float64;
        returned (and memoized) as float32, the forward model's precision.
        The size-distribution integral (and, on GPU backends, Qext) is
        evaluated with JAX kernels (see _mie_jax), matching the float64
        reference to float32 precision; the result is always a host numpy
        array."""
        cache_key = (ri, part_size, sigma, max_zscore, num_integral_points)
        if cache_key in self._mie_eff_xsec_cache:
            return self._mie_eff_xsec_cache[cache_key]

        if isinstance(ri, str):
            if ri not in self.all_cross_secs:
                raise ValueError("Unknown aerosol species: {}".format(ri))
            if sigma <= 0.05:
                raise ValueError(
                    "part_size_std must be > 0.05 for aerosol-species Mie "
                    "scattering (got {})".format(sigma))
            kernel = sigma / self.d_ln_radii
            if (ri, sigma) not in self._filtered_cross_secs:
                self._filtered_cross_secs[(ri, sigma)] = \
                    scipy.ndimage.gaussian_filter(self.all_cross_secs[ri],
                                                  (0, kernel))
            cross_secs = self._filtered_cross_secs[(ri, sigma)]
            if part_size < self.all_radii[3 * int(kernel)] or \
               part_size > self.all_radii[-3 * int(kernel)]:
                raise ValueError("part_size out of bounds: {} m".format(part_size))

            at_radius = interp1d_np(part_size, self.all_radii, cross_secs.T)
            return self._cache_mie_eff_xsec(cache_key, np.interp(
                self.lambda_grid, self.low_res_lambdas, at_radius))

        z_scores = -np.logspace(np.log10(0.1), np.log10(max_zscore),
                                int(num_integral_points / 2))
        z_scores = np.append(z_scores[::-1], -z_scores)

        probs = np.exp(-z_scores**2 / 2) / np.sqrt(2 * np.pi)
        radii = part_size * np.exp(z_scores * sigma)
        geometric_cross_section = np.pi * radii**2

        # log(2 pi r / lambda) computed by broadcasting logs (cheaper than
        # taking the log of the full L x n_radii matrix)
        log_r = np.log(2 * np.pi * radii)
        if self._log_lambda_grid is None:
            self._log_lambda_grid = np.log(self.lambda_grid)
        log_lam = self._log_lambda_grid

        # Extremes of the pairwise differences: fl(a - b) is monotone in both
        # operands, so they are attained at the operand extremes -- no full
        # pass over the (L, R) matrix needed.  np.histogram's equal-width bin
        # edges are np.linspace(min, max, n + 1), computed directly here to
        # skip its counting pass.
        lo = log_r.min() - log_lam.max()
        hi = log_r.max() - log_lam.min()
        # n_bins is exactly invariant under part_size changes (they rigidly
        # shift the log-x distribution; the binning rule uses only the IQR,
        # range, and count), so it is computed once per (sigma, ...) key
        nb_key = (sigma, max_zscore, num_integral_points)
        n_bins = self._mie_nbins_cache.get(nb_key)
        if n_bins is None:
            log_dense_xs = log_r[np.newaxis, :] - log_lam[:, np.newaxis]
            n_bins = get_num_bins(log_dense_xs.ravel(), lo, hi)
            self._mie_nbins_cache[nb_key] = n_bins
        log_x_hist = np.linspace(lo, hi, n_bins + 1)

        use_jax = _MIE_JAX and not _IN_FORKED_CHILD
        qext_func = _mie_multi_x.get_Qext
        if use_jax and _mie_jax.qext_on_device():
            qext_func = _mie_jax.get_Qext
        Qext_hist = self._mie_cache.get_and_update(ri, np.exp(log_x_hist),
                                                   qext_func=qext_func)
        # trapezoid rule folded into per-row BLAS dots with fixed weights
        dz = np.diff(z_scores)
        w = np.zeros(len(z_scores))
        w[:-1] += 0.5 * dz
        w[1:] += 0.5 * dz
        weights = w * probs * geometric_cross_section
        if not use_jax:
            result = _mie_lognormal_integral(
                log_lam, log_r, log_x_hist, Qext_hist, weights)
            return self._cache_mie_eff_xsec(cache_key, result)

        # JAX path, in scaled knot coordinates u = (x - lo) * scale
        # = a[j] + b[i], with a = (log_r - min log_r) * scale and
        # b = (max log_lam - log_lam) * scale.  hi - lo, and hence scale and
        # b, are invariant under part_size changes (like n_bins), so b lives
        # on the device, split into integer and fractional parts.
        dev = self._mie_device_cache.get(nb_key)
        if dev is None:
            scale = n_bins / (hi - lo)
            ib, fb = _mie_jax.split_int_frac(
                (log_lam.max() - log_lam) * scale)
            dev = (scale, _mie_jax.to_device((ib, fb)))
            self._mie_device_cache[nb_key] = dev
        scale, ib_fb = dev
        a = (log_r - log_r.min()) * scale
        result = _mie_jax.spline_lognormal_integral(ib_fb, a, Qext_hist, weights)
        return self._cache_mie_eff_xsec(cache_key, result)

    def _cache_mie_eff_xsec(self, cache_key, result):
        """Memoize an effective cross section as float32 (the forward model's
        working precision), so cache hits skip the conversion.  Kept as a
        numpy array -- not a JAX device array -- so callers (and forked
        children, which use the numpy path) never receive device buffers,
        and it stays mutable for external callers."""
        result = np.asarray(result, dtype=np.float32)
        if len(self._mie_eff_xsec_cache) > 64:
            self._mie_eff_xsec_cache.pop(next(iter(self._mie_eff_xsec_cache)))
        self._mie_eff_xsec_cache[cache_key] = result
        return result

    def _get_mie_scattering_absorption(self, P_cond, T_cond, ri, part_size,
                                       frac_scale_height, max_number_density,
                                       sigma=0.5, max_zscore=5,
                                       num_integral_points=100):
        """Backward-compatible host implementation returning absorption
        coefficients of shape (1, sum(P_cond), N_lambda)."""
        eff_cross_section = self.get_mie_eff_cross_section(
            ri, part_size, sigma, max_zscore, num_integral_points)
        P = np.asarray(self.P_grid)[np.asarray(P_cond)]
        n = max_number_density * np.power(P / max(P), 1.0 / frac_scale_height)
        return n[np.newaxis, :, np.newaxis] * \
            eff_cross_section[np.newaxis, np.newaxis, :]
