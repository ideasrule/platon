"""Host-side preparation of ForwardConfig/ForwardInputs, shared by the
transit and eclipse depth calculators."""
import math
import warnings

import numpy as np

from . import _forward_model as fm
from ._forward_model import ForwardConfig, ForwardInputs
from .constants import Teff_sun
from .errors import AtmosphereError


def _pack_scalars(**kwargs):
    scalars = np.zeros(fm.SC_N_SCALARS)
    for name, value in kwargs.items():
        scalars[fm.SCALAR_INDEX[name]] = value
    return scalars


def prepare_forward_inputs(atm, *, star_radius, planet_mass, planet_radius,
                           P_profile, T_profile, logZ, CO_ratio,
                           gases, vmrs, add_gas_absorption,
                           add_H_minus_absorption, add_scattering,
                           scattering_factor, scattering_slope,
                           scattering_ref_wavelength,
                           add_collisional_absorption, cloudtop_pressure,
                           custom_abundances, T_star, T_het, het_cov_frac,
                           ri, frac_scale_height, number_density, part_size,
                           part_size_std, P_quench, zero_opacities,
                           stellar_blackbody, bot_pressure,
                           min_abundance=1e-99, min_cross_sec=1e-99,
                           surface_pressure=np.inf, a_over_Rs=0.0,
                           surface_temp=None, redist=0.0, T_het2=None,
                           het2_cov_frac=None):
    """Host-side preparation shared by the transit and eclipse calculators.
    Returns (ForwardConfig, ForwardInputs, host bookkeeping dict)."""
    # bot_pressure is min(cloudtop_pressure, surface_pressure): the deepest
    # level light can reach, which is what must lie within the pressure grid
    atm._validate_params(T_profile, logZ, CO_ratio, bot_pressure)

    P_profile = np.asarray(P_profile, dtype=np.float64)
    T_profile = np.asarray(T_profile, dtype=np.float64)
    if not np.all(np.diff(P_profile) > 0):
        raise ValueError(
            "P_profile must be monotonically increasing in pressure")

    if P_profile[0] < atm.P_grid[0] * (1 - 1e-6) or \
       P_profile[-1] > atm.P_grid[-1] * (1 + 1e-6):
        raise ValueError(
            "P_profile must be within {} to {} Pa".format(
                atm.P_grid[0], atm.P_grid[-1]))

    # Abundance mode
    vmrs_arr = None
    custom_log_abund = None
    gas_master_idx = ()
    if (gases is None) != (vmrs is None):
        raise ValueError("gases and vmrs must be specified together")
    if gases is not None:
        if custom_abundances is not None:
            raise ValueError(
                "Cannot use gases/vmrs together with custom_abundances")
        if len(gases) != len(vmrs):
            raise ValueError("gases and vmrs must have the same length")
        if len(set(gases)) != len(gases):
            raise ValueError("gases contains duplicates")
        for gas in gases:
            if gas not in atm.master_index:
                raise ValueError("Unknown gas: {}".format(gas))
            if gas not in atm.raw["opac_names"] and \
               gas not in ["H2", "He", "H2-He", "N2", "O2", "el", "H"]:
                raise ValueError(
                    "The abundance of {} is specified, but its opacity was "
                    "not loaded; add it to include_opacities when "
                    "constructing the calculator".format(gas))
        gas_master_idx = tuple(int(atm.master_index[g]) for g in gases)
        vmrs_arr = np.asarray(vmrs, dtype=np.float32)

    if custom_abundances is None and logZ is not None and CO_ratio is not None:
        # Equilibrium chemistry; any gases/vmrs override the equilibrium
        # abundances of those gases
        abund_mode = "eq"
        active_species = list(atm.abundance_getter.included_species)
        if gases is not None:
            active_species += [g for g in gases if g not in active_species]
    else:
        if logZ is not None or CO_ratio is not None:
            raise ValueError(
                "Must set logZ=None and CO_ratio=None to use custom_abundances")
        if custom_abundances is not None:
            if isinstance(custom_abundances, str):
                from .abundance_getter import AbundanceGetter
                custom_abundances = AbundanceGetter.from_file(custom_abundances)
            if not isinstance(custom_abundances, dict):
                raise ValueError("Unrecognized format for custom_abundances")
            abund_mode = "custom"
            custom_log_abund = atm.custom_abundances_to_log_master(
                custom_abundances, T_profile, P_profile)
            active_species = list(custom_abundances.keys())
            ignored = [s for s in active_species
                       if s in atm.available_opacities
                       and s not in atm.raw["opac_names"]
                       and np.nanmax(custom_abundances[s]) > 1e-9]
            if ignored:
                warnings.warn(
                    "The opacities of {} were not loaded, so their absorption "
                    "is ignored; to include them, add them to "
                    "include_opacities when constructing the "
                    "calculator".format(ignored))
        elif gases is not None:
            abund_mode = "vmr"
            active_species = list(gases)
        else:
            raise ValueError("Unrecognized format for custom_abundances")

    # H- absorption is proportional to n_el * n_H, so it is negligible (and
    # skipped) unless both are among the provided gases/custom_abundances
    add_H_minus_absorption = bool(add_H_minus_absorption) and \
        "el" in active_species and "H" in active_species

    # Mie scattering
    eff_xsec = None
    mie_ref_P = 1.0
    use_mie = ri is not None
    if use_mie:
        if scattering_factor != 1 or scattering_slope != 4:
            raise ValueError(
                "Cannot use both parametric and Mie scattering at the same time")
        eff_xsec = atm.get_mie_eff_cross_section(
            ri, part_size, sigma=part_size_std)   # float32
        mie_ref_P = atm.get_mie_ref_pressure(P_profile, bot_pressure)

    opac_mask = np.ones(len(atm.raw["opac_names"]), dtype=np.float32)
    for name in zero_opacities:
        if name in atm.raw["opac_names"]:
            opac_mask[atm.raw["opac_names"].index(name)] = 0

    n_above, shell_mask = atm.get_above_info(P_profile, bot_pressure)

    if T_het is None:
        T_het = T_star
    if het_cov_frac is None:
        het_cov_frac = 0.0
    T_het2 = T_star if T_het2 is None else T_het2
    het2_cov_frac = 0.0 if het2_cov_frac is None else het2_cov_frac

    # Static stellar-spectrum branches (comparison in float32 to match what
    # the device would compute)
    stellar_temps = atm.raw["stellar_temps"]
    stellar_in_grid = T_star is not None and not stellar_blackbody and \
        stellar_temps[0] <= np.float32(T_star) <= stellar_temps[-1]
    if stellar_in_grid:
        for T, frac in ((T_het, het_cov_frac), (T_het2, het2_cov_frac)):
            if frac != 0 and not stellar_temps[0] <= T <= stellar_temps[-1]:
                raise AtmosphereError(
                    "Heterogeneity temperature {} K is outside the stellar "
                    "grid ({} to {} K)".format(
                        T, stellar_temps[0], stellar_temps[-1]))

    scalars = _pack_scalars(
        rs=star_radius, mp=planet_mass, rp=planet_radius,
        logz=0.0 if logZ is None else logZ,
        co=0.0 if CO_ratio is None else CO_ratio,
        scat_factor=scattering_factor, scat_slope=scattering_slope,
        scat_ref_um=scattering_ref_wavelength * 1e6,
        cloudtop=cloudtop_pressure,
        p_quench=P_quench,
        log10_p_quench=math.log10(max(P_quench, 1e-99)),
        t_star=0.0 if T_star is None else T_star,
        t_het=0.0 if T_het is None else T_het,
        het_frac=het_cov_frac,
        t_het2=0.0 if T_het2 is None else T_het2, het2_frac=het2_cov_frac,
        fsh=frac_scale_height, num_den=number_density,
        ln_min_xsec=math.log(min_cross_sec),
        log_min_abund=math.log10(min_abundance),
        ref_pressure=atm.ref_pressure,
        t_star_hydro=Teff_sun if T_star is None else T_star,
        mie_ref_p=mie_ref_P,
        surface_p=surface_pressure,
        a_over_rs=a_over_Rs,
        surface_temp=0.0 if surface_temp is None else surface_temp,
        redist=redist,
    )

    # Pack all small per-call arrays into one vector: a single host-to-device
    # transfer per call (see ForwardInputs)
    packed = fm.pack_inputs(scalars, n_above - 1, T_profile, P_profile,
                            shell_mask, opac_mask)

    # el/H indices are only meaningful (and validated above) when H-
    # absorption is on, and are only read under cfg.add_hminus.  -1 is a
    # placeholder: JAX would silently read it as the last species, not fail
    config = ForwardConfig(
        n_layers=len(P_profile),
        abund_mode=abund_mode,
        gas_master_idx=gas_master_idx,
        el_idx=int(atm.master_index["el"]) if add_H_minus_absorption else -1,
        h_idx=int(atm.master_index["H"]) if add_H_minus_absorption else -1,
        add_gas=bool(add_gas_absorption),
        add_hminus=add_H_minus_absorption,
        add_scattering=bool(add_scattering),
        add_collisional=bool(add_collisional_absorption),
        # Layer sorting only pays off when layers span multiple T-grid rows
        # (see _opacity); exactly isothermal profiles skip it
        sort_layers=bool(T_profile.max() > T_profile.min()),
        use_mie=use_mie and add_scattering,
        has_t_star=T_star is not None,
        stellar_in_grid=bool(stellar_in_grid),
        has_het=het_cov_frac != 0.0,
        has_het2=het2_cov_frac != 0.0,
    )

    inputs = ForwardInputs(
        packed=packed, vmrs=vmrs_arr, custom_log_abund=custom_log_abund,
        eff_xsec=eff_xsec)

    host = dict(n_above=n_above, active_species=active_species,
                P_profile=P_profile, T_profile=T_profile)
    return config, inputs, host


def atm_info_dict(atm, out, host):
    """Build the backward-compatible full_output info dict entries shared by
    both calculators (arrays truncated to the above-cloud region)."""
    n = host["n_above"]
    atm_out = out.atm
    atm_abund = np.array(atm_out.atm_abund)      # (N, M)
    abundances = {}
    for name in host["active_species"]:
        idx = atm.master_index[name]
        abundances[name] = atm_abund[:n, idx]
    return dict(
        absorption_coeff_atm=np.array(atm_out.absorption_coeff_atm)[:n],
        radii=np.array(atm_out.radii)[:n],
        dr=np.array(atm_out.dr)[:n - 1],
        P_profile=np.array(host["P_profile"])[:n],
        T_profile=np.array(host["T_profile"])[:n],
        mu_profile=np.array(atm_out.mu_profile),
        atm_abundances=abundances,
    )
