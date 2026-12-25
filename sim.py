"""Core rigid-body impact, buckling, bending, and wood resistance physics engine."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

# Material constants (structural carbon steel wire nail)
STEEL_MODULUS_PA: float = 200.0e9
STEEL_YIELD_STRESS_PA: float = 450.0e6
STEEL_DENSITY_KG_M3: float = 7850.0

# Reference wood calibration (pine/spruce baseline)
REF_WOOD_DENSITY_KG_M3: float = 550.0
REF_WOOD_COMPRESSIVE_PA: float = 35.0e6
REF_WOOD_TRANSVERSE_TENSILE_PA: float = 3.2e6

# Energy transfer efficiency factor for rigid-body wood impact (accounts for sound/heat/rebound)
BASE_IMPACT_EFFICIENCY: float = 0.85

# Shank profiles
SHANK_TYPES: tuple[str, ...] = ("smooth", "ring-shank", "spiral-shank")

SHANK_PROFILES: dict[str, dict[str, float]] = {
    "smooth": {
        "mu": 0.28,
        "tip_drag": 1.00,
        "split_factor": 1.00,
        "core_ratio": 1.00,
    },
    "ring-shank": {
        "mu": 0.42,
        "tip_drag": 1.12,
        "split_factor": 1.08,
        "core_ratio": 0.92,
    },
    "spiral-shank": {
        "mu": 0.35,
        "tip_drag": 1.06,
        "split_factor": 0.92,
        "core_ratio": 0.95,
    },
}

VALID_FAILURE_REASONS: tuple[str, ...] = (
    "none",
    "buckled",
    "bent",
    "wood_split",
    "insufficient_length",
    "max_hits_reached",
)

# Wood splitting hoop stress calibration coefficient
SPLIT_HOOP_COEFF: float = 1.50
SPLIT_EXPONENT: float = 2.0


@dataclass
class PlankConfig:
    thickness_mm: float = 50.0
    wood_density_kg_m3: float = 550.0
    edge_distance_mm: float = 18.0


@dataclass
class HammerConfig:
    energy_j: float = 18.0
    mass_kg: float = 0.45


@dataclass
class NailParams:
    shank_type: str
    length_mm: float
    shank_diameter_mm: float
    head_diameter_mm: float
    strike_angle_deg: float
    hammer_offset_mm: float


@dataclass
class HitRecord:
    hit_number: int
    depth_mm: float
    delta_depth_mm: float
    exposed_length_mm: float
    axial_force_n: float
    lateral_force_n: float
    bending_moment_nm: float
    euler_critical_load_n: float
    buckling_ratio: float
    max_stress_mpa: float
    yield_ratio: float
    wood_resistance_n: float
    split_index: float
    elastic_deflection_mm: float
    plastic_bend_deg: float
    cumulative_bend_deg: float
    tip_x_mm: float
    head_x_mm: float
    head_y_mm: float
    buckled: bool
    bent: bool
    wood_split: bool
    energy_delivered_j: float

    def to_dict(self) -> dict:
        data = asdict(self)
        return {
            k: (
                bool(v)
                if isinstance(v, (bool, np.bool_))
                else int(v)
                if isinstance(v, (int, np.integer)) and not isinstance(v, bool)
                else float(v)
            )
            for k, v in data.items()
        }


@dataclass
class SimulationResult:
    params: NailParams
    plank: PlankConfig
    hammer: HammerConfig
    hits: list[HitRecord]
    total_hits: int
    hits_to_full_penetration: Optional[int]
    final_depth_mm: float
    target_depth_mm: float
    full_penetration: bool
    flush_driven: bool
    bent: bool
    buckled: bool
    wood_split: bool
    max_bend_deg: float
    max_buckling_ratio: float
    max_yield_ratio: float
    max_split_index: float
    total_energy_j: float
    failure_reason: str
    score: float
    score_breakdown: dict[str, float]

    def to_summary_dict(self) -> dict:
        return {
            "shank_type": str(self.params.shank_type),
            "length_mm": float(self.params.length_mm),
            "shank_diameter_mm": float(self.params.shank_diameter_mm),
            "head_diameter_mm": float(self.params.head_diameter_mm),
            "strike_angle_deg": float(self.params.strike_angle_deg),
            "hammer_offset_mm": float(self.params.hammer_offset_mm),
            "plank_thickness_mm": float(self.plank.thickness_mm),
            "wood_density_kg_m3": float(self.plank.wood_density_kg_m3),
            "edge_distance_mm": float(self.plank.edge_distance_mm),
            "hammer_energy_j": float(self.hammer.energy_j),
            "hammer_mass_kg": float(self.hammer.mass_kg),
            "total_hits": int(self.total_hits),
            "hits_to_full_penetration": (
                int(self.hits_to_full_penetration)
                if self.hits_to_full_penetration is not None
                else None
            ),
            "final_depth_mm": float(self.final_depth_mm),
            "target_depth_mm": float(self.target_depth_mm),
            "full_penetration": bool(self.full_penetration),
            "flush_driven": bool(self.flush_driven),
            "bent": bool(self.bent),
            "buckled": bool(self.buckled),
            "wood_split": bool(self.wood_split),
            "max_bend_deg": float(self.max_bend_deg),
            "max_buckling_ratio": float(self.max_buckling_ratio),
            "max_yield_ratio": float(self.max_yield_ratio),
            "max_split_index": float(self.max_split_index),
            "total_energy_j": float(self.total_energy_j),
            "failure_reason": str(self.failure_reason),
            "score": float(self.score),
            "penetration_score": float(self.score_breakdown["penetration_score"]),
            "integrity_score": float(self.score_breakdown["integrity_score"]),
            "efficiency_score": float(self.score_breakdown["efficiency_score"]),
            "margin_score": float(self.score_breakdown["margin_score"]),
        }


def _safe_float(value: float, default: float = 0.0) -> float:
    return float(value) if math.isfinite(value) else default


def _get_shank_profile(shank_type: str) -> dict[str, float]:
    if shank_type not in SHANK_PROFILES:
        raise ValueError(
            f"Unsupported shank_type {shank_type!r}. Must be one of {SHANK_TYPES}."
        )
    return SHANK_PROFILES[shank_type]


def _wood_strengths_pa(wood_density_kg_m3: float) -> tuple[float, float]:
    rho_ratio = max(wood_density_kg_m3, 50.0) / REF_WOOD_DENSITY_KG_M3
    sigma_c = REF_WOOD_COMPRESSIVE_PA * (rho_ratio ** 1.25)
    f_t90 = REF_WOOD_TRANSVERSE_TENSILE_PA * (rho_ratio ** 0.90)
    return sigma_c, f_t90


def _nail_mass_kg(
    length_m: float, d_m: float, d_head_m: float, core_ratio: float
) -> float:
    d_eff = d_m * core_ratio
    shank_vol = math.pi * (0.5 * d_eff) ** 2 * length_m
    head_thickness = max(0.35 * d_m, 0.0008)
    head_vol = math.pi * (0.5 * d_head_m) ** 2 * head_thickness
    return max((shank_vol + head_vol) * STEEL_DENSITY_KG_M3, 1.0e-4)


def _penetration_resistance_n(
    z_m: float,
    length_m: float,
    d_m: float,
    d_head_m: float,
    t_plank_m: float,
    sigma_c_pa: float,
    profile: dict[str, float],
) -> float:
    """Total axial wood resistance R(z) in Newtons at tip depth z_m."""
    z = max(0.0, z_m)
    a_shank = math.pi * (0.5 * d_m) ** 2

    # Tip bearing force ramps over tapered point (1.5 * d) and drops smoothly after bottom exit
    entry_ramp = min(1.0, (z + 0.3 * d_m) / max(1.5 * d_m, 1.0e-6))
    if z <= t_plank_m:
        exit_decay = 1.0
    else:
        exit_over = z - t_plank_m
        exit_decay = math.exp(-exit_over / max(1.2 * d_m, 0.003))
    f_tip = 2.2 * profile["tip_drag"] * sigma_c_pa * a_shank * entry_ramp * exit_decay

    # Sidewall friction grows linearly with embedded depth up to plank thickness
    z_emb = min(z, t_plank_m)
    f_fric = profile["mu"] * (0.22 * sigma_c_pa) * math.pi * d_m * z_emb

    # Mild flush head-seating resistance as remaining exposed length approaches 0
    rem = max(0.0, length_m - z)
    head_zone = max(0.8 * d_m, 0.002)
    f_head = 0.0
    if rem < head_zone and d_head_m > d_m:
        a_head_annulus = math.pi * 0.25 * max(0.0, d_head_m ** 2 - d_m ** 2)
        seat_frac = ((head_zone - rem) / head_zone) ** 2
        f_head = 0.12 * sigma_c_pa * a_head_annulus * seat_frac

    return max(1.0, f_tip + f_fric + f_head)


def _solve_depth_advance(
    z_start_m: float,
    energy_j: float,
    length_m: float,
    d_m: float,
    d_head_m: float,
    t_plank_m: float,
    sigma_c_pa: float,
    profile: dict[str, float],
    sub_steps: int = 40,
) -> float:
    """Numerically stable work-energy solver for integral_z^{z+dz} R(u) du = energy_j."""
    remaining_m = max(0.0, length_m - z_start_m)
    if remaining_m <= 1.0e-9 or energy_j <= 0.0:
        return 0.0

    # March forward using trapezoidal work increments until energy is exhausted or nail is flush
    z = z_start_m
    energy_left = energy_j
    step_cap = max(remaining_m / sub_steps, 1.0e-5)

    for _ in range(sub_steps * 4):
        if z >= length_m - 1.0e-9 or energy_left <= 1.0e-9:
            break
        r_curr = _penetration_resistance_n(
            z, length_m, d_m, d_head_m, t_plank_m, sigma_c_pa, profile
        )
        # Estimate adaptive step size from remaining energy and current resistance
        dz_est = energy_left / max(r_curr, 1.0)
        dz = min(step_cap, dz_est, length_m - z)
        if dz <= 1.0e-10:
            break

        r_next = _penetration_resistance_n(
            z + dz, length_m, d_m, d_head_m, t_plank_m, sigma_c_pa, profile
        )
        r_avg = 0.5 * (r_curr + r_next)
        work = r_avg * dz

        if work > energy_left:
            # Refine fractional step with midpoint resistance (one Newton-like correction)
            dz_frac = energy_left / max(r_avg, 1.0)
            r_mid = _penetration_resistance_n(
                z + 0.5 * dz_frac, length_m, d_m, d_head_m, t_plank_m, sigma_c_pa, profile
            )
            dz = min(energy_left / max(r_mid, 1.0), length_m - z)
            z += max(0.0, dz)
            break

        z += dz
        energy_left -= work

    dz_total = max(0.0, min(z - z_start_m, remaining_m))
    return _safe_float(dz_total, 0.0)


def _compute_euler_k_factor(z_m: float, d_m: float) -> float:
    """Effective length factor K transitioning smoothly from 1.10 to 0.70 with embedment z/d."""
    embed_ratio = max(0.0, z_m / max(d_m, 1.0e-6))
    return 0.70 + 0.40 * math.exp(-embed_ratio / 3.5)


def score_simulation(result: SimulationResult) -> tuple[float, dict[str, float]]:
    """Compute calibrated 0-100 score and breakdown dictionary."""
    clean_full = (
        result.full_penetration
        and not result.bent
        and not result.buckled
        and not result.wood_split
    )

    if clean_full:
        penetration_score = 40.0
        integrity_score = 30.0
        efficiency_score = 20.0 * max(0.0, 1.0 - (result.total_hits - 1) / 15.0)
        margin_score = 10.0 * (
            0.4 * max(0.0, 1.0 - result.max_buckling_ratio)
            + 0.3 * max(0.0, 1.0 - result.max_yield_ratio)
            + 0.3 * max(0.0, 1.0 - result.max_split_index)
        )
        total_score = penetration_score + integrity_score + efficiency_score + margin_score
    else:
        target = max(result.target_depth_mm, 1.0e-6)
        penetration_score = 25.0 * min(max(result.final_depth_mm, 0.0) / target, 1.0)
        integrity_score = (
            0.0 if (result.bent or result.buckled or result.wood_split) else 15.0
        )
        efficiency_score = 0.0
        margin_score = 0.0
        total_score = min(40.0, penetration_score + integrity_score)

    breakdown = {
        "penetration_score": float(round(penetration_score, 6)),
        "integrity_score": float(round(integrity_score, 6)),
        "efficiency_score": float(round(efficiency_score, 6)),
        "margin_score": float(round(margin_score, 6)),
        "total_score": float(round(total_score, 6)),
    }
    return float(breakdown["total_score"]), breakdown


def simulate_nail_drive(
    params: NailParams,
    plank: Optional[PlankConfig] = None,
    hammer: Optional[HammerConfig] = None,
    max_hits: int = 25,
    stop_on_failure: bool = True,
) -> SimulationResult:
    """Simulate multi-hit rigid-body hammer impacts driving a nail into a fixed wooden plank."""
    plank = plank if plank is not None else PlankConfig()
    hammer = hammer if hammer is not None else HammerConfig()
    profile = _get_shank_profile(params.shank_type)

    length_m = max(float(params.length_mm), 1.0) * 1.0e-3
    d_m = max(float(params.shank_diameter_mm), 0.2) * 1.0e-3
    d_head_m = max(float(params.head_diameter_mm), d_m * 1.0e3) * 1.0e-3
    t_plank_m = max(float(plank.thickness_mm), 1.0) * 1.0e-3
    edge_dist_m = max(float(plank.edge_distance_mm), 0.5) * 1.0e-3
    offset_m = abs(float(params.hammer_offset_mm)) * 1.0e-3
    offset_sign = -1.0 if params.hammer_offset_mm < 0 else 1.0
    strike_angle_deg = max(10.0, min(90.0, float(params.strike_angle_deg)))

    d_eff_m = d_m * profile["core_ratio"]
    a_eff_m2 = math.pi * (0.5 * d_eff_m) ** 2
    i_eff_m4 = (math.pi / 64.0) * (d_eff_m ** 4)
    r_head_m = max(0.5 * d_head_m, 0.5 * d_m)

    sigma_c_pa, f_t90_pa = _wood_strengths_pa(plank.wood_density_kg_m3)
    m_nail_kg = _nail_mass_kg(length_m, d_m, d_head_m, profile["core_ratio"])
    m_h_kg = max(float(hammer.mass_kg), 0.05)
    e_hit_j = max(float(hammer.energy_j), 0.1)

    eta_mass = m_h_kg / (m_h_kg + m_nail_kg)
    undersized_head_ratio = d_head_m / d_m

    # Dynamic state variables
    z_m = 0.0
    cumulative_bend_deg = 0.0
    tip_x_mm = 0.0

    hits: list[HitRecord] = []
    hits_to_full_pen: Optional[int] = None
    any_buckled = False
    any_bent = False
    any_split = False
    max_buckling_ratio = 0.0
    max_yield_ratio = 0.0
    max_split_index = 0.0
    total_energy_j = 0.0

    target_depth_mm = float(plank.thickness_mm)

    for hit_num in range(1, max(1, int(max_hits)) + 1):
        if z_m >= length_m - 1.0e-6:
            break

        # Effective impact obliquity angle in degrees
        phi_eff_deg = max(0.0, min(85.0, (90.0 - strike_angle_deg) + cumulative_bend_deg))
        phi_eff_rad = math.radians(phi_eff_deg)

        cos_phi = math.cos(phi_eff_rad)
        sin_phi = math.sin(phi_eff_rad)
        eta_angle = cos_phi ** 2

        # Normalized radial offset on the nail head
        r_offset = offset_m / r_head_m
        if r_offset <= 0.7:
            eta_offset = max(0.15, 1.0 - 0.35 * (r_offset ** 2))
            glance_lateral_factor = 0.0
        else:
            # Sharper glancing energy loss and extra lateral kick beyond r = 0.7
            over = min(r_offset - 0.7, 1.5)
            eta_offset = max(0.08, (1.0 - 0.35 * 0.49) * math.exp(-2.2 * over))
            glance_lateral_factor = 0.25 * min(over / 0.3, 2.0)

        # Undersized heads (d_head < 1.6 * d) suffer glancing/slip penalties when offset > 0
        if undersized_head_ratio < 1.6 and offset_m > 0.0:
            head_deficit = (1.6 - undersized_head_ratio) / 1.6
            eta_offset *= max(0.25, 1.0 - 0.75 * head_deficit * min(r_offset + 0.3, 1.2))
            glance_lateral_factor += 0.20 * head_deficit * min(r_offset + 0.2, 1.5)

        e_drive_j = e_hit_j * eta_mass * eta_angle * eta_offset * BASE_IMPACT_EFFICIENCY
        e_drive_j = _safe_float(max(0.0, e_drive_j), 0.0)

        # Advance nail depth via work-energy integration
        dz_m = _solve_depth_advance(
            z_start_m=z_m,
            energy_j=e_drive_j,
            length_m=length_m,
            d_m=d_m,
            d_head_m=d_head_m,
            t_plank_m=t_plank_m,
            sigma_c_pa=sigma_c_pa,
            profile=profile,
            sub_steps=40,
        )

        # If a nail has buckled severely in stop_on_failure=False mode, progress slows sharply
        if any_buckled and not stop_on_failure:
            dz_m *= 0.25

        z_mid_m = z_m + 0.5 * dz_m
        z_new_m = min(length_m, z_m + dz_m)
        l_exp_start_m = max(length_m - z_m, 0.004)
        l_exp_new_m = max(length_m - z_new_m, 0.0)

        # Wood resistance at mid-hit depth
        r_mid_n = _penetration_resistance_n(
            z_mid_m, length_m, d_m, d_head_m, t_plank_m, sigma_c_pa, profile
        )

        # Peak dynamic impact force blended smoothly with inertial impact cap (~800-3500 N)
        f_dynamic = 1.35 * r_mid_n
        f_inertial_cap = 3500.0 * math.sqrt(e_hit_j / 18.0) * (0.65 + 0.35 * eta_offset)
        f_impact_n = f_inertial_cap * math.tanh(f_dynamic / max(f_inertial_cap, 1.0))
        f_impact_n = max(100.0, _safe_float(f_impact_n, r_mid_n))

        f_axial_n = f_impact_n * cos_phi
        f_lateral_n = f_impact_n * (sin_phi + glance_lateral_factor * cos_phi)

        # Euler buckling check using exposed length at hit onset
        k_factor = _compute_euler_k_factor(z_m, d_m)
        p_cr_n = (math.pi ** 2 * STEEL_MODULUS_PA * i_eff_m4) / (
            (k_factor * l_exp_start_m) ** 2
        )
        p_cr_n = max(1.0, _safe_float(p_cr_n, 1.0))
        buckling_ratio = _safe_float(f_axial_n / p_cr_n, 0.0)

        # Effective eccentricity and bending moment (offset torque + constrained lateral shear)
        # Factor 0.35 reflects partial rotational restraint of the nail head on the hammer face
        # and wood surface during dynamic impact (guided-cantilever effective moment arm).
        e_eff_m = offset_m
        m_offset_nm = f_axial_n * e_eff_m
        m_shear_nm = 0.35 * f_lateral_n * l_exp_start_m
        m_total_nm = m_offset_nm + m_shear_nm

        # P-Delta second-order amplification
        if buckling_ratio < 1.0:
            amp = 1.0 / max(1.0 - buckling_ratio, 0.05)
        else:
            amp = 20.0

        # Combined outer-fiber stress
        sigma_axial_pa = f_axial_n / max(a_eff_m2, 1.0e-12)
        sigma_bend_pa = (amp * m_total_nm * (0.5 * d_eff_m)) / max(i_eff_m4, 1.0e-18)
        sigma_max_pa = _safe_float(sigma_axial_pa + sigma_bend_pa, 0.0)
        yield_ratio = _safe_float(sigma_max_pa / STEEL_YIELD_STRESS_PA, 0.0)

        # Elastic cantilever deflection at the head during impact
        elastic_defl_m = (amp * m_total_nm * (l_exp_start_m ** 2)) / (
            3.0 * STEEL_MODULUS_PA * max(i_eff_m4, 1.0e-18)
        )
        elastic_defl_mm = _safe_float(min(elastic_defl_m * 1.0e3, 25.0), 0.0)

        # Wood grain splitting check (radial wedge hoop stress vs transverse tensile strength)
        z_emb_m = min(z_new_m, t_plank_m)
        embed_engage = min(1.0, z_emb_m / max(0.015, 4.0 * d_m))
        d_edge_ratio = d_m / edge_dist_m
        lateral_split_mult = 1.0 + 0.35 * (f_lateral_n / max(f_axial_n, 1.0))
        sigma_hoop_pa = (
            SPLIT_HOOP_COEFF
            * sigma_c_pa
            * (d_edge_ratio ** SPLIT_EXPONENT)
            * profile["split_factor"]
            * lateral_split_mult
            * embed_engage
        )
        split_index = _safe_float(sigma_hoop_pa / max(f_t90_pa, 1.0), 0.0)

        hit_buckled = buckling_ratio >= 1.0
        hit_bent = yield_ratio >= 1.0
        hit_split = split_index >= 1.0

        # Plastic bend angle increment when yielding or buckling occurs
        plastic_bend_deg = 0.0
        if hit_bent or hit_buckled:
            excess_yield = max(0.0, yield_ratio - 1.0)
            excess_buckle = max(0.0, buckling_ratio - 1.0)
            plastic_bend_deg = min(
                35.0,
                3.5 + 8.5 * math.sqrt(excess_yield) + 12.0 * math.sqrt(excess_buckle),
            )
            cumulative_bend_deg = min(75.0, cumulative_bend_deg + plastic_bend_deg)

        # Update tracking state
        z_m = z_new_m
        total_energy_j += e_drive_j
        any_buckled = any_buckled or hit_buckled
        any_bent = any_bent or hit_bent
        any_split = any_split or hit_split
        max_buckling_ratio = max(max_buckling_ratio, buckling_ratio)
        max_yield_ratio = max(max_yield_ratio, yield_ratio)
        max_split_index = max(max_split_index, split_index)

        depth_mm = z_m * 1.0e3
        delta_depth_mm = dz_m * 1.0e3
        exposed_mm = max(0.0, (length_m - z_m) * 1.0e3)

        if hits_to_full_pen is None and depth_mm >= target_depth_mm - 1.0e-6:
            hits_to_full_pen = hit_num

        # Head position consistent with compute_nail_profile_xy
        defl_dir = offset_sign if (abs(params.hammer_offset_mm) > 0.0 or cumulative_bend_deg > 0.0) else 1.0
        bend_rad = math.radians(cumulative_bend_deg)
        head_x_mm = tip_x_mm + defl_dir * (
            exposed_mm * math.sin(bend_rad) + 0.5 * elastic_defl_mm
        )
        head_y_mm = exposed_mm * math.cos(bend_rad)

        hits.append(
            HitRecord(
                hit_number=hit_num,
                depth_mm=float(depth_mm),
                delta_depth_mm=float(delta_depth_mm),
                exposed_length_mm=float(exposed_mm),
                axial_force_n=float(f_axial_n),
                lateral_force_n=float(f_lateral_n),
                bending_moment_nm=float(m_total_nm),
                euler_critical_load_n=float(p_cr_n),
                buckling_ratio=float(buckling_ratio),
                max_stress_mpa=float(sigma_max_pa * 1.0e-6),
                yield_ratio=float(yield_ratio),
                wood_resistance_n=float(r_mid_n),
                split_index=float(split_index),
                elastic_deflection_mm=float(elastic_defl_mm),
                plastic_bend_deg=float(plastic_bend_deg),
                cumulative_bend_deg=float(cumulative_bend_deg),
                tip_x_mm=float(tip_x_mm),
                head_x_mm=float(head_x_mm),
                head_y_mm=float(head_y_mm),
                buckled=bool(hit_buckled),
                bent=bool(hit_bent),
                wood_split=bool(hit_split),
                energy_delivered_j=float(e_drive_j),
            )
        )

        if stop_on_failure and (hit_buckled or hit_bent or hit_split):
            break

        if exposed_mm <= 1.0e-6:
            break

    final_depth_mm = hits[-1].depth_mm if hits else 0.0
    full_penetration = final_depth_mm >= target_depth_mm - 1.0e-6
    flush_driven = final_depth_mm >= float(params.length_mm) - 0.5

    if any_buckled:
        failure_reason = "buckled"
    elif any_bent:
        failure_reason = "bent"
    elif any_split:
        failure_reason = "wood_split"
    elif float(params.length_mm) < target_depth_mm - 1.0e-6:
        failure_reason = "insufficient_length"
    elif not full_penetration:
        failure_reason = "max_hits_reached"
    else:
        failure_reason = "none"

    result = SimulationResult(
        params=params,
        plank=plank,
        hammer=hammer,
        hits=hits,
        total_hits=len(hits),
        hits_to_full_penetration=hits_to_full_pen,
        final_depth_mm=float(final_depth_mm),
        target_depth_mm=float(target_depth_mm),
        full_penetration=bool(full_penetration),
        flush_driven=bool(flush_driven),
        bent=bool(any_bent),
        buckled=bool(any_buckled),
        wood_split=bool(any_split),
        max_bend_deg=float(cumulative_bend_deg),
        max_buckling_ratio=float(max_buckling_ratio),
        max_yield_ratio=float(max_yield_ratio),
        max_split_index=float(max_split_index),
        total_energy_j=float(total_energy_j),
        failure_reason=failure_reason,
        score=0.0,
        score_breakdown={},
    )
    score, breakdown = score_simulation(result)
    result.score = score
    result.score_breakdown = breakdown
    return result


def compute_nail_profile_xy(
    result: SimulationResult,
    hit_index: int = -1,
    num_points: int = 40,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (x_mm, y_mm) coordinates from nail tip to head at a given hit index.

    Coordinate convention:
    - y = 0 is the plank top surface
    - y < 0 is embedded inside the plank
    - y > 0 is exposed above the plank curving under elastic deflection + plastic bend
    """
    n_pts = max(2, int(num_points))
    length_mm = max(float(result.params.length_mm), 1.0)

    if not result.hits:
        xs = np.zeros(n_pts, dtype=float)
        ys = np.linspace(0.0, length_mm, n_pts, dtype=float)
        return xs, ys

    hit = result.hits[hit_index]
    depth_mm = max(0.0, min(length_mm, float(hit.depth_mm)))
    exposed_mm = max(0.0, length_mm - depth_mm)
    tip_x = float(hit.tip_x_mm)
    defl_dir = -1.0 if result.params.hammer_offset_mm < 0 else 1.0
    bend_rad = math.radians(max(0.0, min(75.0, float(hit.cumulative_bend_deg))))
    elastic_defl = float(hit.elastic_deflection_mm)

    s_vals = np.linspace(0.0, length_mm, n_pts, dtype=float)
    xs = np.empty(n_pts, dtype=float)
    ys = np.empty(n_pts, dtype=float)

    for i, s in enumerate(s_vals):
        if s <= depth_mm or exposed_mm <= 1.0e-9:
            xs[i] = tip_x
            ys[i] = s - depth_mm
        else:
            s_exp = s - depth_mm
            u = min(1.0, max(0.0, s_exp / exposed_mm))
            # Smooth progressive bend curve + cantilever elastic deflection shape
            local_theta = bend_rad * u
            bow_plastic = s_exp * math.sin(bend_rad) * (0.5 * u + 0.5)
            # Match exact head_x/head_y at u=1 while curving cleanly from entry (0, 0)
            xs[i] = tip_x + defl_dir * (
                bow_plastic * (u) + 0.5 * elastic_defl * (1.5 * u * u - 0.5 * u * u * u)
            )
            # Keep vertical height smoothly rising and ending at hit.head_y_mm
            ys[i] = s_exp * math.cos(0.5 * local_theta + 0.5 * bend_rad)

    if exposed_mm > 1.0e-9:
        # Ensure exact endpoint consistency with recorded head coordinates
        xs[-1] = float(hit.head_x_mm)
        ys[-1] = float(hit.head_y_mm)
        ys[0] = -depth_mm

    return xs, ys


def simulate_batch(
    param_list: list[NailParams],
    plank: Optional[PlankConfig] = None,
    hammer: Optional[HammerConfig] = None,
    max_hits: int = 25,
) -> list[dict]:
    """Run a batch of nail drive simulations and return flat summary dictionaries."""
    plank = plank if plank is not None else PlankConfig()
    hammer = hammer if hammer is not None else HammerConfig()
    return [
        simulate_nail_drive(params, plank=plank, hammer=hammer, max_hits=max_hits).to_summary_dict()
        for params in param_list
    ]
