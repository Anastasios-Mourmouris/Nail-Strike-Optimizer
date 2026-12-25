"""Interactive Streamlit dashboard for the Nail Strike Optimizer."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from sim import (
    HammerConfig,
    NailParams,
    PlankConfig,
    SHANK_TYPES,
    SimulationResult,
    VALID_FAILURE_REASONS,
    compute_nail_profile_xy,
    simulate_nail_drive,
)

# ---------------------------------------------------------------------------
# Page configuration & styling
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Nail Strike Optimizer", layout="wide")

RESULTS_PATH = Path(__file__).resolve().parent / "results.csv"

EXPECTED_COLUMNS: tuple[str, ...] = (
    "trial_id",
    "stage",
    "shank_type",
    "length_mm",
    "shank_diameter_mm",
    "head_diameter_mm",
    "strike_angle_deg",
    "hammer_offset_mm",
    "total_hits",
    "hits_to_full_penetration",
    "final_depth_mm",
    "full_penetration",
    "flush_driven",
    "bent",
    "buckled",
    "wood_split",
    "max_bend_deg",
    "max_buckling_ratio",
    "max_yield_ratio",
    "max_split_index",
    "total_energy_j",
    "failure_reason",
    "penetration_score",
    "integrity_score",
    "efficiency_score",
    "margin_score",
    "score",
)

BOOL_COLUMNS: tuple[str, ...] = (
    "full_penetration",
    "flush_driven",
    "bent",
    "buckled",
    "wood_split",
)

NUMERIC_COLUMNS: tuple[str, ...] = (
    "length_mm",
    "shank_diameter_mm",
    "head_diameter_mm",
    "strike_angle_deg",
    "hammer_offset_mm",
    "total_hits",
    "hits_to_full_penetration",
    "final_depth_mm",
    "max_bend_deg",
    "max_buckling_ratio",
    "max_yield_ratio",
    "max_split_index",
    "total_energy_j",
    "penetration_score",
    "integrity_score",
    "efficiency_score",
    "margin_score",
    "score",
)

COLOR_PALETTE: dict[str, str] = {
    "primary": "#2563EB",
    "secondary": "#0EA5E9",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "purple": "#8B5CF6",
    "slate": "#64748B",
    "dark": "#1E293B",
    "wood_fill": "#DEB887",
    "wood_grain": "#C49A6C",
    "wood_border": "#8B5A2B",
    "steel": "#334155",
    "steel_highlight": "#0F172A",
}

SHANK_COLORS: dict[str, str] = {
    "smooth": "#2563EB",
    "ring-shank": "#10B981",
    "spiral-shank": "#F59E0B",
}

FAILURE_META: dict[str, tuple[str, str]] = {
    "none": ("Clean Full Penetration", "#10B981"),
    "buckled": ("Buckled", "#EF4444"),
    "bent": ("Bent", "#F97316"),
    "wood_split": ("Wood Split", "#DC2626"),
    "insufficient_length": ("Insufficient Length", "#F59E0B"),
    "max_hits_reached": ("Max Hits Reached", "#EAB308"),
}

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .kpi-card {
        border: 1px solid rgba(100, 116, 139, 0.25);
        border-radius: 0.75rem;
        padding: 0.9rem 1.05rem;
        background: rgba(148, 163, 184, 0.06);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        opacity: 0.7;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.35rem;
        font-weight: 700;
        line-height: 1.25;
        margin-bottom: 0.15rem;
    }
    .kpi-sub {
        font-size: 0.8rem;
        opacity: 0.72;
    }
    .section-subtitle {
        font-size: 0.92rem;
        opacity: 0.75;
        margin-top: -0.4rem;
        margin-bottom: 0.9rem;
    }
    .status-badge {
        display: inline-block;
        padding: 0.38rem 0.85rem;
        border-radius: 999px;
        font-size: 0.9rem;
        font-weight: 700;
        letter-spacing: 0.01em;
        margin-bottom: 0.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------
def _coerce_bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    mapped = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"true": True, "1": True, "1.0": True, "yes": True, "false": False, "0": False, "0.0": False, "no": False})
    )
    return mapped.fillna(False).astype(bool)


@st.cache_data(show_spinner=False)
def _load_results_cached(csv_path_str: str, file_mtime: float, file_size: int) -> pd.DataFrame:
    _ = (file_mtime, file_size)  # Cache key includes mtime & size to detect live updates
    df = pd.read_csv(csv_path_str)
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in BOOL_COLUMNS:
        if col in df.columns:
            df[col] = _coerce_bool_series(df[col])
    if "failure_reason" in df.columns:
        df["failure_reason"] = (
            df["failure_reason"]
            .fillna("none")
            .astype(str)
            .str.strip()
            .replace({"": "none", "nan": "none", "None": "none"})
        )
    if "shank_type" in df.columns:
        df["shank_type"] = df["shank_type"].astype(str).str.strip()
    if all(c in df.columns for c in ("full_penetration", "bent", "buckled", "wood_split")):
        df["clean_pass"] = (
            df["full_penetration"]
            & (~df["bent"])
            & (~df["buckled"])
            & (~df["wood_split"])
        )
    else:
        df["clean_pass"] = False
    return df


def load_results(csv_path: Path) -> tuple[pd.DataFrame | None, str | None]:
    """Load results.csv robustly without crashing when missing or mid-write."""
    if not csv_path.exists():
        return None, f"`{csv_path.name}` was not found yet. Once optimization completes, refresh to explore sweep results. The interactive simulator below is ready to use."
    try:
        stat = csv_path.stat()
        if stat.st_size == 0:
            return None, f"`{csv_path.name}` is currently empty (optimization may still be writing). Refresh once complete."
        df = _load_results_cached(str(csv_path), stat.st_mtime, stat.st_size)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError, UnicodeDecodeError) as exc:
        return None, f"Could not read `{csv_path.name}` cleanly right now ({exc}). Try refreshing in a moment."

    if df.empty:
        return None, f"`{csv_path.name}` contains no trial rows yet."

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        return None, f"`{csv_path.name}` is missing expected columns: {', '.join(missing)}."

    return df, None


def get_winner_row(df: pd.DataFrame | None) -> pd.Series | None:
    if df is None or df.empty:
        return None
    ranked = df.sort_values(
        by=["score", "total_hits"],
        ascending=[False, True],
        na_position="last",
    )
    return ranked.iloc[0]


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def render_kpi_card(label: str, value: str, subtitle: str = "") -> None:
    sub_html = f'<div class="kpi-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_plotly_layout(fig: go.Figure, height: int = 340, **kwargs: Any) -> go.Figure:
    base = dict(
        template="plotly_white",
        height=height,
        margin=dict(l=48, r=28, t=46, b=46),
        font=dict(family="Inter, system-ui, -apple-system, sans-serif", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    base.update(kwargs)
    fig.update_layout(**base)
    return fig


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------
def build_score_breakdown_chart(winner: pd.Series) -> go.Figure:
    categories = [
        "Safety Margin",
        "Strike Efficiency",
        "Structural Integrity",
        "Penetration",
    ]
    max_values = [10.0, 20.0, 30.0, 40.0]
    achieved = [
        float(winner["margin_score"]),
        float(winner["efficiency_score"]),
        float(winner["integrity_score"]),
        float(winner["penetration_score"]),
    ]
    bar_colors = [
        COLOR_PALETTE["purple"],
        COLOR_PALETTE["secondary"],
        COLOR_PALETTE["success"],
        COLOR_PALETTE["primary"],
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=categories,
            x=max_values,
            orientation="h",
            name="Max Possible",
            marker=dict(color="rgba(148, 163, 184, 0.25)", line=dict(width=0)),
            hoverinfo="skip",
            showlegend=True,
        )
    )
    fig.add_trace(
        go.Bar(
            y=categories,
            x=achieved,
            orientation="h",
            name="Winner Score",
            marker=dict(color=bar_colors, line=dict(width=0)),
            text=[f"{a:.2f} / {m:.0f}" for a, m in zip(achieved, max_values)],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Score: %{x:.2f} pts<extra></extra>",
        )
    )
    fig.update_xaxes(range=[0, 49], title_text="Points", showgrid=True)
    fig.update_yaxes(showgrid=False)
    return format_plotly_layout(
        fig,
        height=275,
        barmode="overlay",
        title=dict(text="Winning Score Breakdown (Total / 100)", x=0.0, font=dict(size=15)),
        margin=dict(l=140, r=60, t=50, b=40),
    )


def build_nail_trajectory_figure(
    result: SimulationResult,
    selected_hit: int,
) -> go.Figure:
    plank_t = float(result.plank.thickness_mm)
    length_mm = float(result.params.length_mm)
    d_shank = float(result.params.shank_diameter_mm)
    d_head = float(result.params.head_diameter_mm)
    offset_mm = float(result.params.hammer_offset_mm)
    strike_angle_deg = float(result.params.strike_angle_deg)

    # Gather profiles across all hits to compute stable axis bounds
    all_profiles = [
        compute_nail_profile_xy(result, hit_index=i, num_points=48)
        for i in range(result.total_hits)
    ]
    all_xs = np.concatenate([p[0] for p in all_profiles]) if all_profiles else np.array([0.0])
    all_ys = np.concatenate([p[1] for p in all_profiles]) if all_profiles else np.array([0.0, length_mm])

    hit_idx = max(0, min(selected_hit - 1, result.total_hits - 1))
    curr_x, curr_y = all_profiles[hit_idx]
    curr_hit = result.hits[hit_idx]

    # Head cap endpoints oriented perpendicular to the upper shank tangent
    tx = float(curr_x[-1] - curr_x[-2])
    ty = float(curr_y[-1] - curr_y[-2])
    t_norm = math.hypot(tx, ty)
    if t_norm > 1.0e-9:
        tx, ty = tx / t_norm, ty / t_norm
    else:
        tx, ty = 0.0, 1.0
    # Perpendicular pointing generally rightward (+x)
    nx, ny = ty, -tx
    if nx < 0:
        nx, ny = -nx, -ny
    head_r = 0.5 * d_head
    head_x0, head_y0 = float(curr_x[-1]) - head_r * nx, float(curr_y[-1]) - head_r * ny
    head_x1, head_y1 = float(curr_x[-1]) + head_r * nx, float(curr_y[-1]) + head_r * ny

    # Compute hammer strike arrow approaching the offset point on the head
    phi_rad = math.radians(max(0.0, min(80.0, 90.0 - strike_angle_deg)))
    arrow_len = max(14.0, 0.28 * max(length_mm, plank_t))
    impact_x = float(curr_x[-1]) + offset_mm * nx
    impact_y = float(curr_y[-1]) + offset_mm * ny
    tail_x = impact_x - arrow_len * math.sin(phi_rad)
    tail_y = impact_y + arrow_len * math.cos(phi_rad)

    # Coordinate frame spans with comfortable margins
    max_abs_x = max(
        26.0,
        float(np.max(np.abs(all_xs))) + d_head + 12.0,
        abs(tail_x) + 8.0,
        abs(impact_x) + 8.0,
    )
    y_min = -max(plank_t + 12.0, float(-np.min(all_ys)) + 10.0)
    y_max = max(float(np.max(all_ys)) + arrow_len + 10.0, length_mm * 0.65 + arrow_len)
    plank_half_w = max_abs_x

    fig = go.Figure()

    # Wooden plank cross-section rectangle
    fig.add_shape(
        type="rect",
        x0=-plank_half_w,
        x1=plank_half_w,
        y0=-plank_t,
        y1=0.0,
        fillcolor="rgba(222, 184, 135, 0.48)",
        line=dict(color=COLOR_PALETTE["wood_border"], width=2),
        layer="below",
    )

    # Subtle horizontal wood grain lines
    grain_levels = np.linspace(-plank_t + plank_t * 0.14, -plank_t * 0.14, 6)
    xs_grain = np.linspace(-plank_half_w, plank_half_w, 60)
    for gi, gy in enumerate(grain_levels):
        ys_grain = gy + 0.9 * np.sin(xs_grain * 0.14 + gi * 1.3)
        fig.add_trace(
            go.Scatter(
                x=xs_grain,
                y=ys_grain,
                mode="lines",
                line=dict(color="rgba(139, 90, 43, 0.16)", width=1),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # Top and bottom plank reference labels
    fig.add_hline(y=0.0, line=dict(color=COLOR_PALETTE["wood_border"], width=1.8))
    fig.add_hline(
        y=-plank_t,
        line=dict(color=COLOR_PALETTE["wood_border"], width=1.2, dash="dash"),
        annotation_text=f"Plank Bottom ({plank_t:.0f} mm)",
        annotation_position="bottom right",
        annotation_font=dict(size=11, color=COLOR_PALETTE["wood_border"]),
    )

    # Visual wood split crack if split occurred at or before selected hit
    split_occurred = any(h.wood_split for h in result.hits[:selected_hit])
    if split_occurred:
        crack_depth = min(plank_t, max(curr_hit.depth_mm, 14.0))
        crack_x_r = np.array([0.0, 2.2, 1.1, 4.4, 2.8, 6.2, 4.8])
        crack_y_r = np.linspace(0.0, -crack_depth, len(crack_x_r))
        crack_x_l = np.array([0.0, -1.8, -0.9, -3.5, -2.4, -4.9])
        crack_y_l = np.linspace(0.0, -crack_depth * 0.85, len(crack_x_l))

        fig.add_trace(
            go.Scatter(
                x=crack_x_r,
                y=crack_y_r,
                mode="lines",
                name="Wood Split Crack",
                line=dict(color=COLOR_PALETTE["danger"], width=2.8),
                hovertemplate="Wood split fracture<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=crack_x_l,
                y=crack_y_l,
                mode="lines",
                line=dict(color=COLOR_PALETTE["danger"], width=2.1),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_annotation(
            x=6.8,
            y=-crack_depth * 0.45,
            text="<b>WOOD SPLIT</b>",
            showarrow=False,
            font=dict(color=COLOR_PALETTE["danger"], size=11),
            bgcolor="rgba(255, 255, 255, 0.85)",
            bordercolor=COLOR_PALETTE["danger"],
            borderwidth=1,
            borderpad=3,
            xanchor="left",
        )

    # Ghost nail profiles for previous hits
    if hit_idx > 0:
        for gi in range(hit_idx):
            gx, gy = all_profiles[gi]
            alpha = 0.12 + 0.30 * ((gi + 1) / max(hit_idx, 1))
            fig.add_trace(
                go.Scatter(
                    x=gx,
                    y=gy,
                    mode="lines",
                    line=dict(
                        color=f"rgba(71, 85, 105, {alpha:.3f})",
                        width=max(2.0, min(6.0, d_shank * 1.15)),
                    ),
                    name="Previous Hits" if gi == 0 else None,
                    showlegend=(gi == 0),
                    hovertemplate=(
                        f"Hit {gi + 1}<br>"
                        f"Depth: {result.hits[gi].depth_mm:.1f} mm<br>"
                        f"Bend: {result.hits[gi].cumulative_bend_deg:.1f}°<extra></extra>"
                    ),
                )
            )

    # Determine active nail color based on structural state at selected hit
    if curr_hit.buckled or curr_hit.bent:
        nail_color = COLOR_PALETTE["danger"]
    elif curr_hit.wood_split:
        nail_color = "#B91C1C"
    else:
        nail_color = COLOR_PALETTE["steel_highlight"]

    shank_line_w = max(4.0, min(11.0, d_shank * 2.15))

    # Highlighted active nail shank
    fig.add_trace(
        go.Scatter(
            x=curr_x,
            y=curr_y,
            mode="lines",
            name=f"Nail at Hit {selected_hit}",
            line=dict(color=nail_color, width=shank_line_w, shape="linear"),
            hovertemplate=(
                f"<b>Hit {selected_hit}</b><br>"
                f"x: %{{x:.2f}} mm<br>y: %{{y:.2f}} mm<br>"
                f"Depth: {curr_hit.depth_mm:.1f} mm<br>"
                f"Bend: {curr_hit.cumulative_bend_deg:.1f}°<extra></extra>"
            ),
        )
    )

    # Tapered tip marker
    fig.add_trace(
        go.Scatter(
            x=[float(curr_x[0])],
            y=[float(curr_y[0])],
            mode="markers",
            marker=dict(
                symbol="triangle-down",
                size=max(8, min(14, d_shank * 2.6)),
                color=nail_color,
            ),
            showlegend=False,
            hovertemplate=f"Tip depth: {curr_hit.depth_mm:.2f} mm<extra></extra>",
        )
    )

    # Angled nail head cap segment
    fig.add_trace(
        go.Scatter(
            x=[head_x0, head_x1],
            y=[head_y0, head_y1],
            mode="lines",
            name=f"Nail Head (Ø {d_head:.1f} mm)",
            line=dict(color=nail_color, width=max(5.5, min(10.0, d_shank * 2.1))),
            hovertemplate=f"Head Ø: {d_head:.2f} mm<extra></extra>",
        )
    )

    # Impact point marker & hammer strike vector arrow
    fig.add_trace(
        go.Scatter(
            x=[impact_x],
            y=[impact_y],
            mode="markers",
            name="Strike Point",
            marker=dict(color=COLOR_PALETTE["primary"], size=8, line=dict(color="white", width=1.5)),
            hovertemplate=(
                f"Strike Angle: {strike_angle_deg:.1f}°<br>"
                f"Offset: {offset_mm:.2f} mm<extra></extra>"
            ),
        )
    )

    fig.add_annotation(
        x=impact_x,
        y=impact_y,
        ax=tail_x,
        ay=tail_y,
        xref="x",
        yref="y",
        axref="x",
        ayref="y",
        showarrow=True,
        arrowhead=3,
        arrowsize=1.25,
        arrowwidth=3.0,
        arrowcolor=COLOR_PALETTE["primary"],
    )
    fig.add_annotation(
        x=tail_x,
        y=tail_y + 2.5,
        text=f"<b>{strike_angle_deg:.1f}° | offset {offset_mm:.1f} mm</b>",
        showarrow=False,
        font=dict(color=COLOR_PALETTE["primary"], size=11),
        bgcolor="rgba(255, 255, 255, 0.86)",
        bordercolor="rgba(37, 99, 235, 0.35)",
        borderwidth=1,
        borderpad=3,
        yshift=8,
    )

    fig.update_xaxes(
        title_text="Horizontal Position (mm)",
        range=[-max_abs_x, max_abs_x],
        zeroline=True,
        zerolinecolor="rgba(100,116,139,0.3)",
        showgrid=True,
    )
    fig.update_yaxes(
        title_text="Vertical Position (mm)",
        range=[y_min, y_max],
        scaleanchor="x",
        scaleratio=1,
        showgrid=True,
    )

    return format_plotly_layout(
        fig,
        height=500,
        title=dict(
            text=f"2D Nail Trajectory & Bending — Hit {selected_hit} of {result.total_hits}",
            x=0.0,
            font=dict(size=15),
        ),
        margin=dict(l=56, r=24, t=58, b=50),
    )


def build_depth_telemetry_chart(result: SimulationResult) -> go.Figure:
    hits_x = [h.hit_number for h in result.hits]
    depths = [h.depth_mm for h in result.hits]
    target = float(result.plank.thickness_mm)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hits_x,
            y=depths,
            mode="lines+markers",
            name="Penetration Depth",
            line=dict(color=COLOR_PALETTE["primary"], width=2.6),
            marker=dict(size=7),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.10)",
            hovertemplate="Hit %{x}<br>Depth: %{y:.2f} mm<extra></extra>",
        )
    )
    fig.add_hline(
        y=target,
        line=dict(color=COLOR_PALETTE["wood_border"], width=2, dash="dash"),
        annotation_text=f"Plank Thickness ({target:.0f} mm)",
        annotation_position="top left",
        annotation_font=dict(size=11, color=COLOR_PALETTE["wood_border"]),
    )
    fig.update_xaxes(title_text="Hit #", dtick=1 if len(hits_x) <= 15 else None)
    fig.update_yaxes(title_text="Depth (mm)", range=[0, max(target, max(depths, default=0.0)) * 1.15])
    return format_plotly_layout(
        fig,
        height=310,
        title=dict(text="Penetration Depth vs Hit", x=0.0, font=dict(size=14)),
    )


def build_ratio_telemetry_chart(result: SimulationResult) -> go.Figure:
    hits_x = [h.hit_number for h in result.hits]
    buckling = [h.buckling_ratio for h in result.hits]
    yielding = [h.yield_ratio for h in result.hits]
    y_max = max(1.25, max(buckling + yielding, default=0.0) * 1.15)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hits_x,
            y=buckling,
            mode="lines+markers",
            name="Buckling Ratio",
            line=dict(color=COLOR_PALETTE["warning"], width=2.5),
            marker=dict(size=7),
            hovertemplate="Hit %{x}<br>Buckling Ratio: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hits_x,
            y=yielding,
            mode="lines+markers",
            name="Yield Ratio",
            line=dict(color=COLOR_PALETTE["purple"], width=2.5),
            marker=dict(size=7, symbol="diamond"),
            hovertemplate="Hit %{x}<br>Yield Ratio: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=1.0,
        line=dict(color=COLOR_PALETTE["danger"], width=1.8, dash="dash"),
        annotation_text="Failure Threshold (1.0)",
        annotation_position="top left",
        annotation_font=dict(size=11, color=COLOR_PALETTE["danger"]),
    )
    fig.update_xaxes(title_text="Hit #", dtick=1 if len(hits_x) <= 15 else None)
    fig.update_yaxes(title_text="Ratio (Actual / Limit)", range=[0, y_max])
    return format_plotly_layout(
        fig,
        height=310,
        title=dict(text="Buckling & Yield Ratios vs Hit", x=0.0, font=dict(size=14)),
    )


def build_resistance_split_chart(result: SimulationResult) -> go.Figure:
    hits_x = [h.hit_number for h in result.hits]
    resistance = [h.wood_resistance_n for h in result.hits]
    split_idx = [h.split_index for h in result.hits]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=hits_x,
            y=resistance,
            name="Wood Resistance (N)",
            marker=dict(color="rgba(14, 165, 233, 0.52)", line=dict(color=COLOR_PALETTE["secondary"], width=1)),
            hovertemplate="Hit %{x}<br>Resistance: %{y:,.0f} N<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=hits_x,
            y=split_idx,
            mode="lines+markers",
            name="Split Index",
            line=dict(color=COLOR_PALETTE["danger"], width=2.5),
            marker=dict(size=7),
            hovertemplate="Hit %{x}<br>Split Index: %{y:.3f}<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.add_hline(
        y=1.0,
        secondary_y=True,
        line=dict(color=COLOR_PALETTE["danger"], width=1.6, dash="dash"),
        annotation_text="Split Threshold (1.0)",
        annotation_position="top right",
        annotation_font=dict(size=11, color=COLOR_PALETTE["danger"]),
    )
    fig.update_xaxes(title_text="Hit #", dtick=1 if len(hits_x) <= 15 else None)
    fig.update_yaxes(title_text="Resistance (N)", secondary_y=False, rangemode="tozero")
    fig.update_yaxes(
        title_text="Split Index",
        secondary_y=True,
        range=[0, max(1.25, max(split_idx, default=0.0) * 1.18)],
        showgrid=False,
    )
    return format_plotly_layout(
        fig,
        height=310,
        title=dict(text="Wood Resistance & Split Index vs Hit", x=0.0, font=dict(size=14)),
    )


def _prepare_heatmap_axis(series: pd.Series, decimals: int = 1, max_unique: int = 14) -> tuple[pd.Series, list[str]]:
    rounded = series.round(decimals)
    uniques = sorted(rounded.dropna().unique().tolist())
    if len(uniques) <= max_unique:
        labels = [f"{v:.{decimals}f}" for v in uniques]
        return rounded.map(lambda v: f"{v:.{decimals}f}" if pd.notna(v) else np.nan), labels

    bins = min(10, max(5, int(round(math.sqrt(len(uniques))))))
    cat = pd.cut(series, bins=bins, include_lowest=True)
    interval_labels = [f"{iv.left:.{decimals}f}–{iv.right:.{decimals}f}" for iv in cat.cat.categories]
    mapped = cat.cat.rename_categories(interval_labels).astype(str)
    mapped[cat.isna()] = np.nan
    return mapped, interval_labels


def build_sweep_heatmap(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_label: str,
    y_label: str,
    agg_mode: str,
    title: str,
    x_decimals: int = 1,
    y_decimals: int = 1,
) -> go.Figure:
    work = df.copy()
    work["_x"], x_order = _prepare_heatmap_axis(work[x_col], decimals=x_decimals)
    work["_y"], y_order = _prepare_heatmap_axis(work[y_col], decimals=y_decimals)
    work = work.dropna(subset=["_x", "_y"])

    if agg_mode == "Max Score":
        val_col = "score"
        agg_fn = "max"
        colorbar_title = "Max Score"
        z_min, z_max = 0.0, 100.0
        fmt = ".1f"
        colorscale = "Viridis"
    elif agg_mode == "Mean Score":
        val_col = "score"
        agg_fn = "mean"
        colorbar_title = "Mean Score"
        z_min, z_max = 0.0, 100.0
        fmt = ".1f"
        colorscale = "Viridis"
    else:
        val_col = "_clean_pct"
        work["_clean_pct"] = work["clean_pass"].astype(float) * 100.0
        agg_fn = "mean"
        colorbar_title = "Pass Rate %"
        z_min, z_max = 0.0, 100.0
        fmt = ".0f"
        colorscale = "YlGn"

    piv = work.pivot_table(index="_y", columns="_x", values=val_col, aggfunc=agg_fn)
    piv = piv.reindex(index=y_order, columns=x_order)
    counts = work.pivot_table(index="_y", columns="_x", values="score", aggfunc="count")
    counts = counts.reindex(index=y_order, columns=x_order).fillna(0).astype(int)

    z_vals = piv.to_numpy(dtype=float)
    text_vals = np.where(
        np.isfinite(z_vals),
        np.vectorize(lambda v: f"{v:{fmt}}" if np.isfinite(v) else "")(z_vals),
        "",
    )

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=list(piv.columns),
            y=list(piv.index),
            colorscale=colorscale,
            zmin=z_min,
            zmax=z_max,
            colorbar=dict(title=colorbar_title),
            text=text_vals,
            texttemplate="%{text}" if (len(x_order) <= 10 and len(y_order) <= 10) else None,
            customdata=counts.to_numpy(dtype=int),
            hovertemplate=(
                f"{x_label}: %{{x}}<br>"
                f"{y_label}: %{{y}}<br>"
                f"{colorbar_title}: %{{z:.2f}}<br>"
                "Trials: %{customdata}<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(title_text=x_label, type="category")
    fig.update_yaxes(title_text=y_label, type="category")
    return format_plotly_layout(
        fig,
        height=390,
        title=dict(text=title, x=0.0, font=dict(size=14)),
        margin=dict(l=72, r=32, t=52, b=58),
    )


def build_shank_comparison_chart(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.62, 0.38],
        subplot_titles=("Score Distribution by Shank Type", "Clean Pass Rate (%)"),
        horizontal_spacing=0.10,
    )

    present_shanks = [s for s in SHANK_TYPES if s in set(df["shank_type"])]
    if not present_shanks:
        present_shanks = sorted(df["shank_type"].dropna().unique().tolist())

    pass_rates: list[float] = []
    bar_colors: list[str] = []
    for stype in present_shanks:
        sub = df[df["shank_type"] == stype]
        color = SHANK_COLORS.get(stype, COLOR_PALETTE["slate"])
        bar_colors.append(color)
        fig.add_trace(
            go.Box(
                y=sub["score"],
                name=stype,
                marker_color=color,
                boxmean=True,
                showlegend=False,
                hovertemplate=f"<b>{stype}</b><br>Score: %{{y:.1f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        rate = float(sub["clean_pass"].mean() * 100.0) if len(sub) > 0 else 0.0
        pass_rates.append(rate)

    fig.add_trace(
        go.Bar(
            x=present_shanks,
            y=pass_rates,
            marker_color=bar_colors,
            text=[f"{r:.1f}%" for r in pass_rates],
            textposition="outside",
            cliponaxis=False,
            showlegend=False,
            hovertemplate="<b>%{x}</b><br>Clean Pass Rate: %{y:.1f}%<extra></extra>",
        ),
        row=1,
        col=2,
    )

    fig.update_yaxes(title_text="Score (0–100)", range=[0, 105], row=1, col=1)
    fig.update_yaxes(title_text="Pass Rate (%)", range=[0, 112], row=1, col=2)
    return format_plotly_layout(
        fig,
        height=350,
        margin=dict(l=52, r=24, t=58, b=46),
    )


def build_failure_breakdown_chart(df: pd.DataFrame) -> go.Figure:
    counts_map = df["failure_reason"].value_counts().to_dict()
    total = max(len(df), 1)
    reasons = list(VALID_FAILURE_REASONS)
    # Include any unexpected failure labels gracefully
    for k in sorted(counts_map.keys()):
        if k not in reasons:
            reasons.append(k)

    labels = [FAILURE_META.get(r, (r.replace("_", " ").title(), COLOR_PALETTE["slate"]))[0] for r in reasons]
    colors = [FAILURE_META.get(r, (r, COLOR_PALETTE["slate"]))[1] for r in reasons]
    counts = [int(counts_map.get(r, 0)) for r in reasons]
    pcts = [c / total * 100.0 for c in counts]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=counts,
            marker_color=colors,
            text=[f"{c:,} ({p:.1f}%)" for c, p in zip(counts, pcts)],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>Count: %{y:,}<extra></extra>",
        )
    )
    fig.update_yaxes(title_text="Trial Count", range=[0, max(counts, default=1) * 1.22])
    fig.update_xaxes(title_text="Outcome / Failure Mode")
    return format_plotly_layout(
        fig,
        height=350,
        title=dict(text="Failure Mode Breakdown", x=0.0, font=dict(size=14)),
        margin=dict(l=56, r=24, t=52, b=58),
    )


# ---------------------------------------------------------------------------
# Sidebar state & controls
# ---------------------------------------------------------------------------
results_df, load_warning = load_results(RESULTS_PATH)
winner_row = get_winner_row(results_df)

DEFAULT_CONTROLS: dict[str, Any] = {
    "ctrl_shank_type": "smooth",
    "ctrl_length_mm": 60.0,
    "ctrl_shank_diameter_mm": 3.0,
    "ctrl_head_diameter_mm": 7.5,
    "ctrl_strike_angle_deg": 90.0,
    "ctrl_hammer_offset_mm": 0.0,
    "ctrl_max_hits": 25,
    "ctrl_plank_thickness_mm": 50.0,
    "ctrl_wood_density_kg_m3": 550,
    "ctrl_hammer_energy_j": 18.0,
}
for k, v in DEFAULT_CONTROLS.items():
    if k not in st.session_state:
        st.session_state[k] = v

with st.sidebar:
    st.markdown("## Simulator Controls")
    if st.button(
        "Load Optimal Winner",
        type="primary",
        use_container_width=True,
        disabled=winner_row is None,
        help="Apply the #1 ranked configuration from results.csv to all simulator controls.",
    ):
        if winner_row is not None:
            w_shank = str(winner_row["shank_type"])
            if w_shank not in SHANK_TYPES:
                w_shank = "smooth"
            st.session_state["ctrl_shank_type"] = w_shank
            st.session_state["ctrl_length_mm"] = round(clamp(winner_row["length_mm"], 35.0, 85.0), 1)
            st.session_state["ctrl_shank_diameter_mm"] = round(clamp(winner_row["shank_diameter_mm"], 1.8, 5.5), 2)
            st.session_state["ctrl_head_diameter_mm"] = round(clamp(winner_row["head_diameter_mm"], 4.5, 12.0), 1)
            st.session_state["ctrl_strike_angle_deg"] = round(clamp(winner_row["strike_angle_deg"], 75.0, 90.0), 1)
            st.session_state["ctrl_hammer_offset_mm"] = round(clamp(winner_row["hammer_offset_mm"], 0.0, 5.0), 1)
            st.session_state["force_final_hit"] = True
            st.rerun()

    st.divider()
    st.markdown("#### Nail Geometry")
    shank_type = st.selectbox(
        "Shank Type",
        options=list(SHANK_TYPES),
        key="ctrl_shank_type",
    )
    length_mm = st.slider(
        "Nail Length (mm)",
        min_value=35.0,
        max_value=85.0,
        step=0.5,
        key="ctrl_length_mm",
    )
    shank_diameter_mm = st.slider(
        "Shank Diameter (mm)",
        min_value=1.8,
        max_value=5.5,
        step=0.05,
        key="ctrl_shank_diameter_mm",
    )
    head_diameter_mm = st.slider(
        "Head Diameter (mm)",
        min_value=4.5,
        max_value=12.0,
        step=0.1,
        key="ctrl_head_diameter_mm",
    )
    if head_diameter_mm < shank_diameter_mm:
        st.caption("Note: Head Ø is smaller than shank Ø; physics engine clamps head Ø ≥ shank Ø.")

    st.markdown("#### Strike Parameters")
    strike_angle_deg = st.slider(
        "Strike Angle (°)",
        min_value=75.0,
        max_value=90.0,
        step=0.5,
        key="ctrl_strike_angle_deg",
        help="90° is perfectly vertical straight down onto the nail head.",
    )
    hammer_offset_mm = st.slider(
        "Hammer Offset (mm)",
        min_value=0.0,
        max_value=5.0,
        step=0.1,
        key="ctrl_hammer_offset_mm",
        help="Radial impact eccentricity from the center of the nail head.",
    )
    max_hits = st.slider(
        "Max Hits",
        min_value=1,
        max_value=25,
        step=1,
        key="ctrl_max_hits",
    )

    with st.expander("Plank & Hammer Environment", expanded=False):
        plank_thickness_mm = st.slider(
            "Plank Thickness (mm)",
            min_value=25.0,
            max_value=80.0,
            step=1.0,
            key="ctrl_plank_thickness_mm",
        )
        wood_density_kg_m3 = st.slider(
            "Wood Density (kg/m³)",
            min_value=350,
            max_value=900,
            step=10,
            key="ctrl_wood_density_kg_m3",
        )
        hammer_energy_j = st.slider(
            "Hammer Energy (J)",
            min_value=8.0,
            max_value=35.0,
            step=0.5,
            key="ctrl_hammer_energy_j",
        )

    if results_df is not None:
        st.divider()
        st.caption(f"Loaded `{len(results_df):,}` optimization trials from `results.csv`.")


# ---------------------------------------------------------------------------
# Main page header
# ---------------------------------------------------------------------------
st.title("Nail Strike Optimizer")
st.markdown(
    '<div class="section-subtitle">'
    "Rigid-body impact physics, buckling & bending simulation, and optimization sweep analysis."
    "</div>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Section 1: Optimal Configuration Overview
# ---------------------------------------------------------------------------
st.subheader("1. Optimal Configuration Overview")

if load_warning is not None:
    st.warning(load_warning)
elif winner_row is not None:
    hits_val = (
        int(winner_row["hits_to_full_penetration"])
        if pd.notna(winner_row["hits_to_full_penetration"])
        else int(winner_row["total_hits"])
    )
    winner_status_label, winner_status_color = FAILURE_META.get(
        str(winner_row["failure_reason"]),
        (str(winner_row["failure_reason"]), COLOR_PALETTE["slate"]),
    )

    k1, k2, k3, k4, k5 = st.columns([1.05, 1.45, 1.25, 0.9, 1.0])
    with k1:
        render_kpi_card(
            "Shank Type",
            str(winner_row["shank_type"]),
            f"Stage: {winner_row['stage']} · Trial #{int(winner_row['trial_id'])}" if pd.notna(winner_row["trial_id"]) else f"Stage: {winner_row['stage']}",
        )
    with k2:
        render_kpi_card(
            "Nail Geometry",
            f"{winner_row['length_mm']:.1f} mm",
            f"Shank Ø {winner_row['shank_diameter_mm']:.2f} mm · Head Ø {winner_row['head_diameter_mm']:.1f} mm",
        )
    with k3:
        render_kpi_card(
            "Strike Angle & Offset",
            f"{winner_row['strike_angle_deg']:.1f}°",
            f"Offset: {winner_row['hammer_offset_mm']:.2f} mm from center",
        )
    with k4:
        render_kpi_card(
            "Hits to Drive",
            f"{hits_val}",
            f"Final depth: {winner_row['final_depth_mm']:.1f} mm",
        )
    with k5:
        render_kpi_card(
            "Total Score",
            f"{winner_row['score']:.2f} / 100",
            f'<span style="color:{winner_status_color};font-weight:600;">{winner_status_label}</span>',
        )

    st.plotly_chart(build_score_breakdown_chart(winner_row), use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# Section 2: Interactive Multi-Hit Strike Simulator
# ---------------------------------------------------------------------------
st.subheader("2. Interactive Multi-Hit Strike Simulator")

sim_params = NailParams(
    shank_type=shank_type,
    length_mm=float(length_mm),
    shank_diameter_mm=float(shank_diameter_mm),
    head_diameter_mm=float(head_diameter_mm),
    strike_angle_deg=float(strike_angle_deg),
    hammer_offset_mm=float(hammer_offset_mm),
)
plank_cfg = PlankConfig(
    thickness_mm=float(plank_thickness_mm),
    wood_density_kg_m3=float(wood_density_kg_m3),
)
hammer_cfg = HammerConfig(energy_j=float(hammer_energy_j))

result = simulate_nail_drive(
    params=sim_params,
    plank=plank_cfg,
    hammer=hammer_cfg,
    max_hits=int(max_hits),
)

status_label, status_color = FAILURE_META.get(
    result.failure_reason,
    (result.failure_reason.replace("_", " ").title(), COLOR_PALETTE["slate"]),
)
badge_bg = f"{status_color}22"
st.markdown(
    f'<span class="status-badge" style="color:{status_color};background:{badge_bg};border:1px solid {status_color}55;">'
    f"{status_label}"
    "</span>",
    unsafe_allow_html=True,
)

m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Score", f"{result.score:.2f} / 100")
m2.metric("Hits", f"{result.total_hits}")
m3.metric("Final Depth", f"{result.final_depth_mm:.1f} / {result.target_depth_mm:.0f} mm")
m4.metric("Max Buckling Ratio", f"{result.max_buckling_ratio:.2f}")
m5.metric("Max Yield Ratio", f"{result.max_yield_ratio:.2f}")
m6.metric("Max Split Index", f"{result.max_split_index:.2f}")

# Keep hit-step slider defaulting to final hit whenever simulation parameters change
sim_sig = (
    sim_params.shank_type,
    sim_params.length_mm,
    sim_params.shank_diameter_mm,
    sim_params.head_diameter_mm,
    sim_params.strike_angle_deg,
    sim_params.hammer_offset_mm,
    plank_cfg.thickness_mm,
    plank_cfg.wood_density_kg_m3,
    hammer_cfg.energy_j,
    int(max_hits),
)
if (
    st.session_state.get("last_sim_sig") != sim_sig
    or st.session_state.pop("force_final_hit", False)
    or "hit_step_slider" not in st.session_state
):
    st.session_state["last_sim_sig"] = sim_sig
    st.session_state["hit_step_slider"] = max(1, result.total_hits)
else:
    st.session_state["hit_step_slider"] = int(
        clamp(st.session_state["hit_step_slider"], 1, max(1, result.total_hits))
    )

viz_col, hit_panel_col = st.columns([2.15, 1.0], gap="large")

with viz_col:
    if result.total_hits > 1:
        selected_hit = st.slider(
            "Inspect Hit Step",
            min_value=1,
            max_value=result.total_hits,
            step=1,
            key="hit_step_slider",
        )
    else:
        selected_hit = 1
        st.caption("Showing single hit (`Hit 1 of 1`).")

    st.plotly_chart(
        build_nail_trajectory_figure(result, selected_hit=selected_hit),
        use_container_width=True,
    )

with hit_panel_col:
    st.markdown(f"#### Hit {selected_hit} Telemetry")
    hr = result.hits[selected_hit - 1]
    with st.container(border=True):
        c_a, c_b = st.columns(2)
        c_a.metric("Tip Depth", f"{hr.depth_mm:.1f} mm")
        c_b.metric("Δ Depth", f"{hr.delta_depth_mm:.1f} mm")
        c_c, c_d = st.columns(2)
        c_c.metric("Exposed", f"{hr.exposed_length_mm:.1f} mm")
        c_d.metric("Energy Delivered", f"{hr.energy_delivered_j:.2f} J")
        c_e, c_f = st.columns(2)
        c_e.metric("Axial Force", f"{hr.axial_force_n:,.0f} N")
        c_f.metric("Lateral Force", f"{hr.lateral_force_n:,.0f} N")
        c_g, c_h = st.columns(2)
        c_g.metric("Buckling Ratio", f"{hr.buckling_ratio:.3f}")
        c_h.metric("Yield Ratio", f"{hr.yield_ratio:.3f}")
        c_i, c_j = st.columns(2)
        c_i.metric("Wood Resistance", f"{hr.wood_resistance_n:,.0f} N")
        c_j.metric("Split Index", f"{hr.split_index:.3f}")
        c_k, c_l = st.columns(2)
        c_k.metric("Cumulative Bend", f"{hr.cumulative_bend_deg:.1f}°")
        c_l.metric("Elastic Deflection", f"{hr.elastic_deflection_mm:.2f} mm")

        flags = []
        if hr.buckled:
            flags.append("Buckled")
        if hr.bent:
            flags.append("Bent")
        if hr.wood_split:
            flags.append("Wood Split")
        if flags:
            st.error(f"Failure triggered on hit {selected_hit}: {', '.join(flags)}")
        else:
            st.success("Structurally intact on this hit.")

    with st.container(border=True):
        st.markdown("**Score Breakdown (Current Config)**")
        sb = result.score_breakdown
        st.caption(
            f"Penetration: **{sb['penetration_score']:.1f}** / 40 · "
            f"Integrity: **{sb['integrity_score']:.1f}** / 30\n\n"
            f"Efficiency: **{sb['efficiency_score']:.1f}** / 20 · "
            f"Margin: **{sb['margin_score']:.1f}** / 10"
        )

st.markdown("#### Hit-by-Hit Physics Telemetry")
t1, t2, t3 = st.columns(3)
with t1:
    st.plotly_chart(build_depth_telemetry_chart(result), use_container_width=True)
with t2:
    st.plotly_chart(build_ratio_telemetry_chart(result), use_container_width=True)
with t3:
    st.plotly_chart(build_resistance_split_chart(result), use_container_width=True)

with st.expander("View Per-Hit Data Table", expanded=False):
    hits_df = pd.DataFrame([h.to_dict() for h in result.hits])
    st.dataframe(
        hits_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "hit_number": st.column_config.NumberColumn("Hit", format="%d"),
            "depth_mm": st.column_config.NumberColumn("Depth (mm)", format="%.2f"),
            "delta_depth_mm": st.column_config.NumberColumn("Δ Depth (mm)", format="%.2f"),
            "exposed_length_mm": st.column_config.NumberColumn("Exposed (mm)", format="%.2f"),
            "axial_force_n": st.column_config.NumberColumn("Axial (N)", format="%.0f"),
            "lateral_force_n": st.column_config.NumberColumn("Lateral (N)", format="%.0f"),
            "bending_moment_nm": st.column_config.NumberColumn("Moment (N·m)", format="%.3f"),
            "euler_critical_load_n": st.column_config.NumberColumn("P_cr (N)", format="%.0f"),
            "buckling_ratio": st.column_config.NumberColumn("Buckling Ratio", format="%.3f"),
            "max_stress_mpa": st.column_config.NumberColumn("Max Stress (MPa)", format="%.1f"),
            "yield_ratio": st.column_config.NumberColumn("Yield Ratio", format="%.3f"),
            "wood_resistance_n": st.column_config.NumberColumn("Resistance (N)", format="%.0f"),
            "split_index": st.column_config.NumberColumn("Split Index", format="%.3f"),
            "elastic_deflection_mm": st.column_config.NumberColumn("Elastic Defl (mm)", format="%.2f"),
            "plastic_bend_deg": st.column_config.NumberColumn("Δ Bend (°)", format="%.2f"),
            "cumulative_bend_deg": st.column_config.NumberColumn("Total Bend (°)", format="%.2f"),
            "energy_delivered_j": st.column_config.NumberColumn("Energy (J)", format="%.2f"),
        },
    )

st.divider()

# ---------------------------------------------------------------------------
# Section 3: Optimization Sweep Explorer (results.csv)
# ---------------------------------------------------------------------------
st.subheader("3. Optimization Sweep Explorer")

if results_df is None:
    st.info("Sweep heatmaps, shank comparisons, and the top-15 leaderboard will appear here once `results.csv` is generated.")
else:
    f1, f2, f3 = st.columns([1.1, 1.1, 1.8])
    with f1:
        shank_filter = st.selectbox(
            "Filter by Shank Type",
            options=["All"] + list(SHANK_TYPES),
            index=0,
        )
    with f2:
        agg_mode = st.selectbox(
            "Heatmap Metric Aggregation",
            options=["Max Score", "Mean Score", "Clean Pass Rate %"],
            index=0,
        )
    with f3:
        filtered_df = (
            results_df
            if shank_filter == "All"
            else results_df[results_df["shank_type"] == shank_filter]
        )
        clean_cnt = int(filtered_df["clean_pass"].sum())
        clean_pct = (clean_cnt / len(filtered_df) * 100.0) if len(filtered_df) > 0 else 0.0
        st.markdown(
            f"<div style='padding-top:1.75rem;font-size:0.9rem;opacity:0.8;'>"
            f"Showing <b>{len(filtered_df):,}</b> of {len(results_df):,} trials · "
            f"Clean passes: <b>{clean_cnt:,} ({clean_pct:.1f}%)</b>"
            f"</div>",
            unsafe_allow_html=True,
        )

    if filtered_df.empty:
        st.warning(f"No trials found for shank type `{shank_filter}`.")
    else:
        hm1, hm2 = st.columns(2)
        with hm1:
            st.plotly_chart(
                build_sweep_heatmap(
                    filtered_df,
                    x_col="strike_angle_deg",
                    y_col="hammer_offset_mm",
                    x_label="Strike Angle (°)",
                    y_label="Hammer Offset (mm)",
                    agg_mode=agg_mode,
                    title=f"Strike Angle vs Hammer Offset ({agg_mode})",
                    x_decimals=1,
                    y_decimals=2,
                ),
                use_container_width=True,
            )
        with hm2:
            st.plotly_chart(
                build_sweep_heatmap(
                    filtered_df,
                    x_col="shank_diameter_mm",
                    y_col="length_mm",
                    x_label="Shank Diameter (mm)",
                    y_label="Nail Length (mm)",
                    agg_mode=agg_mode,
                    title=f"Shank Diameter vs Nail Length ({agg_mode})",
                    x_decimals=2,
                    y_decimals=1,
                ),
                use_container_width=True,
            )

        cmp1, cmp2 = st.columns([1.25, 1.0])
        with cmp1:
            st.plotly_chart(
                build_shank_comparison_chart(results_df),
                use_container_width=True,
            )
            if shank_filter != "All":
                st.caption("Shank comparison shows all three shank types side-by-side for reference.")
        with cmp2:
            st.plotly_chart(
                build_failure_breakdown_chart(filtered_df),
                use_container_width=True,
            )

        st.markdown("#### Top 15 Configurations Leaderboard")
        lb_cols = [
            "trial_id",
            "stage",
            "shank_type",
            "length_mm",
            "shank_diameter_mm",
            "head_diameter_mm",
            "strike_angle_deg",
            "hammer_offset_mm",
            "total_hits",
            "final_depth_mm",
            "failure_reason",
            "max_buckling_ratio",
            "max_yield_ratio",
            "max_split_index",
            "score",
        ]
        top15 = (
            filtered_df.sort_values(by=["score", "total_hits"], ascending=[False, True])
            .head(15)[lb_cols]
            .reset_index(drop=True)
        )
        top15.insert(0, "rank", np.arange(1, len(top15) + 1))

        st.dataframe(
            top15,
            use_container_width=True,
            hide_index=True,
            column_config={
                "rank": st.column_config.NumberColumn("Rank", format="%d"),
                "trial_id": st.column_config.NumberColumn("Trial", format="%d"),
                "stage": st.column_config.TextColumn("Stage"),
                "shank_type": st.column_config.TextColumn("Shank"),
                "length_mm": st.column_config.NumberColumn("Length (mm)", format="%.1f"),
                "shank_diameter_mm": st.column_config.NumberColumn("Shank Ø (mm)", format="%.2f"),
                "head_diameter_mm": st.column_config.NumberColumn("Head Ø (mm)", format="%.1f"),
                "strike_angle_deg": st.column_config.NumberColumn("Angle (°)", format="%.1f"),
                "hammer_offset_mm": st.column_config.NumberColumn("Offset (mm)", format="%.2f"),
                "total_hits": st.column_config.NumberColumn("Hits", format="%d"),
                "final_depth_mm": st.column_config.NumberColumn("Depth (mm)", format="%.1f"),
                "failure_reason": st.column_config.TextColumn("Outcome"),
                "max_buckling_ratio": st.column_config.NumberColumn("Max Buckling", format="%.3f"),
                "max_yield_ratio": st.column_config.NumberColumn("Max Yield", format="%.3f"),
                "max_split_index": st.column_config.NumberColumn("Max Split", format="%.3f"),
                "score": st.column_config.ProgressColumn(
                    "Score",
                    format="%.2f",
                    min_value=0.0,
                    max_value=100.0,
                ),
            },
        )
