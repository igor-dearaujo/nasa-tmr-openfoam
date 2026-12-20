"""Interactive Streamlit + Plotly workbench for exploring OpenFOAM & experimental datasets."""

from __future__ import annotations

import io
import math
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

# Ensure the project root is on PYTHONPATH when launched via `streamlit run`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.plotter import _parse_numeric_blocks

# Default analytical freestream fallbacks (overridden by study summary.csv when available)
DEFAULT_U_INF = 69.4448
DEFAULT_NU = 1.388e-05

# Extended color palette (20 distinct colors to avoid repetition across series)
COLOR_PALETTE: tuple[str, ...] = (
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#003f5c", "#bc5090", "#ffa600", "#2f4b7c", "#665191",
    "#a05195", "#d45087", "#f95d6a", "#ff7c43", "#00876c",
)

# Consistent color mapping per turbulence model / base case
MODEL_COLORS: dict[str, str] = {
    "SA": "#1f77b4",
    "kOmegaSST_lowRe": "#ff7f0e",
    "kOmegaSST_WF": "#2ca02c",
    "kOmegaSST_Spalding": "#9467bd",
    "kEpsilon": "#d62728",
    "NASA / Exp": "#111111",
    "Theoretical": "#555555",
}

# Line dash progression from coarse (L1) to fine (L4+) grids
LEVEL_DASH: dict[int, str] = {
    1: "dot",
    2: "dashdot",
    3: "dash",
    4: "solid",
    5: "solid",
}

PLOT_MODES: dict[str, str] = {
    "Lines": "lines",
    "Markers": "markers",
    "Lines + Markers": "lines+markers",
}

LINE_DASH_OPTIONS: dict[str, str] = {
    "Solid": "solid",
    "Dashed": "dash",
    "Dotted": "dot",
    "Dash-Dot": "dashdot",
    "Long Dash": "longdash",
}

MARKER_SYMBOLS: dict[str, str] = {
    "Circle": "circle",
    "Square": "square",
    "Triangle ↑": "triangle-up",
    "Triangle ↓": "triangle-down",
    "Diamond": "diamond",
    "Cross (+)": "cross",
    "X": "x",
    "Star": "star",
    "Hexagon": "hexagon",
    "Open Circle": "circle-open",
    "Open Square": "square-open",
}

VARIABLE_LABELS: dict[str, str] = {
    "x": "x [m]",
    "z": "z [m]",
    "y": "y [m]",
    "coord": "Wall-Normal Distance z [m]",
    "Re_x": "Re_x",
    "Cf": "Cf",
    "Cf_at_x": "Cf (x = 0.97008)",
    "Cd": "CD",
    "Cl": "CL",
    "h_norm": "h = (1/N)^(1/2)",
    "h_sq": "h² = 1/N",
    "n_cells": "Cell Count (N)",
    "nasa_level": "NASA Grid Level",
    "target_yplus": "Target y+",
    "yPlus": "y+ (wall)",
    "yPlus_mean": "Mean y+",
    "yPlus_max": "Max y+",
    "y_plus": "y+",
    "log10_y_plus": "log₁₀(y+)",
    "u_plus": "u+",
    "u_norm": "u / U∞",
    "U_x": "Ux [m/s]",
    "U_y": "Uy [m/s]",
    "U_z": "Uz [m/s]",
    "U_mag": "|U| [m/s]",
    "mut_ratio": "μt / μref",
    "nut": "νt [m²/s]",
    "k": "k [m²/s²]",
    "omega": "ω [1/s]",
    "epsilon": "ε [m²/s³]",
    "p": "p / ρ [m²/s²]",
    "wallShearStress_x": "τw,x / ρ [m²/s²]",
    "Time": "Iteration / Time",
}

REQUIRED_SUMMARY_COLS = {"run_name", "base_case", "h_sq", "Cf_at_x", "nu"}


@dataclass
class DatasetEntry:
    """Unified representation for simulation, experimental/NASA, and analytical curves."""

    id: str
    name: str
    source: str          # "OpenFOAM" | "NASA / Exp" | "Theoretical"
    category: str        # "BL Profile" | "Wall" | "Grid Convergence" | "Iteration History" | "Reference" | "Theoretical"
    base_case: str
    nasa_level: int | None
    station: str | None
    df: pd.DataFrame = field(compare=False)


def _safe_int(val: Any) -> int | None:
    """Safely convert a pandas scalar to `int`, returning `None` if missing."""
    if pd.isna(val):
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


@st.cache_data(show_spinner=False)
def _load_study_datasets(
    study_dir_str: str,
    allow_fallback: bool = True,
) -> tuple[list[DatasetEntry], pd.DataFrame]:
    """Load canonical simulation tables directly from `summary.csv` and `post_processed/`."""
    study_dir = Path(study_dir_str)
    summary_path = study_dir / "summary.csv"

    summary_df = pd.read_csv(summary_path) if summary_path.is_file() else pd.DataFrame()
    needs_regen = summary_df.empty or not REQUIRED_SUMMARY_COLS.issubset(summary_df.columns)

    if needs_regen:
        if not allow_fallback:
            return [], summary_df
        # Lazy import so normal dashboard loads do not pull in PyFoam
        from src.post_processor import PostProcessor

        pp = PostProcessor()
        _, summary_df = pp.process_study(
            study_dir=study_dir,
            only_enabled=False,
            save_csv=True,
        )
        if summary_df.empty:
            return [], summary_df

    datasets: list[DatasetEntry] = []

    # 1. Grid convergence tables (1 curve per base_case / turbulence model)
    if "base_case" in summary_df.columns:
        for base_case, grp in summary_df.groupby("base_case", sort=False, dropna=False):
            bc_label = str(base_case) if pd.notna(base_case) and str(base_case).strip() else "OpenFOAM"
            conv_df = grp.copy()
            if "h_norm" in conv_df.columns:
                conv_df = conv_df.sort_values("h_norm", kind="mergesort")
            conv_df = conv_df.reset_index(drop=True)

            datasets.append(
                DatasetEntry(
                    id=f"sim::conv::{bc_label}",
                    name=f"{bc_label} — Grid Convergence",
                    source="OpenFOAM",
                    category="Grid Convergence",
                    base_case=bc_label,
                    nasa_level=None,
                    station=None,
                    df=conv_df,
                )
            )

    # 2. Per-run wall, profile (per station), and iteration history tables
    runs_dir = study_dir / "runs"
    for _, row in summary_df.iterrows():
        run_name = str(row["run_name"])
        raw_label = row.get("label")
        label = str(raw_label) if pd.notna(raw_label) and str(raw_label).strip() else run_name
        raw_base = row.get("base_case")
        base_case = str(raw_base) if pd.notna(raw_base) and str(raw_base).strip() else "OpenFOAM"
        nasa_level = _safe_int(row.get("nasa_level"))

        post_dir = runs_dir / run_name / "post_processed"

        # Wall distribution (x, Re_x, Cf, yPlus, ...)
        wall_path = post_dir / "wall.csv"
        if wall_path.is_file():
            wall_df = pd.read_csv(wall_path)
            if not wall_df.empty:
                datasets.append(
                    DatasetEntry(
                        id=f"sim::{run_name}::wall",
                        name=f"{label} — Wall",
                        source="OpenFOAM",
                        category="Wall",
                        base_case=base_case,
                        nasa_level=nasa_level,
                        station=None,
                        df=wall_df,
                    )
                )

        # Boundary-layer profiles (already enriched with z, u_norm, y_plus, u_plus, mut_ratio)
        prof_path = post_dir / "profiles.csv"
        if prof_path.is_file():
            prof_df = pd.read_csv(prof_path)
            if not prof_df.empty:
                if "station" in prof_df.columns:
                    for station_val, sdf in prof_df.groupby("station", sort=True, dropna=False):
                        station_str = str(station_val) if pd.notna(station_val) else "unknown"
                        datasets.append(
                            DatasetEntry(
                                id=f"sim::{run_name}::prof::{station_str}",
                                name=f"{label} ({station_str})",
                                source="OpenFOAM",
                                category="BL Profile",
                                base_case=base_case,
                                nasa_level=nasa_level,
                                station=station_str,
                                df=sdf.reset_index(drop=True),
                            )
                        )
                else:
                    datasets.append(
                        DatasetEntry(
                            id=f"sim::{run_name}::prof",
                            name=f"{label} — Profile",
                            source="OpenFOAM",
                            category="BL Profile",
                            base_case=base_case,
                            nasa_level=nasa_level,
                            station=None,
                            df=prof_df,
                        )
                    )

        # Force-coefficient iteration history (Time, Cd, ...)
        hist_path = post_dir / "history.csv"
        if hist_path.is_file():
            hist_df = pd.read_csv(hist_path)
            if not hist_df.empty:
                datasets.append(
                    DatasetEntry(
                        id=f"sim::{run_name}::hist",
                        name=f"{label} — History",
                        source="OpenFOAM",
                        category="Iteration History",
                        base_case=base_case,
                        nasa_level=nasa_level,
                        station=None,
                        df=hist_df,
                    )
                )

    return datasets, summary_df


def _apply_col_op(series: pd.Series, op: str | None) -> pd.Series:
    """Apply an explicit numeric transform declared in `manifest.yaml`."""
    num = pd.to_numeric(series, errors="coerce")
    if op == "pow10":
        return pd.Series(np.power(10.0, num.to_numpy(dtype=float)), index=series.index)
    return num


def _build_mapped_df(
    raw_df: pd.DataFrame,
    columns_map: dict[str, str],
    transforms: list[dict[str, str]],
    extra_series: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Create a canonical DataFrame using explicit manifest rules."""
    out = pd.DataFrame(index=raw_df.index)

    for src, dst in columns_map.items():
        if src in raw_df.columns:
            out[dst] = raw_df[src]

    for tf in transforms:
        src = tf["source"]
        dst = tf["target"]
        if src in raw_df.columns:
            out[dst] = _apply_col_op(raw_df[src], tf.get("op"))

    if extra_series is not None:
        src = extra_series["source"]
        dst = extra_series["target"]
        if src in raw_df.columns:
            out[dst] = _apply_col_op(raw_df[src], extra_series.get("op"))

    return out


@st.cache_data(show_spinner=False)
def _load_reference_datasets(ref_dir_str: str) -> list[DatasetEntry]:
    """Load reference & analytical datasets explicitly declared in `manifest.yaml`."""
    ref_dir = Path(ref_dir_str)
    manifest_path = ref_dir / "manifest.yaml"
    if not manifest_path.is_file():
        return []

    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    datasets: list[DatasetEntry] = []

    for spec in manifest.get("datasets", []):
        path = ref_dir / spec["file"]
        if not path.is_file():
            continue

        fmt = spec.get("format", "tecplot_dat")
        if fmt == "tecplot_dat":
            blocks = _parse_numeric_blocks(path)
        else:
            raw_df = pd.read_csv(
                path,
                sep=spec.get("sep", None),
                engine="python",
                comment=spec.get("comment", "#"),
            )
            blocks = [(spec.get("label", path.stem), raw_df)]

        col_map: dict[str, str] = spec.get("columns", {})
        transforms: list[dict[str, str]] = spec.get("transforms", [])
        series_cfg: list[dict[str, str]] | None = spec.get("series")
        zones_cfg: list[dict[str, Any]] = spec.get("zones", [])
        ignore_unmatched: bool = bool(spec.get("ignore_unmatched_zones", False))

        base_label = str(spec.get("label", path.stem))
        source = str(spec.get("source", "NASA / Exp"))
        category = str(spec.get("category", "Reference"))
        base_case = str(spec.get("base_case", "NASA / Exp"))
        station = spec.get("station")

        for b_idx, (zone_name, raw_df) in enumerate(blocks, start=1):
            # Case 1: wide multi-curve table (e.g., u+y+theory.dat)
            if series_cfg:
                for s_idx, s_item in enumerate(series_cfg, start=1):
                    mapped_df = _build_mapped_df(raw_df, col_map, transforms, extra_series=s_item)
                    if mapped_df.empty:
                        continue
                    datasets.append(
                        DatasetEntry(
                            id=f"ref::{path.name}::b{b_idx}::s{s_idx}",
                            name=str(s_item.get("label", f"{base_label} #{s_idx}")),
                            source=source,
                            category=category,
                            base_case=base_case,
                            nasa_level=None,
                            station=station,
                            df=mapped_df,
                        )
                    )
                continue

            # Case 2: zone-based table (e.g., CFL3D / FUN3D)
            matched = next((z for z in zones_cfg if str(z["match"]) in zone_name), None)
            if matched is not None and matched.get("ignore"):
                continue
            if zones_cfg and matched is None and ignore_unmatched:
                continue

            mapped_df = _build_mapped_df(raw_df, col_map, transforms)
            if mapped_df.empty:
                continue

            if matched is not None:
                entry_name = str(matched.get("label", base_label))
                entry_base_case = str(matched.get("base_case", base_case))
            elif len(blocks) == 1:
                entry_name = base_label
                entry_base_case = base_case
            else:
                # Keeps extra zones visible even if not yet listed in manifest.yaml
                entry_name = f"{base_label} ({zone_name})"
                entry_base_case = base_case

            datasets.append(
                DatasetEntry(
                    id=f"ref::{path.name}::z{b_idx}",
                    name=entry_name,
                    source=source,
                    category=category,
                    base_case=entry_base_case,
                    nasa_level=None,
                    station=station,
                    df=mapped_df,
                )
            )

    return datasets


def _normalize_uploaded_df(df: pd.DataFrame) -> pd.DataFrame:
    """Clean column names and coerce numeric columns for ad-hoc uploaded experimental files."""
    clean = df.copy()
    clean.columns = [str(c).strip() for c in clean.columns]
    for col in clean.columns:
        converted = pd.to_numeric(clean[col], errors="coerce")
        if converted.notna().any():
            clean[col] = converted
    return clean


def _build_analytical_datasets(
    kappa: float = 0.41,
    b_const: float = 5.0,
    u_inf: float = DEFAULT_U_INF,
    nu: float = DEFAULT_NU,
) -> list[DatasetEntry]:
    """Generate analytical flat-plate & Law-of-the-Wall reference datasets."""
    yp_visc = np.geomspace(0.1, 12.0, 80)
    visc_df = pd.DataFrame({"y_plus": yp_visc, "u_plus": yp_visc})

    yp_log = np.geomspace(10.0, 10000.0, 140)
    log_df = pd.DataFrame(
        {"y_plus": yp_log, "u_plus": (1.0 / kappa) * np.log(yp_log) + b_const}
    )

    x_vals = np.linspace(0.02, 2.0, 200)
    re_x = (u_inf * x_vals) / max(nu, 1e-12)
    blasius_df = pd.DataFrame(
        {"x": x_vals, "Re_x": re_x, "Cf": 0.664 / np.sqrt(re_x)}
    )
    turb_1_7_df = pd.DataFrame(
        {"x": x_vals, "Re_x": re_x, "Cf": 0.0592 * (re_x ** (-0.2))}
    )

    return [
        DatasetEntry(
            id="theo::viscous_sublayer",
            name="Theoretical: u+ = y+ (Viscous Sublayer)",
            source="Theoretical",
            category="Theoretical",
            base_case="Theoretical",
            nasa_level=None,
            station=None,
            df=visc_df,
        ),
        DatasetEntry(
            id="theo::log_law",
            name=f"Theoretical: Log Law (κ={kappa:g}, B={b_const:g})",
            source="Theoretical",
            category="Theoretical",
            base_case="Theoretical",
            nasa_level=None,
            station=None,
            df=log_df,
        ),
        DatasetEntry(
            id="theo::blasius",
            name="Theoretical: Blasius Laminar",
            source="Theoretical",
            category="Theoretical",
            base_case="Theoretical",
            nasa_level=None,
            station=None,
            df=blasius_df,
        ),
        DatasetEntry(
            id="theo::prandtl_turb",
            name="Theoretical: Prandtl 1/7 Turbulent",
            source="Theoretical",
            category="Theoretical",
            base_case="Theoretical",
            nasa_level=None,
            station=None,
            df=turb_1_7_df,
        ),
    ]


def _default_style_for_dataset(
    ds: DatasetEntry,
    idx: int,
    semantic_by_model: bool = True,
) -> dict[str, Any]:
    """Build default visual styling for a DatasetEntry."""
    if ds.source == "Theoretical":
        return {
            "visible": False,
            "legend": ds.name,
            "color": "#444444",
            "mode": "Lines",
            "dash": "Dashed" if "Log" in ds.name or "Prandtl" in ds.name else "Dotted",
            "width": 1.6,
            "marker": "Circle",
            "marker_size": 5,
        }

    if ds.source == "NASA / Exp":
        color = COLOR_PALETTE[(idx + 3) % len(COLOR_PALETTE)]
        return {
            "visible": True,
            "legend": ds.name,
            "color": color,
            "mode": "Lines + Markers" if "h_norm" in ds.df.columns else "Lines",
            "dash": "Dashed",
            "width": 2.0,
            "marker": "Square",
            "marker_size": 6,
        }

    # OpenFOAM
    if semantic_by_model and ds.base_case in MODEL_COLORS:
        color = MODEL_COLORS[ds.base_case]
    else:
        color = COLOR_PALETTE[idx % len(COLOR_PALETTE)]

    dash_code = LEVEL_DASH.get(ds.nasa_level or 4, "solid")
    dash_label = next((k for k, v in LINE_DASH_OPTIONS.items() if v == dash_code), "Solid")
    is_conv = ds.category == "Grid Convergence"

    return {
        "visible": True,
        "legend": ds.name,
        "color": color,
        "mode": "Lines + Markers" if is_conv else "Lines",
        "dash": "Solid" if is_conv else dash_label,
        "width": 2.2,
        "marker": "Circle",
        "marker_size": 7 if is_conv else 5,
    }


def _format_title_html(text: str, bold: bool) -> str:
    """Wrap title text in HTML bold tags when requested (without breaking LaTeX `$...$`)."""
    clean = text.strip()
    if not clean:
        return ""
    if bold and not clean.startswith("$"):
        return f"<b>{clean}</b>"
    return clean


def main() -> None:
    st.set_page_config(
        page_title="CFD Parametric Plot Studio",
        page_icon="📈",
        layout="wide",
    )

    if "style_overrides" not in st.session_state:
        st.session_state["style_overrides"] = {}
    if "uploaded_datasets" not in st.session_state:
        st.session_state["uploaded_datasets"] = []
    if "custom_col_maps" not in st.session_state:
        st.session_state["custom_col_maps"] = {}
    if "style_version" not in st.session_state:
        st.session_state["style_version"] = 0
    if "editor_nonce" not in st.session_state:
        st.session_state["editor_nonce"] = 0

    # ------------------------------------------------------------------
    # Sidebar: Study Selector, Dataset Filters, and Experimental Upload
    # ------------------------------------------------------------------
    with st.sidebar:
        st.title("📈 CFD Plot Studio")

        studies_root = Path("studies")
        available_studies = (
            sorted([p for p in studies_root.iterdir() if p.is_dir() and (p / "study_config.csv").is_file()])
            if studies_root.is_dir()
            else []
        )

        if not available_studies:
            st.error("No studies found in `studies/*/study_config.csv`.")
            return

        study_names = [p.name for p in available_studies]
        default_idx = study_names.index("01_grid_and_models") if "01_grid_and_models" in study_names else 0
        selected_study_name = st.selectbox("Study", study_names, index=default_idx)
        study_dir = studies_root / selected_study_name

        col_btn1, col_btn2 = st.columns(2)
        if col_btn1.button("🔄 Reload", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        if col_btn2.button("🎨 Reset Styles", use_container_width=True):
            st.session_state["style_overrides"] = {}
            st.session_state["style_version"] += 1
            st.rerun()

        sim_datasets, summary_df = _load_study_datasets(str(study_dir.resolve()))
        ref_datasets = _load_reference_datasets(str(Path("resources/nasa_ref").resolve()))

        # Read freestream defaults from summary.csv for analytical curves when available
        study_u_inf = (
            float(summary_df["u_inf"].dropna().iloc[0])
            if not summary_df.empty and "u_inf" in summary_df.columns and summary_df["u_inf"].notna().any()
            else float(DEFAULT_U_INF)
        )
        study_nu = (
            float(summary_df["nu"].dropna().iloc[0])
            if not summary_df.empty and "nu" in summary_df.columns and summary_df["nu"].notna().any()
            else float(DEFAULT_NU)
        )

        with st.expander("⚙️ Analytical Curve Parameters", expanded=False):
            u_inf = st.number_input("U∞ [m/s]", value=study_u_inf, format="%.4f")
            nu_val = st.number_input("ν [m²/s]", value=study_nu, format="%.6e")
            kappa = st.number_input("κ (Log Law)", value=0.41, step=0.01, format="%.2f")
            b_const = st.number_input("B (Log Law)", value=5.0, step=0.1, format="%.1f")

        theo_datasets = _build_analytical_datasets(
            kappa=kappa,
            b_const=b_const,
            u_inf=u_inf,
            nu=nu_val,
        )
        uploaded_datasets: list[DatasetEntry] = st.session_state["uploaded_datasets"]

        raw_all_datasets: list[DatasetEntry] = [
            *sim_datasets,
            *ref_datasets,
            *uploaded_datasets,
            *theo_datasets,
        ]

        # Apply user-defined manual column mappings without mutating cached DataFrames
        all_datasets: list[DatasetEntry] = []
        for ds in raw_all_datasets:
            col_map = st.session_state["custom_col_maps"].get(ds.id, {})
            if col_map:
                df_copy = ds.df.copy()
                for src_col, dst_col in col_map.items():
                    if src_col in df_copy.columns and dst_col:
                        df_copy[dst_col] = df_copy[src_col]
                all_datasets.append(replace(ds, df=df_copy))
            else:
                all_datasets.append(ds)

        st.divider()
        st.subheader("1. Dataset Filters")

        all_categories = sorted({d.category for d in all_datasets})
        default_cats = [c for c in ["BL Profile", "Reference", "Theoretical"] if c in all_categories] or all_categories
        selected_cats = st.multiselect("Categories", all_categories, default=default_cats)

        all_models = sorted({d.base_case for d in all_datasets})
        selected_models = st.multiselect("Models / Source", all_models, default=all_models)

        all_levels = sorted({d.nasa_level for d in sim_datasets if d.nasa_level is not None})
        selected_levels = st.multiselect(
            "Grid Levels (L)",
            all_levels,
            default=all_levels,
            format_func=lambda lvl: f"L{lvl}",
        )

        all_stations = sorted({d.station for d in all_datasets if d.station is not None})
        selected_stations = st.multiselect(
            "Profile Stations",
            all_stations,
            default=all_stations,
        )

        # Upload extra experimental curves (.csv / .txt / .dat)
        with st.expander("➕ Add Experimental Dataset", expanded=False):
            uploaded_file = st.file_uploader(
                "Upload (.csv, .txt, .dat)",
                type=["csv", "txt", "dat"],
            )
            exp_label = st.text_input("Experimental curve name", value="Exp. Literature")
            if uploaded_file is not None and st.button("Import Dataset", use_container_width=True):
                raw_bytes = uploaded_file.getvalue()
                try:
                    exp_df = pd.read_csv(io.BytesIO(raw_bytes), sep=None, engine="python", comment="#")
                    exp_df = _normalize_uploaded_df(exp_df)
                    new_id = f"exp::{uploaded_file.name}::{len(uploaded_datasets) + 1}"
                    st.session_state["uploaded_datasets"].append(
                        DatasetEntry(
                            id=new_id,
                            name=exp_label.strip() or uploaded_file.name,
                            source="NASA / Exp",
                            category="Reference",
                            base_case="NASA / Exp",
                            nasa_level=None,
                            station=None,
                            df=exp_df,
                        )
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Error reading file: {exc}")

    # Filter candidate datasets
    filtered_datasets: list[DatasetEntry] = []
    for ds in all_datasets:
        if ds.category not in selected_cats:
            continue
        if ds.base_case not in selected_models:
            continue
        if ds.source == "OpenFOAM" and ds.nasa_level is not None and ds.nasa_level not in selected_levels:
            continue
        if ds.category == "BL Profile" and ds.station is not None and ds.station not in selected_stations:
            continue
        filtered_datasets.append(ds)

    if not filtered_datasets:
        st.warning("No datasets match the filters selected in the sidebar.")
        return

    # ------------------------------------------------------------------
    # Main Area: Quick Presets + Free X / Y Axis Selection
    # ------------------------------------------------------------------
    numeric_cols_union: list[str] = []
    seen_cols: set[str] = set()
    for ds in filtered_datasets:
        for col in ds.df.select_dtypes(include=[np.number]).columns:
            if col not in seen_cols:
                seen_cols.add(col)
                numeric_cols_union.append(col)

    if not numeric_cols_union:
        st.error("No numeric columns available in the filtered datasets.")
        return

    st.subheader("2. Free Axis Selection & Presets")

    preset_col, x_col_ui, y_col_ui, x_scale_ui, y_scale_ui = st.columns([1.4, 1.3, 1.3, 0.8, 0.8])

    presets: dict[str, tuple[str, str, str, str]] = {
        "Custom (Manual)": ("", "", "Linear", "Linear"),
        "Law of the Wall (y+ vs u+)": ("y_plus", "u_plus", "Log", "Linear"),
        "Velocity Profile (u/U∞ vs z)": ("u_norm", "z", "Linear", "Linear"),
        "Eddy Viscosity (μt/μref vs z)": ("mut_ratio", "z", "Linear", "Linear"),
        "Skin Friction along Plate (x vs Cf)": ("x", "Cf", "Linear", "Linear"),
        "CD Grid Convergence (h vs Cd)": ("h_norm", "Cd", "Linear", "Linear"),
        "CD Grid Convergence (h² vs Cd)": ("h_sq", "Cd", "Linear", "Linear"),
        "Cf Grid Convergence (h vs Cf_at_x)": ("h_norm", "Cf_at_x", "Linear", "Linear"),
        "Cf Grid Convergence (h² vs Cf_at_x)": ("h_sq", "Cf_at_x", "Linear", "Linear"),
        "Iteration History (Time vs Cd)": ("Time", "Cd", "Linear", "Linear"),
    }

    chosen_preset = preset_col.selectbox("Quick Preset", list(presets.keys()))
    p_x, p_y, p_xs, p_ys = presets[chosen_preset]

    # Sync axis widgets whenever the user selects a new preset
    if st.session_state.get("last_preset") != chosen_preset:
        st.session_state["last_preset"] = chosen_preset
        if p_x in numeric_cols_union:
            st.session_state["x_var_select"] = p_x
        if p_y in numeric_cols_union:
            st.session_state["y_var_select"] = p_y
        st.session_state["x_scale_select"] = p_xs
        st.session_state["y_scale_select"] = p_ys

    default_x = p_x if p_x in numeric_cols_union else (
        "y_plus" if "y_plus" in numeric_cols_union else numeric_cols_union[0]
    )
    default_y = p_y if p_y in numeric_cols_union else (
        "u_plus"
        if "u_plus" in numeric_cols_union
        else numeric_cols_union[min(1, len(numeric_cols_union) - 1)]
    )

    if st.session_state.get("x_var_select") not in numeric_cols_union:
        st.session_state["x_var_select"] = default_x
    if st.session_state.get("y_var_select") not in numeric_cols_union:
        st.session_state["y_var_select"] = default_y

    x_var = x_col_ui.selectbox(
        "X-Axis Variable",
        numeric_cols_union,
        key="x_var_select",
        format_func=lambda c: f"{c}  ({VARIABLE_LABELS[c]})" if c in VARIABLE_LABELS else c,
    )
    y_var = y_col_ui.selectbox(
        "Y-Axis Variable",
        numeric_cols_union,
        key="y_var_select",
        format_func=lambda c: f"{c}  ({VARIABLE_LABELS[c]})" if c in VARIABLE_LABELS else c,
    )
    x_scale = x_scale_ui.selectbox("X Scale", ["Linear", "Log"], key="x_scale_select")
    y_scale = y_scale_ui.selectbox("Y Scale", ["Linear", "Log"], key="y_scale_select")

    # ------------------------------------------------------------------
    # Visual Controls: Typography, Bold, Axes, Legend & Global Style
    # ------------------------------------------------------------------
    with st.expander("🎨 Font, Bold, Axes, and Global Style Settings", expanded=False):
        tab_font, tab_axes, tab_global_style = st.tabs(
            ["🔤 Font & Bold", "📐 Limits, Labels & Legend", "🖌️ Global Series Style"]
        )

        with tab_font:
            f_c1, f_c2, f_c3, f_c4, f_c5 = st.columns([1.3, 1.0, 1.0, 1.0, 1.0])
            font_family = f_c1.selectbox(
                "Font Family",
                ["Arial", "Times New Roman", "DejaVu Sans", "Courier New", "Helvetica"],
                index=0,
            )
            title_size = f_c2.number_input("Title Size (pt)", min_value=8, max_value=36, value=16)
            title_bold = f_c2.checkbox("Bold Title", value=True)

            axis_title_size = f_c3.number_input("Axis Label Size", min_value=8, max_value=32, value=14)
            axis_title_bold = f_c3.checkbox("Bold Axis Labels", value=False)

            tick_size = f_c4.number_input("Tick Font Size", min_value=6, max_value=28, value=12)
            tick_bold = f_c4.checkbox("Bold Ticks", value=False)

            legend_size = f_c5.number_input("Legend Size", min_value=6, max_value=28, value=11)
            legend_bold = f_c5.checkbox("Bold Legend", value=False)

        with tab_axes:
            a_c1, a_c2, a_c3 = st.columns(3)
            plot_title = a_c1.text_input(
                "Plot Title",
                value=f"{VARIABLE_LABELS.get(y_var, y_var)} vs {VARIABLE_LABELS.get(x_var, x_var)}",
            )
            x_label = a_c2.text_input("X-Axis Label", value=VARIABLE_LABELS.get(x_var, x_var))
            y_label = a_c3.text_input("Y-Axis Label", value=VARIABLE_LABELS.get(y_var, y_var))

            lim_c1, lim_c2, lim_c3, lim_c4, inv_c1, inv_c2 = st.columns(6)
            x_min_str = lim_c1.text_input("X min (auto)", value="")
            x_max_str = lim_c2.text_input("X max (auto)", value="")
            y_min_str = lim_c3.text_input("Y min (auto)", value="")
            y_max_str = lim_c4.text_input("Y max (auto)", value="")
            invert_x = inv_c1.checkbox("Invert X", value=False)
            invert_y = inv_c2.checkbox("Invert Y", value=False)

            l_c1, l_c2, l_c3, l_c4 = st.columns(4)
            show_legend = l_c1.checkbox("Show Legend", value=True)
            legend_pos = l_c2.selectbox(
                "Legend Position",
                [
                    "Outside (Right)",
                    "Inside (Top-Right)",
                    "Inside (Top-Left)",
                    "Inside (Bottom-Right)",
                    "Outside (Top Horizontal)",
                ],
                index=0,
            )
            show_grid = l_c3.checkbox("Show Grid", value=True)
            fig_height = l_c4.number_input("Plot Height (px)", min_value=350, max_value=1200, value=560, step=20)

        with tab_global_style:
            g_c1, g_c2, g_c3, g_c4, g_c5 = st.columns(5)
            global_mode = g_c1.selectbox("Global Mode", list(PLOT_MODES.keys()), index=0)
            global_width = g_c2.slider("Global Line Width", min_value=0.5, max_value=8.0, value=2.2, step=0.1)
            global_marker = g_c3.selectbox("Global Marker Symbol", list(MARKER_SYMBOLS.keys()), index=0)
            global_msize = g_c4.slider("Global Marker Size", min_value=2, max_value=18, value=6, step=1)
            if g_c5.button("⚡ Apply to All Active", use_container_width=True):
                for idx, ds in enumerate(filtered_datasets):
                    cur = st.session_state["style_overrides"].get(
                        ds.id, _default_style_for_dataset(ds, idx)
                    )
                    cur["mode"] = global_mode
                    cur["width"] = float(global_width)
                    cur["marker"] = global_marker
                    cur["marker_size"] = int(global_msize)
                    st.session_state["style_overrides"][ds.id] = cur
                st.session_state["style_version"] += 1
                st.rerun()

            p_b1, p_b2 = st.columns(2)
            if p_b1.button("🎨 Color by Model (Dash by Grid L1–L4)", use_container_width=True):
                for idx, ds in enumerate(filtered_datasets):
                    cur = st.session_state["style_overrides"].get(
                        ds.id, _default_style_for_dataset(ds, idx, semantic_by_model=True)
                    )
                    if ds.base_case in MODEL_COLORS:
                        cur["color"] = MODEL_COLORS[ds.base_case]
                    if ds.source == "OpenFOAM" and ds.nasa_level in LEVEL_DASH:
                        d_code = LEVEL_DASH[ds.nasa_level]
                        cur["dash"] = next(k for k, v in LINE_DASH_OPTIONS.items() if v == d_code)
                    st.session_state["style_overrides"][ds.id] = cur
                st.session_state["style_version"] += 1
                st.rerun()

            if p_b2.button("🌈 Unique Colors per Series", use_container_width=True):
                for idx, ds in enumerate(filtered_datasets):
                    cur = st.session_state["style_overrides"].get(
                        ds.id, _default_style_for_dataset(ds, idx, semantic_by_model=False)
                    )
                    cur["color"] = COLOR_PALETTE[idx % len(COLOR_PALETTE)]
                    st.session_state["style_overrides"][ds.id] = cur
                st.session_state["style_version"] += 1
                st.rerun()

    # ------------------------------------------------------------------
    # Live Per-Dataset Style Editor Table (st.data_editor)
    # ------------------------------------------------------------------
    with st.expander("📋 Edit Individual Series (Color, Lines, Markers, Width, Legend)", expanded=True):
        compatible_datasets = [
            ds for ds in filtered_datasets if {x_var, y_var}.issubset(ds.df.columns)
        ]
        incompatible_count = len(filtered_datasets) - len(compatible_datasets)
        if incompatible_count > 0:
            st.caption(
                f"ℹ️ {incompatible_count} filtered dataset(s) do not contain the pair `{x_var}` × `{y_var}` and were automatically hidden."
            )

        if not compatible_datasets:
            st.warning(f"None of the filtered datasets contain both `{x_var}` and `{y_var}`.")
            return

        # Freeze base DataFrame in session_state so cell edits are never reset on subsequent clicks
        editor_sig = (
            selected_study_name,
            x_var,
            y_var,
            tuple(ds.id for ds in compatible_datasets),
            st.session_state["style_version"],
        )

        if st.session_state.get("editor_sig") != editor_sig:
            editor_rows: list[dict[str, Any]] = []
            for idx, ds in enumerate(compatible_datasets):
                style = st.session_state["style_overrides"].get(
                    ds.id, _default_style_for_dataset(ds, idx)
                )
                st.session_state["style_overrides"][ds.id] = style
                editor_rows.append(
                    {
                        "id": ds.id,
                        "Visible": bool(style["visible"]),
                        "Source": ds.source,
                        "Legend": str(style["legend"]),
                        "Color": str(style["color"]),
                        "Mode": str(style["mode"]),
                        "Line Style": str(style["dash"]),
                        "Width": float(style["width"]),
                        "Marker": str(style["marker"]),
                        "Marker Size": int(style["marker_size"]),
                    }
                )
            st.session_state["editor_base_df"] = pd.DataFrame(editor_rows)
            st.session_state["editor_sig"] = editor_sig
            st.session_state["editor_nonce"] += 1

        edited_df = st.data_editor(
            st.session_state["editor_base_df"],
            hide_index=True,
            use_container_width=True,
            disabled=["id", "Source"],
            column_config={
                "id": None,
                "Visible": st.column_config.CheckboxColumn("Plot", width="small"),
                "Source": st.column_config.TextColumn("Source", width="small"),
                "Legend": st.column_config.TextColumn("Legend", width="medium"),
                "Color": st.column_config.TextColumn("Color (Hex)", width="small"),
                "Mode": st.column_config.SelectboxColumn(
                    "Mode", options=list(PLOT_MODES.keys()), width="small"
                ),
                "Line Style": st.column_config.SelectboxColumn(
                    "Line Style", options=list(LINE_DASH_OPTIONS.keys()), width="small"
                ),
                "Width": st.column_config.NumberColumn(
                    "Width", min_value=0.5, max_value=10.0, step=0.2, width="small"
                ),
                "Marker": st.column_config.SelectboxColumn(
                    "Marker Symbol", options=list(MARKER_SYMBOLS.keys()), width="small"
                ),
                "Marker Size": st.column_config.NumberColumn(
                    "Marker Size", min_value=1, max_value=24, step=1, width="small"
                ),
            },
            key=f"data_editor_{st.session_state['editor_nonce']}",
        )

        # Persist edits to session_state without mutating editor_base_df
        for _, row in edited_df.iterrows():
            ds_id = str(row["id"])
            st.session_state["style_overrides"][ds_id] = {
                "visible": bool(row["Visible"]),
                "legend": str(row["Legend"]),
                "color": str(row["Color"]),
                "mode": str(row["Mode"]),
                "dash": str(row["Line Style"]),
                "width": float(row["Width"]),
                "marker": str(row["Marker"]),
                "marker_size": int(row["Marker Size"]),
            }

    # ------------------------------------------------------------------
    # Plotly Figure Rendering
    # ------------------------------------------------------------------
    fig = go.Figure()
    ds_lookup = {ds.id: ds for ds in compatible_datasets}
    plotted_export_frames: list[pd.DataFrame] = []

    for _, row in edited_df.iterrows():
        if not bool(row["Visible"]):
            continue
        ds_id = str(row["id"])
        ds = ds_lookup[ds_id]
        sub = ds.df[[x_var, y_var]].dropna()
        if x_scale == "Log":
            sub = sub[sub[x_var] > 0]
        if y_scale == "Log":
            sub = sub[sub[y_var] > 0]
        if sub.empty:
            continue

        mode_code = PLOT_MODES.get(str(row["Mode"]), "lines")
        dash_code = LINE_DASH_OPTIONS.get(str(row["Line Style"]), "solid")
        symbol_code = MARKER_SYMBOLS.get(str(row["Marker"]), "circle")
        legend_name = str(row["Legend"])

        fig.add_trace(
            go.Scatter(
                x=sub[x_var],
                y=sub[y_var],
                name=legend_name,
                mode=mode_code,
                line={
                    "color": str(row["Color"]),
                    "width": float(row["Width"]),
                    "dash": dash_code,
                },
                marker={
                    "color": str(row["Color"]),
                    "symbol": symbol_code,
                    "size": int(row["Marker Size"]),
                },
            )
        )

        export_sub = sub.copy()
        export_sub.insert(0, "series", legend_name)
        plotted_export_frames.append(export_sub)

    def _parse_limit(raw: str, is_log: bool) -> float | None:
        txt = raw.strip()
        if not txt:
            return None
        try:
            val = float(txt)
            if is_log:
                return math.log10(val) if val > 0 else None
            return val
        except ValueError:
            return None

    x_min_val = _parse_limit(x_min_str, x_scale == "Log")
    x_max_val = _parse_limit(x_max_str, x_scale == "Log")
    y_min_val = _parse_limit(y_min_str, y_scale == "Log")
    y_max_val = _parse_limit(y_max_str, y_scale == "Log")

    xaxis_cfg: dict[str, Any] = {
        "title": {
            "text": _format_title_html(x_label, axis_title_bold),
            "font": {
                "family": font_family,
                "size": int(axis_title_size),
                "weight": "bold" if axis_title_bold else "normal",
                "color": "#111111",
            },
        },
        "type": "log" if x_scale == "Log" else "linear",
        "tickfont": {
            "family": font_family,
            "size": int(tick_size),
            "weight": "bold" if tick_bold else "normal",
            "color": "#111111",
        },
        "showgrid": show_grid,
        "gridcolor": "#e2e5e9",
        "gridwidth": 0.8,
        "showline": True,
        "mirror": True,
        "linecolor": "#111111",
        "linewidth": 1.2,
        "ticks": "outside",
        "zeroline": False,
    }
    if x_min_val is not None or x_max_val is not None:
        xaxis_cfg["range"] = [x_min_val, x_max_val]
    elif invert_x:
        xaxis_cfg["autorange"] = "reversed"

    yaxis_cfg: dict[str, Any] = {
        "title": {
            "text": _format_title_html(y_label, axis_title_bold),
            "font": {
                "family": font_family,
                "size": int(axis_title_size),
                "weight": "bold" if axis_title_bold else "normal",
                "color": "#111111",
            },
        },
        "type": "log" if y_scale == "Log" else "linear",
        "tickfont": {
            "family": font_family,
            "size": int(tick_size),
            "weight": "bold" if tick_bold else "normal",
            "color": "#111111",
        },
        "showgrid": show_grid,
        "gridcolor": "#e2e5e9",
        "gridwidth": 0.8,
        "showline": True,
        "mirror": True,
        "linecolor": "#111111",
        "linewidth": 1.2,
        "ticks": "outside",
        "zeroline": False,
    }
    if y_min_val is not None or y_max_val is not None:
        yaxis_cfg["range"] = [y_min_val, y_max_val]
    elif invert_y:
        yaxis_cfg["autorange"] = "reversed"

    legend_positions: dict[str, dict[str, Any]] = {
        "Outside (Right)": {"x": 1.02, "y": 1.0, "xanchor": "left", "yanchor": "top", "orientation": "v"},
        "Inside (Top-Right)": {"x": 0.98, "y": 0.98, "xanchor": "right", "yanchor": "top", "orientation": "v"},
        "Inside (Top-Left)": {"x": 0.02, "y": 0.98, "xanchor": "left", "yanchor": "top", "orientation": "v"},
        "Inside (Bottom-Right)": {"x": 0.98, "y": 0.02, "xanchor": "right", "yanchor": "bottom", "orientation": "v"},
        "Outside (Top Horizontal)": {"x": 0.5, "y": 1.03, "xanchor": "center", "yanchor": "bottom", "orientation": "h"},
    }

    fig.update_layout(
        title={
            "text": _format_title_html(plot_title, title_bold),
            "x": 0.5,
            "xanchor": "center",
            "font": {
                "family": font_family,
                "size": int(title_size),
                "weight": "bold" if title_bold else "normal",
                "color": "#111111",
            },
        },
        xaxis=xaxis_cfg,
        yaxis=yaxis_cfg,
        plot_bgcolor="white",
        paper_bgcolor="white",
        height=int(fig_height),
        margin={"l": 70, "r": 40, "t": 70, "b": 60},
        showlegend=show_legend,
        legend={
            **legend_positions[legend_pos],
            "bgcolor": "rgba(255, 255, 255, 0.88)",
            "bordercolor": "#cccccc",
            "borderwidth": 1,
            "font": {
                "family": font_family,
                "size": int(legend_size),
                "weight": "bold" if legend_bold else "normal",
                "color": "#111111",
            },
        },
        hovermode="closest",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displaylogo": False,
            "toImageButtonOptions": {
                "format": "png",
                "filename": f"{selected_study_name}_{x_var}_vs_{y_var}",
                "scale": 3,
            },
        },
    )

    # ------------------------------------------------------------------
    # Experimental Column Mapping & Export
    # ------------------------------------------------------------------
    exp_c1, exp_c2 = st.columns([1.4, 1.0])

    with exp_c1.expander("🧭 Map Columns for NASA / Experimental Files", expanded=False):
        ref_only = [d for d in all_datasets if d.source == "NASA / Exp"]
        if not ref_only:
            st.caption("No files found in `resources/nasa_ref` or uploaded yet.")
        else:
            ref_by_id = {d.id: d for d in ref_only}
            target_ref_id = st.selectbox(
                "NASA / Experimental Dataset",
                list(ref_by_id.keys()),
                format_func=lambda rid: ref_by_id[rid].name,
            )
            target_ref = ref_by_id[target_ref_id]

            mc1, mc2, mc3 = st.columns([1, 1, 0.8])
            raw_col = mc1.selectbox("Source column", list(target_ref.df.columns))
            std_col = mc2.selectbox(
                "Map to variable",
                ["x", "z", "Cf", "Cd", "Cf_at_x", "h_norm", "h_sq", "y_plus", "u_plus", "u_norm", "mut_ratio"],
            )
            if mc3.button("Apply Mapping", use_container_width=True):
                st.session_state["custom_col_maps"].setdefault(target_ref.id, {})[raw_col] = std_col
                st.rerun()

    with exp_c2:
        dl1, dl2 = st.columns(2)
        if plotted_export_frames:
            combined_csv = pd.concat(plotted_export_frames, ignore_index=True).to_csv(index=False)
            dl1.download_button(
                "⬇️ Download Plotted CSV",
                data=combined_csv,
                file_name=f"{selected_study_name}_{x_var}_vs_{y_var}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        try:
            png_bytes = fig.to_image(format="png", scale=3)
            dl2.download_button(
                "🖼️ Download PNG (300 DPI)",
                data=png_bytes,
                file_name=f"{selected_study_name}_{x_var}_vs_{y_var}.png",
                mime="image/png",
                use_container_width=True,
            )
        except Exception:
            dl2.caption("💡 Use the camera icon 📷 in the top-right corner of the plot to save PNG.")


if __name__ == "__main__":
    main()
