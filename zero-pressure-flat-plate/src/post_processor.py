"""Post-processing utilities for extracting OpenFOAM run, wall, profile, force, and mesh data."""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PyFoam.RunDictionary.ParsedParameterFile import ParsedParameterFile

from .case_workflow import METADATA_FILENAME, RunConfig, load_study_config

logger = logging.getLogger(__name__)

# Default NASA TMR 2DZP freestream conditions (M_inf = 0.2, Re_L = 5e6 on L = 1 m)
DEFAULT_RHO_INF = 1.0  # OpenFOAM incompressible solvers use kinematic properties
DEFAULT_U_INF = 69.4448
DEFAULT_Q_INF = 0.5 * DEFAULT_RHO_INF * (DEFAULT_U_INF**2)
DEFAULT_NU = 1.388e-05
DEFAULT_CF_TARGET_X = 0.97008

KNOWN_VECTOR_FIELDS = {"U", "wallShearStress", "vorticity"}


@dataclass
class MeshMetrics:
    """Mesh size and quality metadata extracted from `log.checkMesh`."""

    n_cells: int | None = None
    n_points: int | None = None
    n_faces: int | None = None
    h_norm: float | None = None
    h_sq: float | None = None
    mesh_ok: bool = False


@dataclass
class RunPostProcessData:
    """All post-processed tables and summary metrics for a single simulation run."""

    run_name: str
    case_dir: Path
    summary: dict[str, Any]
    profiles_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    wall_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    history_df: pd.DataFrame = field(default_factory=pd.DataFrame)


def _find_latest_time_dir(base_dir: Path) -> tuple[str | None, Path | None]:
    """Find the latest numeric time subdirectory inside an OpenFOAM output directory."""
    if not base_dir.is_dir():
        return None, None

    numeric_dirs: list[tuple[float, str, Path]] = []
    for entry in base_dir.iterdir():
        if not entry.is_dir():
            continue
        try:
            t_val = float(entry.name)
        except ValueError:
            continue
        if math.isfinite(t_val):
            numeric_dirs.append((t_val, entry.name, entry))

    if not numeric_dirs:
        return None, None

    numeric_dirs.sort(key=lambda item: item[0])
    _, time_label, latest_path = numeric_dirs[-1]
    return time_label, latest_path


def _time_sort_key(path: Path, root: Path) -> tuple[float, str]:
    """Sort OpenFOAM postProcessing files numerically by their leading time directory."""
    rel_parts = path.relative_to(root).parts
    try:
        return (float(rel_parts[0]), path.as_posix())
    except (IndexError, ValueError):
        return (float("-inf"), path.as_posix())


def read_kinematic_viscosity(case_dir: Path, default_nu: float = DEFAULT_NU) -> float:
    """Extract laminar kinematic viscosity `nu` from `constant/transportProperties`."""
    tp_path = Path(case_dir) / "constant" / "transportProperties"
    if not tp_path.is_file():
        logger.warning(
            "transportProperties not found at %s; using default nu=%g.",
            tp_path,
            default_nu,
        )
        return default_nu

    try:
        tp = ParsedParameterFile(str(tp_path))
        if "nu" in tp:
            val = tp["nu"]
            if isinstance(val, (int, float)):
                return float(val)
            if isinstance(val, (list, tuple)) and val:
                for item in reversed(val):
                    try:
                        return float(item)
                    except (TypeError, ValueError):
                        continue
    except Exception:
        pass

    text = tp_path.read_text(encoding="utf-8", errors="replace")
    match = re.search(
        r"\bnu\b[^;]*?([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*;",
        text,
    )
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass

    logger.warning(
        "Could not parse 'nu' from %s; using default nu=%g.",
        tp_path,
        default_nu,
    )
    return default_nu


def interpolate_at_x(
    wall_df: pd.DataFrame,
    col: str,
    target_x: float = DEFAULT_CF_TARGET_X,
) -> float | None:
    """Interpolate a wall variable at a given streamwise station `target_x`."""
    if wall_df.empty or not {"x", col}.issubset(wall_df.columns):
        return None
    clean = wall_df[["x", col]].dropna().sort_values("x", kind="mergesort")
    if len(clean) < 2:
        return None
    x_vals = clean["x"].to_numpy(dtype=float)
    y_vals = clean[col].to_numpy(dtype=float)
    ux, idx = np.unique(x_vals, return_index=True)
    if len(ux) < 2 or not (ux[0] <= target_x <= ux[-1]):
        return None
    return float(np.interp(target_x, ux, y_vals[idx]))


def enrich_profile_df(
    prof_df: pd.DataFrame,
    wall_df: pd.DataFrame,
    x_pos: float | None,
    nu: float,
    u_inf: float,
    q_inf: float,
) -> pd.DataFrame:
    """Compute dimensionless boundary-layer variables (`z`, `u_norm`, `y_plus`, `u_plus`, `mut_ratio`)."""
    df = prof_df.copy()
    if "coord" in df.columns and "z" not in df.columns:
        df["z"] = df["coord"]

    if "U_x" in df.columns and u_inf > 0:
        df["u_norm"] = df["U_x"] / u_inf

    if "nut" in df.columns and nu > 0:
        df["mut_ratio"] = df["nut"] / nu

    if x_pos is not None and "z" in df.columns and "U_x" in df.columns and nu > 0:
        tau_rho: float | None = None
        if "wallShearStress_x" in wall_df.columns:
            wss_x = interpolate_at_x(wall_df, "wallShearStress_x", target_x=float(x_pos))
            if wss_x is not None:
                tau_rho = -wss_x
        elif "Cf" in wall_df.columns:
            cf_val = interpolate_at_x(wall_df, "Cf", target_x=float(x_pos))
            if cf_val is not None:
                tau_rho = cf_val * q_inf

        if tau_rho is not None and tau_rho > 0.0:
            u_tau = math.sqrt(tau_rho)
            df["y_plus"] = df["z"] * u_tau / nu
            df["u_plus"] = df["U_x"] / u_tau

    return df


def parse_check_mesh(log_path: Path) -> MeshMetrics:
    """Parse cell/point/face counts and compute grid sizes `h = 1/sqrt(N)` and `h^2 = 1/N`."""
    log_path = Path(log_path)
    metrics = MeshMetrics()

    if not log_path.is_file():
        logger.warning("checkMesh log not found: %s", log_path)
        return metrics

    text = log_path.read_text(encoding="utf-8", errors="replace")

    for attr, pat in (
        ("n_points", r"(?m)^\s*points:\s+(\d+)\b"),
        ("n_faces", r"(?m)^\s*faces:\s+(\d+)\b"),
        ("n_cells", r"(?m)^\s*cells:\s+(\d+)\b"),
    ):
        match = re.search(pat, text)
        if match:
            setattr(metrics, attr, int(match.group(1)))

    if metrics.n_cells and metrics.n_cells > 0:
        metrics.h_sq = 1.0 / float(metrics.n_cells)
        metrics.h_norm = 1.0 / math.sqrt(float(metrics.n_cells))

    metrics.mesh_ok = bool(re.search(r"(?m)^\s*Mesh OK\.?\s*$", text))
    return metrics


def _infer_station_from_stem(stem: str) -> tuple[str, float | None]:
    """Extract station identifier and numeric x coordinate from a sample set stem.

    Note: assumes a single integer digit before the decimal point (e.g. `x097` -> `0.97`,
    `x190` -> `1.90`), which holds for the 0 <= x < 10 m flat-plate domain.
    """
    match = re.search(r"(?:^|_)(x(\d+))(?:_|$)", stem)
    if not match:
        return stem, None

    station_label = match.group(1)
    digits = match.group(2)
    try:
        x_pos = float(digits) / (10.0 ** (len(digits) - 1))
    except ValueError:
        x_pos = None
    return station_label, x_pos


def _expand_field_columns(tokens: list[str]) -> list[str]:
    """Expand OpenFOAM field names into column names (3 components for vector fields)."""
    cols: list[str] = []
    for tok in tokens:
        if tok in KNOWN_VECTOR_FIELDS:
            cols.extend([f"{tok}_x", f"{tok}_y", f"{tok}_z"])
        else:
            cols.append(tok)
    return cols


def _parse_xy_file(xy_path: Path) -> pd.DataFrame:
    """Read a single OpenFOAM `raw` `.xy` sample file into a DataFrame."""
    header_tokens: list[str] | None = None
    rows: list[list[float]] = []

    for raw_line in xy_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            tokens = line.lstrip("#").split()
            if tokens:
                header_tokens = tokens
            continue
        rows.append([float(tok) for tok in line.split()])

    if not rows:
        return pd.DataFrame()

    ncols = len(rows[0])
    if any(len(r) != ncols for r in rows):
        raise ValueError(f"Inconsistent column count in sample file: {xy_path}")

    arr = np.asarray(rows, dtype=float)
    stem = xy_path.stem

    station_label, x_pos = _infer_station_from_stem(stem)
    field_match = re.search(r"(?:^|_)x\d+_(.+)$", stem)
    field_name = field_match.group(1) if field_match else stem
    field_tokens = field_name.split("_")

    col_names: list[str] | None = None

    if header_tokens and header_tokens[0].lower() in {"x", "y", "z", "coord", "distance"}:
        if len(header_tokens) == ncols:
            col_names = header_tokens[1:]
        else:
            expanded = _expand_field_columns(header_tokens[1:])
            if len(expanded) == ncols - 1:
                col_names = expanded

    if col_names is None:
        expanded = _expand_field_columns(field_tokens)
        if len(expanded) == ncols - 1:
            col_names = expanded
        elif ncols == 4 and len(field_tokens) == 1:
            col_names = [f"{field_name}_x", f"{field_name}_y", f"{field_name}_z"]
        else:
            col_names = [f"{field_name}_{idx}" for idx in range(1, ncols)]

    df = pd.DataFrame({"coord": arr[:, 0]})
    for idx, col in enumerate(col_names, start=1):
        df[col] = arr[:, idx]

    vec_candidates = KNOWN_VECTOR_FIELDS | (
        {field_name} if ncols == 4 and len(field_tokens) == 1 else set()
    )
    for vec in vec_candidates:
        comps = [f"{vec}_x", f"{vec}_y", f"{vec}_z"]
        if all(c in df.columns for c in comps):
            df[f"{vec}_mag"] = np.linalg.norm(df[comps].to_numpy(dtype=float), axis=1)

    df["station"] = station_label
    df["x_pos"] = x_pos
    df["source_file"] = xy_path.name
    return df


def parse_sample_dict(run_dir: Path) -> tuple[pd.DataFrame, str | None]:
    """Parse all `.xy` profile files from the latest time folder in `postProcessing/sampleDict`."""
    sample_root = Path(run_dir) / "postProcessing" / "sampleDict"
    time_label, time_dir = _find_latest_time_dir(sample_root)
    if time_dir is None:
        logger.warning("No time directory found under %s", sample_root)
        return pd.DataFrame(), None

    xy_files = sorted(time_dir.glob("*.xy"))
    if not xy_files:
        logger.warning("No .xy files found in %s", time_dir)
        return pd.DataFrame(), time_label

    station_frames: dict[str, pd.DataFrame] = {}
    for xy_file in xy_files:
        parsed = _parse_xy_file(xy_file)
        if parsed.empty:
            continue

        station_name = str(parsed["station"].iloc[0])
        x_val = parsed["x_pos"].iloc[0]
        value_cols = [
            c for c in parsed.columns if c not in {"coord", "station", "x_pos", "source_file"}
        ]

        if station_name not in station_frames:
            base_df = parsed[["coord"]].copy()
            base_df["station"] = station_name
            base_df["x_pos"] = x_val
            for col in value_cols:
                base_df[col] = parsed[col].to_numpy()
            station_frames[station_name] = base_df
        else:
            existing = station_frames[station_name]
            if len(parsed) == len(existing):
                for col in value_cols:
                    existing[col] = parsed[col].to_numpy()
            else:
                logger.warning(
                    "Skipping '%s' for station '%s': expected %d rows, got %d.",
                    xy_file.name,
                    station_name,
                    len(existing),
                    len(parsed),
                )

    if not station_frames:
        return pd.DataFrame(), time_label

    combined = pd.concat(list(station_frames.values()), ignore_index=True)
    combined["time"] = time_label
    return combined, time_label


def _parse_raw_surface_file(raw_path: Path) -> pd.DataFrame:
    """Parse an OpenFOAM `raw` surface output file (e.g. from `sampleWall`)."""
    raw_lines = raw_path.read_text(encoding="utf-8", errors="replace").splitlines()
    data_lines: list[list[float]] = []
    header_names: list[str] | None = None

    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            tokens = stripped.lstrip("#").strip().split()
            if tokens and tokens[0] in {"x", "X", "coord"}:
                header_names = tokens
            continue
        data_lines.append([float(tok) for tok in stripped.split()])

    if not data_lines:
        return pd.DataFrame()

    arr = np.asarray(data_lines, dtype=float)
    ncols = arr.shape[1]
    stem = raw_path.stem
    field_name = stem.split("_")[0] if "_" in stem else stem

    if header_names and len(header_names) == ncols:
        columns = header_names
    elif ncols == 4:
        columns = ["x", "y", "z", field_name]
    elif ncols == 6:
        columns = ["x", "y", "z", f"{field_name}_x", f"{field_name}_y", f"{field_name}_z"]
    else:
        columns = ["x", "y", "z"] + [f"{field_name}_{i}" for i in range(1, ncols - 2)]

    df = pd.DataFrame(arr, columns=columns)
    if {f"{field_name}_x", f"{field_name}_y", f"{field_name}_z"}.issubset(df.columns):
        df[f"{field_name}_mag"] = np.sqrt(
            df[f"{field_name}_x"] ** 2
            + df[f"{field_name}_y"] ** 2
            + df[f"{field_name}_z"] ** 2
        )
    df["source_file"] = raw_path.name
    return df


def parse_sample_wall(
    run_dir: Path,
    q_inf: float = DEFAULT_Q_INF,
    nu: float | None = None,
    u_inf: float | None = None,
) -> tuple[pd.DataFrame, dict[str, float | None], str | None]:
    """Parse wall data (`p`, `wallShearStress`, `yPlus`) from latest `sampleWall` time dir."""
    wall_root = Path(run_dir) / "postProcessing" / "sampleWall"
    time_label, time_dir = _find_latest_time_dir(wall_root)
    stats: dict[str, float | None] = {
        "yPlus_min": None,
        "yPlus_max": None,
        "yPlus_mean": None,
        "Cf_min": None,
        "Cf_max": None,
    }

    if time_dir is None:
        logger.warning("No time directory found under %s", wall_root)
        return pd.DataFrame(), stats, None

    raw_files = sorted(time_dir.glob("*.raw"))
    if not raw_files:
        logger.warning("No .raw files found in %s", time_dir)
        return pd.DataFrame(), stats, time_label

    merged: pd.DataFrame | None = None
    for raw_file in raw_files:
        df = _parse_raw_surface_file(raw_file)
        if df.empty:
            continue

        coord_cols = [c for c in ["x", "y", "z"] if c in df.columns]
        value_cols = [c for c in df.columns if c not in set(coord_cols) | {"source_file"}]

        if merged is None:
            merged = df[coord_cols + value_cols].copy()
        elif len(df) == len(merged):
            for col in value_cols:
                if col not in merged.columns:
                    merged[col] = df[col].to_numpy()
        else:
            logger.warning(
                "Wall sample length mismatch in '%s' (%d vs %d rows); concatenating rows.",
                raw_file.name,
                len(df),
                len(merged),
            )
            merged = pd.concat([merged, df[coord_cols + value_cols]], ignore_index=True)

    if merged is None or merged.empty:
        return pd.DataFrame(), stats, time_label

    if "wallShearStress_x" in merged.columns and q_inf > 0:
        merged["Cf"] = -merged["wallShearStress_x"] / q_inf
        stats["Cf_min"] = float(np.nanmin(merged["Cf"]))
        stats["Cf_max"] = float(np.nanmax(merged["Cf"]))

    if "yPlus" in merged.columns:
        yplus_vals = merged["yPlus"].to_numpy(dtype=float)
        stats["yPlus_min"] = float(np.nanmin(yplus_vals))
        stats["yPlus_max"] = float(np.nanmax(yplus_vals))
        stats["yPlus_mean"] = float(np.nanmean(yplus_vals))

    if "x" in merged.columns:
        if nu is not None and nu > 0 and u_inf is not None and u_inf > 0:
            merged["Re_x"] = (u_inf * merged["x"]) / nu
        merged = merged.sort_values("x", kind="mergesort").reset_index(drop=True)

    merged["time"] = time_label
    return merged, stats, time_label


def _read_coefficient_dat(dat_path: Path) -> pd.DataFrame:
    """Read a single OpenFOAM `coefficient.dat` file into a DataFrame."""
    header_tokens: list[str] | None = None
    rows: list[list[float]] = []

    for raw_line in dat_path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            tokens = stripped.lstrip("#").strip().split()
            if tokens and tokens[0].lower() == "time":
                header_tokens = tokens
            continue
        try:
            rows.append([float(tok) for tok in stripped.split()])
        except ValueError:
            continue

    if not rows:
        return pd.DataFrame()

    ncols = len(rows[0])
    valid_rows = [r for r in rows if len(r) == ncols]
    if header_tokens and len(header_tokens) == ncols:
        columns = header_tokens
    else:
        base = ["Time", "Cd"]
        columns = base[:ncols] + [f"col_{idx}" for idx in range(len(base), ncols)]

    return pd.DataFrame(valid_rows, columns=columns)


def parse_force_coeffs_history(run_dir: Path) -> pd.DataFrame:
    """Load and merge all `postProcessing/forceCoeffs1/*/coefficient.dat` files in numeric time order."""
    fc_root = Path(run_dir) / "postProcessing" / "forceCoeffs1"
    if not fc_root.is_dir():
        return pd.DataFrame()

    dat_files = sorted(
        fc_root.rglob("coefficient.dat"),
        key=lambda p: _time_sort_key(p, fc_root),
    )
    if not dat_files:
        return pd.DataFrame()

    frames = [df for dat_file in dat_files if not (df := _read_coefficient_dat(dat_file)).empty]
    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    if "Time" in combined.columns:
        combined["Time"] = pd.to_numeric(combined["Time"], errors="coerce")
        combined = (
            combined.dropna(subset=["Time"])
            .drop_duplicates(subset=["Time"], keep="last")
            .sort_values("Time", kind="mergesort")
            .reset_index(drop=True)
        )
    return combined


def parse_latest_cd(run_dir: Path) -> float | None:
    """Read the final `Cd` value from `postProcessing/forceCoeffs1/*/coefficient.dat`."""
    hist_df = parse_force_coeffs_history(run_dir)
    if hist_df.empty or "Cd" not in hist_df.columns:
        return None
    valid_cd = pd.to_numeric(hist_df["Cd"], errors="coerce").dropna()
    return float(valid_cd.iloc[-1]) if not valid_cd.empty else None


class PostProcessor:
    """Post-process simulation runs, mesh metrics, and study summary tables."""

    def __init__(
        self,
        q_inf: float | None = None,
        u_inf: float = DEFAULT_U_INF,
        rho_inf: float = DEFAULT_RHO_INF,
        cf_target_x: float = DEFAULT_CF_TARGET_X,
        output_subdir: str = "post_processed",
    ) -> None:
        self.u_inf = float(u_inf)
        self.rho_inf = float(rho_inf)
        self.q_inf = (
            float(q_inf)
            if q_inf is not None
            else 0.5 * self.rho_inf * (self.u_inf**2)
        )
        self.cf_target_x = float(cf_target_x)
        self.output_subdir = output_subdir

    def process_run(
        self,
        case_dir: Path,
        config: RunConfig | None = None,
        save_csv: bool = True,
    ) -> RunPostProcessData:
        """Extract enriched profile, wall, force history, and mesh data for a single run."""
        case_dir = Path(case_dir).resolve()
        if not case_dir.is_dir():
            raise FileNotFoundError(f"Run directory not found: {case_dir}")

        meta_path = case_dir / METADATA_FILENAME
        meta: dict[str, Any] = (
            json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.is_file()
            else {}
        )

        run_name = config.run_name if config else str(meta.get("run_name") or case_dir.name)
        base_case = config.base_case if config else str(meta.get("base_case") or "")
        nasa_level = config.nasa_level if config else meta.get("nasa_level")
        target_yplus = config.target_yplus if config else meta.get("target_yplus")
        label = config.label if config else str(meta.get("label") or run_name)
        n_procs = config.n_procs if config else int(meta.get("n_procs") or 1)

        nu = read_kinematic_viscosity(case_dir)
        mesh_metrics = parse_check_mesh(case_dir / "log.checkMesh")
        profiles_df, dict_time = parse_sample_dict(case_dir)
        wall_df, wall_stats, wall_time = parse_sample_wall(
            case_dir,
            q_inf=self.q_inf,
            nu=nu,
            u_inf=self.u_inf,
        )

        # Enrich boundary-layer profiles per station using local wall shear stress
        if not profiles_df.empty:
            enriched_groups: list[pd.DataFrame] = []
            for _, sdf in profiles_df.groupby("station", sort=False):
                x_pos = (
                    float(sdf["x_pos"].iloc[0])
                    if "x_pos" in sdf.columns and pd.notna(sdf["x_pos"].iloc[0])
                    else None
                )
                enriched_groups.append(
                    enrich_profile_df(
                        sdf,
                        wall_df=wall_df,
                        x_pos=x_pos,
                        nu=nu,
                        u_inf=self.u_inf,
                        q_inf=self.q_inf,
                    )
                )
            profiles_df = pd.concat(enriched_groups, ignore_index=True)

        history_df = parse_force_coeffs_history(case_dir)
        if not history_df.empty and "Cd" in history_df.columns:
            valid_cd = pd.to_numeric(history_df["Cd"], errors="coerce").dropna()
            cd_val = float(valid_cd.iloc[-1]) if not valid_cd.empty else None
        else:
            cd_val = None

        cf_at_x = interpolate_at_x(wall_df, "Cf", target_x=self.cf_target_x)

        if save_csv:
            out_dir = case_dir / self.output_subdir
            out_dir.mkdir(parents=True, exist_ok=True)
            if not profiles_df.empty:
                profiles_df.to_csv(out_dir / "profiles.csv", index=False)
            if not wall_df.empty:
                wall_df.to_csv(out_dir / "wall.csv", index=False)
            if not history_df.empty:
                history_df.to_csv(out_dir / "history.csv", index=False)

        summary: dict[str, Any] = {
            "run_name": run_name,
            "label": label,
            "base_case": base_case,
            "nasa_level": nasa_level,
            "target_yplus": target_yplus,
            "n_procs": n_procs,
            "n_cells": mesh_metrics.n_cells,
            "h_norm": mesh_metrics.h_norm,
            "h_sq": mesh_metrics.h_sq,
            "mesh_ok": mesh_metrics.mesh_ok,
            "u_inf": self.u_inf,
            "rho_inf": self.rho_inf,
            "q_inf": self.q_inf,
            "nu": nu,
            "cf_target_x": self.cf_target_x,
            "sample_dict_time": dict_time,
            "sample_wall_time": wall_time,
            "Cd": cd_val,
            "Cf_at_x": cf_at_x,
            **wall_stats,
            "elapsed_seconds": meta.get("elapsed_seconds"),
        }

        return RunPostProcessData(
            run_name=run_name,
            case_dir=case_dir,
            summary=summary,
            profiles_df=profiles_df,
            wall_df=wall_df,
            history_df=history_df,
        )

    def process_study(
        self,
        study_dir: Path,
        config_filename: str = "study_config.csv",
        only_enabled: bool = True,
        save_csv: bool = True,
    ) -> tuple[dict[str, RunPostProcessData], pd.DataFrame]:
        """Process all runs in a study directory and write `summary.csv`."""
        study_dir = Path(study_dir).resolve()
        configs = load_study_config(study_dir / config_filename)
        selected = [cfg for cfg in configs if cfg.enabled] if only_enabled else configs
        runs_dir = study_dir / "runs"

        results: dict[str, RunPostProcessData] = {}
        summary_rows: list[dict[str, Any]] = []

        for cfg in selected:
            case_dir = runs_dir / cfg.run_name
            if not case_dir.is_dir():
                logger.warning(
                    "Skipping run '%s': directory %s does not exist.",
                    cfg.run_name,
                    case_dir,
                )
                continue

            run_data = self.process_run(case_dir=case_dir, config=cfg, save_csv=save_csv)
            results[cfg.run_name] = run_data
            summary_rows.append(run_data.summary)

        summary_df = pd.DataFrame(summary_rows)
        if save_csv and not summary_df.empty:
            summary_path = study_dir / "summary.csv"
            summary_df.to_csv(summary_path, index=False)
            logger.info("Wrote study summary to %s", summary_path)

        return results, summary_df  