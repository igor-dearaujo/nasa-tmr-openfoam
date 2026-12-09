# This file must contain functions that:
#   - Go trhough the run directories of a study, reads the postProcessing/ subdirectory:
#   - from sampleDict/500/ gets the informations of T_nuTilda_nut_p_U based on the 
#     profile .xy files (reference position in file name)
#   - from sampleWall/500/ gets the informations of pressure, wallShearStress and yPlus
#     in the file based on the individual files
#
# After that it will save information in a good data file format (ex: csv) in the run directory
# and return pandas datasets to make them easy to plot

"""Post-processing utilities for extracting OpenFOAM run, wall, profile, and mesh data."""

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

from .case_workflow import METADATA_FILENAME, RunConfig, load_study_config
from .mesh_manager import MeshManager

logger = logging.getLogger(__name__)

# Default NASA TMR 2DZP freestream conditions (M_inf = 0.2, Re_L = 5e6 on L = 1 m)
DEFAULT_RHO_INF = 1.176592
DEFAULT_U_INF = 69.4448
DEFAULT_Q_INF = 0.5 * DEFAULT_RHO_INF * (DEFAULT_U_INF**2)

KNOWN_VECTOR_FIELDS = {"U", "wallShearStress", "vorticity"}


@dataclass
class MeshMetrics:
    """Mesh size and quality metadata extracted from `log.checkMesh`."""

    mesh_id: str
    n_cells: int | None = None
    n_points: int | None = None
    n_faces: int | None = None
    h_norm: float | None = None
    mesh_ok: bool = False
    log_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mesh_id": self.mesh_id,
            "n_cells": self.n_cells,
            "n_points": self.n_points,
            "n_faces": self.n_faces,
            "h_norm": self.h_norm,
            "mesh_ok": self.mesh_ok,
        }


@dataclass
class RunPostProcessData:
    """All post-processed tables and summary metrics for a single simulation run."""

    run_name: str
    case_dir: Path
    summary: dict[str, Any]
    profiles_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    wall_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    force_coeffs_df: pd.DataFrame = field(default_factory=pd.DataFrame)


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


def parse_check_mesh(log_path: Path, mesh_id: str | None = None) -> MeshMetrics:
    """Parse cell/point/face counts and compute characteristic grid size h = 1/sqrt(N_cells)."""
    log_path = Path(log_path)
    resolved_id = mesh_id or log_path.parent.parent.name
    metrics = MeshMetrics(mesh_id=resolved_id, log_path=log_path)

    if not log_path.is_file():
        logger.warning("checkMesh log not found: %s", log_path)
        return metrics

    text = log_path.read_text(encoding="utf-8", errors="replace")

    patterns = {
        "n_points": r"(?m)^\s*points:\s+(\d+)\b",
        "n_faces": r"(?m)^\s*faces:\s+(\d+)\b",
        "n_cells": r"(?m)^\s*cells:\s+(\d+)\b",
    }
    for attr, pat in patterns.items():
        match = re.search(pat, text)
        if match:
            setattr(metrics, attr, int(match.group(1)))

    if metrics.n_cells and metrics.n_cells > 0:
        metrics.h_norm = 1.0 / math.sqrt(float(metrics.n_cells))

    metrics.mesh_ok = bool(re.search(r"(?m)^\s*Mesh OK\.?\s*$", text))
    return metrics


def _infer_station_from_stem(stem: str) -> tuple[str, float | None]:
    """Extract station identifier and numeric x coordinate from a sample set stem.

    Examples:
        `profile_x097_U` -> `("x097", 0.97)`
        `profile_x190_nut` -> `("x190", 1.90)`
    """
    match = re.search(r"(?:^|_)(x(\d+))(?:_|$)", stem)
    if not match:
        return stem, None

    station_label = match.group(1)
    digits = match.group(2)
    try:
        # e.g. "097" -> 0.97, "190" -> 1.90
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

    # 1. Tenta cabeçalho do próprio arquivo (exato ou expandindo vetores)
    if header_tokens and header_tokens[0].lower() in {"x", "y", "z", "coord", "distance"}:
        if len(header_tokens) == ncols:
            col_names = header_tokens[1:]
        else:
            expanded = _expand_field_columns(header_tokens[1:])
            if len(expanded) == ncols - 1:
                col_names = expanded

    # 2. Tenta os tokens do nome do arquivo (ex: nut_p_U -> nut, p, U_x, U_y, U_z)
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

    # Calcula magnitude para qualquer campo vetorial presente
    for vec in KNOWN_VECTOR_FIELDS | ({field_name} if ncols == 4 and len(field_tokens) == 1 else set()):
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

        key = f"{parsed['station'].iloc[0]}|{parsed['source_file'].iloc[0]}"
        station_name = str(parsed["station"].iloc[0])
        x_val = parsed["x_pos"].iloc[0]

        drop_cols = {"station", "x_pos", "source_file"}
        value_cols = [c for c in parsed.columns if c not in drop_cols]

        if station_name not in station_frames:
            base_df = parsed[["coord"]].copy()
            base_df["station"] = station_name
            base_df["x_pos"] = x_val
            for col in value_cols:
                if col != "coord":
                    base_df[col] = parsed[col].to_numpy()
            station_frames[station_name] = base_df
        else:
            existing = station_frames[station_name]
            for col in value_cols:
                if col == "coord":
                    continue
                if len(parsed) == len(existing):
                    existing[col] = parsed[col].to_numpy()
                else:
                    logger.debug(
                        "Length mismatch merging %s (%s); keeping standalone rows.",
                        key,
                        col,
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
            # OpenFOAM raw surface files often include a header line starting with `# x y z ...`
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

    # Strip trailing surface name suffix if present (e.g. `wallShearStress_plate_wall`)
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
        value_cols = [
            c for c in df.columns if c not in set(coord_cols) | {"source_file"}
        ]

        if merged is None:
            merged = df[coord_cols + value_cols].copy()
        elif len(df) == len(merged):
            for col in value_cols:
                if col not in merged.columns:
                    merged[col] = df[col].to_numpy()
        else:
            merged = pd.concat([merged, df], ignore_index=True)

    if merged is None or merged.empty:
        return pd.DataFrame(), stats, time_label

    # OpenFOAM wallShearStress is stress exerted by wall on fluid; Cf along +x is -tau_wx / q_inf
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
        merged = merged.sort_values("x", kind="mergesort").reset_index(drop=True)

    merged["time"] = time_label
    return merged, stats, time_label


def parse_latest_cd(run_dir: Path) -> float | None:
    """Read the final `Cd` value from `postProcessing/forceCoeffs1/*/coefficient.dat`."""
    fc_root = Path(run_dir) / "postProcessing" / "forceCoeffs1"
    if not fc_root.is_dir():
        return None

    dat_files = sorted(fc_root.rglob("coefficient.dat"))
    if not dat_files:
        return None

    last_cd: float | None = None
    for dat_file in dat_files:
        for line in dat_file.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            # Standard OpenFOAM coefficient.dat columns: Time Cd Cd(f) Cd(r) Cl ...
            if len(parts) >= 2:
                try:
                    last_cd = float(parts[1])
                except ValueError:
                    continue
    return last_cd


class PostProcessor:
    """Post-process simulation runs, mesh metrics, and study summary tables."""

    def __init__(
        self,
        meshes_dir: Path,
        q_inf: float = DEFAULT_Q_INF,
        output_subdir: str = "post_processed",
    ) -> None:
        self.mesh_manager = MeshManager(meshes_dir=meshes_dir)
        self.q_inf = float(q_inf)
        self.output_subdir = output_subdir

    def get_mesh_metrics(self, mesh_filename: str) -> MeshMetrics:
        """Return mesh metrics from `meshes/converted/<mesh_id>/logs/log.checkMesh`."""
        mesh_id = self.mesh_manager.get_mesh_id(mesh_filename)
        check_log = self.mesh_manager.converted_dir / mesh_id / "logs" / "log.checkMesh"
        return parse_check_mesh(check_log, mesh_id=mesh_id)

    def process_run(
        self,
        case_dir: Path,
        config: RunConfig | None = None,
        save_csv: bool = True,
    ) -> RunPostProcessData:
        """Extract profile, wall, force, and mesh data for a single run directory."""
        case_dir = Path(case_dir).resolve()
        if not case_dir.is_dir():
            raise FileNotFoundError(f"Run directory not found: {case_dir}")

        meta_path = case_dir / METADATA_FILENAME
        meta: dict[str, Any] = {}
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

        run_name = config.run_name if config else str(meta.get("run_name") or case_dir.name)
        mesh_name = config.mesh if config else str(meta.get("mesh") or "")
        base_case = config.base_case if config else str(meta.get("base_case") or "")
        label = config.label if config else str(meta.get("label") or run_name)
        n_procs = config.n_procs if config else int(meta.get("n_procs") or 1)

        mesh_metrics = (
            self.get_mesh_metrics(mesh_name)
            if mesh_name
            else MeshMetrics(mesh_id="unknown")
        )

        profiles_df, dict_time = parse_sample_dict(case_dir)
        wall_df, wall_stats, wall_time = parse_sample_wall(case_dir, q_inf=self.q_inf)
        cd_val = parse_latest_cd(case_dir)

        if save_csv:
            out_dir = case_dir / self.output_subdir
            out_dir.mkdir(parents=True, exist_ok=True)
            if not profiles_df.empty:
                profiles_df.to_csv(out_dir / "profiles.csv", index=False)
            if not wall_df.empty:
                wall_df.to_csv(out_dir / "wall.csv", index=False)

        summary: dict[str, Any] = {
            "run_name": run_name,
            "label": label,
            "base_case": base_case,
            "mesh": mesh_name,
            "n_procs": n_procs,
            "n_cells": mesh_metrics.n_cells,
            "h_norm": mesh_metrics.h_norm,
            "mesh_ok": mesh_metrics.mesh_ok,
            "sample_dict_time": dict_time,
            "sample_wall_time": wall_time,
            "Cd": cd_val,
            **wall_stats,
            "elapsed_seconds": meta.get("elapsed_seconds"),
        }

        return RunPostProcessData(
            run_name=run_name,
            case_dir=case_dir,
            summary=summary,
            profiles_df=profiles_df,
            wall_df=wall_df,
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
        csv_path = study_dir / config_filename
        runs_dir = study_dir / "runs"

        configs = load_study_config(csv_path)
        selected = [cfg for cfg in configs if cfg.enabled] if only_enabled else configs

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