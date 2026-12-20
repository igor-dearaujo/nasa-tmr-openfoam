"""Plotting utilities for 2DZP flat plate studies and NASA TMR reference data."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PyFoam.RunDictionary.ParsedParameterFile import ParsedParameterFile

from .post_processor import DEFAULT_RHO_INF, DEFAULT_U_INF, RunPostProcessData

logger = logging.getLogger(__name__)


def _parse_numeric_blocks(dat_path: Path) -> list[tuple[str, pd.DataFrame]]:
    """Parse NASA/Tecplot `.dat` files (single or multi-zone) into numeric DataFrames."""
    if not dat_path.is_file():
        return []

    blocks: list[tuple[str, pd.DataFrame]] = []
    zone_title = dat_path.stem
    headers: list[str] = []
    rows: list[list[float]] = []

    def _flush() -> None:
        nonlocal rows
        if not rows:
            return
        arr = np.asarray(rows, dtype=float)
        ncols = arr.shape[1]
        if len(headers) == ncols:
            cols = headers
        else:
            cols = [f"col_{i}" for i in range(ncols)]
        df = pd.DataFrame(arr, columns=cols)
        idx = len(blocks) + 1
        label = f"{zone_title} (zone {idx})" if idx > 1 else zone_title
        blocks.append((label, df))
        rows = []

    for raw_line in dat_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue

        low = line.lower()
        if low.startswith("variables"):
            quoted = re.findall(r'"([^"]+)"', line)
            if quoted:
                headers = [re.sub(r"\W+", "_", q).strip("_") for q in quoted]
            continue

        if low.startswith("zone"):
            _flush()
            m = re.search(r'(?:title|t)\s*=\s*"([^"]+)"', line, re.IGNORECASE)
            if m:
                zone_title = m.group(1).strip()
            else:
                quoted = re.findall(r'"([^"]+)"', line)
                if quoted:
                    zone_title = quoted[0].strip()
            continue

        if line.startswith("#") or re.match(r"^[A-Za-z_]", line):
            continue

        tokens = re.findall(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", line)
        if len(tokens) >= 2:
            try:
                rows.append([float(t) for t in tokens])
            except ValueError:
                continue

    _flush()
    return blocks


def _load_force_coeffs_history(case_dir: Path) -> pd.DataFrame:
    """Load iteration history from any forceCoeffs `.dat` inside `case_dir/postProcessing`."""
    post_dir = Path(case_dir) / "postProcessing"
    if not post_dir.is_dir():
        return pd.DataFrame()

    func_dir: Path | None = None
    for candidate in sorted(post_dir.iterdir()):
        if not candidate.is_dir():
            continue
        if any(candidate.glob("*/coefficient.dat")) or any(candidate.glob("*/forceCoeffs.dat")):
            func_dir = candidate
            break

    if func_dir is None:
        return pd.DataFrame()

    time_dirs: list[tuple[float, Path]] = []
    for sub in func_dir.iterdir():
        if sub.is_dir():
            try:
                time_dirs.append((float(sub.name), sub))
            except ValueError:
                continue
    time_dirs.sort(key=lambda item: item[0])

    frames: list[pd.DataFrame] = []
    for _, tdir in time_dirs:
        dat_file = next(
            (
                tdir / fname
                for fname in ("coefficient.dat", "forceCoeffs.dat")
                if (tdir / fname).is_file()
            ),
            None,
        )
        if dat_file is None:
            continue

        columns: list[str] | None = None
        rows: list[list[float]] = []
        for raw_line in dat_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                tokens = line.lstrip("#").split()
                if tokens and tokens[0].lower() == "time":
                    columns = tokens
                continue
            parts = line.split()
            try:
                rows.append([float(p) for p in parts])
            except ValueError:
                continue

        if not rows:
            continue
        ncols = len(rows[0])
        if not columns or len(columns) != ncols:
            columns = ["Time"] + [f"col_{i}" for i in range(1, ncols)]
        frames.append(pd.DataFrame(rows, columns=columns))

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates(subset=["Time"], keep="last").sort_values("Time").reset_index(drop=True)


class StudyPlotter:
    """Generate convergence, wall, and boundary-layer plots for 2DZP studies."""

    def __init__(
        self,
        nasa_ref_dir: Path | None = Path("resources/nasa_ref"),
        include_nasa: bool = True,
        u_inf: float = DEFAULT_U_INF,
        rho_inf: float = DEFAULT_RHO_INF,
        mu_ref: float = 1.388e-05,
        cf_target_x: float = 0.97008,
    ) -> None:
        self.nasa_ref_dir = Path(nasa_ref_dir) if nasa_ref_dir else None
        self.include_nasa = include_nasa
        self.u_inf = float(u_inf)
        self.rho_inf = float(rho_inf)
        self.mu_ref = float(mu_ref)
        self.cf_target_x = float(cf_target_x)

    def _load_nasa(self, filename: str) -> list[tuple[str, pd.DataFrame]]:
        if not self.include_nasa or self.nasa_ref_dir is None:
            return []
        path = self.nasa_ref_dir / filename
        if not path.is_file():
            logger.debug("NASA reference file not present: %s", path)
            return []
        return _parse_numeric_blocks(path)

    @staticmethod
    def _resolve_nasa_convergence_cols(ndf: pd.DataFrame) -> tuple[int, int]:
        """Return (h_col_idx, y_col_idx) for NASA convergence `.dat` tables."""
        ncols = ndf.shape[1]
        if ncols == 2:
            return 0, 1

        cols_lower = [str(c).lower() for c in ndf.columns]

        h_idx: int | None = None
        for idx, col in enumerate(cols_lower):
            if "sqrt" in col or col in {"h", "h_norm"}:
                h_idx = idx
                break
        if h_idx is None:
            h_idx = 2 if ncols >= 4 else 0

        y_idx = h_idx + 1 if h_idx + 1 < ncols else ncols - 1
        return h_idx, y_idx

    @staticmethod
    def _resolve_nasa_profile_cols(ndf: pd.DataFrame) -> tuple[int, int]:
        """Return (val_col_idx, y_col_idx) for NASA boundary-layer profile `.dat` tables."""
        ncols = ndf.shape[1]
        if ncols == 2:
            return 1, 0

        cols_lower = [str(c).lower() for c in ndf.columns]
        y_idx = next((i for i, c in enumerate(cols_lower) if c in {"y", "z"}), None)
        val_idx = next(
            (i for i, c in enumerate(cols_lower) if "mut" in c or "nu" in c),
            None,
        )

        if y_idx is None:
            y_idx = 1 if ncols >= 3 else 0
        if val_idx is None or val_idx == y_idx:
            val_idx = ncols - 1

        return val_idx, y_idx

    @classmethod
    def _filter_nasa_grid_points(
        cls,
        ndf: pd.DataFrame,
        target_hs: list[float],
        rtol: float = 0.10,
    ) -> tuple[pd.Series, pd.Series]:
        """Filter NASA convergence points matching simulated `h = (1/N)^0.5` levels."""
        if ndf.empty or ndf.shape[1] < 2 or not target_hs:
            empty = pd.Series(dtype=float)
            return empty, empty

        h_col, y_col = cls._resolve_nasa_convergence_cols(ndf)
        nasa_h = ndf.iloc[:, h_col].to_numpy(dtype=float)
        if nasa_h.size == 0:
            empty = pd.Series(dtype=float)
            return empty, empty

        selected_indices: set[int] = set()
        for h_sim in target_hs:
            if not np.isfinite(h_sim):
                continue
            diffs = np.abs(nasa_h - h_sim)
            nearest_idx = int(np.argmin(diffs))
            if diffs[nearest_idx] <= rtol * max(abs(h_sim), 1e-12):
                selected_indices.add(nearest_idx)

        if not selected_indices:
            empty = pd.Series(dtype=float)
            return empty, empty

        filtered = ndf.iloc[sorted(selected_indices)].sort_values(
            by=ndf.columns[h_col], ascending=False
        )
        return filtered.iloc[:, h_col], filtered.iloc[:, y_col]

    def _interpolate_cf_at_target(self, wall_df: pd.DataFrame) -> float | None:
        """Interpolate skin friction coefficient `Cf` at `self.cf_target_x`."""
        if wall_df.empty or not {"x", "Cf"}.issubset(wall_df.columns):
            return None

        clean = wall_df[["x", "Cf"]].dropna().sort_values("x", kind="mergesort")
        if len(clean) < 2:
            return None

        x_vals = clean["x"].to_numpy(dtype=float)
        cf_vals = clean["Cf"].to_numpy(dtype=float)

        unique_x, unique_idx = np.unique(x_vals, return_index=True)
        if len(unique_x) < 2:
            return None
        unique_cf = cf_vals[unique_idx]

        if not (unique_x[0] <= self.cf_target_x <= unique_x[-1]):
            logger.debug(
                "Target x=%.5f outside wall x range [%.5f, %.5f]; skipping Cf interpolation.",
                self.cf_target_x,
                unique_x[0],
                unique_x[-1],
            )
            return None

        return float(np.interp(self.cf_target_x, unique_x, unique_cf))

    def plot_study(
        self,
        results: dict[str, RunPostProcessData],
        summary_df: pd.DataFrame,
        output_dir: Path,
    ) -> list[Path]:
        """Generate study plots and return created file paths."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        generated: list[Path] = []

        if summary_df is None or summary_df.empty:
            logger.warning("Empty summary_df; skipping plots.")
            return generated

        p_cd = self._plot_cd_convergence(summary_df, out_dir)
        if p_cd:
            generated.append(p_cd)

        p_cf_x097 = self._plot_cf_at_x_convergence(results, summary_df, out_dir)
        if p_cf_x097:
            generated.append(p_cf_x097)

        p_cf_plate = self._plot_cf_along_plate(results, out_dir)
        if p_cf_plate:
            generated.append(p_cf_plate)

        generated.extend(self._plot_profiles(results, out_dir))

        p_uplus = self.plot_uplus_vs_yplus(results, positions=[0.97], out_dir=out_dir, rho=1.0)
        if p_uplus:
            generated.append(p_uplus)

        return generated

    def _plot_cd_convergence(
        self,
        summary_df: pd.DataFrame,
        out_dir: Path,
    ) -> Path | None:
        """Plot total drag coefficient Cd vs h = 1/sqrt(N)."""
        df = summary_df.dropna(subset=["h_norm", "Cd"]).sort_values("h_norm", ascending=False)
        fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=150)
        plotted = False
        target_hs: list[float] = []

        if not df.empty:
            target_hs = df["h_norm"].astype(float).tolist()
            for base_case, grp in df.groupby("base_case", sort=False):
                ax.plot(
                    grp["h_norm"],
                    grp["Cd"],
                    marker="o",
                    linewidth=1.8,
                    label=f"OpenFOAM ({base_case})",
                )
                plotted = True

        for zone_label, ndf in self._load_nasa("drag_convergence.dat"):
            nasa_h, nasa_cd = self._filter_nasa_grid_points(ndf, target_hs)
            if not nasa_h.empty:
                ax.plot(
                    nasa_h,
                    nasa_cd,
                    linestyle="--",
                    marker="s",
                    markersize=4,
                    alpha=0.85,
                    label=f"NASA: {zone_label}",
                )
                plotted = True

        if not plotted:
            plt.close(fig)
            return None

        ax.set_xlim(left=0.0)
        ax.set_xlabel(r"$h = (1/N)^{1/2}$")
        ax.set_ylabel(r"$C_D$")
        ax.set_ylim(bottom= 0.0026, top= 0.003)
        ax.set_title(r"Drag Coefficient Convergence ($M=0.2$, $Re_L=5\times 10^6$)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8)
        fig.tight_layout()

        out_path = out_dir / "cd_convergence.png"
        fig.savefig(out_path)
        plt.close(fig)
        logger.info("Saved plot: %s", out_path)
        return out_path

    def _plot_cf_at_x_convergence(
        self,
        results: dict[str, RunPostProcessData],
        summary_df: pd.DataFrame,
        out_dir: Path,
    ) -> Path | None:
        """Plot interpolated Cf at `self.cf_target_x` (default 0.97008) vs h = 1/sqrt(N)."""
        summary_lookup = (
            summary_df.set_index("run_name")
            if "run_name" in summary_df.columns
            else pd.DataFrame()
        )
        grouped_points: dict[str, list[tuple[float, float]]] = {}

        for run_name, data in results.items():
            cf_val = self._interpolate_cf_at_target(data.wall_df)
            if cf_val is None:
                continue

            h_val = data.summary.get("h_norm")
            base_case = str(data.summary.get("base_case") or "OpenFOAM")

            if (
                (h_val is None or pd.isna(h_val))
                and not summary_lookup.empty
                and run_name in summary_lookup.index
            ):
                row = summary_lookup.loc[run_name]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                h_val = row.get("h_norm")
                base_case = str(row.get("base_case") or base_case)

            if h_val is None or pd.isna(h_val):
                continue

            grouped_points.setdefault(base_case, []).append((float(h_val), cf_val))

        fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=150)
        plotted = False
        target_hs = [h for pts in grouped_points.values() for h, _ in pts]

        for base_case, pts in grouped_points.items():
            pts_sorted = sorted(pts, key=lambda item: item[0], reverse=True)
            hs = [p[0] for p in pts_sorted]
            cfs = [p[1] for p in pts_sorted]
            ax.plot(
                hs,
                cfs,
                marker="o",
                linewidth=1.8,
                label=f"OpenFOAM ({base_case})",
            )
            plotted = True

        for zone_label, ndf in self._load_nasa("cf_convergence.dat"):
            nasa_h, nasa_cf = self._filter_nasa_grid_points(ndf, target_hs)
            if not nasa_h.empty:
                ax.plot(
                    nasa_h,
                    nasa_cf,
                    linestyle="--",
                    marker="^",
                    markersize=4,
                    alpha=0.85,
                    label=f"NASA: {zone_label}",
                )
                plotted = True

        if not plotted:
            plt.close(fig)
            return None

        ax.set_xlim(left=0.0)
        ax.set_ylim(bottom= 0.0025, top= 0.0028)
        ax.set_xlabel(r"$h = (1/N)^{1/2}$")
        ax.set_ylabel(rf"$C_f$ at $x = {self.cf_target_x:.5f}$")
        ax.set_title(rf"Skin Friction Convergence at $x = {self.cf_target_x:.5f}$")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8)
        fig.tight_layout()

        out_path = out_dir / "cf_x097_convergence.png"
        fig.savefig(out_path)
        plt.close(fig)
        logger.info("Saved plot: %s", out_path)
        return out_path

    def _plot_cf_along_plate(
        self,
        results: dict[str, RunPostProcessData],
        out_dir: Path,
    ) -> Path | None:
        """Plot Cf along plate x in [0, 2] with optional NASA `cf_plate.dat`."""
        fig, ax = plt.subplots(figsize=(7.4, 4.8), dpi=150)
        plotted = False

        for run_name, data in results.items():
            wdf = data.wall_df
            if wdf.empty or "x" not in wdf.columns or "Cf" not in wdf.columns:
                continue
            plate_df = wdf[(wdf["x"] >= 0.0) & (wdf["x"] <= 2.0)]
            if plate_df.empty:
                continue
            label = str(data.summary.get("label") or run_name)
            ax.plot(plate_df["x"], plate_df["Cf"], linewidth=1.6, label=label)
            plotted = True

        for zone_label, ndf in self._load_nasa("cf_plate.dat"):
            if ndf.shape[1] >= 2:
                ax.plot(
                    ndf.iloc[:, 0],
                    ndf.iloc[:, 1],
                    linestyle="--",
                    alpha=0.85,
                    label=f"NASA: {zone_label}",
                )
                plotted = True

        if not plotted:
            plt.close(fig)
            return None

        ax.set_xlim(0.0, 2.0)
        ax.set_ylim(0.002, 0.006)
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$C_f$")
        ax.set_title(r"Surface Skin Friction Coefficient Along Plate")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8)
        fig.tight_layout()

        out_path = out_dir / "cf_plate.png"
        fig.savefig(out_path)
        plt.close(fig)
        logger.info("Saved plot: %s", out_path)
        return out_path

    def _plot_profiles(
        self,
        results: dict[str, RunPostProcessData],
        out_dir: Path,
    ) -> list[Path]:
        """Plot u / U_inf vs z and mu_t / mu_ref vs z at sampled stations."""
        saved: list[Path] = []
        stations: set[str] = set()
        for data in results.values():
            if not data.profiles_df.empty and "station" in data.profiles_df.columns:
                stations.update(data.profiles_df["station"].dropna().astype(str).unique())

        for station in sorted(stations):
            fig_u, ax_u = plt.subplots(figsize=(7.0, 4.8), dpi=150)
            has_u = False

            for run_name, data in results.items():
                pdf = data.profiles_df
                if pdf.empty:
                    continue
                sub = pdf[pdf["station"] == station]
                if sub.empty or "coord" not in sub.columns or "U_x" not in sub.columns:
                    continue
                label = str(data.summary.get("label") or run_name)
                ax_u.plot(sub["U_x"] / self.u_inf, sub["coord"], linewidth=1.6, label=label)
                has_u = True

            if has_u:
                ax_u.set_xlabel(r"$u / U_{\infty}$")
                ax_u.set_ylabel(r"$z$")
                ax_u.set_title(f"Velocity Profile ({station})")
                ax_u.grid(True, linestyle=":", alpha=0.6)
                ax_u.legend(fontsize=8)
                fig_u.tight_layout()
                u_path = out_dir / f"velocity_{station}.png"
                fig_u.savefig(u_path)
                saved.append(u_path)
                logger.info("Saved plot: %s", u_path)
            plt.close(fig_u)

            fig_m, ax_m = plt.subplots(figsize=(7.0, 4.8), dpi=150)
            has_m = False

            for run_name, data in results.items():
                pdf = data.profiles_df
                if pdf.empty:
                    continue
                sub = pdf[pdf["station"] == station]
                if sub.empty or "coord" not in sub.columns:
                    continue
                if "nut" in sub.columns:
                    mut_ratio = (self.rho_inf * sub["nut"]) / self.mu_ref
                elif "nuTilda" in sub.columns:
                    mut_ratio = (self.rho_inf * sub["nuTilda"]) / self.mu_ref
                else:
                    continue
                label = str(data.summary.get("label") or run_name)
                ax_m.plot(mut_ratio, sub["coord"], linewidth=1.6, label=label)
                has_m = True

            if station == "x097":
                for zone_label, ndf in self._load_nasa("mut_0.97.dat"):
                    if ndf.shape[1] >= 2:
                        val_col, y_col = self._resolve_nasa_profile_cols(ndf)
                        ax_m.plot(
                            ndf.iloc[:, val_col],
                            ndf.iloc[:, y_col],
                            linestyle="--",
                            alpha=0.85,
                            label=f"NASA: {zone_label}",
                        )
                        has_m = True

            if has_m:
                if station == "x097":
                    ax_m.set_ylim(0.0, 0.025)
                ax_m.set_xlabel(r"$\mu_t / \mu_{\mathrm{ref}}$")
                ax_m.set_ylabel(r"$z$")
                ax_m.set_title(f"Eddy Viscosity Profile ({station})")
                ax_m.grid(True, linestyle=":", alpha=0.6)
                ax_m.legend(fontsize=8)
                fig_m.tight_layout()
                m_path = out_dir / f"eddy_viscosity_{station}.png"
                fig_m.savefig(m_path)
                saved.append(m_path)
                logger.info("Saved plot: %s", m_path)
            plt.close(fig_m)

        return saved

    def plot_run_qoi_history(
        self,
        case_dir: Path,
        qois: tuple[str, ...] = ("Cd",),
        tol_line: float | None = 1e-6,
    ) -> list[Path]:
        """Generate per-run QoI evolution plots directly inside `case_dir`."""
        case_dir = Path(case_dir)
        hdf = _load_force_coeffs_history(case_dir)
        if hdf.empty or "Time" not in hdf.columns:
            logger.debug("No forceCoeffs history found in %s", case_dir)
            return []

        saved: list[Path] = []
        for col in qois:
            if col not in hdf.columns:
                logger.debug("Column '%s' not found in %s history.", col, case_dir.name)
                continue

            sub = hdf[["Time", col]].dropna().sort_values("Time")
            if len(sub) < 2:
                continue

            t = sub["Time"].to_numpy(dtype=float)
            val = sub[col].to_numpy(dtype=float)
            delta = np.abs(np.diff(val))
            delta = np.where(delta > 0.0, delta, np.nan)

            fig, (ax_val, ax_res) = plt.subplots(
                2,
                1,
                figsize=(7.4, 6.0),
                dpi=150,
                sharex=True,
                gridspec_kw={"height_ratios": [1.2, 1.0]},
            )

            ax_val.plot(t, val, linewidth=1.5, color="tab:blue", label=f"{col} (final = {val[-1]:.6g})")
            if len(val) >= 20:
                tail = val[int(0.2 * len(val)) :]
                vmin, vmax = float(np.nanmin(tail)), float(np.nanmax(tail))
                span = vmax - vmin
                pad = 0.15 * span if span > 0 else max(abs(vmax) * 0.05, 1e-6)
                ax_val.set_ylim(vmin - pad, vmax + pad)

            ax_val.set_ylabel(col)
            ax_val.set_title(f"{case_dir.name} — {col} Convergence History")
            ax_val.grid(True, linestyle=":", alpha=0.6)
            ax_val.legend(fontsize=8)

            ax_res.semilogy(t[1:], delta, linewidth=1.2, color="tab:orange", label=rf"$|\Delta {col}|$")
            if tol_line is not None:
                ax_res.axhline(
                    tol_line,
                    color="black",
                    linestyle=":",
                    linewidth=1.0,
                    label=f"tol = {tol_line:.0e}",
                )

            ax_res.set_xlabel("Iteration")
            ax_res.set_ylabel(rf"$|\Delta {col}|$")
            ax_res.grid(True, which="both", linestyle=":", alpha=0.5)
            ax_res.legend(fontsize=8)

            fig.tight_layout()
            out_path = case_dir / f"{col.lower()}_history.png"
            fig.savefig(out_path)
            plt.close(fig)
            logger.info("Saved run QoI plot: %s", out_path)
            saved.append(out_path)

        return saved

    @staticmethod
    def _read_kinematic_viscosity(case_dir: Path, default_nu: float = 1.388896e-5) -> float:
        """Read `nu` from `constant/transportProperties`, falling back to `default_nu`."""
        tp_file = case_dir / "constant" / "transportProperties"
        if tp_file.is_file():
            transport_props = ParsedParameterFile(str(tp_file))
            if "nu" in transport_props and transport_props["nu"] is not None:
                nu = transport_props["nu"]
                return float(nu.val if hasattr(nu, "val") else nu)

        return default_nu

    def plot_uplus_vs_yplus(
        self,
        results: dict[str, RunPostProcessData],
        positions: list[float],
        out_dir: Path,
        rho: float = 1.0,
        default_nu: float = 1.388896e-5,
    ) -> Path | None:
        """Plot u+ vs y+ (log scale) to verify boundary layer subregions at each x in `positions`."""
        fig, ax = plt.subplots(figsize=(7.4, 4.8), dpi=150)
        plotted = False

        yplus_visc = np.logspace(-1, np.log10(12.0), 100)
        ax.plot(yplus_visc, yplus_visc, "k--", lw=1.0, alpha=0.7, label=r"$u^+ = y^+$")

        kappa, B = 0.41, 5.0
        yplus_log = np.logspace(np.log10(10.0), 4.0, 200)
        ax.plot(
            yplus_log,
            (1.0 / kappa) * np.log(yplus_log) + B,
            "k:",
            lw=1.2,
            alpha=0.8,
            label=rf"$u^+ = \frac{{1}}{{{kappa}}}\ln(y^+) + {B}$",
        )

        for run_name, run_data in results.items():
            wall_df = run_data.wall_df
            profiles_df = run_data.profiles_df

            if wall_df.empty or profiles_df.empty:
                logger.warning("Skipping '%s' in u+ vs y+: missing wall or profile data.", run_name)
                continue
            if not {"x", "wallShearStress_x"}.issubset(wall_df.columns):
                logger.warning("Skipping '%s': wall_df missing x or wallShearStress_x.", run_name)
                continue
            if not {"coord", "x_pos", "U_x"}.issubset(profiles_df.columns):
                logger.warning("Skipping '%s': profiles_df missing coord, x_pos, or U_x.", run_name)
                continue

            nu = self._read_kinematic_viscosity(run_data.case_dir, default_nu=default_nu)

            wall_sorted = wall_df.sort_values("x")
            x_wall = wall_sorted["x"].to_numpy(dtype=float)
            wss_x = wall_sorted["wallShearStress_x"].to_numpy(dtype=float)

            run_label = str(run_data.summary.get("label") or run_name)

            for pos in positions:
                if not (x_wall[0] <= pos <= x_wall[-1]):
                    logger.warning(
                        "Position x=%.4g outside wall range [%.4g, %.4g] for '%s'.",
                        pos, x_wall[0], x_wall[-1], run_name,
                    )
                    continue

                tau_w = abs(float(np.interp(pos, x_wall, wss_x)))
                if tau_w <= 0.0:
                    logger.warning("Non-positive tau_w at x=%.4g for '%s'.", pos, run_name)
                    continue

                u_tau = float(np.sqrt(tau_w / rho))

                prof = profiles_df[np.isclose(profiles_df["x_pos"], pos, atol=1e-3)]
                if prof.empty:
                    logger.warning("No profile found near x=%.4g for '%s'.", pos, run_name)
                    continue

                prof = prof.sort_values("coord")
                y = prof["coord"].to_numpy(dtype=float)
                u = prof["U_x"].to_numpy(dtype=float)

                mask = y > 0.0
                if not np.any(mask):
                    continue

                y_plus = y[mask] * u_tau / nu
                u_plus = u[mask] / u_tau

                curve_label = f"{run_label} (x={pos:g})" if len(positions) > 1 else run_label
                ax.plot(y_plus, u_plus, lw=1.6, label=curve_label)
                plotted = True

        if not plotted:
            plt.close(fig)
            return None

        ax.set_xscale("log")
        ax.set_xlim(left=1e-1)
        ax.set_ylim(bottom=0.0)
        ax.set_xlabel(r"$y^+$")
        ax.set_ylabel(r"$u^+$")
        title_pos = ", ".join(f"x={p:g}" for p in positions)
        ax.set_title(f"Law of the Wall ($u^+$ vs $y^+$) at {title_pos}")
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.5, loc="upper left")
        fig.tight_layout()

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "uplus_vs_yplus.png"
        fig.savefig(out_path)
        plt.close(fig)
        logger.info("Saved u+ vs y+ plot to %s", out_path)
        return out_path