"""Workflow orchestration for individual OpenFOAM simulation cases."""

from __future__ import annotations

import csv
import json
import logging
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from PyFoam.RunDictionary.ParsedParameterFile import ParsedParameterFile

from .mesh_manager import MeshManager
from .of_runner import run_of_command

logger = logging.getLogger(__name__)

METADATA_FILENAME = "run_metadata.json"

# Confirme se estes nomes batem com os dicionários em `baseCases/<caso>/system/`
DEFAULT_POST_PROCESS_FUNCS: tuple[str, ...] = (
    "wallShearStress",
    "forces",
    "sampleWall",
    "sampleDict",
)


def _parse_bool(value: str | None, default: bool = True) -> bool:
    """Parse common truthy/falsy strings from CSV configuration files."""
    if value is None or value.strip() == "":
        return default
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean value in CSV: '{value}'")


@dataclass(frozen=True)
class RunConfig:
    """Configuration for a single simulation case loaded from `study_config.csv`."""

    run_name: str
    mesh: str
    base_case: str
    n_procs: int = 1
    enabled: bool = True
    label: str = ""

    def __post_init__(self) -> None:
        if not self.run_name:
            raise ValueError("`run_name` cannot be empty.")
        if not self.mesh:
            raise ValueError(f"`mesh` cannot be empty for run '{self.run_name}'.")
        if not self.base_case:
            raise ValueError(f"`base_case` cannot be empty for run '{self.run_name}'.")
        if self.n_procs < 1:
            raise ValueError(
                f"`n_procs` must be >= 1 for run '{self.run_name}', got {self.n_procs}."
            )

    @classmethod
    def from_csv_row(cls, row: dict[str, str]) -> RunConfig:
        """Build a RunConfig from a `csv.DictReader` row."""
        run_name = (row.get("run_name") or "").strip()
        mesh = (row.get("mesh") or "").strip()
        base_case = (row.get("base_case") or "").strip()
        n_procs_raw = (row.get("n_procs") or "1").strip()
        enabled = _parse_bool(row.get("enabled"), default=True)
        label = (row.get("label") or "").strip() or run_name

        return cls(
            run_name=run_name,
            mesh=mesh,
            base_case=base_case,
            n_procs=int(n_procs_raw),
            enabled=enabled,
            label=label,
        )


def load_study_config(csv_path: Path) -> list[RunConfig]:
    """Load and validate all run definitions from a study CSV file."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Study configuration CSV not found: {csv_path}")

    required_columns = {"run_name", "mesh", "base_case"}
    runs: list[RunConfig] = []
    seen_names: set[str] = set()

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file is empty: {csv_path}")

        fieldnames = {name.strip() for name in reader.fieldnames}
        missing = required_columns - fieldnames
        if missing:
            raise ValueError(
                f"CSV '{csv_path}' is missing required columns: {sorted(missing)}"
            )

        for idx, row in enumerate(reader, start=2):
            if not any((val or "").strip() for val in row.values()):
                continue
            config = RunConfig.from_csv_row(row)
            if config.run_name in seen_names:
                raise ValueError(
                    f"Duplicate `run_name` '{config.run_name}' at line {idx} of {csv_path}."
                )
            seen_names.add(config.run_name)
            runs.append(config)

    return runs


def configure_decompose_par(case_dir: Path, n_procs: int) -> Path:
    """Update `numberOfSubdomains` in `system/decomposeParDict` using PyFoam."""
    dict_path = case_dir / "system" / "decomposeParDict"
    if not dict_path.is_file():
        raise FileNotFoundError(
            f"Parallel execution requested (n_procs={n_procs}), "
            f"but {dict_path} was not found in the base case."
        )

    decomp = ParsedParameterFile(str(dict_path))
    decomp["numberOfSubdomains"] = n_procs
    decomp.writeFile()

    logger.info("Set numberOfSubdomains=%d in %s", n_procs, dict_path)
    return dict_path


def get_solver_name(case_dir: Path, default: str = "rhoSimpleFoam") -> str:
    """Extract the `application` solver name from `system/controlDict`."""
    control_dict = case_dir / "system" / "controlDict"
    if not control_dict.is_file():
        return default

    control = ParsedParameterFile(str(control_dict))
    if "application" in control and control["application"]:
        return str(control["application"])
    return default


class CaseWorkflow:
    """Execute the full OpenFOAM pipeline for individual study runs."""

    def __init__(
        self,
        base_cases_dir: Path,
        mesh_manager: MeshManager,
        use_pyfoam: bool = True,
        show_live_plots: bool = True,
        clean_processors: bool = False,
        post_process_funcs: Sequence[str] = DEFAULT_POST_PROCESS_FUNCS,
    ) -> None:
        self.base_cases_dir = Path(base_cases_dir)
        self.mesh_manager = mesh_manager
        self.use_pyfoam = use_pyfoam
        self.show_live_plots = show_live_plots
        self.clean_processors = clean_processors
        self.post_process_funcs = tuple(post_process_funcs)

    @staticmethod
    def is_completed(case_dir: Path) -> bool:
        """Return True if the case has a completion metadata marker."""
        return (case_dir / METADATA_FILENAME).is_file()

    def run_case(
        self,
        config: RunConfig,
        runs_dir: Path,
        force: bool = False,
        only_postprocess: bool = False,
    ) -> tuple[Path, str]:
        """Run or resume a single simulation case.

        Returns:
            Tuple of `(case_dir, status)` where status is one of
            `"completed"`, `"skipped"`, or `"postprocessed"`.
        """
        case_dir = Path(runs_dir).resolve() / config.run_name

        if only_postprocess:
            if not case_dir.is_dir():
                raise FileNotFoundError(
                    f"Cannot run post-processing; case directory not found: {case_dir}"
                )
            logger.info("[%s] Running post-processing only", config.run_name)
            self._run_post_processing(case_dir)
            return case_dir, "postprocessed"

        if self.is_completed(case_dir) and not force:
            logger.info(
                "[%s] Already completed (%s exists). Skipping (use --force to re-run).",
                config.run_name,
                METADATA_FILENAME,
            )
            return case_dir, "skipped"

        start_time = time.monotonic()
        logger.info(
            "=== Starting run '%s' (base=%s, mesh=%s, n_procs=%d) ===",
            config.run_name,
            config.base_case,
            config.mesh,
            config.n_procs,
        )

        self._prepare_case_directory(config, case_dir)
        self.mesh_manager.copy_mesh_to_case(config.mesh, case_dir)

        solver = get_solver_name(case_dir)
        self._run_solver(case_dir, solver=solver, n_procs=config.n_procs)
        self._run_post_processing(case_dir)

        elapsed_s = round(time.monotonic() - start_time, 2)
        self._write_metadata(case_dir, config=config, solver=solver, elapsed_s=elapsed_s)

        logger.info(
            "=== Finished run '%s' in %.1f s ===",
            config.run_name,
            elapsed_s,
        )
        return case_dir, "completed"

    def _prepare_case_directory(self, config: RunConfig, case_dir: Path) -> None:
        """Clone the base case template into `case_dir`, discarding stale artifacts."""
        base_case_path = self.base_cases_dir / config.base_case
        if not base_case_path.is_dir():
            raise FileNotFoundError(f"Base case directory not found: {base_case_path}")

        if case_dir.exists():
            logger.info("Removing existing case directory: %s", case_dir)
            shutil.rmtree(case_dir)

        case_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            base_case_path,
            case_dir,
            ignore=shutil.ignore_patterns(
                "processor*",
                "postProcessing",
                "log.*",
                "PyFoam*",
                "*.grf",
                "*.png",
                "polyMesh",
            ),
        )
        logger.info("Cloned base case '%s' -> %s", config.base_case, case_dir)

    def _build_pyfoam_cmd(self, solver: str, n_procs: int) -> list[str]:
        """Build pyFoamPlotRunner command with optional headless plotting."""
        cmd: list[str] = []
        if not self.show_live_plots:
            cmd.extend(["env", "MPLBACKEND=Agg"])

        cmd.append("pyFoamPlotRunner.py")

        if not self.show_live_plots:
            cmd.append("--implementation=matplotlib")

        cmd.append("--hardcopy")
        if n_procs > 1:
            cmd.append(f"--proc={n_procs}")

        cmd.append(solver)
        return cmd

    def _run_solver(self, case_dir: Path, solver: str, n_procs: int) -> None:
        """Execute the solver in serial or parallel (with decompose/reconstruct)."""
        if n_procs > 1:
            configure_decompose_par(case_dir, n_procs=n_procs)
            run_of_command(["decomposePar"], cwd=case_dir, log_name="decomposePar")

            if self.use_pyfoam:
                cmd = self._build_pyfoam_cmd(solver, n_procs=n_procs)
            else:
                cmd = ["mpirun", "-np", str(n_procs), solver, "-parallel"]

            run_of_command(cmd, cwd=case_dir, log_name=solver)
            run_of_command(
                ["reconstructPar", "-latestTime"],
                cwd=case_dir,
                log_name="reconstructPar",
            )

            if self.clean_processors:
                for proc_dir in sorted(case_dir.glob("processor*")):
                    if proc_dir.is_dir():
                        shutil.rmtree(proc_dir)
                logger.info("Cleaned processor* directories in %s", case_dir)
        else:
            if self.use_pyfoam:
                cmd = self._build_pyfoam_cmd(solver, n_procs=1)
            else:
                cmd = [solver]
            run_of_command(cmd, cwd=case_dir, log_name=solver)

    def _run_post_processing(self, case_dir: Path) -> None:
        """Run configured `postProcess` dictionaries present in `case_dir/system/`."""
        for func_name in self.post_process_funcs:
            dict_file = case_dir / "system" / func_name
            if not dict_file.is_file():
                logger.warning(
                    "Skipping postProcess '%s': %s not found.", func_name, dict_file
                )
                continue

            run_of_command(
                ["postProcess", "-func", func_name, "-latestTime"],
                cwd=case_dir,
                log_name=f"postProcess.{func_name}",
            )

    @staticmethod
    def _write_metadata(
        case_dir: Path,
        config: RunConfig,
        solver: str,
        elapsed_s: float,
    ) -> None:
        """Persist completion metadata used to track finished runs."""
        metadata = {
            **asdict(config),
            "solver": solver,
            "elapsed_seconds": elapsed_s,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        (case_dir / METADATA_FILENAME).write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )