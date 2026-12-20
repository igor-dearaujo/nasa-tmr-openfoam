"""Workflow orchestration for individual OpenFOAM simulation cases."""

from __future__ import annotations

import csv
import json
import logging
import math
import re
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from PyFoam.RunDictionary.ParsedParameterFile import ParsedParameterFile

from .of_runner import run_of_command

logger = logging.getLogger(__name__)

METADATA_FILENAME = "run_metadata.json"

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


def _has_reconstructed_solution(case_dir: Path) -> bool:
    """Return True if `case_dir` contains at least one numeric time folder > 0."""
    for entry in case_dir.iterdir():
        if not entry.is_dir():
            continue
        try:
            t_val = float(entry.name)
        except ValueError:
            continue
        if math.isfinite(t_val) and t_val > 0.0:
            return True
    return False


@dataclass(frozen=True)
class RunConfig:
    """Configuration for a single simulation case loaded from `study_config.csv`."""

    run_name: str
    base_case: str
    nasa_level: int
    target_yplus: float | None = None
    init_from: str | None = None
    n_procs: int = 1
    enabled: bool = True
    label: str = ""

    def __post_init__(self) -> None:
        if not self.run_name:
            raise ValueError("`run_name` cannot be empty.")
        if not self.base_case:
            raise ValueError(f"`base_case` cannot be empty for run '{self.run_name}'.")
        if self.nasa_level < 1:
            raise ValueError(
                f"`nasa_level` must be >= 1 for run '{self.run_name}', got {self.nasa_level}."
            )
        if self.target_yplus is not None and self.target_yplus <= 0:
            raise ValueError(
                f"`target_yplus` must be > 0 for run '{self.run_name}', got {self.target_yplus}."
            )
        if self.init_from and self.init_from == self.run_name:
            raise ValueError(
                f"`init_from` cannot reference the same run ('{self.run_name}')."
            )
        if self.n_procs < 1:
            raise ValueError(
                f"`n_procs` must be >= 1 for run '{self.run_name}', got {self.n_procs}."
            )

    @classmethod
    def from_csv_row(cls, row: dict[str, str]) -> RunConfig:
        """Build a RunConfig from a `csv.DictReader` row."""
        run_name = (row.get("run_name") or "").strip()
        base_case = (row.get("base_case") or "").strip()
        nasa_level_raw = (row.get("nasa_level") or "").strip()
        yplus_raw = (row.get("target_yplus") or "").strip()
        init_from_raw = (row.get("init_from") or "").strip()
        n_procs_raw = (row.get("n_procs") or "1").strip()
        enabled = _parse_bool(row.get("enabled"), default=True)
        label = (row.get("label") or "").strip() or run_name

        return cls(
            run_name=run_name,
            base_case=base_case,
            nasa_level=int(nasa_level_raw),
            target_yplus=float(yplus_raw) if yplus_raw else None,
            init_from=init_from_raw or None,
            n_procs=int(n_procs_raw),
            enabled=enabled,
            label=label,
        )


def load_study_config(csv_path: Path) -> list[RunConfig]:
    """Load and validate all run definitions from a study CSV file."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Study configuration CSV not found: {csv_path}")

    required_columns = {"run_name", "base_case", "nasa_level"}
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


def _replace_dict_entry(text: str, key: str, value: int | float, dict_path: Path) -> str:
    """Replace a top-level `<key> <val>;` entry without breaking `#eval`/`#codeStream`."""
    pattern = rf"(?m)^(\s*{re.escape(key)}\s+)[^;]+(;)"
    updated, count = re.subn(pattern, rf"\g<1>{value}\2", text, count=1)
    if count == 0:
        raise ValueError(f"Entry '{key}' not found in {dict_path}")
    return updated


def configure_block_mesh(
    case_dir: Path,
    nasa_level: int,
    target_yplus: float | None = None,
) -> Path:
    """Update `nasaLevel` (and optionally `targetYPlus`) in `system/blockMeshDict`."""
    dict_path = case_dir / "system" / "blockMeshDict"
    if not dict_path.is_file():
        raise FileNotFoundError(f"blockMeshDict not found in base case: {dict_path}")

    text = dict_path.read_text(encoding="utf-8")
    text = _replace_dict_entry(text, "nasaLevel", nasa_level, dict_path)
    if target_yplus is not None:
        text = _replace_dict_entry(text, "targetYPlus", target_yplus, dict_path)

    dict_path.write_text(text, encoding="utf-8")
    logger.info(
        "[%s] Configured blockMeshDict (nasaLevel=%d%s)",
        case_dir.name,
        nasa_level,
        f", targetYPlus={target_yplus}" if target_yplus is not None else "",
    )
    return dict_path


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

    logger.info("[%s] Set numberOfSubdomains=%d", case_dir.name, n_procs)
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
        use_pyfoam: bool = True,
        show_live_plots: bool = True,
        clean_processors: bool = False,
        post_process_funcs: Sequence[str] = DEFAULT_POST_PROCESS_FUNCS,
    ) -> None:
        self.base_cases_dir = Path(base_cases_dir)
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
        on_step: Callable[[str], None] | None = None,
    ) -> tuple[Path, str]:
        """Run or resume a single simulation case."""
        runs_dir = Path(runs_dir).resolve()
        case_dir = runs_dir / config.run_name

        if only_postprocess:
            if not case_dir.is_dir():
                raise FileNotFoundError(
                    f"Cannot run post-processing; case directory not found: {case_dir}"
                )
            if on_step:
                on_step("post")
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
            "=== Starting run '%s' (base=%s, nasaLevel=%d, y+=%s, init_from=%s, n_procs=%d) ===",
            config.run_name,
            config.base_case,
            config.nasa_level,
            config.target_yplus if config.target_yplus is not None else "default",
            config.init_from or "none",
            config.n_procs,
        )

        if on_step:
            on_step("mesh")
        self._prepare_case_directory(config, case_dir)
        self._build_mesh(case_dir, config)

        if config.init_from:
            if on_step:
                on_step("map")
            self._map_fields(case_dir, runs_dir=runs_dir, init_from=config.init_from)

        if on_step:
            on_step("solve")
        solver = get_solver_name(case_dir)
        self._run_solver(case_dir, solver=solver, n_procs=config.n_procs)

        if on_step:
            on_step("post")
        self._run_post_processing(case_dir)

        elapsed_s = round(time.monotonic() - start_time, 2)
        self._write_metadata(case_dir, config=config, solver=solver, elapsed_s=elapsed_s)

        logger.info("=== Finished run '%s' in %.1f s ===", config.run_name, elapsed_s)
        return case_dir, "completed"

    def _prepare_case_directory(self, config: RunConfig, case_dir: Path) -> None:
        """Clone the base case template into `case_dir`, discarding stale artifacts."""
        base_case_path = self.base_cases_dir / config.base_case
        if not base_case_path.is_dir():
            raise FileNotFoundError(f"Base case directory not found: {base_case_path}")

        if case_dir.exists():
            logger.debug("[%s] Removing existing case directory: %s", config.run_name, case_dir)
            shutil.rmtree(case_dir)

        case_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            base_case_path,
            case_dir,
            ignore=shutil.ignore_patterns(
                "processor*",
                "postProcessing",
                "dynamicCode",
                "log.*",
                "PyFoam*",
                "*.grf",
                "*.png",
                "polyMesh",
            ),
        )
        logger.info("[%s] Cloned base case '%s'", config.run_name, config.base_case)

    def _build_mesh(self, case_dir: Path, config: RunConfig) -> None:
        """Configure `blockMeshDict` and run `blockMesh` + `checkMesh`."""
        configure_block_mesh(
            case_dir,
            nasa_level=config.nasa_level,
            target_yplus=config.target_yplus,
        )
        run_of_command(["blockMesh"], cwd=case_dir, log_name="blockMesh")
        run_of_command(["checkMesh"], cwd=case_dir, log_name="checkMesh")

    @staticmethod
    def _resolve_init_source(runs_dir: Path, init_from: str) -> Path:
        """Resolve `init_from` as a sibling run name in `runs_dir` or an explicit path."""
        sibling = runs_dir / init_from
        if sibling.is_dir():
            return sibling.resolve()

        explicit = Path(init_from).expanduser()
        if explicit.is_dir():
            return explicit.resolve()

        raise FileNotFoundError(
            f"Source case '{init_from}' for mapFields not found in '{runs_dir}'. "
            f"Make sure '{init_from}' appears earlier in study_config.csv or already ran."
        )

    def _map_fields(self, case_dir: Path, runs_dir: Path, init_from: str) -> None:
        """Initialize `0/` fields from a previously solved case via `mapFields`."""
        source_dir = self._resolve_init_source(runs_dir, init_from)
        cmd = ["mapFields", str(source_dir), "-sourceTime", "latestTime", "-consistent"]

        if not _has_reconstructed_solution(source_dir):
            if (source_dir / "processor0").is_dir():
                cmd.append("-parallelSource")
            else:
                raise FileNotFoundError(
                    f"No solved time directory (> 0) found in source case '{source_dir}'."
                )

        logger.info("[%s] Mapping fields from '%s'", case_dir.name, source_dir.name)
        run_of_command(cmd, cwd=case_dir, log_name="mapFields")

        phi_file = case_dir / "0" / "phi"
        if phi_file.is_file():
            phi_file.unlink()
            logger.debug("[%s] Removed 0/phi so face fluxes are recomputed", case_dir.name)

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

            cmd = (
                self._build_pyfoam_cmd(solver, n_procs=n_procs)
                if self.use_pyfoam
                else ["mpirun", "-np", str(n_procs), solver, "-parallel"]
            )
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
                logger.debug("[%s] Cleaned processor* directories", case_dir.name)
        else:
            cmd = (
                self._build_pyfoam_cmd(solver, n_procs=1)
                if self.use_pyfoam
                else [solver]
            )
            run_of_command(cmd, cwd=case_dir, log_name=solver)

    def _run_post_processing(self, case_dir: Path) -> None:
        """Run configured `postProcess` dictionaries present in `case_dir/system/`."""
        for func_name in self.post_process_funcs:
            dict_file = case_dir / "system" / func_name
            if not dict_file.is_file():
                logger.debug(
                    "[%s] Skipping optional postProcess '%s' (dict not present).",
                    case_dir.name,
                    func_name,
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