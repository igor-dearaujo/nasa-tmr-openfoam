"""CLI entry point for running NASA TMR OpenFOAM parametric studies."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .case_workflow import CaseWorkflow, load_study_config
from .mesh_manager import MeshManager
from .of_runner import OpenFOAMCommandError
from .plotter import StudyPlotter
from .post_processor import PostProcessor

logger = logging.getLogger(__name__)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Automate OpenFOAM parametric studies driven by a CSV config.",
    )
    parser.add_argument(
        "study_dir",
        type=Path,
        help="Study directory containing `study_config.csv` (e.g. studies/SA_grid_study).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="study_config.csv",
        help="Name of the CSV configuration file inside `study_dir`.",
    )
    parser.add_argument(
        "--meshes-dir",
        type=Path,
        default=Path("meshes"),
        help="Root meshes directory (default: meshes).",
    )
    parser.add_argument(
        "--base-cases-dir",
        type=Path,
        default=Path("baseCases"),
        help="Root baseCases directory (default: baseCases).",
    )
    parser.add_argument(
        "--nasa-dir",
        type=Path,
        default=Path("resources/nasa_ref"),
        help="Directory containing NASA TMR reference `.dat` files.",
    )
    parser.add_argument(
        "--no-nasa",
        action="store_true",
        help="Disable overlaying NASA TMR reference data on plots.",
    )
    parser.add_argument(
        "--only-plot",
        action="store_true",
        help="Skip solver and postProcess execution; only post-process existing runs and plot.",
    )
    parser.add_argument(
        "--no-live-plots",
        action="store_true",
        help="Run pyFoamPlotRunner without opening live plot windows (still saves hardcopy PNGs).",
    )
    parser.add_argument(
        "--run",
        dest="run_filter",
        nargs="+",
        default=None,
        help="Optional list of specific `run_name` entries to execute.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run cases even if they are already marked as completed.",
    )
    parser.add_argument(
        "--only-postprocess",
        action="store_true",
        help="Skip solver execution and only re-run OpenFOAM `postProcess` steps.",
    )
    parser.add_argument(
        "--no-pyfoam",
        action="store_true",
        help="Run the OpenFOAM solver directly instead of via `pyFoamPlotRunner.py`.",
    )
    parser.add_argument(
        "--clean-processors",
        action="store_true",
        help="Delete `processor*` folders after `reconstructPar` succeeds.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = _build_arg_parser().parse_args(argv)

    study_dir = args.study_dir.resolve()
    csv_path = study_dir / args.config
    runs_dir = study_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    configs = load_study_config(csv_path)
    if args.run_filter:
        requested = set(args.run_filter)
        available = {cfg.run_name for cfg in configs}
        unknown = requested - available
        if unknown:
            logger.error("Unknown run_name(s) in --run: %s", sorted(unknown))
            return 1
        selected = [cfg for cfg in configs if cfg.run_name in requested]
    else:
        selected = [cfg for cfg in configs if cfg.enabled]

    if not selected:
        logger.warning("No enabled runs selected in %s.", csv_path)
        return 0

    mesh_manager = MeshManager(meshes_dir=args.meshes_dir)
    post_processor = PostProcessor(meshes_dir=args.meshes_dir)
    plotter = StudyPlotter(
        nasa_ref_dir=args.nasa_dir,
        include_nasa=not args.no_nasa,
    )

    if not args.only_plot:
        workflow = CaseWorkflow(
            base_cases_dir=args.base_cases_dir,
            mesh_manager=mesh_manager,
            use_pyfoam=not args.no_pyfoam,
            show_live_plots=not args.no_live_plots,
            clean_processors=args.clean_processors,
        )

        counts = {"completed": 0, "skipped": 0, "postprocessed": 0}
        try:
            for cfg in selected:
                _, status = workflow.run_case(
                    config=cfg,
                    runs_dir=runs_dir,
                    force=args.force,
                    only_postprocess=args.only_postprocess,
                )
                counts[status] += 1
        except (OpenFOAMCommandError, FileNotFoundError, ValueError) as exc:
            logger.error("%s", exc)
            return 1

        logger.info(
            "Study finished | completed=%d, skipped=%d, postprocessed=%d",
            counts["completed"],
            counts["skipped"],
            counts["postprocessed"],
        )

    results, summary_df = post_processor.process_study(
        study_dir=study_dir,
        config_filename=args.config,
    )
    plotter.plot_study(
        results=results,
        summary_df=summary_df,
        output_dir=study_dir / "plots",
    )

    for cfg in selected:
        case_dir = runs_dir / cfg.run_name
        if case_dir.is_dir():
            plotter.plot_run_qoi_history(case_dir, qois=("Cd",))

    return 0


if __name__ == "__main__":
    sys.exit(main())