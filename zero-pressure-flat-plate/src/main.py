"""CLI entry point for running NASA TMR OpenFOAM parametric studies."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.live import Live

from .case_workflow import CaseWorkflow, load_study_config
from .of_runner import OpenFOAMCommandError
from .plotter import StudyPlotter
from .post_processor import PostProcessor
from .status_board import StudyStatusBoard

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
        "--live-log",
        "--verbose",
        "-v",
        action="store_true",
        help="Stream live logs to the terminal instead of using the static status board.",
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


def _configure_logging(study_dir: Path, to_console: bool) -> Path:
    """Route detailed logs to `study_dir/study.log` (and optionally to stdout)."""
    log_path = study_dir / "study.log"
    formatter = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")

    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    handlers: list[logging.Handler] = [file_handler]

    if to_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        handlers.append(console_handler)

    logging.basicConfig(level=logging.INFO, handlers=handlers, force=True)
    return log_path


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    console = Console()

    study_dir = args.study_dir.resolve()
    study_dir.mkdir(parents=True, exist_ok=True)
    csv_path = study_dir / args.config
    runs_dir = study_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    use_board = (not args.only_plot) and (not args.live_log)
    log_path = _configure_logging(study_dir, to_console=not use_board)

    configs = load_study_config(csv_path)
    if args.run_filter:
        requested = set(args.run_filter)
        unknown = requested - {cfg.run_name for cfg in configs}
        if unknown:
            console.print(f"[bold red]Unknown run_name(s) in --run:[/bold red] {sorted(unknown)}")
            return 1
        selected = [cfg for cfg in configs if cfg.run_name in requested]
    else:
        selected = [cfg for cfg in configs if cfg.enabled]

    if not selected:
        console.print(f"[yellow]No enabled runs selected in {csv_path}.[/yellow]")
        return 0

    if not args.only_plot:
        workflow = CaseWorkflow(
            base_cases_dir=args.base_cases_dir,
            use_pyfoam=not args.no_pyfoam,
            show_live_plots=not args.no_live_plots,
            clean_processors=args.clean_processors,
        )

        counts = {"completed": 0, "skipped": 0, "postprocessed": 0}
        total = len(selected)

        if use_board:
            board = StudyStatusBoard(study_dir=study_dir, runs=selected)
            with Live(board, console=console, refresh_per_second=4, transient=False):
                for cfg in selected:
                    board.start_run(cfg.run_name)
                    try:
                        _, status = workflow.run_case(
                            config=cfg,
                            runs_dir=runs_dir,
                            force=args.force,
                            only_postprocess=args.only_postprocess,
                            on_step=lambda step, name=cfg.run_name: board.set_step(name, step),
                        )
                        board.finish_run(cfg.run_name, status=status)
                        counts[status] += 1
                    except (OpenFOAMCommandError, FileNotFoundError, ValueError) as exc:
                        board.finish_run(cfg.run_name, status="failed", error_msg=type(exc).__name__)
                        logger.error("[%s] %s", cfg.run_name, exc)
                        console.print(f"\n[bold red]Error in '{cfg.run_name}':[/bold red] {exc}")
                        console.print(f"[dim]Check full details in: {log_path}[/dim]")
                        return 1
        else:
            try:
                for idx, cfg in enumerate(selected, start=1):
                    logger.info("[%d/%d] Processing '%s'", idx, total, cfg.run_name)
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

    post_processor = PostProcessor()
    plotter = StudyPlotter(
        nasa_ref_dir=args.nasa_dir,
        include_nasa=not args.no_nasa,
    )

    if use_board:
        with console.status("[bold cyan]Generating summary tables and plots...[/bold cyan]"):
            results, summary_df = post_processor.process_study(
                study_dir=study_dir,
                config_filename=args.config,
            )
            plots_dir = study_dir / "plots"
            generated_plots = plotter.plot_study(
                results=results,
                summary_df=summary_df,
                output_dir=plots_dir,
            )
            for cfg in selected:
                case_dir = runs_dir / cfg.run_name
                if case_dir.is_dir():
                    plotter.plot_run_qoi_history(case_dir, qois=("Cd",))
    else:
        results, summary_df = post_processor.process_study(
            study_dir=study_dir,
            config_filename=args.config,
        )
        plots_dir = study_dir / "plots"
        generated_plots = plotter.plot_study(
            results=results,
            summary_df=summary_df,
            output_dir=plots_dir,
        )
        for cfg in selected:
            case_dir = runs_dir / cfg.run_name
            if case_dir.is_dir():
                plotter.plot_run_qoi_history(case_dir, qois=("Cd",))

    console.print(
        f"[bold green]✓ Done![/bold green] Generated {len(generated_plots)} study plot(s) in "
        f"[cyan]studies/{study_dir.name}/plots/[/cyan]"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())