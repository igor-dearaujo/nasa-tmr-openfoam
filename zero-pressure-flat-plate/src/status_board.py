"""Live static terminal board for OpenFOAM parametric studies."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

if TYPE_CHECKING:
    from .case_workflow import RunConfig

SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")


@dataclass
class _RowState:
    run_name: str
    meta: str
    has_init: bool
    n_procs: int
    status: str = "pending"  # pending | running | completed | skipped | postprocessed | failed
    step: str = "waiting"    # waiting | mesh | map | solve | post
    run_start: float | None = None
    step_start: float | None = None
    elapsed: float | None = None
    error_msg: str = ""


class StudyStatusBoard:
    """Static terminal table updated in-place via `rich.live.Live`."""

    def __init__(self, study_dir: Path, runs: list[RunConfig]) -> None:
        self.study_name = study_dir.name
        self.log_rel_path = f"studies/{study_dir.name}/study.log"
        self.study_start = time.perf_counter()
        self.rows: dict[str, _RowState] = {}

        for r in runs:
            yplus_part = f", y+={r.target_yplus:g}" if r.target_yplus is not None else ""
            init_part = f", init={r.init_from}" if r.init_from else ""
            meta = f"{r.base_case}, L{r.nasa_level}{yplus_part}{init_part}"
            self.rows[r.run_name] = _RowState(
                run_name=r.run_name,
                meta=meta,
                has_init=bool(r.init_from),
                n_procs=r.n_procs,
            )

    def start_run(self, run_name: str) -> None:
        row = self.rows[run_name]
        now = time.perf_counter()
        row.status = "running"
        row.step = "mesh"
        row.run_start = now
        row.step_start = now

    def set_step(self, run_name: str, step: str) -> None:
        row = self.rows[run_name]
        row.step = step
        row.step_start = time.perf_counter()

    def finish_run(self, run_name: str, status: str, error_msg: str = "") -> None:
        row = self.rows[run_name]
        now = time.perf_counter()
        row.status = status
        if status in {"completed", "postprocessed"} and row.run_start is not None:
            row.elapsed = now - row.run_start
        else:
            row.elapsed = None
        row.error_msg = error_msg

    def _format_eta(self) -> str:
        # Calcula média apenas das rodadas efetivamente executadas (ignora skipped)
        solved_times = [
            r.elapsed for r in self.rows.values() if r.status == "completed" and r.elapsed is not None
        ]
        remaining = sum(1 for r in self.rows.values() if r.status in {"pending", "running"})
        if not solved_times or remaining == 0:
            return "--"
        eta_sec = (sum(solved_times) / len(solved_times)) * remaining
        mins, secs = divmod(int(eta_sec), 60)
        return f"~{mins}m{secs:02d}s" if mins else f"~{secs}s"

    def _render_pipeline(self, row: _RowState, spinner: str) -> Text:
        if row.status == "pending":
            return Text("waiting...", style="dim")

        if row.status == "skipped":
            return Text("skipped (already completed)", style="yellow")

        if row.status == "postprocessed":
            dur = f" ({row.elapsed:.1f}s)" if row.elapsed is not None else ""
            return Text(f"post ✓{dur}", style="green")

        if row.status == "completed":
            parts = ["mesh ✓"]
            if row.has_init:
                parts.append("map ✓")
            dur = f" ({row.elapsed:.1f}s)" if row.elapsed is not None else ""
            parts.extend(["solve ✓", f"post ✓{dur}"])
            return Text(" | ".join(parts), style="green")

        if row.status == "failed":
            msg = f"✗ failed at {row.step}"
            if row.error_msg:
                msg += f" ({row.error_msg})"
            return Text(msg, style="bold red")

        # Running: exibe etapas concluídas + etapa atual com cronômetro ao vivo
        step_sec = int(time.perf_counter() - row.step_start) if row.step_start else 0
        parts: list[str] = []

        if row.step == "mesh":
            parts.append(f"{spinner} mesh ({step_sec}s)...")
        elif row.step == "map":
            parts.extend(["mesh ✓", f"{spinner} mapFields ({step_sec}s)..."])
        elif row.step == "solve":
            parts.append("mesh ✓")
            if row.has_init:
                parts.append("map ✓")
            proc_tag = f"{row.n_procs}p, " if row.n_procs > 1 else ""
            parts.append(f"{spinner} solver ({proc_tag}{step_sec}s)...")
        elif row.step == "post":
            parts.append("mesh ✓")
            if row.has_init:
                parts.append("map ✓")
            parts.extend(["solve ✓", f"{spinner} postProcess ({step_sec}s)..."])

        return Text(" | ".join(parts), style="bold cyan")

    def __rich__(self) -> Panel:
        total = len(self.rows)
        finished_states = {"completed", "skipped", "postprocessed", "failed"}
        done_count = sum(1 for r in self.rows.values() if r.status in finished_states)
        pct = (100.0 * done_count / total) if total else 100.0

        total_elapsed = int(time.perf_counter() - self.study_start)
        mins, secs = divmod(total_elapsed, 60)
        spinner = SPINNER_FRAMES[int(time.perf_counter() * 4) % len(SPINNER_FRAMES)]

        header = Text.assemble(
            ("Study: ", "bold"),
            (self.study_name, "bold cyan"),
            f"   Progress: {done_count}/{total} ({pct:3.0f}%)",
            f"   Elapsed: {mins}m{secs:02d}s",
            f"   ETA: {self._format_eta()}",
        )

        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column("idx", style="dim", no_wrap=True)
        table.add_column("run", style="bold", no_wrap=True)
        table.add_column("meta", style="dim", no_wrap=True)
        table.add_column("arrow", style="dim", no_wrap=True)
        table.add_column("state", no_wrap=True)

        for idx, row in enumerate(self.rows.values(), start=1):
            table.add_row(
                f"[{idx:>2}/{total}]",
                row.run_name,
                f"({row.meta})",
                "->",
                self._render_pipeline(row, spinner),
            )

        footer = Text(f"Detailed logs -> {self.log_rel_path}", style="dim")
        return Panel(Group(header, Text(""), table, Text(""), footer), border_style="blue")