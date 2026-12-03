"""Utilities for executing OpenFOAM commands with structured logging."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Sequence

logger = logging.getLogger(__name__)

class OpenFOAMCommandError(RuntimeError):
    """Raised when an OpenFOAM CLI utility exits with a non-zero status."""

    def __init__(
        self,
        cmd: Sequence[str],
        returncode: int,
        log_file: Path,
        tail: str = "",
    ) -> None:
        self.cmd = list(cmd)
        self.returncode = returncode
        self.log_file = log_file
        message = (
            f"Command `{' '.join(self.cmd)}` failed with exit code {returncode}.\n"
            f"Full log: {log_file}"
        )
        if tail:
            message += f"\n--- Last lines of {log_file.name} ---\n{tail}"
        super().__init__(message)


def _read_log_tail(log_file: Path, max_lines: int = 25) -> str:
    """Return the last `max_lines` lines from a log file."""
    if not log_file.is_file():
        return ""
    lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


def verify_executable(executable: str) -> str:
    """Verify that an OpenFOAM or helper executable is available on PATH."""
    resolved = shutil.which(executable)
    if resolved is None:
        raise FileNotFoundError(
            f"Executable '{executable}' not found in PATH. "
            "Make sure your OpenFOAM environment is sourced before running."
        )
    return resolved



def run_of_command(
    cmd: Sequence[str],
    cwd: Path,
    log_name: str | None = None,
    log_dir: Path | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run an OpenFOAM command in `cwd` and redirect stdout/stderr to a log file.

    Args:
        cmd: Command and arguments, e.g. ["topoSet"] or ["createPatch", "-overwrite"].
        cwd: Working directory (OpenFOAM case directory).
        log_name: Suffix for the log file (`log.<log_name>`). Defaults to `cmd[0]`.
        log_dir: Directory where the log file is written. Defaults to `cwd`.
        check: If True, raise OpenFOAMCommandError on non-zero exit code.

    Returns:
        CompletedProcess instance from subprocess.run.
    """
    if not cmd:
        raise ValueError("Command sequence cannot be empty.")

    verify_executable(cmd[0])

    cwd = Path(cwd)
    target_log_dir = Path(log_dir) if log_dir is not None else cwd
    target_log_dir.mkdir(parents=True, exist_ok=True)

    safe_name = log_name or Path(cmd[0]).name
    log_file = target_log_dir / f"log.{safe_name}"

    logger.info("Running `%s` in %s (log: %s)", " ".join(cmd), cwd, log_file.name)

    with log_file.open("w", encoding="utf-8") as fh:
        result = subprocess.run(
            list(cmd),
            cwd=cwd,
            stdout=fh,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )

    if check and result.returncode != 0:
        tail = _read_log_tail(log_file)
        raise OpenFOAMCommandError(
            cmd=cmd,
            returncode=result.returncode,
            log_file=log_file,
            tail=tail,
        )

    return result