"""Plot3D-to-OpenFOAM mesh conversion and polyMesh caching utilities."""

from __future__ import annotations

import argparse
import logging
import shutil
import tempfile
from pathlib import Path

from PyFoam.RunDictionary.ParsedParameterFile import ParsedBoundaryDict
from .of_runner import run_of_command

logger = logging.getLogger(__name__)

MINIMAL_CONTROL_DICT = """/*--------------------------------*- C++ -*----------------------------------*\\
| =========                 |                                                 |
| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\\\    /   O peration     | Version:  v2412                                 |
|   \\\\  /    A nd           | Website:  www.openfoam.com                      |
|    \\\\/     M anipulation  |                                                 |
\\*---------------------------------------------------------------------------*/
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      controlDict;
}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

application     rhoSimpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         1;
deltaT          1;
writeControl    timeStep;
writeInterval   1;
writeFormat     ascii;
writePrecision  8;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;

// ************************************************************************* //
"""


def set_patch_type_empty(boundary_file: Path, patch_name: str = "defaultFaces") -> None:
    """Update a patch definition in `constant/polyMesh/boundary` to `type empty;`.

    Args:
        boundary_file: Path to the OpenFOAM `boundary` file.
        patch_name: Name of the patch to set as `empty` (default: "defaultFaces").
    """
    if not boundary_file.is_file():
        raise FileNotFoundError(f"Boundary file not found: {boundary_file}")

    boundary = ParsedBoundaryDict(str(boundary_file))
    if patch_name not in boundary:
        raise ValueError(f"Patch '{patch_name}' not found in {boundary_file}.")

    boundary[patch_name]["type"] = "empty"
    if "physicalType" in boundary[patch_name]:
        boundary[patch_name]["physicalType"] = "empty"

    boundary.writeFile()
    logger.info("Set patch '%s' to type empty in %s", patch_name, boundary_file)


class MeshManager:
    """Manage conversion and caching of Plot3D and pre-built OpenFOAM polyMesh dirs."""

    def __init__(
        self,
        meshes_dir: Path,
        empty_patch_name: str = "defaultFaces",
    ) -> None:
        self.meshes_dir = Path(meshes_dir).resolve()
        self.raw_dir = self.meshes_dir / "raw"
        self.converted_dir = self.meshes_dir / "converted"
        self.template_dir = self.meshes_dir / "converter_template"
        self.empty_patch_name = empty_patch_name

    @staticmethod
    def get_mesh_id(mesh_filename: str) -> str:
        """Derive a clean folder identifier from a mesh filename or pre-converted ID."""
        clean_name = mesh_filename.strip().rstrip("/\\")
        return Path(clean_name).stem

    def get_cached_polymesh_path(self, mesh_filename: str) -> Path:
        """Return the expected path to the cached `polyMesh` directory."""
        mesh_id = self.get_mesh_id(mesh_filename)
        return self.converted_dir / mesh_id / "polyMesh"

    def is_cached(self, mesh_filename: str) -> bool:
        """Return True if a converted/pre-built `polyMesh` already exists in `converted/`."""
        polymesh_dir = self.get_cached_polymesh_path(mesh_filename)
        return (polymesh_dir / "boundary").is_file()

    def has_raw_source(self, mesh_filename: str) -> bool:
        """Return True if a raw mesh file exists in `meshes/raw/`."""
        return (self.raw_dir / mesh_filename).is_file()

    def ensure_check_mesh_log(self, mesh_filename: str, force: bool = False) -> Path:
        """Ensure `meshes/converted/<mesh_id>/logs/log.checkMesh` exists for post-processing."""
        mesh_id = self.get_mesh_id(mesh_filename)
        target_mesh_dir = self.converted_dir / mesh_id
        polymesh_dir = target_mesh_dir / "polyMesh"
        target_logs = target_mesh_dir / "logs"
        check_log = target_logs / "log.checkMesh"

        if not (polymesh_dir / "boundary").is_file():
            raise FileNotFoundError(f"Cannot run checkMesh: polyMesh not found at {polymesh_dir}")

        if check_log.is_file() and not force:
            return check_log

        logger.info("Generating missing checkMesh log for '%s'...", mesh_id)
        with tempfile.TemporaryDirectory(prefix=f"of_check_{mesh_id}_") as tmp:
            work_dir = Path(tmp) / "case"
            (work_dir / "system").mkdir(parents=True)
            (work_dir / "constant").mkdir(parents=True)

            template_ctrl = self.template_dir / "system" / "controlDict"
            if template_ctrl.is_file():
                shutil.copy2(template_ctrl, work_dir / "system" / "controlDict")
            else:
                (work_dir / "system" / "controlDict").write_text(
                    MINIMAL_CONTROL_DICT, encoding="utf-8"
                )

            shutil.copytree(polymesh_dir, work_dir / "constant" / "polyMesh")
            run_of_command(["checkMesh"], cwd=work_dir, log_name="checkMesh")

            generated_log = work_dir / "log.checkMesh"
            if generated_log.is_file():
                target_logs.mkdir(parents=True, exist_ok=True)
                shutil.copy2(generated_log, check_log)

        return check_log

    def ensure_converted(self, mesh_filename: str, force: bool = False) -> Path:
        """Ensure a mesh is ready in `converted/<mesh_id>/polyMesh` and return its path.

        Supports both:
        - Raw Plot3D meshes in `meshes/raw/<mesh_filename>` (converted & cached).
        - Pre-built OpenFOAM meshes placed directly in `meshes/converted/<mesh_id>/polyMesh`
          (e.g., generated via `blockMesh` without a `raw/` source file).
        """
        polymesh_dir = self.get_cached_polymesh_path(mesh_filename)
        cached = self.is_cached(mesh_filename)
        has_raw = self.has_raw_source(mesh_filename)

        if cached and not has_raw:
            if force:
                logger.info(
                    "Mesh '%s' is pre-built in %s (no raw source to reconvert); refreshing checkMesh log.",
                    mesh_filename,
                    polymesh_dir,
                )
            else:
                logger.info(
                    "Using pre-converted polyMesh for '%s': %s",
                    mesh_filename,
                    polymesh_dir,
                )
            self.ensure_check_mesh_log(mesh_filename, force=force)
            return polymesh_dir

        if cached and not force:
            logger.info("Using cached polyMesh for '%s': %s", mesh_filename, polymesh_dir)
            self.ensure_check_mesh_log(mesh_filename, force=False)
            return polymesh_dir

        if not has_raw:
            raise FileNotFoundError(
                f"Mesh '{mesh_filename}' not found in raw directory ({self.raw_dir / mesh_filename}) "
                f"and no pre-converted polyMesh exists at {polymesh_dir}."
            )

        return self._convert_mesh(mesh_filename)

    def _convert_mesh(self, mesh_filename: str) -> Path:
        """Convert a Plot3D mesh inside an isolated temporary case and cache the result."""
        raw_mesh_path = self.raw_dir / mesh_filename
        if not raw_mesh_path.is_file():
            raise FileNotFoundError(f"Raw mesh file not found: {raw_mesh_path}")

        self._validate_template()

        mesh_id = self.get_mesh_id(mesh_filename)
        target_mesh_dir = self.converted_dir / mesh_id
        target_polymesh = target_mesh_dir / "polyMesh"
        target_logs = target_mesh_dir / "logs"

        logger.info("Converting mesh '%s' -> %s", mesh_filename, target_polymesh)

        with tempfile.TemporaryDirectory(prefix=f"of_mesh_{mesh_id}_") as tmp:
            work_dir = Path(tmp) / "case"
            shutil.copytree(self.template_dir, work_dir)
            (work_dir / "constant").mkdir(exist_ok=True)

            # 1. Convert Plot3D structured grid to OpenFOAM polyMesh
            run_of_command(
                ["plot3dToFoam", "-noBlank", str(raw_mesh_path)],
                cwd=work_dir,
                log_name="plot3dToFoam",
            )

            # 2. Build faceSets/cellSets and extract physical boundary patches
            run_of_command(["topoSet"], cwd=work_dir, log_name="topoSet")
            run_of_command(
                ["createPatch", "-overwrite"],
                cwd=work_dir,
                log_name="createPatch",
            )

            # 3. Mark front/back planes as 2D empty boundary
            boundary_file = work_dir / "constant" / "polyMesh" / "boundary"
            set_patch_type_empty(boundary_file, patch_name=self.empty_patch_name)

            # 4. Validate converted mesh quality and topology
            run_of_command(["checkMesh"], cwd=work_dir, log_name="checkMesh")

            # 5. Persist converted polyMesh and conversion logs into cache
            if target_mesh_dir.exists():
                shutil.rmtree(target_mesh_dir)
            target_mesh_dir.mkdir(parents=True, exist_ok=True)

            shutil.copytree(work_dir / "constant" / "polyMesh", target_polymesh)
            target_logs.mkdir(exist_ok=True)
            for log_file in work_dir.glob("log.*"):
                shutil.copy2(log_file, target_logs / log_file.name)

        logger.info("Mesh '%s' successfully cached at %s", mesh_filename, target_polymesh)
        return target_polymesh

    def _validate_template(self) -> None:
        """Ensure required OpenFOAM dictionaries exist in `converter_template/`."""
        required_files = [
            self.template_dir / "system" / "controlDict",
            self.template_dir / "system" / "fvSchemes",
            self.template_dir / "system" / "fvSolution",
            self.template_dir / "system" / "topoSetDict",
            self.template_dir / "system" / "createPatchDict",
        ]
        missing = [str(f) for f in required_files if not f.is_file()]
        if missing:
            raise FileNotFoundError(
                "Converter template is missing required files:\n  - "
                + "\n  - ".join(missing)
            )

    def copy_mesh_to_case(
        self,
        mesh_filename: str,
        case_dir: Path,
        force_reconvert: bool = False,
    ) -> Path:
        """Copy the cached/pre-built `polyMesh` into `<case_dir>/constant/polyMesh`."""
        cached_polymesh = self.ensure_converted(mesh_filename, force=force_reconvert)
        dest_polymesh = Path(case_dir) / "constant" / "polyMesh"
        dest_polymesh.parent.mkdir(parents=True, exist_ok=True)

        if dest_polymesh.exists():
            shutil.rmtree(dest_polymesh)

        shutil.copytree(cached_polymesh, dest_polymesh)
        logger.info("Copied polyMesh for '%s' into %s", mesh_filename, dest_polymesh)
        return dest_polymesh

    def list_available_meshes(self, raw_pattern: str = "*.p3dfmt") -> list[str]:
        """List all available raw mesh filenames and standalone pre-converted mesh IDs."""
        available: dict[str, str] = {}

        if self.raw_dir.is_dir():
            for raw_file in sorted(self.raw_dir.glob(raw_pattern)):
                available[raw_file.stem] = raw_file.name

        if self.converted_dir.is_dir():
            for sub in sorted(self.converted_dir.iterdir()):
                if sub.is_dir() and (sub / "polyMesh" / "boundary").is_file():
                    available.setdefault(sub.name, sub.name)

        return list(available.values())

    def convert_all_raw(
        self,
        pattern: str = "*.p3dfmt",
        force: bool = False,
    ) -> list[Path]:
        """Batch-convert all matching raw mesh files in `meshes/raw/`."""
        raw_files = sorted(self.raw_dir.glob(pattern)) if self.raw_dir.is_dir() else []
        if not raw_files:
            logger.warning("No files matching '%s' found in %s", pattern, self.raw_dir)
            return []

        return [self.ensure_converted(f.name, force=force) for f in raw_files]


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert and cache NASA TMR Plot3D meshes (or validate pre-converted polyMesh dirs)."
    )
    parser.add_argument(
        "--meshes-dir",
        type=Path,
        default=Path("meshes"),
        help="Root meshes directory containing raw/, converted/, and converter_template/.",
    )
    parser.add_argument(
        "--mesh",
        type=str,
        default=None,
        help="Single mesh filename in raw/ or pre-converted ID in converted/. If omitted, converts all *.p3dfmt.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force reconversion (for raw meshes) or refresh checkMesh log (for pre-converted meshes).",
    )
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = _build_arg_parser().parse_args()
    manager = MeshManager(meshes_dir=args.meshes_dir)

    if args.mesh:
        manager.ensure_converted(args.mesh, force=args.force)
    else:
        manager.convert_all_raw(force=args.force)


if __name__ == "__main__":
    main()