"""Build the Milestone 1 handoff zips.

Produces two separate zips (per client point 5 - source code and sample
data/output must be separate):
  1. <name>_source_code.zip   - code, README, requirements, .env.example,
     config, schemas. No secrets, no __pycache__, no data/output, no logs.
  2. <name>_sample_output.zip - the final Metadata workbook/CSV plus the
     full delivery_package (page manifest, OCR text, candidate logs,
     validation report, usage summary, processing log).

Run from the project root: python scripts/build_delivery_zips.py
"""

from __future__ import annotations

import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = ROOT / "delivery_zips"

# Anything matching these is never included in either zip, regardless of
# which top-level folder it's under.
EXCLUDE_NAMES = {
    ".env",
    "__pycache__",
    ".venv",
    "venv",
    ".pytest_cache",
    ".DS_Store",
}
EXCLUDE_SUFFIXES = {".pyc", ".pyo"}


def _is_excluded(path: Path) -> bool:
    if any(part in EXCLUDE_NAMES for part in path.parts):
        return True
    if path.suffix in EXCLUDE_SUFFIXES:
        return True
    if path.suffix == ".zip":
        return True
    if path.name.startswith(".~lock."):
        return True
    return False


SOURCE_CODE_PATHS = [
    "src",
    "config",
    "main.py",
    "requirements.txt",
    ".env.example",
    "README.md",
    ".gitignore",
    "tests",
    "scripts",
]

SAMPLE_OUTPUT_PATHS = [
    "data/output/Metadata_Output.xlsx",
    "data/output/Metadata_Output.csv",
    "data/delivery_package",
]


def _add_path(zf: zipfile.ZipFile, rel_path: str) -> list[str]:
    added: list[str] = []
    src = ROOT / rel_path
    if not src.exists():
        print(f"  SKIP (not found): {rel_path}")
        return added
    if src.is_file():
        if _is_excluded(src):
            return added
        zf.write(src, arcname=rel_path)
        added.append(rel_path)
        return added
    for f in src.rglob("*"):
        if f.is_dir() or _is_excluded(f):
            continue
        arcname = f.relative_to(ROOT).as_posix()
        zf.write(f, arcname=arcname)
        added.append(arcname)
    return added


def build_zip(name: str, paths: list[str]) -> Path:
    OUT_DIR.mkdir(exist_ok=True)
    out_path = OUT_DIR / f"{name}_{STAMP}.zip"
    added_total: list[str] = []
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in paths:
            added_total.extend(_add_path(zf, p))
    print(f"{name}: {len(added_total)} files -> {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


def main() -> None:
    print("Building source code package...")
    src_zip = build_zip("Tri_Sigma_Metadata_Processor_source_code", SOURCE_CODE_PATHS)

    print("\nBuilding sample data/output package...")
    out_zip = build_zip("Tri_Sigma_Metadata_Processor_sample_output", SAMPLE_OUTPUT_PATHS)

    print("\nVerifying no secrets/excluded content leaked in...")
    for zpath in (src_zip, out_zip):
        with zipfile.ZipFile(zpath) as zf:
            names = zf.namelist()
            bad = [
                n
                for n in names
                if ".env" == Path(n).name
                or "__pycache__" in n
                or n.endswith(".zip")
                or Path(n).name.startswith(".~lock.")
            ]
            if bad:
                raise SystemExit(f"FAILED verification for {zpath.name}: found {bad}")
            print(f"  {zpath.name}: clean ({len(names)} files)")


if __name__ == "__main__":
    main()
