"""Package the complete well-documented source code and curated sample corpus into deliverables/."""

from __future__ import annotations

import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_ZIP = PROJECT_ROOT / "deliverables" / "Assignment1_GS5_Source_Code.zip"

INCLUDE_DIRS = ["app", "frontend", "scripts", "tests", "data/curated"]
INCLUDE_FILES = ["README.md", "requirements.txt", ".env.example"]
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", ".venv", "chroma_db", "uploads", "chroma_granularity_tmp"}


def main() -> None:
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    added = 0
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fname in INCLUDE_FILES:
            fp = PROJECT_ROOT / fname
            if fp.exists():
                zf.write(fp, arcname=fname)
                added += 1

        for drel in INCLUDE_DIRS:
            dpath = PROJECT_ROOT / drel
            if not dpath.exists():
                continue
            for item in sorted(dpath.rglob("*")):
                if item.is_file():
                    if any(part in EXCLUDE_PARTS for part in item.parts):
                        continue
                    if item.suffix == ".pyc":
                        continue
                    arcname = str(item.relative_to(PROJECT_ROOT)).replace("\\", "/")
                    zf.write(item, arcname=arcname)
                    added += 1

    size_mb = OUT_ZIP.stat().st_size / (1024 * 1024)
    print(f"Packaged {added} files into {OUT_ZIP} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
