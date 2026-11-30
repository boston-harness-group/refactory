"""Shared LibreOffice stand-in for SpreadsheetBench V2 tests."""
from __future__ import annotations

from pathlib import Path


def make_fake_lo(folder: Path) -> Path:
    """Create a LibreOffice stand-in directory with soffice and python stubs.

    ``soffice --version`` prints ``LibreOffice stand-in`` (used to detect the
    mode).  ``python`` copies the workbook without recalculating — the minimum
    the V2 grader needs to run.
    """
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "soffice").write_text("#!/bin/sh\necho 'LibreOffice stand-in'\n")
    (folder / "python").write_text(
        '#!/bin/sh\nfor a; do src=$dst; dst=$a; done\n'
        'cp "$src" "$dst" && echo \'{"ok": true}\'\n'
    )
    for name in ("soffice", "python"):
        (folder / name).chmod(0o755)
    return folder
