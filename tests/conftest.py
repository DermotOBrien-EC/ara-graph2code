"""Shared test plumbing.

``requires_upstream`` skips tests that exercise Step-1 ``generate()``/graph
building, which loads the authors' reference implementation from the
GITIGNORED ``upstream_ara/`` extraction (deliberately never committed —
contamination discipline + licensing). On a machine without the extraction
(CI, a fresh clone) those tests SKIP with a reason instead of mass-failing;
everything Step-2 and every self-contained Step-1 test still runs.
"""

from __future__ import annotations

from pathlib import Path

import pytest

_UPSTREAM_SCORING = (
    Path(__file__).resolve().parents[1]
    / "upstream_ara"
    / "src"
    / "ara_pipeline"
    / "repro_scoring.py"
)

requires_upstream = pytest.mark.skipif(
    not _UPSTREAM_SCORING.exists(),
    reason="upstream_ara/ reference extraction not present on this machine "
    "(gitignored; Step-1 generate() loads its graph builder)",
)
