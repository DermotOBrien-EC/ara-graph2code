"""Executable module shim for ``python -m ara_step1_graph2code``."""

from __future__ import annotations

from .cli import main

raise SystemExit(main())
