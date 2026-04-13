"""Reuse ContextSortLM evaluation for surface_pairwisescoring_globalcontext_v4 outputs."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.eval_contextsortlm import main as contextsortlm_main


def main() -> None:  # pragma: no cover - thin wrapper
    contextsortlm_main()


if __name__ == "__main__":
    main()

