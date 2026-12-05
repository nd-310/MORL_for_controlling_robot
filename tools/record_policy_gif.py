"""CLI entry point for the GIF recorder in simulation."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulation.record_policy_gif import main


if __name__ == "__main__":
    raise SystemExit(main())
