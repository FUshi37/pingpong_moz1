"""Compatibility imports for historical ``training_state`` pickle identities.

New code imports ``pingpong_controller.algorithms.state`` directly.
"""

if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from pingpong_controller.algorithms.state import (
    CmdpBatch, OptimState, PpoBatch, RunnerState, TrainState, Transition,
)

__all__ = ["CmdpBatch", "OptimState", "PpoBatch", "RunnerState", "TrainState", "Transition"]
