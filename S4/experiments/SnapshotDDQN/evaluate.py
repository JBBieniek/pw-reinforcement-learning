"""Evaluate a SnapshotDDQN checkpoint in unmodified Breakout on the shared seed benchmark.

Because `scale_value` is strictly monotonic, greedy action selection `argmax_a Q(s, a)` is
identical in scaled and unscaled value space, so evaluation delegates directly to ConceptCheck's
benchmark evaluator on unmodified `ALE/Breakout-v5`.
"""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.ConceptCheck.evaluate import evaluate, main

__all__ = ["evaluate"]


if __name__ == "__main__":
    main()
