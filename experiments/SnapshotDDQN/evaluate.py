"""Evaluate a SnapshotDDQN checkpoint in unmodified Breakout on the shared seed benchmark.

Because `scale_value` is strictly monotonic, greedy action selection `argmax_a Q(s, a)` is
identical in scaled and unscaled value space, so evaluation delegates directly to ConceptCheck's
benchmark evaluator on unmodified `ALE/Breakout-v5`.
"""

import argparse
import json
from pathlib import Path
import sys

try:
    from experiments.ConceptCheck.evaluate import evaluate
except ModuleNotFoundError:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from experiments.ConceptCheck.evaluate import evaluate


__all__ = ["evaluate"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1847319063)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-steps", type=int, default=27000)
    args = parser.parse_args()
    if args.episodes <= 0 or args.max_steps <= 0 or not 0 <= args.seed < 2**32:
        parser.error("episodes/max-steps must be positive and seed must fit uint32")
    print(
        json.dumps(
            evaluate(args.model, args.output, args.episodes, args.seed, args.device, args.max_steps)[
                "summary"
            ]
        )
    )
