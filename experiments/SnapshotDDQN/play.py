"""Run a trained SnapshotDDQN checkpoint headlessly for stats and/or watch a live game."""

from pathlib import Path
import sys

try:
    from experiments.ConceptCheck.play import main, make_breakout_env, play_episode
except ModuleNotFoundError:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from experiments.ConceptCheck.play import main, make_breakout_env, play_episode


__all__ = ["main", "make_breakout_env", "play_episode"]


if __name__ == "__main__":
    main()
