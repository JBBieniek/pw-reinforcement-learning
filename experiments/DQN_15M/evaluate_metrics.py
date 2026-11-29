"""
Convenience entry point for testing and evaluating DQN-15M metrics:
- Average points achieved per agent
- Relative stability (std dev / mean)
- Average platform (paddle) hits and standard deviation
- Generates 4-panel visual metrics plot across 20 standard game mode runs
"""
import os
import sys

# Ensure experiment directory is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test import main

if __name__ == "__main__":
    main()

