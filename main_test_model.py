"""Convenience entry point for evaluating the new PPO checkpoint."""
import sys
from racing_rl.cli import main

if __name__ == "__main__":
    sys.argv.insert(1, "evaluate")
    main()
