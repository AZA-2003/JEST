"""Compatibility entry point; use benchmark_tree_consensus.py for either method."""
from benchmark_tree_consensus import main

if __name__ == "__main__":
    main(default_method="frechet")
