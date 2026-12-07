"""Backward-compatible imports for the shared :mod:`JEST.tree_consensus` API."""
from functools import partial
from . import tree_consensus

consensus = partial(tree_consensus.consensus, method="frechet")
run = partial(tree_consensus.run, method="frechet")
from .CTree import TreeConsensusIndex as FrechetTreeIndex

__all__ = ["consensus", "run", "FrechetTreeIndex"]
