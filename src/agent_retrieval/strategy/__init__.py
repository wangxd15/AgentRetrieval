"""Active query strategy helpers (decomposition, statistical expansion, JEV config constants)."""

from agent_retrieval.strategy import decompose, expand, jev_config
from agent_retrieval.strategy.expand import ExpandDeps, expand_terms, run_expand_terms

__all__ = [
    "ExpandDeps",
    "decompose",
    "expand",
    "expand_terms",
    "jev_config",
    "run_expand_terms",
]
