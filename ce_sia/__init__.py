"""
CE-SIA: Context Engineering for Self-Improving Agents

A framework for context engineering as a control problem in contextual MDPs.
"""

from .core import CESIAContext, ContextFragment
from .agent import CESIAAgent
from .environment import ToyTaskEnv
from .utils import hash_embedding, cosine_sim, approx_token_len

__version__ = "0.1.0"
__all__ = [
    "CESIAContext",
    "ContextFragment",
    "CESIAAgent",
    "ToyTaskEnv",
    "hash_embedding",
    "cosine_sim",
    "approx_token_len",
]
