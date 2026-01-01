"""
Utilities for CE-SIA: stable hashing, embeddings, and token counting.
"""

from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Optional, Tuple

import numpy as np


def _blake_digest(data: bytes, digest_size: int = 32, key: bytes = b"") -> bytes:
    h = hashlib.blake2b(data, digest_size=digest_size, key=key)
    return h.digest()


def hash_embedding(text: str, d: int = 64, key: bytes = b"ce-sia-embed") -> np.ndarray:
    """
    Deterministic pseudo-embedding from text -> R^d using BLAKE2b expansion.
    This avoids external model dependencies while remaining stable and reproducible.
    """
    if d <= 0:
        raise ValueError("Embedding dimension d must be positive.")
    blocks = (d + 15) // 16
    out = []
    for i in range(blocks):
        msg = (f"{i}|{text}").encode("utf-8")
        digest = _blake_digest(msg, digest_size=64, key=key)
        for j in range(0, 64, 4):
            # map 32-bit chunk to float in roughly [-1, 1]
            u = int.from_bytes(digest[j:j+4], "little", signed=False)
            out.append(((u / 2**32) * 2.0) - 1.0)
            if len(out) >= d:
                break
        if len(out) >= d:
            break
    v = np.array(out[:d], dtype=np.float32)
    n = np.linalg.norm(v) + 1e-12
    return v / n


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(np.dot(a, b) / denom)


def approx_token_len(text: str) -> int:
    """
    Token proxy: typical English token length is ~4 chars/token on average.
    """
    return max(1, (len(text) + 3) // 4)
