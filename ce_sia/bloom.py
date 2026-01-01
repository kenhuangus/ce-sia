"""
Bloom filters for provenance tracking in CE-SIA.
"""

from __future__ import annotations

from typing import List

import numpy as np


class BloomFilter:
    """
    Simple Bloom filter with k hashes and m bits.
    Uses keyed BLAKE2b for stable hashing with independent salts per hash index.
    """
    def __init__(self, m_bits: int = 2048, k_hashes: int = 6, key: bytes = b"ce-sia-bloom"):
        if m_bits <= 0 or k_hashes <= 0:
            raise ValueError("m_bits and k_hashes must be positive.")
        self.m_bits = m_bits
        self.k_hashes = k_hashes
        self.key = key
        self.bits = bytearray((m_bits + 7) // 8)

    def _indices(self, item: str) -> List[int]:
        from .utils import _blake_digest  # Import here to avoid circular
        raw = item.encode("utf-8")
        idx = []
        for i in range(self.k_hashes):
            salt = i.to_bytes(2, "little", signed=False)
            digest = _blake_digest(raw + salt, digest_size=8, key=self.key)
            v = int.from_bytes(digest, "little", signed=False)
            idx.append(v % self.m_bits)
        return idx

    def add(self, item: str) -> None:
        for bit in self._indices(item):
            self.bits[bit >> 3] |= (1 << (bit & 7))

    def contains(self, item: str) -> bool:
        for bit in self._indices(item):
            if (self.bits[bit >> 3] & (1 << (bit & 7))) == 0:
                return False
        return True

    def union_inplace(self, other: "BloomFilter") -> None:
        if self.m_bits != other.m_bits or self.k_hashes != other.k_hashes:
            raise ValueError("Bloom filters must have same parameters to union.")
        for i in range(len(self.bits)):
            self.bits[i] |= other.bits[i]

    def copy(self) -> "BloomFilter":
        bf = BloomFilter(self.m_bits, self.k_hashes, self.key)
        bf.bits = bytearray(self.bits)
        return bf


class HierarchicalBloom:
    """
    Three-level provenance sketch:
    - sources: origin identifiers
    - policies: policy gates passed
    - content: content hashes or ids
    """
    def __init__(self, sources: BloomFilter, policies: BloomFilter, content: BloomFilter):
        self.sources = sources
        self.policies = policies
        self.content = content

    @staticmethod
    def create(m_bits: int = 2048, k_hashes: int = 6) -> "HierarchicalBloom":
        return HierarchicalBloom(
            sources=BloomFilter(m_bits, k_hashes, key=b"ce-sia-bloom-sources"),
            policies=BloomFilter(m_bits, k_hashes, key=b"ce-sia-bloom-policies"),
            content=BloomFilter(m_bits, k_hashes, key=b"ce-sia-bloom-content"),
        )

    def add_source(self, src: str) -> None:
        self.sources.add(src)

    def add_policy(self, pol: str) -> None:
        self.policies.add(pol)

    def add_content(self, c: str) -> None:
        self.content.add(c)

    def union_if_agree(self, others: List["HierarchicalBloom"], agree: bool) -> "HierarchicalBloom":
        out = HierarchicalBloom(
            sources=self.sources.copy(),
            policies=self.policies.copy(),
            content=self.content.copy(),
        )
        if agree:
            for hb in others:
                out.sources.union_inplace(hb.sources)
                out.policies.union_inplace(hb.policies)
                out.content.union_inplace(hb.content)
        return out
