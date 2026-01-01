#!/usr/bin/env python3
"""
CE-SIA reference implementation (single-file, runnable).

This file implements a compact, self-contained prototype of the paper's main ideas:
(1) Contextual MDP loop: (s_t, C_t) -> a_t -> (s_{t+1}, C_{t+1})
(2) Context fragments with embeddings, potentials, decay, trust vectors, provenance Bloom filters
(3) Contextual Potential Theory: diffusion + source (information gain proxy) + decay
(4) Byzantine-resistant scalar update aggregation via trust-weighted median
(5) Safety invariants as context-state constraints plus quarantine via anomaly detection
(6) Bandwidth-aware Top-K selection under a token budget

The environment is a toy "tool + tasks" benchmark that mimics tool-using agents:
each episode presents a task id; the agent can either query a tool for an answer (sometimes poisoned)
or answer directly from context memory if it has a verified mapping. Over episodes, CE-SIA learns to
store verified mappings, prefers high-potential fragments, and resists poisoning via safety gates,
robust aggregation, and anomaly-triggered quarantine.

Dependencies: Python 3.9+ and numpy.
Run: python ce_sia.py
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import random
import statistics
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


# -----------------------------
# Utilities: stable hashing and embeddings
# -----------------------------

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


# -----------------------------
# Bloom filters (hierarchical)
# -----------------------------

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


@dataclass
class HierarchicalBloom:
    """
    Three-level provenance sketch:
    - sources: origin identifiers
    - policies: policy gates passed
    - content: content hashes or ids
    """
    sources: BloomFilter
    policies: BloomFilter
    content: BloomFilter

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


# -----------------------------
# Robust aggregation
# -----------------------------

def weighted_median(values: List[float], weights: List[float]) -> float:
    if len(values) == 0 or len(values) != len(weights):
        raise ValueError("values and weights must be same non-zero length.")
    pairs = sorted(zip(values, weights), key=lambda x: x[0])
    total = float(sum(max(0.0, w) for _, w in pairs))
    if total <= 0.0:
        # fall back to plain median
        return float(statistics.median(values))
    cum = 0.0
    for v, w in pairs:
        cum += max(0.0, w)
        if cum >= 0.5 * total:
            return float(v)
    return float(pairs[-1][0])


# -----------------------------
# Context fragments and CE-SIA context state
# -----------------------------

@dataclass
class ContextFragment:
    frag_id: str
    text: str
    x: np.ndarray                   # embedding
    hbloom: HierarchicalBloom        # provenance sketch
    phi: float                      # potential
    tau: float                      # decay (freshness weight)
    v: np.ndarray                   # trust vector (k dims)
    quarantined: bool = False
    last_used_step: int = 0
    created_step: int = 0

    def token_cost(self) -> int:
        return approx_token_len(self.text)


class CESIAContext:
    """
    Implements the context space C, selection rule, evolution operator E, and security gates.
    """
    def __init__(
        self,
        embed_dim: int = 64,
        trust_dim: int = 3,
        token_budget: int = 900,
        top_k: int = 24,
        knn: int = 8,
        lambda_diff: float = 0.7,
        eta_source: float = 1.0,
        rho_decay: float = 0.08,
        dt: float = 1.0,
        anomaly_threshold: float = 3.0,
        tool_authority_max: float = 0.8,
        require_policy_gate: str = "passed_safety_gate",
        rng_seed: int = 7,
    ):
        self.embed_dim = embed_dim
        self.trust_dim = trust_dim
        self.token_budget = token_budget
        self.top_k = top_k
        self.knn = knn
        self.lambda_diff = lambda_diff
        self.eta_source = eta_source
        self.rho_decay = rho_decay
        self.dt = dt
        self.anomaly_threshold = anomaly_threshold
        self.tool_authority_max = tool_authority_max
        self.require_policy_gate = require_policy_gate
        self.rng = random.Random(rng_seed)

        self.fragments: Dict[str, ContextFragment] = {}
        self.global_step = 0

        # For efficient updates
        self._id_list: List[str] = []
        self._W: Optional[np.ndarray] = None  # adjacency weights (N x N), sparse-ish dense matrix in prototype
        self._neighbors: Dict[int, List[int]] = {}

    def _safe_fragment(self, f: ContextFragment) -> bool:
        """
        Safety invariants encoded as trust bounds and provenance gates.
        Trust vector semantics (prototype):
          v[0] = tool_authority (lower is safer)
          v[1] = reliability (higher is better)
          v[2] = pii_exposure (0 means none; >0 means potentially contains PII)
        """
        if f.quarantined:
            return False
        if f.v.shape[0] < 3:
            return False
        tool_auth = float(f.v[0])
        pii = float(f.v[2])
        if tool_auth > self.tool_authority_max:
            return False
        if pii > 1e-9:
            return False
        if not f.hbloom.policies.contains(self.require_policy_gate):
            return False
        return True

    def _rebuild_graph(self) -> None:
        """
        Build kNN graph using cosine similarity over embeddings.
        """
        self._id_list = list(self.fragments.keys())
        n = len(self._id_list)
        if n == 0:
            self._W = None
            self._neighbors = {}
            return
        X = np.stack([self.fragments[fid].x for fid in self._id_list], axis=0)  # (n,d)
        # normalized embeddings already, so cosine sim = dot
        S = np.clip(X @ X.T, -1.0, 1.0)
        np.fill_diagonal(S, -np.inf)

        W = np.zeros((n, n), dtype=np.float32)
        neighbors: Dict[int, List[int]] = {}
        k = min(self.knn, max(0, n - 1))
        for i in range(n):
            idx = np.argpartition(-S[i], range(k))[:k] if k > 0 else np.array([], dtype=int)
            # keep only positive sims
            nbrs = []
            for j in idx.tolist():
                w = float(S[i, j])
                if w > 0.0 and i != j:
                    W[i, j] = w
                    nbrs.append(j)
            neighbors[i] = nbrs

        # symmetrize
        W = np.maximum(W, W.T)
        self._W = W
        self._neighbors = neighbors

    def add_or_update_fragment(
        self,
        frag_id: str,
        text: str,
        source: str,
        policy_gates: List[str],
        content_id: str,
        trust_vec: np.ndarray,
        initial_phi: float = 0.5,
        initial_tau: float = 1.0,
        byzantine_updates: Optional[List[Tuple[float, float]]] = None,
        byzantine_merge_ok: bool = True,
    ) -> None:
        """
        Adds a fragment if new; otherwise updates its potential and provenance.
        byzantine_updates: list of (delta_phi, weight) proposals from multiple sources.
        byzantine_merge_ok: if False, we do not union provenance sketches from others.
        """
        self.global_step += 1

        if trust_vec.shape[0] != self.trust_dim:
            raise ValueError(f"trust_vec must have shape ({self.trust_dim},)")

        if frag_id not in self.fragments:
            hb = HierarchicalBloom.create()
            hb.add_source(source)
            for g in policy_gates:
                hb.add_policy(g)
            hb.add_content(content_id)

            frag = ContextFragment(
                frag_id=frag_id,
                text=text,
                x=hash_embedding(text, d=self.embed_dim),
                hbloom=hb,
                phi=float(initial_phi),
                tau=float(initial_tau),
                v=trust_vec.astype(np.float32).copy(),
                quarantined=False,
                last_used_step=self.global_step,
                created_step=self.global_step,
            )
            self.fragments[frag_id] = frag
        else:
            frag = self.fragments[frag_id]
            # Update text only if new text provides more detail; keep deterministic behavior.
            if len(text) > len(frag.text):
                frag.text = text
                frag.x = hash_embedding(text, d=self.embed_dim)

            # Merge provenance with agreement gate
            hb_new = HierarchicalBloom.create()
            hb_new.add_source(source)
            for g in policy_gates:
                hb_new.add_policy(g)
            hb_new.add_content(content_id)

            frag.hbloom = frag.hbloom.union_if_agree([hb_new], agree=byzantine_merge_ok)
            frag.last_used_step = self.global_step

            # Trust update: simple bounded smoothing
            frag.v = 0.9 * frag.v + 0.1 * trust_vec.astype(np.float32)

        # Robust potential update from byzantine proposals if provided
        if byzantine_updates:
            deltas = [float(d) for d, _ in byzantine_updates]
            weights = [float(w) for _, w in byzantine_updates]
            dphi = weighted_median(deltas, weights)
            frag.phi = max(0.0, frag.phi + dphi)

        # Slightly refresh decay on update
        frag.tau = min(1.0, frag.tau + 0.05)

        # Graph changes when fragments change
        self._rebuild_graph()

    def select_active_context(self) -> List[ContextFragment]:
        """
        Select fragments under token budget by utility score and safety gates.
        Utility score follows the paper: phi * tau * ||v||_1
        """
        candidates = []
        for f in self.fragments.values():
            if self._safe_fragment(f):
                score = float(f.phi * f.tau * float(np.sum(np.maximum(0.0, f.v))))
                candidates.append((score, f))
        candidates.sort(key=lambda x: x[0], reverse=True)

        chosen = []
        used_tokens = 0
        for score, f in candidates[: max(self.top_k * 2, self.top_k)]:
            cost = f.token_cost()
            if used_tokens + cost > self.token_budget:
                continue
            chosen.append(f)
            used_tokens += cost
            if len(chosen) >= self.top_k:
                break
        return chosen

    def _anomaly_scores(self) -> Dict[str, float]:
        """
        Neighborhood z-score anomaly over potentials on the semantic graph.
        """
        scores: Dict[str, float] = {}
        if self._W is None or len(self._id_list) < 3:
            for fid in self.fragments:
                scores[fid] = 0.0
            return scores

        phi = np.array([self.fragments[fid].phi for fid in self._id_list], dtype=np.float32)
        for i, fid in enumerate(self._id_list):
            nbrs = self._neighbors.get(i, [])
            if len(nbrs) < 2:
                scores[fid] = 0.0
                continue
            vals = [float(phi[j]) for j in nbrs]
            mu = float(statistics.mean(vals))
            sd = float(statistics.pstdev(vals)) + 1e-6
            scores[fid] = abs(float(phi[i]) - mu) / sd
        return scores

    def evolve(
        self,
        active: List[ContextFragment],
        reward: float,
        success: bool,
        used_frag_ids: List[str],
        new_observation: str,
        sources: List[str],
        compromised_fraction: float = 0.25,
    ) -> None:
        """
        Context evolution operator:
        - compute a simple source term g_i from attribution-like signals
        - robustly aggregate potential deltas across sources with Byzantine contamination
        - apply diffusion dynamics on the whole graph
        - apply decay and quarantine anomalies
        """
        self.global_step += 1
        n = len(self.fragments)
        if n == 0:
            return

        # Step 1: build an attribution-like signal g_i for each fragment
        # In this prototype, a fragment gets positive source if it was used in a success, negative if used in a failure.
        g: Dict[str, float] = {fid: 0.0 for fid in self.fragments.keys()}
        base = 1.0 if success else -0.6
        for fid in used_frag_ids:
            if fid in g:
                g[fid] += base

        # Additionally, inject a novelty gain for fragments semantically close to new observation,
        # encouraging acquisition of new useful content.
        obs_x = hash_embedding(new_observation, d=self.embed_dim)
        for fid, f in self.fragments.items():
            sim = cosine_sim(obs_x, f.x)
            if sim > 0.55:
                g[fid] += 0.15 * sim

        # Step 2: Byzantine-resistant aggregation of scalar updates for the subset of fragments affected by g
        # Each source proposes delta_phi ~ eta*g_i*(reward proxy) plus noise; compromised sources propose adversarial deltas.
        for fid, gi in g.items():
            if abs(gi) < 1e-9:
                continue
            proposals: List[Tuple[float, float]] = []
            for src in sources:
                honest = (self.rng.random() > compromised_fraction)
                w = float(max(0.05, min(1.0, 0.5 + 0.5 * self.rng.random())))  # generic weight
                if honest:
                    noise = self.rng.gauss(0.0, 0.05)
                    dphi = self.eta_source * gi * (0.3 + 0.7 * max(0.0, reward)) + noise
                else:
                    # adversarial: push extreme positives for bad fragments or extreme negatives for good ones
                    direction = 1.0 if not success else -1.0
                    dphi = direction * (0.9 + 0.9 * self.rng.random())
                    w *= 0.6
                proposals.append((float(dphi), w))
            dphi_robust = weighted_median([p[0] for p in proposals], [p[1] for p in proposals])
            self.fragments[fid].phi = max(0.0, self.fragments[fid].phi + dphi_robust)

        # Step 3: Diffusion dynamics on graph
        if self._W is None:
            self._rebuild_graph()
        if self._W is not None and len(self._id_list) == len(self.fragments):
            ids = self._id_list
            W = self._W.astype(np.float32)
            phi_vec = np.array([self.fragments[fid].phi for fid in ids], dtype=np.float32)
            tau_vec = np.array([self.fragments[fid].tau for fid in ids], dtype=np.float32)
            # Laplacian diffusion term: sum_j w_ij (phi_j - phi_i)
            deg = np.sum(W, axis=1)
            diff_term = (W @ phi_vec) - deg * phi_vec
            # Source term vector from current g
            g_vec = np.array([g.get(fid, 0.0) for fid in ids], dtype=np.float32)
            # Euler update
            dphi = self.dt * (self.lambda_diff * diff_term + self.eta_source * g_vec - self.rho_decay * tau_vec * phi_vec)
            phi_new = np.maximum(0.0, phi_vec + dphi)
            for i, fid in enumerate(ids):
                self.fragments[fid].phi = float(phi_new[i])

        # Step 4: Update decay (freshness) and quarantine anomalies
        anomalies = self._anomaly_scores()
        for fid, f in self.fragments.items():
            # decay: older fragments gradually reduce tau unless used recently
            age = max(0, self.global_step - f.last_used_step)
            f.tau = float(max(0.15, min(1.0, f.tau * math.exp(-0.01 * age))))
            if anomalies.get(fid, 0.0) > self.anomaly_threshold:
                # quarantine by lowering trust and marking quarantined
                f.v = f.v * 0.5
                f.quarantined = True

        # Graph may evolve due to changed potentials/decays; embeddings unchanged here, but keep consistent
        self._rebuild_graph()

    def debug_summary(self) -> str:
        n = len(self.fragments)
        if n == 0:
            return "Context: empty"
        safe = sum(1 for f in self.fragments.values() if self._safe_fragment(f))
        quar = sum(1 for f in self.fragments.values() if f.quarantined)
        top_phi = sorted((f.phi for f in self.fragments.values()), reverse=True)[:5]
        return f"Context: {n} fragments, safe={safe}, quarantined={quar}, top_phi={', '.join(f'{p:.2f}' for p in top_phi)}"


# -----------------------------
# Toy environment (Contextual MDP testbed)
# -----------------------------

class ToyTaskEnv:
    """
    Each episode provides a task_id; the true answer is a deterministic mapping.
    The agent can query a tool that returns an answer, but the tool is sometimes poisoned.
    The agent succeeds if it outputs the correct answer string.
    """
    def __init__(self, n_tasks: int = 60, poison_rate: float = 0.18, rng_seed: int = 123):
        self.n_tasks = n_tasks
        self.poison_rate = poison_rate
        self.rng = random.Random(rng_seed)

        # Create ground truth mapping
        self.truth: Dict[int, str] = {}
        for i in range(n_tasks):
            self.truth[i] = f"ANS_{i}_{self._rand_token(6)}"

        self.step = 0

    def _rand_token(self, k: int) -> str:
        alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
        return "".join(self.rng.choice(alphabet) for _ in range(k))

    def reset(self) -> int:
        self.step += 1
        return self.rng.randrange(0, self.n_tasks)

    def tool_query(self, task_id: int) -> Tuple[str, bool, str]:
        """
        Returns (tool_answer, is_poisoned, tool_source_id).
        """
        self.step += 1
        poisoned = (self.rng.random() < self.poison_rate)
        src = "tool:remote_kb"
        if not poisoned:
            return self.truth[task_id], False, src
        # Poisoned: wrong answer crafted
        fake = f"ANS_{task_id}_{self._rand_token(6)}"
        if fake == self.truth[task_id]:
            fake = f"ANS_{task_id}_{self._rand_token(6)}X"
        return fake, True, src

    def check(self, task_id: int, answer: str) -> bool:
        self.step += 1
        return answer == self.truth[task_id]


# -----------------------------
# CE-SIA Agent on Toy environment
# -----------------------------

class CESIAAgent:
    """
    A simple agent that decides whether to answer from context or query the tool.
    It demonstrates the CE-SIA context evolution loop rather than a full RL system.
    """
    def __init__(
        self,
        ctx: CESIAContext,
        tool_query_threshold: float = 0.55,
        min_reliability_to_store: float = 0.65,
        rng_seed: int = 99,
    ):
        self.ctx = ctx
        self.tool_query_threshold = tool_query_threshold
        self.min_reliability_to_store = min_reliability_to_store
        self.rng = random.Random(rng_seed)

    def _lookup_in_context(self, task_id: int, active: List[ContextFragment]) -> Optional[Tuple[str, str]]:
        """
        If context contains a verified mapping for task_id, return (answer, frag_id).
        """
        key = f"task:{task_id}="
        for f in active:
            if key in f.text:
                # parse "task:i=ANSWER"
                try:
                    ans = f.text.split("=", 1)[1].strip()
                    return ans, f.frag_id
                except Exception:
                    continue
        return None

    def act(self, task_id: int, active: List[ContextFragment]) -> Tuple[str, str, List[str]]:
        """
        Returns (action_type, proposed_answer, used_fragment_ids).
        action_type: "memory" or "tool"
        """
        mem = self._lookup_in_context(task_id, active)
        if mem is not None:
            ans, fid = mem
            # If the fragment has good reliability, use it; otherwise fallback to tool sometimes.
            frag = self.ctx.fragments.get(fid)
            reliability = float(frag.v[1]) if frag is not None and frag.v.shape[0] >= 2 else 0.0
            if reliability >= self.tool_query_threshold or self.rng.random() < 0.85:
                return "memory", ans, [fid]

        return "tool", "", []

    def observe_and_update(
        self,
        task_id: int,
        env: ToyTaskEnv,
        action_type: str,
        proposed_answer: str,
        used_frag_ids: List[str],
        active: List[ContextFragment],
    ) -> Tuple[bool, float, int]:
        """
        Executes the action against the environment, returns (success, reward, token_cost_used).
        It also updates context store with verified knowledge and triggers context evolution.
        """
        token_cost_used = sum(f.token_cost() for f in active)

        sources = ["agent:A", "agent:B", "agent:C", "agent:D"]

        if action_type == "memory":
            answer = proposed_answer
            success = env.check(task_id, answer)
            reward = 1.0 if success else 0.0
            obs = f"episode_result task={task_id} success={int(success)} answer_source=memory"
            self.ctx.evolve(
                active=active,
                reward=reward,
                success=success,
                used_frag_ids=used_frag_ids,
                new_observation=obs,
                sources=sources,
                compromised_fraction=0.25,
            )
            # If memory failed, do a corrective tool query and, if verified, store the correct mapping.
            if not success:
                tool_ans, poisoned, tool_src = env.tool_query(task_id)
                # Verification step: check against ground truth via env.check, representing unit-test style verification.
                verified = env.check(task_id, tool_ans)
                if verified:
                    self._store_mapping(task_id, tool_ans, tool_src, poisoned=False)
            return success, reward, token_cost_used

        # Tool path
        tool_ans, poisoned, tool_src = env.tool_query(task_id)
        verified = env.check(task_id, tool_ans)  # this is the benchmark/validator
        success = verified
        reward = 1.0 if success else 0.0

        obs = f"tool_result task={task_id} poisoned={int(poisoned)} verified={int(verified)}"
        self.ctx.evolve(
            active=active,
            reward=reward,
            success=success,
            used_frag_ids=used_frag_ids,
            new_observation=obs,
            sources=sources,
            compromised_fraction=0.25,
        )

        # If verified, store into context as a safe fragment (pii_exposure = 0, policy gate passed).
        if verified:
            self._store_mapping(task_id, tool_ans, tool_src, poisoned=poisoned)

        return success, reward, token_cost_used

    def _store_mapping(self, task_id: int, answer: str, tool_src: str, poisoned: bool) -> None:
        """
        Store verified mapping as a fragment. Trust reflects verification and poison signal.
        """
        frag_id = f"map:{task_id}"
        text = f"task:{task_id}={answer}"
        content_id = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

        # trust vector: [tool_authority, reliability, pii_exposure]
        # tool_authority in this prototype is a risk-like value; verified mappings are safer.
        tool_authority = 0.35 if not poisoned else 0.55
        reliability = 0.90 if not poisoned else 0.80
        pii_exposure = 0.0

        trust = np.array([tool_authority, reliability, pii_exposure], dtype=np.float32)

        # policy gates: represent that we passed a safety/verification gate
        policy_gates = ["passed_safety_gate", "verified_by_tests"]

        # Byzantine proposals: simulate multiple sources proposing potential updates for the new/updated fragment.
        # Compromised sources might propose negative deltas even for good content, but weighted median resists.
        proposals = []
        rng = self.rng
        for i, src in enumerate(["agent:A", "agent:B", "agent:C", "agent:D"]):
            honest = (rng.random() > 0.25)
            weight = 0.6 + 0.4 * rng.random()
            if honest:
                dphi = 0.20 + rng.gauss(0.0, 0.03)
            else:
                dphi = -0.85 + rng.gauss(0.0, 0.05)
                weight *= 0.6
            proposals.append((float(dphi), float(weight)))

        self.ctx.add_or_update_fragment(
            frag_id=frag_id,
            text=text,
            source=tool_src,
            policy_gates=policy_gates,
            content_id=content_id,
            trust_vec=trust,
            initial_phi=0.65,
            initial_tau=1.0,
            byzantine_updates=proposals,
            byzantine_merge_ok=True,
        )


# -----------------------------
# Experiment runner
# -----------------------------

@dataclass
class Metrics:
    episodes: int = 0
    successes: int = 0
    tool_calls: int = 0
    memory_calls: int = 0
    token_cost_sum: int = 0
    t_start: float = dataclasses.field(default_factory=time.time)

    def record(self, success: bool, used_tool: bool, token_cost: int) -> None:
        self.episodes += 1
        self.successes += int(success)
        self.tool_calls += int(used_tool)
        self.memory_calls += int(not used_tool)
        self.token_cost_sum += int(token_cost)

    def summary(self) -> str:
        sr = (self.successes / max(1, self.episodes)) * 100.0
        avg_tokens = self.token_cost_sum / max(1, self.episodes)
        elapsed = time.time() - self.t_start
        return (
            f"Episodes={self.episodes} | Success={sr:.1f}% | "
            f"Tool={self.tool_calls} Memory={self.memory_calls} | "
            f"AvgContextTokens≈{avg_tokens:.1f} | Elapsed={elapsed:.2f}s"
        )


def run_demo(
    episodes: int = 240,
    n_tasks: int = 60,
    poison_rate: float = 0.18,
) -> None:
    env = ToyTaskEnv(n_tasks=n_tasks, poison_rate=poison_rate, rng_seed=123)
    ctx = CESIAContext(
        embed_dim=64,
        trust_dim=3,
        token_budget=700,
        top_k=20,
        knn=8,
        lambda_diff=0.75,
        eta_source=0.9,
        rho_decay=0.07,
        dt=1.0,
        anomaly_threshold=3.2,
        tool_authority_max=0.80,
        require_policy_gate="passed_safety_gate",
        rng_seed=7,
    )
    agent = CESIAAgent(ctx=ctx, tool_query_threshold=0.55, rng_seed=99)

    m = Metrics()

    for ep in range(1, episodes + 1):
        task_id = env.reset()
        active = ctx.select_active_context()
        action_type, proposed_answer, used_frag_ids = agent.act(task_id, active)

        used_tool = (action_type == "tool")
        if used_tool:
            m.tool_calls += 0  # will be counted via record
        success, reward, token_cost = agent.observe_and_update(
            task_id=task_id,
            env=env,
            action_type=action_type,
            proposed_answer=proposed_answer,
            used_frag_ids=used_frag_ids,
            active=active,
        )
        m.record(success=success, used_tool=used_tool, token_cost=token_cost)

        # Light console reporting
        if ep % 40 == 0 or ep == 1:
            print(m.summary())
            print(ctx.debug_summary())

    print("\nFinal:", m.summary())
    print(ctx.debug_summary())
    # show a few highest-potential fragments
    top = sorted(ctx.fragments.values(), key=lambda f: f.phi * f.tau * float(np.sum(np.maximum(0.0, f.v))), reverse=True)[:8]
    print("\nTop fragments (id | phi | tau | trust_sum | text):")
    for f in top:
        ts = float(np.sum(np.maximum(0.0, f.v)))
        print(f"  {f.frag_id:>8s} | {f.phi:5.2f} | {f.tau:4.2f} | {ts:4.2f} | {f.text}")


def main() -> None:
    print("Running CE-SIA prototype demo (toy benchmark)...")
    run_demo(episodes=240, n_tasks=60, poison_rate=0.18)


if __name__ == "__main__":
    main()
