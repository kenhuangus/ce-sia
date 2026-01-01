"""
Core CE-SIA components: Context fragments and the contextual MDP context space.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import random
import statistics
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.asymmetric.padding import PSS, MGF1
from cryptography.hazmat.primitives.serialization import Encoding, PrivateFormat, NoEncryption

from .bloom import HierarchicalBloom
from .security import weighted_median
from .utils import approx_token_len, cosine_sim, hash_embedding


@dataclass
class ContextFragment:
    frag_id: str
    text: str
    x: np.ndarray                   # embedding
    hbloom: HierarchicalBloom        # provenance sketch
    phi: float                      # potential
    tau: float                      # decay (freshness weight)
    v: np.ndarray                   # trust vector (k dims)
    content_hash: str = ""          # SHA-256 hash of content
    signature: bytes = b""          # cryptographic signature (placeholder for now)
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

        # Cryptographic key for signing fragments
        self._private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

        self.fragments: Dict[str, ContextFragment] = {}
        self.global_step = 0
        self.energy_history: List[float] = []  # Track energy functional over time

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

        # Compute content hash and cryptographic signature
        content_hash = hashlib.sha256(text.encode('utf-8')).hexdigest()
        frag.content_hash = content_hash
        signature = self._private_key.sign(
            content_hash.encode('utf-8'),
            PSS(mgf=MGF1(hashes.SHA256()), salt_length=PSS.MAX_LENGTH),
            hashes.SHA256()
        )
        frag.signature = signature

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

        # Track energy functional for convergence analysis
        self.energy_history.append(self.compute_energy())

        # Graph may evolve due to changed potentials/decays; embeddings unchanged here, but keep consistent
        self._rebuild_graph()

    def compute_energy(self, g_vec: Optional[np.ndarray] = None) -> float:
        """
        Compute the convex energy functional E(phi) = 1/2 lambda phi^T L phi + 1/2 rho |phi|^2 - eta r^T phi
        As per Section 3.2 of the paper.
        """
        if self._W is None or len(self._id_list) != len(self.fragments):
            return 0.0

        ids = self._id_list
        L = np.diag(np.sum(self._W, axis=1)) - self._W  # Laplacian matrix
        phi_vec = np.array([self.fragments[fid].phi for fid in ids], dtype=np.float32)

        if g_vec is None:
            g_vec = np.zeros(len(ids), dtype=np.float32)  # Default to zero if no source

        energy = (0.5 * self.lambda_diff * phi_vec.T @ L @ phi_vec +
                  0.5 * self.rho_decay * np.sum(phi_vec**2) -
                  self.eta_source * g_vec.T @ phi_vec)
        return float(energy)

    def debug_summary(self) -> str:
        n = len(self.fragments)
        if n == 0:
            return "Context: empty"
        safe = sum(1 for f in self.fragments.values() if self._safe_fragment(f))
        quar = sum(1 for f in self.fragments.values() if f.quarantined)
        top_phi = sorted((f.phi for f in self.fragments.values()), reverse=True)[:5]
        return f"Context: {n} fragments, safe={safe}, quarantined={quar}, top_phi={', '.join(f'{p:.2f}' for p in top_phi)}"
