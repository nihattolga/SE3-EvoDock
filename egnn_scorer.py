import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.utils import scatter


# ════════════════════════════════════════════════════════════════════════════════
# 1. EQUIVARIANT BUILDING BLOCKS (Batch-Safe)
# ════════════════════════════════════════════════════════════════════════════════

class EquivariantLayerNorm(nn.Module):
    def __init__(self, scalar_dim: int, vector_dim: int = 0, eps: float = 1e-6):
        super().__init__()
        self.scalar_norm = nn.LayerNorm(scalar_dim, eps=eps)
        self.vector_norm = nn.LayerNorm(vector_dim, eps=eps) if vector_dim > 0 else None

    def forward(self, s: torch.Tensor, v: Optional[torch.Tensor] = None):
        s = self.scalar_norm(s)
        if v is not None and self.vector_norm is not None:
            norm = torch.norm(v, dim=-1, keepdim=True).clamp(min=1e-8)
            v = v / norm * self.vector_norm(norm.squeeze(-1)).unsqueeze(-1)
        return s, v


class EquivariantMessagePassing(nn.Module):
    """SE(3)-equivariant message passing over scalar (invariant) and vector (equivariant) channels."""

    def __init__(self, scalar_dim: int, vector_dim: int, edge_dim: int, hidden_dim: Optional[int] = None):
        super().__init__()
        hidden_dim = hidden_dim or scalar_dim * 2
        self.scalar_dim = scalar_dim
        self.vector_dim = vector_dim

        self.edge_net = nn.Sequential(
            nn.Linear(scalar_dim * 2 + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, scalar_dim + 1),
        )
        self.vector_net = nn.Sequential(
            nn.Linear(scalar_dim * 2 + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, vector_dim),
        ) if vector_dim > 0 else None

        self.update_net = nn.Sequential(
            nn.Linear(scalar_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, scalar_dim),
        )
        self.vector_update = nn.Linear(vector_dim * 2, vector_dim, bias=False) if vector_dim > 0 else None

    def forward(
        self,
        s: torch.Tensor,
        v: Optional[torch.Tensor],
        pos: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        src, dst = edge_index[0], edge_index[1]
        s_i, s_j = s[dst], s[src]
        rel_pos = pos[src] - pos[dst]
        dist = torch.norm(rel_pos, dim=-1, keepdim=True)
        direction = rel_pos / (dist + 1e-8)

        edge_input = torch.cat([s_i, s_j, edge_attr], dim=-1)
        edge_out = self.edge_net(edge_input)
        scalar_msg = edge_out[:, :-1] * torch.sigmoid(edge_out[:, -1:])

        n_nodes = s.size(0)
        s_agg = scatter(scalar_msg, dst, dim=0, dim_size=n_nodes, reduce="mean")
        s_out = self.update_net(torch.cat([s, s_agg], dim=-1))

        v_out = None
        if v is not None and self.vector_net is not None and self.vector_update is not None:
            v_weight = self.vector_net(edge_input)
            vector_msg = v_weight.unsqueeze(-1) * direction.unsqueeze(1)
            v_agg = scatter(vector_msg, dst, dim=0, dim_size=n_nodes, reduce="mean")
            v_cat = torch.cat([v, v_agg], dim=1).permute(0, 2, 1)
            v_out = self.vector_update(v_cat).permute(0, 2, 1)

        return s_out, v_out


class BatchSafeCrossAttention(nn.Module):
    """Cross-attention between atoms and residues strictly masked by graph batch ID."""

    def __init__(self, scalar_dim: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = scalar_dim // num_heads
        assert scalar_dim % num_heads == 0

        self.q_proj = nn.Linear(scalar_dim, scalar_dim)
        self.k_proj = nn.Linear(scalar_dim, scalar_dim)
        self.v_proj = nn.Linear(scalar_dim, scalar_dim)
        self.out_proj = nn.Linear(scalar_dim, scalar_dim)
        self.scale = math.sqrt(self.head_dim)

    def forward(
        self,
        q_s: torch.Tensor,
        k_s: torch.Tensor,
        q_pos: torch.Tensor,
        k_pos: torch.Tensor,
        q_batch: torch.Tensor,
        k_batch: torch.Tensor,
    ) -> torch.Tensor:
        N_q, N_k = q_s.size(0), k_s.size(0)
        Q = self.q_proj(q_s).view(N_q, self.num_heads, self.head_dim)
        K = self.k_proj(k_s).view(N_k, self.num_heads, self.head_dim)
        V = self.v_proj(k_s).view(N_k, self.num_heads, self.head_dim)

        attn = torch.einsum("qhd,khd->qhk", Q, K) / self.scale
        dist = torch.cdist(q_pos, k_pos)
        attn = attn - (dist / 5.0).unsqueeze(1)

        # Mask out cross-graph pairs so atoms never attend to another complex in the batch
        same_graph = q_batch.unsqueeze(1) == k_batch.unsqueeze(0)  # [N_q, N_k]
        attn = attn.masked_fill(~same_graph.unsqueeze(1), float("-inf"))

        attn = F.softmax(attn, dim=-1)
        out = torch.einsum("qhk,khd->qhd", attn, V).reshape(N_q, -1)
        return self.out_proj(out)


# ════════════════════════════════════════════════════════════════════════════════
# 2. MULTI-SCALE EGNN SCORER (Semi-Supervised: Affinity + Pose + Denoising)
# ════════════════════════════════════════════════════════════════════════════════

class EGNNEncoder(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, scalar_dim: int = 128, vector_dim: int = 16, num_layers: int = 4, dropout: float = 0.1):
        super().__init__()
        self.node_embed = nn.Sequential(
            nn.Linear(node_dim, scalar_dim),
            nn.LayerNorm(scalar_dim),
            nn.SiLU(),
            nn.Linear(scalar_dim, scalar_dim),
        )
        self.edge_embed = nn.Sequential(
            nn.Linear(edge_dim, scalar_dim // 2),
            nn.SiLU(),
            nn.Linear(scalar_dim // 2, scalar_dim // 2),
        )
        self.layers = nn.ModuleList([
            EquivariantMessagePassing(scalar_dim, vector_dim, scalar_dim // 2)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([EquivariantLayerNorm(scalar_dim, vector_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.vector_dim = vector_dim

    def forward(self, x: torch.Tensor, pos: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        s = self.node_embed(x)
        e = self.edge_embed(edge_attr)
        v = torch.zeros(s.size(0), self.vector_dim, 3, device=s.device)

        for layer, norm in zip(self.layers, self.norms):
            s_res, v_res = layer(s, v, pos, edge_index, e)
            s = s + self.dropout(s_res)
            if v_res is not None:
                v = v + v_res
            s, v = norm(s, v)

        return s, v


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal timestep embedding (same family as zero_com_diffusion) for noise conditioning."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: [B] float in [0, 1] -> [B, dim]"""
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(1, half - 1)
        )
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class MultiScaleEGNNScorer(nn.Module):
    """
    Hierarchical Atom -> Residue -> Global SE(3)-Equivariant Scorer.
    Supports semi-supervised training:
      1. Supervised binding affinity regression (on labeled subset)
      2. Self-supervised 3D ligand denoising (on 100% of complexes)
      3. Self-supervised native vs. decoy pose ranking (on 100% of complexes)
    """

    def __init__(
        self,
        node_dim: int = 51,
        edge_dim: int = 26,
        scalar_dim: int = 128,
        vector_dim: int = 16,
        num_layers: int = 4,
        dropout: float = 0.1,
        timesteps: int = 250,
    ):
        super().__init__()
        self.timesteps = timesteps
        self.atom_encoder = EGNNEncoder(
            node_dim, edge_dim, scalar_dim, vector_dim, num_layers, dropout
        )
        self.res_to_atom_attn = BatchSafeCrossAttention(scalar_dim, num_heads=4)

        # Noise-conditioning: inject diffusion timestep into scalar features
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(scalar_dim),
            nn.Linear(scalar_dim, scalar_dim),
            nn.SiLU(),
            nn.Linear(scalar_dim, scalar_dim),
        )

        # Equivariant 3D displacement head (for self-supervised ligand coordinate denoising)
        self.denoise_vector_head = nn.Linear(vector_dim, 1, bias=False)

        # Pose quality head (distinguishes native crystal poses from perturbed decoys)
        self.pose_head = nn.Sequential(
            nn.Linear(scalar_dim * 2, scalar_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(scalar_dim, 1),
        )

        # Binding affinity head (pKd / pKi)
        self.affinity_head = nn.Sequential(
            nn.Linear(scalar_dim * 2, scalar_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(scalar_dim, 1),
        )

    def forward(self, batch: Union[Batch, Data], t: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        x, pos, edge_index, edge_attr = batch.x, batch.pos, batch.edge_index, batch.edge_attr
        b_idx = getattr(batch, "batch", None)
        if b_idx is None:
            b_idx = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        lig_mask = getattr(
            batch, "ligand_mask", torch.zeros(x.size(0), dtype=torch.bool, device=x.device)
        ).bool()
        res_ids = getattr(batch, "residue_ids", None)

        atom_s, atom_v = self.atom_encoder(x, pos, edge_index, edge_attr)

        # Inject diffusion timestep conditioning into scalar node features
        if t is not None:
            t_emb = self.time_mlp(t.float() / self.timesteps)  # [B, scalar_dim]
            atom_s = atom_s + t_emb[b_idx]

        # Hierarchical residue pooling (offset residue_ids per graph in batch so graphs never collide)
        if res_ids is not None:
            num_graphs = int(b_idx.max().item()) + 1
            global_res_id = torch.zeros_like(res_ids)
            offset = 0
            for g in range(num_graphs):
                g_mask = b_idx == g
                r_g = res_ids[g_mask]
                _, inv = torch.unique(r_g, return_inverse=True)
                global_res_id[g_mask] = inv + offset
                offset += int(inv.max().item()) + 1

            res_s = scatter(atom_s, global_res_id, dim=0, reduce="mean")
            res_pos = scatter(pos, global_res_id, dim=0, reduce="mean")
            res_batch = scatter(b_idx, global_res_id, dim=0, reduce="max")

            atom_s = atom_s + self.res_to_atom_attn(
                atom_s, res_s, pos, res_pos, b_idx, res_batch
            )

        # Pool separate ligand and pocket representations per graph
        num_graphs = int(b_idx.max().item()) + 1
        lig_feat = scatter(
            atom_s[lig_mask], b_idx[lig_mask], dim=0, dim_size=num_graphs, reduce="mean"
        )
        pocket_feat = scatter(
            atom_s[~lig_mask], b_idx[~lig_mask], dim=0, dim_size=num_graphs, reduce="mean"
        )
        complex_emb = torch.cat([lig_feat, pocket_feat], dim=-1)  # [B, 2*D]

        affinity_pred = self.affinity_head(complex_emb).squeeze(-1)  # [B]
        pose_logit = self.pose_head(complex_emb).squeeze(-1)         # [B]
        denoise_vec = self.denoise_vector_head(atom_v.permute(0, 2, 1)).squeeze(-1)  # [N, 3]

        return {
            "affinity": affinity_pred,
            "pose_logit": pose_logit,
            "denoise_vec": denoise_vec,
            "complex_emb": complex_emb,
        }


# ════════════════════════════════════════════════════════════════════════════════
# 3. SEMI-SUPERVISED TRAINER & DEEP ENSEMBLE UCB SCORER
# ════════════════════════════════════════════════════════════════════════════════

def make_perturbed_batch(batch: Batch, noise_std: float = 0.75) -> Tuple[Batch, torch.Tensor]:
    """Creates a noisy ligand pose copy on-the-fly for self-supervised denoising & decoy ranking."""
    noisy_batch = batch.clone()
    lig_mask = noisy_batch.ligand_mask.bool()
    noise = torch.zeros_like(noisy_batch.pos)
    noise[lig_mask] = torch.randn_like(noisy_batch.pos[lig_mask]) * noise_std
    noisy_batch.pos = noisy_batch.pos + noise
    return noisy_batch, noise


def train_one_epoch(
    model: MultiScaleEGNNScorer,
    loader,
    optimizer: torch.optim.Optimizer,
    device: str,
    grad_accum: int = 1,
    amp: bool = False,
) -> Dict[str, float]:
    model.train()
    totals = {"loss": 0.0, "aff": 0.0, "pose": 0.0, "denoise": 0.0, "steps": 0, "aff_steps": 0}
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    for i, batch in enumerate(loader):
        batch = batch.to(device)

        with torch.amp.autocast("cuda", enabled=amp):
            # 1. Native crystal pose pass
            out_native = model(batch)

            # 2. Perturbed decoy pose pass (self-supervised on 100% of data)
            noisy_batch, added_noise = make_perturbed_batch(batch, noise_std=0.8)
            out_noisy = model(noisy_batch)

            # Self-supervised 3D denoising loss (predict -added_noise on ligand atoms)
            lig_mask = batch.ligand_mask.bool()
            loss_denoise = F.mse_loss(out_noisy["denoise_vec"][lig_mask], -added_noise[lig_mask])

            # Self-supervised pose ranking loss (native pose score > noisy pose score)
            loss_pose = F.softplus(-(out_native["pose_logit"] - out_noisy["pose_logit"])).mean()

            # Supervised affinity loss (only on graphs that have non-NaN ground-truth affinity)
            loss_aff = torch.tensor(0.0, device=device)
            if hasattr(batch, "affinity") and batch.affinity is not None:
                aff_target = batch.affinity.view(-1)
                valid = ~torch.isnan(aff_target)
                if valid.any():
                    loss_aff = F.smooth_l1_loss(out_native["affinity"][valid], aff_target[valid])
                    totals["aff"] += loss_aff.item()
                    totals["aff_steps"] += 1

            loss = loss_aff + 0.5 * loss_pose + 0.5 * loss_denoise
            loss = loss / grad_accum

        scaler.scale(loss).backward()

        if (i + 1) % grad_accum == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        totals["loss"] += loss.item() * grad_accum
        totals["pose"] += loss_pose.item()
        totals["denoise"] += loss_denoise.item()
        totals["steps"] += 1

    return {
        "total_loss": totals["loss"] / max(1, totals["steps"]),
        "affinity_loss": totals["aff"] / max(1, totals["aff_steps"]),
        "pose_loss": totals["pose"] / max(1, totals["steps"]),
        "denoise_loss": totals["denoise"] / max(1, totals["steps"]),
    }


class EnsembleUCBScorer:
    """
    5-Model Deep Ensemble wrapper for Evolutionary Drug Discovery.
    Balances Exploitation (mean affinity + pose quality) with Exploration (uncertainty + novelty).
    """

    def __init__(
        self,
        models: List[MultiScaleEGNNScorer],
        train_embeddings: torch.Tensor,
        device: str = "cpu",
    ):
        self.models = [m.to(device).eval() for m in models]
        self.train_emb_norm = F.normalize(train_embeddings.to(device), dim=-1)
        self.device = device

    @torch.no_grad()
    def score_candidates(
        self, batch: Batch, beta: float = 0.5, gamma: float = 0.3
    ) -> Dict[str, torch.Tensor]:
        batch = batch.to(self.device)
        aff_preds, pose_probs, embs = [], [], []

        for m in self.models:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                out = m(batch)
            aff_preds.append(out["affinity"].float())
            pose_probs.append(torch.sigmoid(out["pose_logit"].float()))
            embs.append(out["complex_emb"].float())

        aff_stack = torch.stack(aff_preds, dim=0)    # [M, B]
        pose_stack = torch.stack(pose_probs, dim=0)  # [M, B]
        mean_emb = torch.stack(embs, dim=0).mean(dim=0)

        mu_aff = aff_stack.mean(dim=0)               # Exploitation: predicted pKd
        sigma_aff = aff_stack.std(dim=0)             # Exploration 1: epistemic uncertainty
        pose_conf = pose_stack.mean(dim=0)           # Physical pose validity [0, 1]

        # Exploration 2: structural novelty = 1 - max cosine similarity to training complexes
        cand_norm = F.normalize(mean_emb, dim=-1)
        sim_matrix = torch.matmul(cand_norm, self.train_emb_norm.t())
        novelty = 1.0 - sim_matrix.max(dim=-1).values

        ucb_fitness = pose_conf * (mu_aff + beta * sigma_aff + gamma * novelty)

        return {
            "fitness": ucb_fitness,
            "affinity_mean": mu_aff,
            "uncertainty_std": sigma_aff,
            "pose_confidence": pose_conf,
            "novelty": novelty,
        }
