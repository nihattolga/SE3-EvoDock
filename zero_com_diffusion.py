#!/usr/bin/env python3
"""
Lightweight Pocket-Conditioned Zero-CoM SE(3)-Equivariant Diffusion (DiffSBDD-style)
Wired directly to `featurized_dataset/pyg_dataset_collated.pt`.

Trains from scratch on small GPUs (~300k params) and samples 3D ligands into `.sdf`
for downstream optimization in `evolve_ligands.py --seed-sdf`.

Usage (Train):
    python zero_com_diffusion.py --mode train \
        --data featurized_dataset/pyg_dataset_collated.pt \
        --out checkpoints/zero_com_diff.pt --epochs 30 --batch-size 8

Usage (Sample 3D Ligands inside a Pocket):
    python zero_com_diffusion.py --mode sample \
        --ckpt checkpoints/zero_com_diff.pt \
        --protein multi_pocket_results/clean_receptor.pdb \
        --pocket-center 12.5 -4.2 18.0 \
        --num-samples 32 --num-atoms 22 --out-sdf diff_seeds.sdf
"""

import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from Bio.PDB import PDBParser
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDetermineBonds
from scipy.spatial import cKDTree
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader
from torch_geometric.utils import scatter

from train import load_and_prepare_graphs

RDLogger.DisableLog("rdApp.*")

# 10 core medicinal chemistry heavy-atom classes
LIG_ATOM_TYPES = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "C"]
NUM_LIG_TYPES = 10


# ════════════════════════════════════════════════════════════════════════════════
# 1. NOISE SCHEDULE & SINUSOIDAL TIME EMBEDDING
# ════════════════════════════════════════════════════════════════════════════════

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: [B] float in [0, 1] -> [B, dim]"""
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine noise schedule (Nichol & Dhariwal) — much gentler on 3D coordinates than linear."""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 0.0001, 0.999).float()


# ════════════════════════════════════════════════════════════════════════════════
# 2. SE(3)-EQUIVARIANT DENOISING LAYER
# ════════════════════════════════════════════════════════════════════════════════

class EquivariantDenoisingBlock(nn.Module):
    """
    Updates scalar features `h` (invariant) and coordinates `pos` (equivariant)
    only for movable ligand atoms (`lig_mask == True`), keeping pocket atoms fixed.
    """

    def __init__(self, hidden_dim: int, num_rbf: int = 16):
        super().__init__()
        self.register_buffer("rbf_centers", torch.linspace(0.0, 10.0, num_rbf))
        self.register_buffer("rbf_gamma", torch.tensor(1.0 / ((10.0 / num_rbf) ** 2)))

        in_edge_dim = hidden_dim * 2 + num_rbf + 1  # h_i, h_j, rbf(d), is_cross_edge
        self.edge_mlp = nn.Sequential(
            nn.Linear(in_edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        pos: torch.Tensor,
        edge_index: torch.Tensor,
        lig_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        src, dst = edge_index[0], edge_index[1]
        rel_pos = pos[src] - pos[dst]  # [E, 3]
        dist = torch.norm(rel_pos, dim=-1, keepdim=True)  # [E, 1]
        direction = rel_pos / (dist + 1e-8)

        rbf = torch.exp(-self.rbf_gamma * (dist - self.rbf_centers) ** 2)
        is_cross = (lig_mask[src] != lig_mask[dst]).float().unsqueeze(-1)

        msg = self.edge_mlp(torch.cat([h[dst], h[src], rbf, is_cross], dim=-1))

        # Equivariant coordinate displacement (summed over neighbors)
        coord_weights = self.coord_mlp(msg) / (dist + 1.0)
        coord_delta = scatter(coord_weights * direction, dst, dim=0, dim_size=h.size(0), reduce="mean")

        # Only move ligand atoms; pocket atoms act as fixed boundary anchors
        pos_next = pos + coord_delta * lig_mask.float().unsqueeze(-1)

        # Invariant scalar update
        h_agg = scatter(msg, dst, dim=0, dim_size=h.size(0), reduce="mean")
        h_next = self.norm(h + self.node_mlp(torch.cat([h, h_agg], dim=-1)))
        return h_next, pos_next


# ════════════════════════════════════════════════════════════════════════════════
# 3. ZERO-COM POCKET-CONDITIONED DIFFUSION MODEL
# ════════════════════════════════════════════════════════════════════════════════

class ZeroCoMPocketDiffusion(nn.Module):
    """
    Joint Continuous-Discrete SE(3)-Equivariant Diffusion Model.
    Predicts coordinate noise `eps_x` and atom-type noise `eps_h` for ligand atoms
    conditioned on a fixed 3D protein pocket.
    """

    def __init__(
        self,
        pocket_dim: int = 51,
        lig_type_dim: int = NUM_LIG_TYPES,
        hidden_dim: int = 96,
        num_layers: int = 4,
        timesteps: int = 250,
        cutoff: float = 8.0,
    ):
        super().__init__()
        self.timesteps = timesteps
        self.cutoff = cutoff
        self.lig_type_dim = lig_type_dim

        betas = cosine_beta_schedule(timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

        self.pocket_in = nn.Linear(pocket_dim, hidden_dim)
        self.lig_in = nn.Linear(lig_type_dim, hidden_dim)
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.blocks = nn.ModuleList([
            EquivariantDenoisingBlock(hidden_dim=hidden_dim) for _ in range(num_layers)
        ])
        self.type_out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, lig_type_dim),
        )

    def _build_dynamic_radius_graph(self, pos: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """Builds batch-masked radius graph up to `self.cutoff` Å on current noisy positions."""
        dist_mat = torch.cdist(pos, pos)
        same_graph = batch.unsqueeze(1) == batch.unsqueeze(0)
        mask = same_graph & (dist_mat < self.cutoff) & (dist_mat > 1e-5)
        return mask.nonzero(as_tuple=False).t().contiguous()

    def predict_noise(
        self,
        pocket_x: torch.Tensor,
        pocket_pos: torch.Tensor,
        lig_h_t: torch.Tensor,
        lig_pos_t: torch.Tensor,
        lig_mask: torch.Tensor,
        batch: torch.Tensor,
        t_per_graph: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predicts added noise `(eps_x_hat, eps_h_hat)` on ligand nodes."""
        n_total = lig_mask.size(0)
        h = torch.zeros(n_total, self.pocket_in.out_features, device=lig_pos_t.device)
        pos = torch.zeros(n_total, 3, device=lig_pos_t.device)

        h[~lig_mask] = self.pocket_in(pocket_x).float()
        h[lig_mask] = self.lig_in(lig_h_t).float()
        pos[~lig_mask] = pocket_pos
        pos[lig_mask] = lig_pos_t

        t_emb = self.time_mlp(t_per_graph.float() / self.timesteps)  # [B, D]
        h = h + t_emb[batch]

        edge_index = self._build_dynamic_radius_graph(pos, batch)
        pos_in = pos.clone()

        for block in self.blocks:
            h, pos = block(h, pos, edge_index, lig_mask)

        # Equivariant noise prediction = total coordinate displacement on ligand nodes
        eps_x_hat = (pos - pos_in)[lig_mask]
        eps_h_hat = self.type_out(h[lig_mask])
        return eps_x_hat, eps_h_hat

    @staticmethod
    def extract_lig_onehot(x_lig: torch.Tensor) -> torch.Tensor:
        """Maps first 10 element channels of CompletePDFeaturizer [H,C,N,O,F,S,P,Cl,Br,I] to 10D."""
        elem_slice = x_lig[:, :10]
        # Shift H (idx 0) into Carbon/Other (idx 9) since heavy atoms only are modeled
        oh = torch.zeros(x_lig.size(0), NUM_LIG_TYPES, device=x_lig.device)
        oh[:, :9] = elem_slice[:, 1:10]
        fallback = oh.sum(dim=-1) == 0
        oh[fallback, 9] = 1.0
        return oh

    def compute_training_loss(self, batch: Batch) -> Dict[str, torch.Tensor]:
        """Forward diffusion + noise prediction MSE loss in Zero-CoM pocket frame."""
        lig_mask = batch.ligand_mask.bool()
        b_idx = batch.batch
        num_graphs = int(b_idx.max().item()) + 1

        # 1. Center every complex at its pocket Center of Mass (Zero-CoM subspace)
        pocket_com = scatter(
            batch.pos[~lig_mask], b_idx[~lig_mask], dim=0, dim_size=num_graphs, reduce="mean"
        )
        pos_centered = batch.pos - pocket_com[b_idx]

        pocket_x = batch.x[~lig_mask]
        pocket_pos = pos_centered[~lig_mask]
        lig_pos_0 = pos_centered[lig_mask]
        lig_h_0 = self.extract_lig_onehot(batch.x[lig_mask])
        lig_batch = b_idx[lig_mask]

        # 2. Sample random diffusion step t per graph
        t = torch.randint(0, self.timesteps, (num_graphs,), device=batch.x.device)
        t_node = t[lig_batch]

        # 3. Sample Gaussian noise and corrupt coordinates + one-hot types
        eps_x = torch.randn_like(lig_pos_0)
        eps_h = torch.randn_like(lig_h_0)

        a_bar = self.sqrt_alphas_cumprod[t_node].unsqueeze(-1)
        one_minus_a_bar = self.sqrt_one_minus_alphas_cumprod[t_node].unsqueeze(-1)

        lig_pos_t = a_bar * lig_pos_0 + one_minus_a_bar * eps_x
        lig_h_t = a_bar * lig_h_0 + one_minus_a_bar * eps_h

        # 4. Predict noise and compute MSE
        eps_x_hat, eps_h_hat = self.predict_noise(
            pocket_x, pocket_pos, lig_h_t, lig_pos_t, lig_mask, b_idx, t
        )
        loss_x = F.mse_loss(eps_x_hat, eps_x)
        loss_h = F.mse_loss(eps_h_hat, eps_h)
        return {"loss": loss_x + 0.5 * loss_h, "loss_x": loss_x, "loss_h": loss_h}

    @torch.no_grad()
    def sample_in_pocket(
        self,
        pocket_x: torch.Tensor,
        pocket_pos_world: torch.Tensor,
        num_samples: int = 16,
        num_lig_atoms: int = 22,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Reverse DDPM sampling inside a fixed pocket.
        Returns `(sampled_coords_world [S, M, 3], sampled_atom_indices [S, M])`.
        """
        self.eval()
        device = pocket_x.device
        pocket_com = pocket_pos_world.mean(dim=0, keepdim=True)
        pocket_pos_0 = pocket_pos_world - pocket_com

        n_p = pocket_x.size(0)
        p_x_rep = pocket_x.repeat(num_samples, 1)
        p_pos_rep = pocket_pos_0.repeat(num_samples, 1)

        lig_pos_t = torch.randn(num_samples * num_lig_atoms, 3, device=device)
        lig_h_t = torch.randn(num_samples * num_lig_atoms, self.lig_type_dim, device=device)

        lig_mask = torch.cat([
            torch.zeros(n_p, dtype=torch.bool, device=device),
            torch.ones(num_lig_atoms, dtype=torch.bool, device=device),
        ]).repeat(num_samples)
        batch_vec = torch.arange(num_samples, device=device).repeat_interleave(n_p + num_lig_atoms)

        for step in reversed(range(self.timesteps)):
            t_graph = torch.full((num_samples,), step, dtype=torch.long, device=device)
            eps_x_hat, eps_h_hat = self.predict_noise(
                p_x_rep, p_pos_rep, lig_h_t, lig_pos_t, lig_mask, batch_vec, t_graph
            )

            beta_t = self.betas[step]
            alpha_t = self.alphas[step]
            sqrt_one_minus_abar = self.sqrt_one_minus_alphas_cumprod[step]
            coef = beta_t / sqrt_one_minus_abar

            lig_pos_t = (1.0 / torch.sqrt(alpha_t)) * (lig_pos_t - coef * eps_x_hat)
            lig_h_t = (1.0 / torch.sqrt(alpha_t)) * (lig_h_t - coef * eps_h_hat)

            if step > 0:
                sigma_t = torch.sqrt(beta_t)
                lig_pos_t = lig_pos_t + sigma_t * torch.randn_like(lig_pos_t)
                lig_h_t = lig_h_t + sigma_t * torch.randn_like(lig_h_t)

        coords_world = lig_pos_t.view(num_samples, num_lig_atoms, 3) + pocket_com.unsqueeze(0)
        atom_type_idx = lig_h_t.view(num_samples, num_lig_atoms, self.lig_type_dim).argmax(dim=-1)
        return coords_world, atom_type_idx


# ════════════════════════════════════════════════════════════════════════════════
# 4. RDKIT BOND RECONSTRUCTION & CLI ENTRYPOINT
# ════════════════════════════════════════════════════════════════════════════════

def coords_to_rdkit_mol(coords: np.ndarray, type_indices: np.ndarray) -> Optional[Chem.Mol]:
    """Converts raw generated 3D coordinates + atom symbols into a sanitized RDKit Mol."""
    try:
        xyz_lines = [str(len(coords)), "generated_ligand"]
        for (x, y, z), idx in zip(coords, type_indices):
            sym = LIG_ATOM_TYPES[int(idx)]
            xyz_lines.append(f"{sym} {x:.4f} {y:.4f} {z:.4f}")
        raw_mol = Chem.MolFromXYZBlock("\n".join(xyz_lines))
        if raw_mol is None:
            return None
        rdDetermineBonds.DetermineConnectivity(raw_mol)
        Chem.SanitizeMol(raw_mol)
        frags = Chem.GetMolFrags(raw_mol, asMols=True, sanitizeFrags=True)
        if not frags:
            return None
        best = max(frags, key=lambda m: m.GetNumHeavyAtoms())
        return best if best.GetNumHeavyAtoms() >= 6 else None
    except Exception:
        return None


def extract_pocket_from_pdb(
    protein_pdb: str, center: Tuple[float, float, float], cutoff: float = 10.0
) -> Data:
    """Builds a pocket-only graph around `center` using CompletePDFeaturizer's atom encoder."""
    from featurizers.main import CompletePDFeaturizer, _get_element, _is_standard_aa

    feat = CompletePDFeaturizer(pocket_cutoff=cutoff)
    struct = feat._load_structure(protein_pdb)
    model = struct[0]
    c_arr = np.asarray(center, dtype=np.float32)

    coords_list, feats_list = [], []
    for chain in model.get_chains():
        for res in chain.get_residues():
            if not _is_standard_aa(res):
                continue
            heavy = [a for a in res.get_atoms() if _get_element(a) != "H"]
            if not heavy:
                continue
            r_coords = np.asarray([a.get_coord() for a in heavy], dtype=np.float32)
            if np.min(np.linalg.norm(r_coords - c_arr, axis=1)) <= cutoff:
                rname = res.get_resname().strip().upper()
                for a in heavy:
                    coords_list.append(a.get_coord())
                    feats_list.append(feat._featurize_atom(a, is_ligand=False, resname=rname))

    return Data(
        x=torch.from_numpy(np.stack(feats_list, axis=0)),
        pos=torch.from_numpy(np.asarray(coords_list, dtype=np.float32)),
    )


def main():
    parser = argparse.ArgumentParser(description="Lightweight Zero-CoM SE(3) Diffusion")
    parser.add_argument("--mode", choices=["train", "sample"], required=True)
    parser.add_argument("--data", type=str, default="featurized_dataset/pyg_dataset_collated.pt")
    parser.add_argument("--ckpt", type=str, default="checkpoints/zero_com_diff.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--timesteps", type=int, default=250)
    # Sampling arguments
    parser.add_argument("--protein", type=str, default=None)
    parser.add_argument("--pocket-center", type=float, nargs=3, default=None)
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--num-atoms", type=int, default=22)
    parser.add_argument("--out-sdf", type=str, default="zero_com_seeds.sdf")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.mode == "train":
        graphs = load_and_prepare_graphs(args.data)
        pocket_dim = int(graphs[0].x.size(-1))
        loader = DataLoader(graphs, batch_size=args.batch_size, shuffle=True)

        model = ZeroCoMPocketDiffusion(
            pocket_dim=pocket_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            timesteps=args.timesteps,
        ).to(args.device)
        print(f"Initialized ZeroCoMPocketDiffusion ({sum(p.numel() for p in model.parameters()):,} params)")

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        Path(args.ckpt).parent.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, args.epochs + 1):
            model.train()
            tot_x, tot_h, steps = 0.0, 0.0, 0
            for batch in loader:
                batch = batch.to(args.device)
                opt.zero_grad()
                losses = model.compute_training_loss(batch)
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot_x += losses["loss_x"].item()
                tot_h += losses["loss_h"].item()
                steps += 1
            print(f"Epoch {epoch:02d}/{args.epochs:02d} | Coord MSE: {tot_x/steps:.4f} | Type MSE: {tot_h/steps:.4f}")

        torch.save(
            {
                "config": {
                    "pocket_dim": pocket_dim,
                    "hidden_dim": args.hidden_dim,
                    "num_layers": args.num_layers,
                    "timesteps": args.timesteps,
                },
                "state_dict": model.cpu().state_dict(),
            },
            args.ckpt,
        )
        print(f"Saved diffusion checkpoint to {args.ckpt}")

    elif args.mode == "sample":
        if not args.protein or not args.pocket_center:
            raise ValueError("--protein and --pocket-center x y z are required for --mode sample")
        ckpt = torch.load(args.ckpt, map_location=args.device, weights_only=True)
        cfg = ckpt["config"]
        model = ZeroCoMPocketDiffusion(**cfg).to(args.device)
        model.load_state_dict(ckpt["state_dict"])
        pocket = extract_pocket_from_pdb(args.protein, tuple(args.pocket_center)).to(args.device)
        coords, types = model.sample_in_pocket(
        pocket.x, pocket.pos, num_samples=args.num_samples, num_lig_atoms=args.num_atoms
        )
        out_path = Path(args.out_sdf)
        writer = None
        valid_count = 0
        for i in range(args.num_samples):
            mol = coords_to_rdkit_mol(coords[i].cpu().numpy(), types[i].cpu().numpy())
            if mol is not None:
                if writer is None:
                    writer = Chem.SDWriter(str(out_path))
                mol.SetProp("Name", f"zerocom_gen{i}")
                writer.write(mol)
                valid_count += 1
        if writer is not None:
            writer.close()
        elif out_path.exists():
            out_path.unlink()
        print(f"Saved {valid_count}/{args.num_samples} valid generated ligands to {args.out_sdf}")

if __name__ == "__main__":
    main()