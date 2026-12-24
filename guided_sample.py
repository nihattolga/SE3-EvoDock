#!/usr/bin/env python3
"""
Ensemble-Guided Zero-CoM SE(3) Diffusion Sampler.
Couples a 5-model `MultiScaleEGNNScorer` ensemble with `ZeroCoMPocketDiffusion`
via uncertainty-penalized classifier guidance on denoised coordinates (x_0_hat).
"""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from rdkit import Chem
from torch_geometric.data import Batch

# Update this import to match the filename containing MultiScaleEGNNScorer
from egnn_scorer import MultiScaleEGNNScorer
from physics_proxy import physics_proxy_loss
from pocket_utils import (
    extract_pocket_with_flex,
    relax_sidechain_fit,
    write_pocket_pdb,
)
from trajectory_reweighting import MultiObjectiveReweighter, sa_score, qed_score
from zero_com_diffusion import (
    ZeroCoMPocketDiffusion,
    coords_to_rdkit_mol,
)
from featurizers.main import CompletePDFeaturizer


def build_differentiable_complex_batch(
    pocket_x: torch.Tensor,          # [N_p, 51]
    pocket_pos: torch.Tensor,        # [N_p, 3]
    pocket_res_ids: torch.Tensor,    # [N_p]
    lig_h_0_hat: torch.Tensor,       # [S * M, 10] (differentiable)
    lig_pos_0_hat: torch.Tensor,     # [S * M, 3]  (differentiable)
    num_samples: int,
    num_lig_atoms: int,
    cutoff: float = 8.0,
    edge_dim: int = 26,
) -> Batch:
    """
    Constructs a differentiable PyG Batch compatible with `MultiScaleEGNNScorer`
    from fixed pocket atoms and denoised ligand estimates `(lig_pos_0_hat, lig_h_0_hat)`.
    """
    device = pocket_pos.device
    n_p = pocket_x.size(0)
    n_per_graph = n_p + num_lig_atoms

    # 1. Map 10D diffusion atom probs [C,N,O,S,F,Cl,Br,I,P,Other] -> 51D scorer node features
    # CompletePDFeaturizer first 10 dims: [H, C, N, O, F, S, P, Cl, Br, I]
    lig_probs = F.softmax(lig_h_0_hat, dim=-1)  # [S*M, 10]
    lig_x = torch.zeros(num_samples * num_lig_atoms, pocket_x.size(1), device=device)
    # Map C,N,O (0,1,2 -> 1,2,3), S (3->5), F (4->4), Cl,Br,I (5,6,7 -> 7,8,9), P (8->6)
    lig_x[:, 1:4] = lig_probs[:, 0:3]
    lig_x[:, 4] = lig_probs[:, 4]
    lig_x[:, 5] = lig_probs[:, 3]
    lig_x[:, 6] = lig_probs[:, 8]
    lig_x[:, 7:10] = lig_probs[:, 5:8]
    lig_x[:, 1] = lig_x[:, 1] + lig_probs[:, 9]  # fallback 'Other' -> Carbon channel
    # Mark ligand indicator flag (typically last or dedicated feature channel)
    lig_x[:, -1] = 1.0

    # 2. Interleave pocket and ligand nodes per sample
    p_x_rep = pocket_x.unsqueeze(0).expand(num_samples, -1, -1)          # [S, N_p, 51]
    p_pos_rep = pocket_pos.unsqueeze(0).expand(num_samples, -1, -1)      # [S, N_p, 3]
    l_x_view = lig_x.view(num_samples, num_lig_atoms, -1)                # [S, M, 51]
    l_pos_view = lig_pos_0_hat.view(num_samples, num_lig_atoms, 3)       # [S, M, 3]

    x_full = torch.cat([p_x_rep, l_x_view], dim=1).reshape(-1, pocket_x.size(1))
    pos_full = torch.cat([p_pos_rep, l_pos_view], dim=1).reshape(-1, 3)

    lig_mask = torch.cat([
        torch.zeros(n_p, dtype=torch.bool, device=device),
        torch.ones(num_lig_atoms, dtype=torch.bool, device=device),
    ]).repeat(num_samples)

    # Assign all ligand atoms to a single virtual residue ID after pocket residues
    max_res = int(pocket_res_ids.max().item()) + 1 if pocket_res_ids.numel() > 0 else 1
    lig_res = torch.full((num_lig_atoms,), max_res, dtype=torch.long, device=device)
    res_ids = torch.cat([pocket_res_ids, lig_res]).repeat(num_samples)

    b_idx = torch.arange(num_samples, device=device).repeat_interleave(n_per_graph)

    # 3. Differentiable radius graph + 26D RBF/interaction edge features
    dist_mat = torch.cdist(pos_full, pos_full)
    same_graph = b_idx.unsqueeze(1) == b_idx.unsqueeze(0)
    edge_mask = same_graph & (dist_mat < cutoff) & (dist_mat > 1e-5)
    edge_index = edge_mask.nonzero(as_tuple=False).t().contiguous()

    src, dst = edge_index[0], edge_index[1]
    d = torch.norm(pos_full[src] - pos_full[dst], dim=-1, keepdim=True)  # Differentiable!

    # Smooth cosine envelope so atoms near the 8.0 Å boundary don't cause gradient spikes
    envelope = 0.5 * (torch.cos(torch.pi * (d / cutoff).clamp(0.0, 1.0)) + 1.0)
    rbf_centers = torch.linspace(0.5, cutoff, edge_dim - 2, device=device)
    rbf = torch.exp(-2.0 * (d - rbf_centers) ** 2) * envelope

    is_cross = (lig_mask[src] != lig_mask[dst]).float().unsqueeze(-1)
    is_cov = ((d < 1.9) & (lig_mask[src] & lig_mask[dst]).unsqueeze(-1)).float()
    edge_attr = torch.cat([rbf, is_cross, is_cov], dim=-1)

    return Batch(
        x=x_full,
        pos=pos_full,
        edge_index=edge_index,
        edge_attr=edge_attr,
        ligand_mask=lig_mask,
        residue_ids=res_ids,
        batch=b_idx,
    )


def sample_with_ensemble_guidance(
    diff_model: ZeroCoMPocketDiffusion,
    ensemble_models: List[MultiScaleEGNNScorer],
    pocket_x: torch.Tensor,
    pocket_pos_world: torch.Tensor,
    pocket_res_ids: torch.Tensor,
    num_samples: int = 16,
    num_lig_atoms: int = 22,
    guidance_scale: float = 0.25,
    uncertainty_penalty: float = 0.5,
    pose_weight: float = 0.5,
    guidance_start_frac: float = 0.25,
    guidance_chunk_size: int = 8,
    physics_weight: float = 0.1,
    physics_cutoff: float = 6.0,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """
    Reverse DDPM sampling steered by the 5-model `MultiScaleEGNNScorer` ensemble.
    """
    diff_model.eval()
    for m in ensemble_models:
        m.eval()

    # Noise-aware scorers expect a timestep input; base scorers do not.
    device = pocket_x.device
    pocket_com = pocket_pos_world.mean(dim=0, keepdim=True)
    pocket_pos_0 = pocket_pos_world - pocket_com

    n_p = pocket_x.size(0)
    p_x_rep = pocket_x.repeat(num_samples, 1)
    p_pos_rep = pocket_pos_0.repeat(num_samples, 1)

    lig_pos_t = torch.randn(num_samples * num_lig_atoms, 3, device=device)
    lig_h_t = torch.randn(num_samples * num_lig_atoms, diff_model.lig_type_dim, device=device)

    lig_mask = torch.cat([
        torch.zeros(n_p, dtype=torch.bool, device=device),
        torch.ones(num_lig_atoms, dtype=torch.bool, device=device),
    ]).repeat(num_samples)
    batch_vec = torch.arange(num_samples, device=device).repeat_interleave(n_p + num_lig_atoms)

    is_noise_aware = any(getattr(m, "noise_aware", False) for m in ensemble_models)
    effective_start_frac = max(guidance_start_frac, 0.85) if is_noise_aware else guidance_start_frac
    guidance_start_step = int(diff_model.timesteps * effective_start_frac)

    for step in reversed(range(diff_model.timesteps)):
        t_graph = torch.full((num_samples,), step, dtype=torch.long, device=device)
        use_guidance = (guidance_scale > 0.0) and (step <= guidance_start_step)

        if use_guidance:
            lig_pos_t = lig_pos_t.detach().requires_grad_(True)
            lig_h_t = lig_h_t.detach().requires_grad_(True)

        # Noise prediction is detached (treated as a constant): guidance gradients flow
        # through the ensemble and the direct x_t dependence, not backprop through the
        # denoiser, so the denoiser graph is not retained across the ensemble backward.
        with torch.no_grad():
            eps_x_hat, eps_h_hat = diff_model.predict_noise(
                p_x_rep, p_pos_rep, lig_h_t, lig_pos_t, lig_mask, batch_vec, t_graph
            )

        if use_guidance:
            # 1. Tweedie estimate of clean x_0 and h_0 at timestep t
            sqrt_abar = diff_model.sqrt_alphas_cumprod[step]
            sqrt_one_minus_abar = diff_model.sqrt_one_minus_alphas_cumprod[step]

            # 2. Score sample chunks with the ensemble and accumulate the position
            #    gradient, bounding peak memory by the chunk size.
            grad_pos = torch.zeros_like(lig_pos_t)
            for start in range(0, num_samples, guidance_chunk_size):
                end = min(start + guidance_chunk_size, num_samples)
                n_chunk = end - start
                rows = slice(start * num_lig_atoms, end * num_lig_atoms)

                chunk_pos_0_hat = (lig_pos_t[rows] - sqrt_one_minus_abar * eps_x_hat[rows]) / sqrt_abar
                chunk_h_0_hat = (lig_h_t[rows] - sqrt_one_minus_abar * eps_h_hat[rows]) / sqrt_abar

                chunk_batch = build_differentiable_complex_batch(
                    pocket_x=pocket_x,
                    pocket_pos=pocket_pos_0,
                    pocket_res_ids=pocket_res_ids,
                    lig_h_0_hat=chunk_h_0_hat,
                    lig_pos_0_hat=chunk_pos_0_hat,
                    num_samples=n_chunk,
                    num_lig_atoms=num_lig_atoms,
                )

                aff_preds, pose_logits = [], []
                for m in ensemble_models:
                    # Time conditioning is per-model: legacy checkpoints trained
                    # before diffusion-time conditioning must be called with t=None.
                    t_arg = t_graph[start:end] if getattr(m, "time_conditioned", False) else None
                    out = m(chunk_batch, t=t_arg)
                    aff_preds.append(out["affinity"])
                    pose_logits.append(out["pose_logit"])

                aff_stack = torch.stack(aff_preds, dim=0)      # [5, n_chunk]
                pose_stack = torch.stack(pose_logits, dim=0)   # [5, n_chunk]

                mu_aff = aff_stack.mean(dim=0)
                sigma_aff = aff_stack.std(dim=0)
                pose_score = F.logsigmoid(pose_stack).mean(dim=0)

                # Trust-region objective: maximize affinity + pose validity,
                # penalize epistemic uncertainty, and subtract physics energy.
                base_obj = (mu_aff + pose_weight * pose_score - uncertainty_penalty * sigma_aff).sum()

                # Differentiable physics / Vina proxy: steric + vdW + H-bond
                # (lower energy -> higher objective).
                chunk_h_probs = F.softmax(chunk_h_0_hat.detach(), dim=-1)
                physics_loss = physics_proxy_loss(
                    pocket_x=pocket_x,
                    pocket_pos=pocket_pos_0,
                    lig_pos=chunk_pos_0_hat,
                    lig_h_probs=chunk_h_probs,
                    num_samples=n_chunk,
                    num_lig_atoms=num_lig_atoms,
                    cutoff=physics_cutoff,
                    weight=physics_weight,
                )
                chunk_obj = base_obj - physics_loss

                grad_pos[rows] = torch.autograd.grad(chunk_obj, lig_pos_t)[0][rows]

            # Clip guidance gradient norm per atom to prevent coordinate explosions
            grad_pos = torch.clamp(grad_pos, -1.0, 1.0)

            # Classifier guidance shifts predicted noise toward higher objective
            eps_x_hat = eps_x_hat - guidance_scale * sqrt_one_minus_abar * grad_pos

        with torch.no_grad():
            beta_t = diff_model.betas[step]
            alpha_t = diff_model.alphas[step]
            sqrt_one_minus_abar = diff_model.sqrt_one_minus_alphas_cumprod[step]
            coef = beta_t / sqrt_one_minus_abar

            lig_pos_t = (1.0 / torch.sqrt(alpha_t)) * (lig_pos_t - coef * eps_x_hat)
            lig_h_t = (1.0 / torch.sqrt(alpha_t)) * (lig_h_t - coef * eps_h_hat)

            if step > 0:
                sigma_t = torch.sqrt(beta_t)
                lig_pos_t = lig_pos_t + sigma_t * torch.randn_like(lig_pos_t)
                lig_h_t = lig_h_t + sigma_t * torch.randn_like(lig_h_t)

    # Final ensemble scoring pass on clean generated coordinates
    with torch.no_grad():
        final_batch = build_differentiable_complex_batch(
            pocket_x=pocket_x,
            pocket_pos=pocket_pos_0,
            pocket_res_ids=pocket_res_ids,
            lig_h_0_hat=lig_h_t,
            lig_pos_0_hat=lig_pos_t,
            num_samples=num_samples,
            num_lig_atoms=num_lig_atoms,
        )
        affs, poses = [], []
        for m in ensemble_models:
            t_arg = (
                torch.zeros(num_samples, device=device, dtype=torch.long)
                if getattr(m, "time_conditioned", False)
                else None
            )
            out = m(final_batch, t=t_arg)
            affs.append(out["affinity"])
            poses.append(torch.sigmoid(out["pose_logit"]))
        metrics = {
            "affinity_mean": torch.stack(affs).mean(0).cpu().numpy(),
            "uncertainty_std": torch.stack(affs).std(0).cpu().numpy(),
            "pose_conf": torch.stack(poses).mean(0).cpu().numpy(),
        }
        coords_world = lig_pos_t.view(num_samples, num_lig_atoms, 3) + pocket_com.unsqueeze(0)
        atom_type_idx = lig_h_t.view(num_samples, num_lig_atoms, diff_model.lig_type_dim).argmax(dim=-1)

        return coords_world, atom_type_idx, metrics

def pocket_residue_ids_from_meta(meta: List[dict]) -> torch.Tensor:
    """Builds per-atom residue indices from extraction metadata (chain, resseq, resname, icode)."""
    index: Dict[Tuple[str, int, str, str], int] = {}
    ids = []
    for m in meta:
        key = (str(m["chain"]), int(m["resseq"]), str(m["resname"]), str(m.get("icode", "")))
        if key not in index:
            index[key] = len(index)
        ids.append(index[key])
    return torch.tensor(ids, dtype=torch.long)


def relax_pose_sidechains(
    pocket_x: torch.Tensor,             # [N, 51] pocket features
    pocket_pos_world: torch.Tensor,     # [N, 3] world-frame pocket coords
    flex_mask: torch.Tensor,            # [N] bool (non-backbone heavy atoms)
    lig_pos_world: torch.Tensor,        # [M, 3] fixed ligand pose (world frame)
    lig_type_probs: torch.Tensor,       # [M, 10] diffusion-order element probs
    iterations: int = 100,
    lr: float = 0.02,
    restraint_weight: float = 1.0,
    cutoff: float = 6.0,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Induced-fit relaxation: moves only flexible pocket atoms around a fixed ligand.

    Returns (relaxed_pocket_coords [N,3], displacements [F,3], max_disp Angstrom).
    """
    relaxed_pocket, displacements = relax_sidechain_fit(
        pocket_x=pocket_x,
        pocket_pos=pocket_pos_world,
        flex_mask=flex_mask,
        ligand_pos=lig_pos_world.detach(),
        ligand_type_probs=lig_type_probs.detach(),
        restraint_weight=restraint_weight,
        iterations=iterations,
        lr=lr,
        cutoff=cutoff,
    )
    max_disp = float(displacements.norm(dim=-1).max()) if displacements.numel() > 0 else 0.0
    return relaxed_pocket, displacements, max_disp


def _build_scorer_from_state(sd: dict, cfg: dict, device: str) -> MultiScaleEGNNScorer:
        """Builds a scorer and loads weights, supporting legacy checkpoints trained
        before diffusion-time conditioning (missing time_mlp keys are ignored)."""
        has_time = any(k.startswith("time_mlp.") for k in sd.keys())
        m = MultiScaleEGNNScorer(
            node_dim=cfg.get("node_dim", 51),
            edge_dim=cfg.get("edge_dim", 26),
            scalar_dim=cfg.get("scalar_dim", 128),
            vector_dim=cfg.get("vector_dim", 16),
            num_layers=cfg.get("num_layers", 4),
            timesteps=cfg.get("timesteps", 250) if has_time else 0,
        ).to(device)
        try:
            m.load_state_dict(sd)
        except RuntimeError:
            # Legacy ensemble: time_mlp was absent at training time and is unused.
            m.load_state_dict(sd, strict=False)
        m.eval()
        m.time_conditioned = has_time
        m.noise_aware = bool(cfg.get("noise_aware", False)) and has_time
        return m


def load_ensemble_models(scorer_paths: List[str], device: str) -> List[MultiScaleEGNNScorer]:
    """Loads scorers from either an ensemble bundle
    ({"config", "state_dicts": [...], "train_embeddings"}) or a single-model
    checkpoint ({"model_state_dict"/"state_dict", "config"} or a raw state dict)."""
    models: List[MultiScaleEGNNScorer] = []
    for path in scorer_paths:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "state_dicts" in ckpt and "config" in ckpt:
            cfg = ckpt["config"]
            for sd in ckpt["state_dicts"]:
                models.append(_build_scorer_from_state(sd, cfg, device))
        else:
            state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
            cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
            models.append(_build_scorer_from_state(state, cfg, device))
    return models


def main():
    parser = argparse.ArgumentParser(description="Ensemble-Guided Zero-CoM Diffusion Sampling")
    parser.add_argument("--diff-ckpt", type=str, default="checkpoints/zero_com_diff.pt")
    parser.add_argument(
        "--scorer-ckpts",
        type=str,
        default="checkpoints/egnn_ensemble/ensemble_bundle.pt",
        nargs="+",
        required=True,
        help="Paths to the 5 ensemble .pt checkpoints",
    )
    parser.add_argument("--protein", type=str, required=True)
    parser.add_argument("--pocket-center", type=float, nargs=3, required=True)
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--num-atoms", type=int, default=22)
    parser.add_argument("--guidance-scale", type=float, default=0.25)
    parser.add_argument("--uncertainty-penalty", type=float, default=0.5)
    parser.add_argument("--physics-weight", type=float, default=0.1, help="Vina-like physics proxy weight (steric + vdW + H-bond)")
    parser.add_argument("--physics-cutoff", type=float, default=6.0, help="Ligand-pocket pair cutoff (Angstrom) for physics terms")
    parser.add_argument("--reweight", action="store_true", help="Enable multi-objective trajectory re-weighting (Affinity + QED + SA)")
    parser.add_argument("--reweight-w-affinity", type=float, default=0.5, help="Re-weighting weight for predicted affinity")
    parser.add_argument("--reweight-w-qed", type=float, default=0.25, help="Re-weighting weight for QED drug-likeness")
    parser.add_argument("--reweight-w-sa", type=float, default=0.25, help="Re-weighting weight for synthetic accessibility")
    parser.add_argument("--reweight-temperature", type=float, default=1.0, help="Softmax temperature for importance weights (lower = sharper selection)")
    parser.add_argument("--reweight-top-k", type=int, default=None, help="Keep only top-K re-weighted samples (default: keep all, re-ordered)")
    parser.add_argument("--relax-sidechain-weight", type=float, default=1.0, help="Induced-fit side-chain restraint weight (0 disables relaxation)")
    parser.add_argument("--relax-iterations", type=int, default=100, help="Gradient steps for flexible side-chain relaxation")
    parser.add_argument("--relax-lr", type=float, default=0.02, help="Adam learning rate for side-chain relaxation")
    parser.add_argument("--relax-cutoff", type=float, default=6.0, help="Ligand-pocket cutoff (Angstrom) for relaxation energies")
    parser.add_argument("--relaxed-pocket-pdb", type=str, default=None, help="Optional path to write the relaxed induced-fit pocket PDB")
    parser.add_argument("--guidance-chunk-size", type=int, default=4, help="Samples per ensemble-guidance chunk (bounds GPU memory)")
    parser.add_argument("--out-sdf", type=str, default="guided_zero_com_seeds.sdf")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    # 1. Load Zero-CoM Diffusion Backbone
    d_ckpt = torch.load(args.diff_ckpt, map_location=args.device, weights_only=True)
    diff_model = ZeroCoMPocketDiffusion(**d_ckpt["config"]).to(args.device)
    diff_model.load_state_dict(d_ckpt["state_dict"])

    # 2. Load MultiScaleEGNNScorer ensemble (bundle or single-model checkpoints)
    ensemble = load_ensemble_models(args.scorer_ckpts, args.device)
    print(f"Loaded {len(ensemble)} MultiScaleEGNNScorer ensemble models.")

    # 3. Extract Pocket (with flexible side-chain mask) & Run Guided Sampling
    pocket_info = extract_pocket_with_flex(args.protein, tuple(args.pocket_center), cutoff=10.0)
    pocket = pocket_info["data"].to(args.device)
    pocket_flex_mask = torch.as_tensor(
        pocket_info["flex_mask_np"], dtype=torch.bool, device=args.device
    )
    pocket_meta = pocket_info["meta"]
    pocket_res_ids = pocket_residue_ids_from_meta(pocket_meta).to(args.device)

    coords, types, metrics = sample_with_ensemble_guidance(
        diff_model=diff_model,
        ensemble_models=ensemble,
        pocket_x=pocket.x,
        pocket_pos_world=pocket.pos,
        pocket_res_ids=pocket_res_ids,
        num_samples=args.num_samples,
        num_lig_atoms=args.num_atoms,
        guidance_scale=args.guidance_scale,
        uncertainty_penalty=args.uncertainty_penalty,
        physics_weight=args.physics_weight,
        physics_cutoff=args.physics_cutoff,
        guidance_chunk_size=args.guidance_chunk_size,
    )

    # 3b. Induced-fit relaxation: move only flexible pocket side chains around
    #     each generated pose (ligand positions/types stay fixed).
    best_relaxed = None
    best_max_disp = 0.0
    if args.relax_sidechain_weight > 0.0 and bool(pocket_flex_mask.any()):
        type_probs = F.one_hot(types.clamp(max=9), num_classes=10).float()
        best_i = int(torch.argmax(torch.tensor(metrics["affinity_mean"])).item())
        print(
            f"Relaxing {int(pocket_flex_mask.sum())} flexible pocket atoms around "
            f"{args.num_samples} generated poses..."
        )
        for i in range(args.num_samples):
            relaxed_pocket, displacements, max_disp = relax_pose_sidechains(
                pocket_x=pocket.x,
                pocket_pos_world=pocket.pos,
                flex_mask=pocket_flex_mask,
                lig_pos_world=coords[i],
                lig_type_probs=type_probs[i],
                iterations=args.relax_iterations,
                lr=args.relax_lr,
                restraint_weight=args.relax_sidechain_weight,
                cutoff=args.relax_cutoff,
            )
            if i == best_i:
                best_relaxed = (relaxed_pocket.cpu(), displacements.cpu(), max_disp)
            best_max_disp = max(best_max_disp, max_disp)
        print(f"Side-chain relaxation complete (max displacement across poses: {best_max_disp:.3f} A).")
        if args.relaxed_pocket_pdb and best_relaxed is not None:
            relaxed_pocket, displacements, max_disp = best_relaxed
            out_pocket = Path(args.relaxed_pocket_pdb)
            out_pocket.parent.mkdir(parents=True, exist_ok=True)
            write_pocket_pdb(
                relaxed_pocket.numpy(),
                pocket_meta,
                str(out_pocket),
                flex_mask=pocket_flex_mask.cpu().numpy(),
            )
            print(
                f"Saved relaxed induced-fit pocket (best pose {best_i}, "
                f"max disp {max_disp:.3f} A) to {out_pocket}"
            )

    # 4. Write Sanitized Molecules with Ensemble Metadata to SDF
    out_path = Path(args.out_sdf)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw_mols = []
    raw_metrics = []
    for i in range(args.num_samples):
        mol = coords_to_rdkit_mol(coords[i].cpu().numpy(), types[i].cpu().numpy())
        if mol is not None:
            raw_mols.append(mol)
            raw_metrics.append({
                "affinity_mean": float(metrics["affinity_mean"][i]),
                "uncertainty_std": float(metrics["uncertainty_std"][i]),
                "pose_conf": float(metrics["pose_conf"][i]),
                "idx": i,
            })

    def _write_mol(writer, mol, rank, extra_props):
        mol.SetProp("Name", f"guided_gen_{rank}")
        mol.SetProp("Pred_pKd_Mean", f"{extra_props['affinity_mean']:.3f}")
        mol.SetProp("Pred_pKd_Std", f"{extra_props['uncertainty_std']:.3f}")
        mol.SetProp("Pose_Confidence", f"{extra_props['pose_conf']:.3f}")
        for k, v in extra_props.items():
            if k in ("affinity_mean", "uncertainty_std", "pose_conf", "idx"):
                continue
            mol.SetProp(k, f"{v:.4f}" if isinstance(v, float) else str(v))
        writer.write(mol)

    if args.reweight and raw_mols:
        featurizer = CompletePDFeaturizer(pocket_cutoff=10.0, edge_cutoff=5.5, minimal_features=True)
        reweighter = MultiObjectiveReweighter(
            ensemble_models=ensemble,
            featurizer=featurizer,
            protein_pdb=args.protein,
            pocket_center=tuple(args.pocket_center),
            device=args.device,
            w_affinity=args.reweight_w_affinity,
            w_qed=args.reweight_w_qed,
            w_sa=args.reweight_w_sa,
            temperature=args.reweight_temperature,
        )
        result = reweighter.reweight(raw_mols, top_k=args.reweight_top_k)
        order = result["order"]
        top_k = result.get("top_k", order)
        writer = None
        written = 0
        for rank, i in enumerate(top_k):
            m = raw_mols[int(i)]
            props = dict(raw_metrics[int(i)])
            props.update({
                "MO_Score": float(result["score"][int(i)]),
                "MO_Weight": float(result["weight"][int(i)]),
                "MO_QED": float(result["qed"][int(i)]),
                "MO_SA": float(result["sa"][int(i)]),
                "MO_Affinity": float(result["affinity"][int(i)]),
            })
            if writer is None:
                writer = Chem.SDWriter(str(out_path))
            _write_mol(writer, m, rank, props)
            written += 1
        if writer is not None:
            writer.close()
        elif out_path.exists():
            out_path.unlink()
        print(
            f"Saved {written}/{len(raw_mols)} multi-objective re-weighted ligands to {args.out_sdf} "
            f"(w_aff={args.reweight_w_affinity}, w_qed={args.reweight_w_qed}, w_sa={args.reweight_w_sa}, "
            f"temp={args.reweight_temperature})"
        )
    else:
        writer = None
        written = 0
        for rank, m in enumerate(raw_mols):
            props = raw_metrics[rank]
            if writer is None:
                writer = Chem.SDWriter(str(out_path))
            _write_mol(writer, m, rank, props)
            written += 1
        if writer is not None:
            writer.close()
        elif out_path.exists():
            out_path.unlink()
        print(f"Saved {written}/{args.num_samples} ensemble-guided ligands to {args.out_sdf}")



if __name__ == "__main__":
    main()
