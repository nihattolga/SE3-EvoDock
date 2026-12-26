#!/usr/bin/env python3
"""
Ensemble-Guided Zero-CoM SE(3) Diffusion Sampler.
Couples a 5-model `MultiScaleEGNNScorer` ensemble with `ZeroCoMPocketDiffusion`
via uncertainty-penalized classifier guidance on denoised coordinates (x_0_hat).
"""

import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from featurizers.main import CompletePDFeaturizer, ELEMENT_TO_IDX, AA_TO_IDX
from featurizers.chemistry import ChemicalPeriodicTable


# Diffusion class -> ELEMENT_TO_IDX channel map for [C, N, O, S, F, Cl, Br, I, P, Other]
_DIFF_CLASS_TO_ELEM_CH = [1, 2, 3, 5, 4, 7, 8, 9, 6, 1]  # Other -> C (channel 1)
# Ligand pharmacophoric class membership (from CompletePDFeaturizer._featurize_atom, is_ligand=True)
# is_hbd = {N, O, S} → classes 1, 2, 3
# is_hba = {N, O, S, F} → classes 1, 2, 3, 4
# is_arom = {C} → classes 0, 9 (Other->C)
# is_cat = {N} → class 1
# is_ani = {O, P, S} → classes 2, 8, 3
# is_hyd = {C, Cl, Br, I, F} → classes 0, 5, 6, 7, 4, 9
_PHARM_CLASS_ROWS = [
    [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # is_hbd
    [0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # is_hba
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # is_arom (C + Other)
    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # is_cat (N)
    [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # is_ani (O, P, S)
    [1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0],  # is_hyd (C, Cl, Br, I, F, Other)
]
_PERIODIC_LOOKUP: Optional[torch.Tensor] = None


def _build_periodic_lookup(device: str) -> torch.Tensor:
    """Lazy-build [10, 4] periodic-property lookup for the 10 diffusion classes."""
    global _PERIODIC_LOOKUP
    if _PERIODIC_LOOKUP is None:
        rows = []
        for elem in ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "C"]:
            feat = ChemicalPeriodicTable.get_element_features(elem)
            rows.append([
                feat["atomic_number"] / 100.0,
                feat["covalent_radius"] / 2.5,
                feat["electronegativity"] / 4.0,
                feat["polarizability"] / 50.0,
            ])
        _PERIODIC_LOOKUP = torch.tensor(rows, dtype=torch.float32, device=device)
    return _PERIODIC_LOOKUP.to(device)


def _lig_x_from_probs(lig_probs: torch.Tensor, device: str) -> torch.Tensor:
    """Build full 51D ligand node features from 10D diffusion atom-type probs.

    Mirrors CompletePDFeaturizer._featurize_atom(..., is_ligand=True) so that
    guided-diffusion / evolution inference features match the training distribution
    instead of leaving channels 10-49 as zeros (a distribution shift).
    """
    n = lig_probs.size(0)
    lig_x = torch.zeros(n, 51, device=device)

    # 1. Element one-hot (17D, channels 0-16)
    for cls_idx, elem_ch in enumerate(_DIFF_CLASS_TO_ELEM_CH):
        lig_x[:, elem_ch] += lig_probs[:, cls_idx]

    # 2. Periodic properties (4D, channels 17-20) - weighted average by element probs
    periodic = _build_periodic_lookup(device)
    lig_x[:, 17:21] = lig_probs @ periodic

    # 3. Pharmacophoric flags (6D, channels 21-26) - weighted average by element probs
    pharm = torch.tensor(_PHARM_CLASS_ROWS, dtype=torch.float32, device=device)  # [6, 10]
    lig_x[:, 21:27] = lig_probs @ pharm.t()

    # 4. Structural role (2D, channels 27-28)
    lig_x[:, 27] = 0.0  # is_backbone = 0 for ligand atoms
    lig_x[:, 28] = 1.0  # is_ligand = 1 for ligand atoms

    # 5. Residue context one-hot (22D, channels 29-50) - all LIG
    lig_idx = AA_TO_IDX["LIG"]
    lig_x[:, 29 + lig_idx] = 1.0  # channel 49

    return lig_x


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
    # Mirrors CompletePDFeaturizer._featurize_atom(..., is_ligand=True) so inference
    # features match the training distribution (no zero-filled channels 10-49).
    lig_probs = F.softmax(lig_h_0_hat, dim=-1)  # [S*M, 10]
    lig_x = _lig_x_from_probs(lig_probs, device)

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
    # Soft covalent-bond signal: Gaussian centered at ~1.5 A (typical heavy-atom bond
    # length), width ~0.25 A. Only active for ligand-ligand pairs. A hard d < 1.9 A
    # threshold creates false covalent edges during early/mid diffusion when ligand
    # atoms are still noisy clouds; the soft kernel stays near 0 for random cloud
    # proximity and approaches 1 as atoms settle into proper bond distances.
    # Differentiable, so it flows into guidance gradients.
    cov_center = 1.5
    cov_width = 0.25
    lig_pair = (lig_mask[src] & lig_mask[dst]).float().unsqueeze(-1)
    is_cov = torch.exp(-((d - cov_center) ** 2) / (2.0 * cov_width ** 2)) * lig_pair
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


def _amp_autocast():
    """bf16 autocast for model forwards (CUDA only); a no-op on CPU."""
    return torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available())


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
    com_restraint_weight: float = 0.1,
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
            with _amp_autocast():
                eps_x_hat, eps_h_hat = diff_model.predict_noise(
                    p_x_rep, p_pos_rep, lig_h_t, lig_pos_t, lig_mask, batch_vec, t_graph
                )
            eps_x_hat = eps_x_hat.float()
            eps_h_hat = eps_h_hat.float()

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
                    with _amp_autocast():
                        out = m(chunk_batch, t=t_arg)
                    aff_preds.append(out["affinity"].float())
                    pose_logits.append(out["pose_logit"].float())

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
                with _amp_autocast():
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
                physics_loss = physics_loss.float()
                chunk_obj = base_obj - physics_loss

                grad_pos[rows] = torch.autograd.grad(chunk_obj, lig_pos_t)[0][rows].float()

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

            # Soft harmonic CoM restraint: keep per-sample ligand CoM at the pocket
            # CoM (origin in Zero-CoM frame) to prevent drift during reverse sampling.
            # Stronger at early/high-noise steps, tapering to zero as t -> 0.
            if com_restraint_weight > 0.0:
                com_w = com_restraint_weight * (step / max(1, diff_model.timesteps - 1))
                if com_w > 0.0:
                    lig_com = lig_pos_t.view(num_samples, num_lig_atoms, 3).mean(dim=1, keepdim=True)  # [S,1,3]
                    lig_pos_t = (lig_pos_t.view(num_samples, num_lig_atoms, 3) - com_w * lig_com).reshape(-1, 3)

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
            with _amp_autocast():
                out = m(final_batch, t=t_arg)
            affs.append(out["affinity"].float())
            poses.append(torch.sigmoid(out["pose_logit"].float()))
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


def load_guided_stack(diff_ckpt: str, scorer_ckpts: List[str], device: str):
    """Loads the diffusion backbone + ensemble scorers once for in-process reuse."""
    d_ckpt = torch.load(diff_ckpt, map_location=device, weights_only=True)
    diff_model = ZeroCoMPocketDiffusion(**d_ckpt["config"]).to(device)
    diff_model.load_state_dict(d_ckpt["state_dict"])
    diff_model.eval()
    ensemble = load_ensemble_models(scorer_ckpts, device)
    print(f"Loaded {len(ensemble)} MultiScaleEGNNScorer ensemble models.")
    return diff_model, ensemble


def run_guided_sampling(
    diff_model,
    ensemble_models: List[MultiScaleEGNNScorer],
    protein: str,
    pocket_center: Tuple[float, float, float],
    out_sdf: str,
    num_samples: int = 32,
    num_atoms: int = 22,
    device: str = "cpu",
    guidance_scale: float = 0.25,
    uncertainty_penalty: float = 0.5,
    guidance_chunk_size: int = 4,
    physics_weight: float = 0.1,
    physics_cutoff: float = 6.0,
    relax_sidechain_weight: float = 1.0,
    relax_iterations: int = 100,
    relax_lr: float = 0.02,
    relax_cutoff: float = 6.0,
    relaxed_pocket_pdb: Optional[str] = None,
    reweight: bool = False,
    reweight_w_affinity: float = 0.5,
    reweight_w_qed: float = 0.25,
    reweight_w_sa: float = 0.25,
    reweight_temperature: float = 1.0,
    reweight_top_k: Optional[int] = None,
) -> bool:
    """In-process guided sampling + optional re-weighting. Returns True if any valid mol was written."""
    pocket_info = extract_pocket_with_flex(protein, tuple(pocket_center), cutoff=10.0)
    pocket = pocket_info["data"].to(device)
    pocket_flex_mask = torch.as_tensor(pocket_info["flex_mask_np"], dtype=torch.bool, device=device)
    pocket_meta = pocket_info["meta"]
    pocket_res_ids = pocket_residue_ids_from_meta(pocket_meta).to(device)

    # Over-sample to compensate for RDKit perception/sanitization dropouts,
    # then filter down to exactly num_samples valid molecules.
    _OVERSAMPLE = 3
    sample_count = num_samples * _OVERSAMPLE
    coords_all, types_all, metrics_all = sample_with_ensemble_guidance(
        diff_model=diff_model,
        ensemble_models=ensemble_models,
        pocket_x=pocket.x,
        pocket_pos_world=pocket.pos,
        pocket_res_ids=pocket_res_ids,
        num_samples=sample_count,
        num_lig_atoms=num_atoms,
        guidance_scale=guidance_scale,
        uncertainty_penalty=uncertainty_penalty,
        physics_weight=physics_weight,
        physics_cutoff=physics_cutoff,
        guidance_chunk_size=guidance_chunk_size,
    )

    valid_coords: List[torch.Tensor] = []
    valid_types: List[torch.Tensor] = []
    valid_mols: List[Chem.Mol] = []
    valid_metrics: Dict[str, List[float]] = {"affinity_mean": [], "uncertainty_std": [], "pose_conf": []}
    for i in range(sample_count):
        if len(valid_coords) >= num_samples:
            break
        mol = coords_to_rdkit_mol(coords_all[i].cpu().numpy(), types_all[i].cpu().numpy())
        if mol is None:
            continue
        valid_coords.append(coords_all[i].clone())
        valid_types.append(types_all[i].clone())
        valid_mols.append(mol)
        valid_metrics["affinity_mean"].append(float(metrics_all["affinity_mean"][i]))
        valid_metrics["uncertainty_std"].append(float(metrics_all["uncertainty_std"][i]))
        valid_metrics["pose_conf"].append(float(metrics_all["pose_conf"][i]))

    if not valid_coords:
        print(f"[Guided] No valid molecules after over-sampling {sample_count} candidates.")
        return False

    actual_n = len(valid_coords)
    metrics = {k: np.asarray(v, dtype=np.float32) for k, v in valid_metrics.items()}
    num_samples = actual_n

    out_path = Path(out_sdf)
    out_path.parent.mkdir(parents=True, exist_ok=True)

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

    writer = None
    written = 0
    raw_mols = valid_mols
    raw_metrics = [
        {
            "affinity_mean": float(metrics["affinity_mean"][i]),
            "uncertainty_std": float(metrics["uncertainty_std"][i]),
            "pose_conf": float(metrics["pose_conf"][i]),
            "idx": i,
        }
        for i in range(num_samples)
    ]
    if reweight and raw_mols:
        featurizer = CompletePDFeaturizer(pocket_cutoff=10.0, edge_cutoff=5.5, minimal_features=True)
        reweighter = MultiObjectiveReweighter(
            ensemble_models=ensemble_models,
            featurizer=featurizer,
            protein_pdb=protein,
            pocket_center=tuple(pocket_center),
            pocket_x=pocket.x,
            pocket_pos_world=pocket.pos,
            pocket_res_ids=pocket_res_ids,
            device=device,
            w_affinity=reweight_w_affinity,
            w_qed=reweight_w_qed,
            w_sa=reweight_w_sa,
            temperature=reweight_temperature,
        )
        result = reweighter.reweight(raw_mols, top_k=reweight_top_k)
        top_k_idx = result.get("top_k", result["order"])
        for rank, i in enumerate(top_k_idx):
            i = int(i)
            props = dict(raw_metrics[i])
            props.update({
                "MO_Score": float(result["score"][i]),
                "MO_Weight": float(result["weight"][i]),
                "MO_QED": float(result["qed"][i]),
                "MO_SA": float(result["sa"][i]),
                "MO_Affinity": float(result["affinity"][i]),
            })
            if writer is None:
                writer = Chem.SDWriter(str(out_path))
            _write_mol(writer, raw_mols[i], rank, props)
            written += 1
        if writer is not None:
            writer.close()
        elif out_path.exists():
            out_path.unlink()
        print(f"Saved {written}/{len(raw_mols)} multi-objective re-weighted ligands to {out_sdf} "
              f"(w_aff={reweight_w_affinity}, w_qed={reweight_w_qed}, w_sa={reweight_w_sa}, temp={reweight_temperature})")
    else:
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
        print(f"Saved {written}/{num_samples} ensemble-guided ligands to {out_sdf}")
    return written > 0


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

    diff_model, ensemble = load_guided_stack(args.diff_ckpt, args.scorer_ckpts, args.device)

    ok = run_guided_sampling(
        diff_model=diff_model,
        ensemble_models=ensemble,
        protein=args.protein,
        pocket_center=tuple(args.pocket_center),
        out_sdf=args.out_sdf,
        num_samples=args.num_samples,
        num_atoms=args.num_atoms,
        device=args.device,
        guidance_scale=args.guidance_scale,
        uncertainty_penalty=args.uncertainty_penalty,
        guidance_chunk_size=args.guidance_chunk_size,
        physics_weight=args.physics_weight,
        physics_cutoff=args.physics_cutoff,
        relax_sidechain_weight=args.relax_sidechain_weight,
        relax_iterations=args.relax_iterations,
        relax_lr=args.relax_lr,
        relax_cutoff=args.relax_cutoff,
        relaxed_pocket_pdb=args.relaxed_pocket_pdb,
        reweight=args.reweight,
        reweight_w_affinity=args.reweight_w_affinity,
        reweight_w_qed=args.reweight_w_qed,
        reweight_w_sa=args.reweight_w_sa,
        reweight_temperature=args.reweight_temperature,
        reweight_top_k=args.reweight_top_k,
    )
    if not ok:
        raise SystemExit("No valid guided ligands were generated.")


if __name__ == "__main__":
    main()
