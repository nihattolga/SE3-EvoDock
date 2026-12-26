#!/usr/bin/env python3
"""
Differentiable Vina-like physics proxy for classifier guidance.

Computes a per-sample physics energy over ligand–pocket atom pairs:
  1. Lennard-Jones 12-6 (steric repulsion at short range + vdW attraction at contact),
     with type-weighted equilibrium distance = sum of van der Waals radii.
  2. Hydrogen-bond distance well for donor–acceptor pairs (heavy-atom proxy;
     no H-atom angle term, since only heavy atoms are modeled).

All terms are differentiable w.r.t. ligand coordinates, so the energy can be
subtracted from the guidance objective (lower energy -> higher objective).
"""

import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

# Diffusion ligand type order (LIG_ATOM_TYPES in zero_com_diffusion.py):
#   0:C, 1:N, 2:O, 3:S, 4:F, 5:Cl, 6:Br, 7:I, 8:P, 9:Other(C)
# Pocket element channel order (first 10 channels of CompletePDFeaturizer):
#   0:H, 1:C, 2:N, 3:O, 4:F, 5:S, 6:P, 7:Cl, 8:Br, 9:I
# Map diffusion type index -> pocket element channel index.
DIFF_TO_POCKET_ELEM = [1, 2, 3, 5, 4, 7, 8, 9, 6, 1]

# Van der Waals radii (Angstrom) keyed by pocket element channel index 0..9.
VDW_BY_POCKET_CH = {
    0: 1.20,  # H
    1: 1.70,  # C
    2: 1.55,  # N
    3: 1.52,  # O
    4: 1.47,  # F
    5: 1.80,  # S
    6: 1.80,  # P
    7: 1.75,  # Cl
    8: 1.85,  # Br
    9: 1.98,  # I
}

# Element channel indices that can donate / accept H-bonds (heavy-atom proxy).
HBOND_DONOR_CH = {2, 3, 5}   # N, O, S
HBOND_ACCEPTOR_CH = {2, 3, 4, 5}  # N, O, F, S

# Default vdW radius for pocket element channels >= 10 (metals, etc.).
DEFAULT_VDW = 1.70


def _pocket_element_info(pocket_x: torch.Tensor):
    """
    Returns (pocket_type_idx [N_p], pocket_vdw [N_p], pocket_donor [N_p], pocket_acceptor [N_p]).
    Reads element one-hot from the first 30 channels of pocket_x.
    """
    n_p = pocket_x.size(0)
    if pocket_x.size(1) >= 10:
        # First 10 channels are the element one-hot [H,C,N,O,F,S,P,Cl,Br,I];
        # later channels are additional features and must not be argmaxed.
        pocket_type_idx = pocket_x[:, :10].argmax(dim=-1)  # [N_p]
    else:
        pocket_type_idx = torch.full((n_p,), 1, dtype=torch.long, device=pocket_x.device)

    # vdW radius per pocket atom (default for channels >= 10)
    vdw = torch.full((n_p,), DEFAULT_VDW, dtype=pocket_x.dtype, device=pocket_x.device)
    for ch, r in VDW_BY_POCKET_CH.items():
        mask = pocket_type_idx == ch
        if mask.any():
            vdw[mask] = r

    pocket_donor = torch.isin(pocket_type_idx, torch.tensor(list(HBOND_DONOR_CH), device=pocket_type_idx.device)).float()
    pocket_acceptor = torch.isin(pocket_type_idx, torch.tensor(list(HBOND_ACCEPTOR_CH), device=pocket_type_idx.device)).float()
    return pocket_type_idx, vdw, pocket_donor, pocket_acceptor


def _lig_type_info(lig_h_probs: torch.Tensor):
    """
    lig_h_probs: [S*M, 10] over diffusion type order.
    Returns (lig_vdw [S*M], lig_donor [S*M], lig_acceptor [S*M]) using the
    DIFF_TO_POCKET_ELEM mapping to pocket element channels.
    """
    device = lig_h_probs.device
    # vdW radius per diffusion type index (mapped to pocket channel vdW)
    vdw_per_diff_type = torch.tensor(
        [VDW_BY_POCKET_CH[DIFF_TO_POCKET_ELEM[k]] for k in range(10)],
        dtype=lig_h_probs.dtype, device=device,
    )  # [10]
    lig_vdw = lig_h_probs @ vdw_per_diff_type  # [S*M]

    # Donor/acceptor types in diffusion order (0:C, 1:N, 2:O, 3:S, 4:F, 5:Cl, ...)
    donor_types = torch.tensor([1, 2, 3], dtype=torch.long, device=device)       # N, O, S
    acceptor_types = torch.tensor([1, 2, 3, 4], dtype=torch.long, device=device)  # N, O, S, F
    lig_donor = lig_h_probs[:, donor_types].sum(dim=-1)                      # [S*M]
    lig_acceptor = lig_h_probs[:, acceptor_types].sum(dim=-1)                # [S*M]
    return lig_vdw, lig_donor, lig_acceptor


def compute_physics_proxy(
    pocket_x: torch.Tensor,          # [N_p, F] first channels are element one-hot
    pocket_pos: torch.Tensor,        # [N_p, 3]
    lig_pos: torch.Tensor,           # [S, M, 3]  (requires grad)
    lig_h_probs: torch.Tensor,       # [S, M, 10] softmax probs (constants w.r.t. pos)
    cutoff: float = 6.0,
    lj_weight: float = 1.0,
    hbond_weight: float = 0.5,
    lj_eps: float = 0.05,
    hbond_eq: float = 3.0,
    hbond_sigma: float = 0.5,
    d_min: float = 0.4,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Differentiable Vina-like physics energy per sample.

    Returns:
        energy_per_sample: [S]  (higher = worse; subtract from guidance objective)
        components: dict with per-sample 'lj' and 'hbond' energies [S]
    """
    S, M, _ = lig_pos.shape
    device = lig_pos.device
    dtype = lig_pos.dtype

    _, pocket_vdw, pocket_donor, pocket_acceptor = _pocket_element_info(pocket_x)
    lig_vdw, lig_donor, lig_acceptor = _lig_type_info(lig_h_probs.reshape(S * M, 10))

    lig_pos_v = lig_pos.reshape(S * M, 3)              # [S*M, 3]
    lig_vdw_v = lig_vdw.reshape(S * M, 1)              # [S*M, 1]
    lig_donor_v = lig_donor.reshape(S * M, 1)          # [S*M, 1]
    lig_acceptor_v = lig_acceptor.reshape(S * M, 1)    # [S*M, 1]

    # Pairwise ligand–pocket distances [S*M, N_p]
    d = torch.cdist(lig_pos_v, pocket_pos)  # differentiable w.r.t. lig_pos
    d = torch.clamp(d, min=d_min)

    # Equilibrium (contact) distance per pair = lig vdW + pocket vdW [S*M, N_p]
    r_eq = lig_vdw_v + pocket_vdw.unsqueeze(0)

    # -------- Lennard-Jones 12-6: steric repulsion + vdW attraction --------
    # E = eps * ((r_eq/d)^12 - 2*(r_eq/d)^6), minimum -eps at d = r_eq
    ratio = r_eq / d
    ratio6 = ratio ** 6
    ratio12 = ratio6 * ratio6
    lj = lj_eps * (ratio12 - 2.0 * ratio6)
    lj = torch.clamp(lj, min=-5.0, max=5.0)  # prevent explosions at tiny d
    lj = torch.where(d < cutoff, lj, torch.zeros_like(lj))  # cutoff mask
    lj_per_sample = lj.reshape(S, M, -1).sum(dim=(1, 2))  # [S]

    # -------- Hydrogen bond distance well --------
    # donor–acceptor in either direction
    hbond_pair = (
        lig_donor_v * pocket_acceptor.unsqueeze(0)
        + lig_acceptor_v * pocket_donor.unsqueeze(0)
    )  # [S*M, N_p] in [0, 2]
    hbond_well = torch.exp(-((d - hbond_eq) / hbond_sigma) ** 2)
    hbond = hbond_weight * hbond_pair * hbond_well
    hbond = torch.where(d < cutoff, hbond, torch.zeros_like(hbond))
    hbond_per_sample = hbond.reshape(S, M, -1).sum(dim=(1, 2))  # [S]

    energy_per_sample = lj_weight * lj_per_sample + hbond_per_sample

    components = {
        "lj": lj_per_sample,
        "hbond": hbond_per_sample,
    }
    return energy_per_sample, components


def physics_proxy_loss(
    pocket_x: torch.Tensor,
    pocket_pos: torch.Tensor,
    lig_pos: torch.Tensor,
    lig_h_probs: torch.Tensor,
    num_samples: int,
    num_lig_atoms: int,
    cutoff: float = 6.0,
    weight: float = 0.1,
) -> torch.Tensor:
    """
    Convenience: returns a scalar physics loss (mean over samples) to subtract
    from the guidance objective (lower energy -> higher objective).
    """
    lig_pos_v = lig_pos.view(num_samples, num_lig_atoms, 3)
    lig_h_v = lig_h_probs.view(num_samples, num_lig_atoms, -1)
    energy_per_sample, _ = compute_physics_proxy(
        pocket_x, pocket_pos, lig_pos_v, lig_h_v,
        cutoff=cutoff, lj_weight=1.0, hbond_weight=0.5,
    )
    return weight * energy_per_sample.mean()
