#!/usr/bin/env python3
"""
Pocket side-chain (induced-fit) utilities.

Detects flexible side-chain atoms (non-backbone heavy atoms) in a binding pocket and
provides a gradient-based relaxation that moves those side chains to reduce steric
clashes / optimize H-bonds with a fixed ligand, restrained toward their original
positions (to avoid unphysical chi-angle swings).

The relaxation objective is a differentiable analogue of the physics proxy:
    E = LJ12-6 (steric repulsion + vdW contact) + H-bond distance well
        + restraint_weight * ||sidechain - original_sidechain||^2

Optimized with Adam. Works with any generated ligand (heavy-atom coordinates +
per-atom type probabilities), independent of the diffusion model's training.
"""

from typing import Dict, List, Tuple

import numpy as np
import torch

from physics_proxy import (
    VDW_BY_POCKET_CH,
    DIFF_TO_POCKET_ELEM,
    HBOND_DONOR_CH,
    HBOND_ACCEPTOR_CH,
)

BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}


def is_backbone_atom(atom_name: str) -> bool:
    """True for backbone atoms (N, CA, C, O, OXT); side-chain atoms are flexible."""
    return atom_name.strip().upper() in BACKBONE_ATOMS


def extract_pocket_with_flex(
    protein_pdb: str, center: Tuple[float, float, float], cutoff: float = 10.0
) -> Dict:
    """
    Builds a pocket Data (x, pos, flex_mask) plus atom metadata for PDB writing.

    Returns a dict with:
      - data: torch_geometric.data.Data with x, pos, flex_mask
      - coords_np: [N, 3] numpy
      - elements: list[str] length N (pocket element channel layout)
      - meta: list of dicts (element, resname, resseq, icode, chain, atom_name)
      - flex_mask_np: [N] bool (non-backbone heavy atoms are flexible)
    """
    from featurizers.main import CompletePDFeaturizer, _get_element, _is_standard_aa

    feat = CompletePDFeaturizer(pocket_cutoff=cutoff)
    struct = feat._load_structure(protein_pdb)
    model = struct[0]
    c_arr = np.asarray(center, dtype=np.float32)

    coords_list, feats_list, flex_list, meta_list = [], [], [], []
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
                    flexible = not is_backbone_atom(a.get_name())
                    flex_list.append(flexible)
                    meta_list.append(
                        {
                            "element": _get_element(a),
                            "resname": rname,
                            "resseq": int(res.id[1]),
                            "icode": res.id[2].strip(),
                            "chain": chain.id,
                            "atom_name": a.get_name(),
                        }
                    )

    coords_np = np.asarray(coords_list, dtype=np.float32)
    flex_np = np.asarray(flex_list, dtype=bool)
    from torch_geometric.data import Data

    data = Data(
        x=torch.from_numpy(np.stack(feats_list, axis=0)),
        pos=torch.from_numpy(coords_np.copy()),
        flex_mask=torch.from_numpy(flex_np),
    )
    return {
        "data": data,
        "coords_np": coords_np,
        "elements": [m["element"] for m in meta_list],
        "meta": meta_list,
        "flex_mask_np": flex_np,
    }


def _lig_type_info_from_probs(lig_h_probs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """lig_h_probs: [L, 10] diffusion order -> (vdw [L], donor [L], acceptor [L])."""
    device = lig_h_probs.device
    vdw_per_diff = torch.tensor(
        [VDW_BY_POCKET_CH[DIFF_TO_POCKET_ELEM[k]] for k in range(10)],
        dtype=torch.float32, device=device,
    )
    vdw = lig_h_probs @ vdw_per_diff
    donor_types = torch.tensor([1, 2, 3], dtype=torch.long, device=device)       # N, O, S
    acceptor_types = torch.tensor([1, 2, 3, 4], dtype=torch.long, device=device)  # N, O, S, F
    donor = lig_h_probs[:, donor_types].sum(dim=-1)
    acceptor = lig_h_probs[:, acceptor_types].sum(dim=-1)
    return vdw, donor, acceptor


def _pair_energy(
    pos_i: torch.Tensor, vdw_i: torch.Tensor, donor_i: torch.Tensor, acc_i: torch.Tensor,
    pos_j: torch.Tensor, vdw_j: torch.Tensor, donor_j: torch.Tensor, acc_j: torch.Tensor,
    cutoff: float, lj_weight: float, hbond_weight: float,
    lj_eps: float, hbond_eq: float, hbond_sigma: float, d_min: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pairwise LJ + H-bond energy between sets i and j. Returns (lj_total, hbond_total)."""
    d = torch.cdist(pos_i, pos_j)
    d = torch.clamp(d, min=d_min)
    r_eq = vdw_i.unsqueeze(1) + vdw_j.unsqueeze(0)  # [Ni, Nj]
    ratio = r_eq / d
    ratio6 = ratio ** 6
    lj = lj_eps * (ratio6 * ratio6 - 2.0 * ratio6)
    lj = torch.clamp(lj, min=-5.0, max=5.0)
    lj = torch.where(d < cutoff, lj, torch.zeros_like(lj))

    hbond_pair = donor_i.unsqueeze(1) * acc_j.unsqueeze(0) + acc_i.unsqueeze(1) * donor_j.unsqueeze(0)
    hbond_well = torch.exp(-((d - hbond_eq) / hbond_sigma) ** 2)
    hbond = hbond_weight * hbond_pair * hbond_well
    hbond = torch.where(d < cutoff, hbond, torch.zeros_like(hbond))
    return lj.sum(), hbond.sum()


def relax_sidechain_fit(
    pocket_x: torch.Tensor,       # [N, F] element one-hot in first 30 channels (from extract_pocket_with_flex data.x)
    pocket_pos: torch.Tensor,      # [N, 3]
    flex_mask: torch.Tensor,      # [N] bool
    ligand_pos: torch.Tensor,     # [L, 3]
    ligand_type_probs: torch.Tensor,  # [L, 10] diffusion-order probs
    restraint_weight: float = 1.0,
    iterations: int = 100,
    lr: float = 0.02,
    cutoff: float = 6.0,
    lj_weight: float = 1.0,
    hbond_weight: float = 0.5,
    lj_eps: float = 0.05,
    hbond_eq: float = 3.0,
    hbond_sigma: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Gradient-based side-chain relaxation of flexible pocket atoms around a fixed ligand.

    Returns (relaxed_pos [N,3], flex_displacements [F,3]).
    """
    device = pocket_pos.device
    n = pocket_pos.size(0)
    flex_idx = torch.where(flex_mask)[0]
    if flex_idx.numel() == 0:
        return pocket_pos.clone(), torch.zeros((0, 3), device=device)

    # flexible-atom features from pocket element one-hot (first 10 channels)
    elem_onehot = pocket_x[:, :10] if pocket_x.size(1) >= 10 else pocket_x[:, :30]
    pocket_type_idx = elem_onehot.argmax(dim=-1)  # [N] element channel

    # vdw/donor/acc per pocket atom from channel
    vdw_all = torch.full((n,), 1.70, dtype=torch.float32, device=device)
    for ch_i, r in VDW_BY_POCKET_CH.items():
        vdw_all[pocket_type_idx == ch_i] = r
    donor_all = torch.isin(pocket_type_idx, torch.tensor(list(HBOND_DONOR_CH), device=device)).float()
    acc_all = torch.isin(pocket_type_idx, torch.tensor(list(HBOND_ACCEPTOR_CH), device=device)).float()

    flex_pos = pocket_pos[flex_idx].clone().detach().requires_grad_(True)
    flex_pos0 = pocket_pos[flex_idx].detach()
    flex_vdw = vdw_all[flex_idx]
    flex_donor = donor_all[flex_idx]
    flex_acc = acc_all[flex_idx]

    lig_pos = ligand_pos.detach()
    lig_vdw, lig_donor, lig_acc = _lig_type_info_from_probs(ligand_type_probs.detach())

    opt = torch.optim.Adam([flex_pos], lr=lr)
    for _ in range(max(1, iterations)):
        lj_sum, hbond_sum = _pair_energy(
            flex_pos, flex_vdw, flex_donor, flex_acc,
            lig_pos, lig_vdw, lig_donor, lig_acc,
            cutoff, lj_weight, hbond_weight, lj_eps, hbond_eq, hbond_sigma, 0.4,
        )
        restraint = restraint_weight * ((flex_pos - flex_pos0) ** 2).sum()
        obj = lj_sum + hbond_sum + restraint
        opt.zero_grad()
        obj.backward()
        opt.step()

    relaxed = pocket_pos.clone()
    relaxed[flex_idx] = flex_pos.detach()
    displacements = (flex_pos.detach() - flex_pos0)
    return relaxed, displacements


def write_pocket_pdb(
    coords: np.ndarray,
    meta: List[dict],
    path: str,
    flex_mask: np.ndarray = None,
    occupancy: float = 1.0,
    bfactor: float = 0.0,
):
    """Writes a minimal PDB from coordinates + metadata (ATOM records)."""
    lines = []
    serial = 1
    for i, m in enumerate(meta):
        x, y, z = coords[i]
        el = str(m["element"]).upper()
        el_field = el[:2].rjust(2) if len(el) > 1 else el.rjust(2)
        # align atom name: 4-char right-justified unless starts with element letter
        name = m["atom_name"]
        name_field = f"{name:>4s}"
        line = (
            f"ATOM  {serial:5d} {name_field} {m['resname']:>3s} "
            f"{m['chain']:1s}{m['resseq']:4d}{m['icode']:1s}   "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bfactor:6.2f}          "
            f"{el_field}"
        )
        lines.append(line)
        serial += 1
    lines.append("END")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
