import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import QED as _QED
from torch_geometric.data import Batch

from egnn_scorer import MultiScaleEGNNScorer
from featurizers.main import CompletePDFeaturizer

try:
    from rdkit.Contrib.SA_Score import sascorer as _sascorer

    _SA_AVAILABLE = True
except Exception:
    _SA_AVAILABLE = False

# Matches LIG_ATOM_TYPES = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "C"]
_ATOMIC_NUM_TO_DIFF_IDX = {
    6: 0,   # C
    7: 1,   # N
    8: 2,   # O
    16: 3,  # S
    9: 4,   # F
    17: 5,  # Cl
    35: 6,  # Br
    53: 7,  # I
    15: 8,  # P
}


def sa_score(mol: Chem.Mol) -> float:
    """Synthetic Accessibility normalized to [0, 1] (higher = easier to synthesize)."""
    if not _SA_AVAILABLE or mol is None:
        return 0.5
    try:
        raw = float(_sascorer.calculateScore(mol))
    except Exception:
        return 0.5
    return float(max(0.0, min(1.0, (10.0 - raw) / 9.0)))


def qed_score(mol: Chem.Mol) -> float:
    """QED drug-likeness in [0, 1] (higher = more drug-like)."""
    if mol is None:
        return 0.0
    try:
        return float(_QED.qed(mol))
    except Exception:
        return 0.0


def _mol_to_complex_pdb(mol: Chem.Mol, protein_pdb: str, out_path: str, ligand_name: str = "LIG") -> bool:
    """Fallback PDB writer for standalone reweight_sdf usage."""
    try:
        prot_lines = [
            line for line in Path(protein_pdb).read_text().splitlines()
            if line.startswith(("ATOM  ", "TER"))
        ]
        pdb_block = Chem.MolToPDBBlock(mol)
        lig_lines = []
        for line in pdb_block.splitlines():
            if line.startswith(("ATOM  ", "HETATM")):
                fixed = "HETATM" + line[6:17] + f"{ligand_name} L   1" + line[26:]
                lig_lines.append(fixed)
        Path(out_path).write_text("\n".join(prot_lines + lig_lines + ["END"]) + "\n")
        return True
    except Exception:
        return False


def _mols_to_batched_tensors(
    mols: List[Chem.Mol], device: str
) -> Tuple[List[int], torch.Tensor, torch.Tensor]:
    """
    Extracts heavy-atom 3D coordinates and 10D diffusion logits from RDKit Mols
    directly in memory. Supports variable heavy-atom counts across sanitized mols.
    """
    valid_indices: List[int] = []
    pos_list: List[torch.Tensor] = []
    logits_list: List[torch.Tensor] = []

    for idx, mol in enumerate(mols):
        if mol is None or mol.GetNumConformers() == 0:
            continue
        conf = mol.GetConformer()
        coords = np.asarray(conf.GetPositions(), dtype=np.float32)
        type_indices = [
            _ATOMIC_NUM_TO_DIFF_IDX.get(atom.GetAtomicNum(), 9)
            for atom in mol.GetAtoms()
        ]
        # High-confidence logits (~1.0 after softmax) matching build_differentiable_complex_batch
        one_hot = F.one_hot(torch.tensor(type_indices, dtype=torch.long), num_classes=10).float()
        logits = one_hot * 20.0

        valid_indices.append(idx)
        pos_list.append(torch.from_numpy(coords))
        logits_list.append(logits)

    if not valid_indices:
        return [], torch.empty((0, 3), device=device), torch.empty((0, 10), device=device)

    return valid_indices, pos_list, logits_list


class MultiObjectiveReweighter:
    """
    Importance-reweights generated ligand trajectories using a multi-objective
    score: w_aff * affinity + w_qed * QED + w_sa * SA (each min-max normalized
    across the batch), then softmax with temperature.
    Uses vectorized in-memory tensor batching when pocket tensors are provided.
    """

    def __init__(
        self,
        ensemble_models: List[MultiScaleEGNNScorer],
        featurizer: Optional[CompletePDFeaturizer] = None,
        protein_pdb: Optional[str] = None,
        pocket_center: Optional[Tuple[float, float, float]] = None,
        device: str = "cpu",
        w_affinity: float = 0.5,
        w_qed: float = 0.25,
        w_sa: float = 0.25,
        temperature: float = 1.0,
        pocket_x: Optional[torch.Tensor] = None,
        pocket_pos_world: Optional[torch.Tensor] = None,
        pocket_res_ids: Optional[torch.Tensor] = None,
        chunk_size: int = 16,
    ):
        self.models = [m.to(device).eval() for m in ensemble_models]
        self.featurizer = featurizer
        self.protein_pdb = protein_pdb
        self.pocket_center = tuple(pocket_center) if pocket_center is not None else None
        self.device = device
        self.w_affinity = float(w_affinity)
        self.w_qed = float(w_qed)
        self.w_sa = float(w_sa)
        self.temperature = float(temperature)
        self.chunk_size = int(chunk_size)

        # Pre-cache pocket tensors in Zero-CoM frame for fast in-memory batching
        if pocket_x is not None and pocket_pos_world is not None:
            self.pocket_x = pocket_x.to(device)
            self.pocket_com = pocket_pos_world.to(device).mean(dim=0, keepdim=True)
            self.pocket_pos_0 = pocket_pos_world.to(device) - self.pocket_com
            self.pocket_res_ids = (
                pocket_res_ids.to(device)
                if pocket_res_ids is not None
                else torch.arange(self.pocket_x.size(0), device=device)
            )
        else:
            self.pocket_x = None
            self.pocket_com = None
            self.pocket_pos_0 = None
            self.pocket_res_ids = None

    @torch.no_grad()
    def _affinity_scores_fast(self, mols: List[Chem.Mol]) -> np.ndarray:
        """Vectorized GPU/CPU scoring without writing temporary PDB files."""
        from guided_sample import build_differentiable_complex_batch

        n_total = len(mols)
        aff_out = np.full(n_total, np.nan, dtype=np.float32)
        valid_indices, pos_list, logits_list = _mols_to_batched_tensors(mols, self.device)
        if not valid_indices:
            return aff_out

        # Group molecules by heavy-atom count so fixed-shape tensor batching works
        # even if RDKit sanitization dropped disconnected fragments on some samples
        by_size: Dict[int, List[int]] = {}
        for list_pos, orig_idx in enumerate(valid_indices):
            m_atoms = pos_list[list_pos].size(0)
            by_size.setdefault(m_atoms, []).append(list_pos)

        for num_lig_atoms, group_positions in by_size.items():
            for start in range(0, len(group_positions), self.chunk_size):
                sub = group_positions[start : start + self.chunk_size]
                n_chunk = len(sub)

                lig_pos_world = torch.cat([pos_list[k] for k in sub], dim=0).to(self.device)
                lig_pos_0 = lig_pos_world - self.pocket_com
                lig_h_logits = torch.cat([logits_list[k] for k in sub], dim=0).to(self.device)

                batch = build_differentiable_complex_batch(
                    pocket_x=self.pocket_x,
                    pocket_pos=self.pocket_pos_0,
                    pocket_res_ids=self.pocket_res_ids,
                    lig_h_0_hat=lig_h_logits,
                    lig_pos_0_hat=lig_pos_0,
                    num_samples=n_chunk,
                    num_lig_atoms=num_lig_atoms,
                )

                preds = []
                for m in self.models:
                    t_arg = (
                        torch.zeros(n_chunk, device=self.device, dtype=torch.long)
                        if getattr(m, "time_conditioned", False)
                        else None
                    )
                    preds.append(m(batch, t=t_arg)["affinity"])

                mean_aff = torch.stack(preds, dim=0).mean(dim=0).cpu().numpy()
                for local_i, list_pos in enumerate(sub):
                    aff_out[valid_indices[list_pos]] = float(mean_aff[local_i])

        return aff_out

    @torch.no_grad()
    def _affinity_scores(self, mols: List[Chem.Mol]) -> np.ndarray:
        if self.pocket_x is not None and self.pocket_pos_0 is not None:
            return self._affinity_scores_fast(mols)

        # Fallback path when called standalone without pre-extracted pocket tensors
        affs: List[float] = []
        for mol in mols:
            if mol is None:
                affs.append(float("nan"))
                continue
            with tempfile.TemporaryDirectory() as tmp:
                complex_pdb = os.path.join(tmp, "complex.pdb")
                if not _mol_to_complex_pdb(mol, self.protein_pdb, complex_pdb):
                    affs.append(float("nan"))
                    continue
                g = self.featurizer.featurize_pair(complex_pdb, ligand_name="LIG", source_pdb="reweight")
                if g is None:
                    affs.append(float("nan"))
                    continue
                batch = Batch.from_data_list([g.to(self.device)])
                preds = [m(batch)["affinity"].item() for m in self.models]
                affs.append(float(np.mean(preds)))
        return np.asarray(affs, dtype=np.float32)

    def _objectives(self, mols: List[Chem.Mol]) -> Dict[str, np.ndarray]:
        aff = self._affinity_scores(mols)
        qed = np.asarray([qed_score(m) for m in mols], dtype=np.float32)
        sa = np.asarray([sa_score(m) for m in mols], dtype=np.float32)
        return {"affinity": aff, "qed": qed, "sa": sa}

    @staticmethod
    def _minmax(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        valid = ~np.isnan(x)
        if not valid.any():
            return np.zeros_like(x)
        vmin = float(np.nanmin(x))
        vmax = float(np.nanmax(x))
        span = vmax - vmin
        out = np.full_like(x, 0.5)
        if span < 1e-8:
            return out
        out[valid] = (x[valid] - vmin) / span
        return out

    def combined_score(self, objs: Dict[str, np.ndarray]) -> np.ndarray:
        aff_n = self._minmax(objs["affinity"])
        qed_n = self._minmax(objs["qed"])
        sa_n = self._minmax(objs["sa"])
        return self.w_affinity * aff_n + self.w_qed * qed_n + self.w_sa * sa_n

    def importance_weights(self, scores: np.ndarray) -> np.ndarray:
        s = np.asarray(scores, dtype=np.float32)
        s = s - np.nanmax(s)
        w = np.exp(s / max(self.temperature, 1e-6))
        total = np.nansum(w)
        if total <= 0:
            return np.ones_like(s) / max(s.size, 1)
        w = w / total
        return np.nan_to_num(w, nan=0.0)

    def reweight(self, mols: List[Chem.Mol], top_k: Optional[int] = None) -> Dict[str, np.ndarray]:
        n = len(mols)
        objs = self._objectives(mols)
        score = self.combined_score(objs)
        weight = self.importance_weights(score)
        order = np.argsort(-score)
        result = {
            "affinity": objs["affinity"],
            "qed": objs["qed"],
            "sa": objs["sa"],
            "score": score,
            "weight": weight,
            "order": order,
        }
        if top_k is not None:
            result["top_k"] = order[: min(top_k, n)]
        return result


def reweight_sdf(
    sdf_path: str,
    ensemble_models: List[MultiScaleEGNNScorer],
    featurizer: CompletePDFeaturizer,
    protein_pdb: str,
    pocket_center: Tuple[float, float, float],
    device: str = "cpu",
    w_affinity: float = 0.5,
    w_qed: float = 0.25,
    w_sa: float = 0.25,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
) -> Tuple[List[Chem.Mol], Dict[str, np.ndarray]]:
    """
    Load an SDF of generated ligands, re-weight by the multi-objective score,
    and return the re-ranked mols plus the score/weight arrays.
    """
    suppl = Chem.SDMolSupplier(sdf_path, removeHs=True)
    mols = [m for m in suppl if m is not None]
    if not mols:
        return [], {
            "affinity": np.array([]),
            "qed": np.array([]),
            "sa": np.array([]),
            "score": np.array([]),
            "weight": np.array([]),
            "order": np.array([]),
        }

    reweighter = MultiObjectiveReweighter(
        ensemble_models=ensemble_models,
        featurizer=featurizer,
        protein_pdb=protein_pdb,
        pocket_center=pocket_center,
        device=device,
        w_affinity=w_affinity,
        w_qed=w_qed,
        w_sa=w_sa,
        temperature=temperature,
    )
    result = reweighter.reweight(mols, top_k=top_k)
    order = result["order"]
    ranked = [mols[i] for i in order]
    if top_k is not None:
        ranked = ranked[: min(top_k, len(mols))]
    return ranked, result
