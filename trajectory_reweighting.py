#!/usr/bin/env python3
"""
Multi-Objective Trajectory Re-Weighting (Affinity + QED + SA).

PILOT-style importance sampling (Chemical Science 2024): re-weight generated
diffusion trajectories at inference time to jointly optimize predicted binding
affinity, drug-likeness (QED), and synthetic accessibility (SA) without
retraining the diffusion backbone.

Each generated ligand is scored on three objectives:
  1. Affinity: mean predicted pKd across the 5-model EGNN ensemble
  2. QED: RDKit drug-likeness in [0, 1]
  3. SA: RDKit synthetic accessibility, normalized to [0, 1] (higher = easier)

Objectives are min-max normalized across the batch, combined with user weights,
then converted to importance weights via softmax with temperature.
"""

import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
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
    """Writes protein + ligand HETATM complex PDB."""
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


class MultiObjectiveReweighter:
    """
    Importance-reweights generated ligand trajectories using a multi-objective
    score: w_aff * affinity + w_qed * QED + w_sa * SA (each min-max normalized
    across the batch), then softmax with temperature.
    """

    def __init__(
        self,
        ensemble_models: List[MultiScaleEGNNScorer],
        featurizer: CompletePDFeaturizer,
        protein_pdb: str,
        pocket_center: Tuple[float, float, float],
        device: str = "cpu",
        w_affinity: float = 0.5,
        w_qed: float = 0.25,
        w_sa: float = 0.25,
        temperature: float = 1.0,
    ):
        self.models = [m.to(device).eval() for m in ensemble_models]
        self.featurizer = featurizer
        self.protein_pdb = protein_pdb
        self.pocket_center = tuple(pocket_center)
        self.device = device
        self.w_affinity = float(w_affinity)
        self.w_qed = float(w_qed)
        self.w_sa = float(w_sa)
        self.temperature = float(temperature)

    @torch.no_grad()
    def _affinity_scores(self, mols: List[Chem.Mol]) -> np.ndarray:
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
        return [], {"affinity": np.array([]), "qed": np.array([]), "sa": np.array([]), "score": np.array([]), "weight": np.array([]), "order": np.array([])}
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
