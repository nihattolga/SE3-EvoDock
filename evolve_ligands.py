#!/usr/bin/env python3
"""
Closed-Loop Evolutionary Drug Discovery Pipeline:
  [DiffSBDD / TargetDiff .sdf or Starter SMILES]
        -> [RDKit Chemical Sanitization & Drug-Likeness Filter]
        -> [GNINA Local 3D Pose Minimization (--minimize)]
        -> [CompletePDFeaturizer (10A Pocket + 51D Nodes + 26D Edges)]
        -> [5x MultiScaleEGNNScorer Ensemble UCB (Affinity + Uncertainty + Novelty)]
        -> [Graph-Based Evolutionary Mutations -> Next Generation]

Usage:
    python evolve_ligands.py \
        --protein target_protein.pdb \
        --seed-sdf diffsbdd_generated.sdf \
        --bundle checkpoints/egnn_ensemble/ensemble_bundle.pt \
        --generations 10 --pop-size 64 --top-k 16
"""

import argparse
import random
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, QED
from torch_geometric.data import Batch

from egnn_scorer import EnsembleUCBScorer, MultiScaleEGNNScorer
from featurizers.main import CompletePDFeaturizer

RDLogger.DisableLog("rdApp.*")


# ════════════════════════════════════════════════════════════════════════════════
# 1. LOAD TRAINED 5-MODEL ENSEMBLE BUNDLE
# ════════════════════════════════════════════════════════════════════════════════

def load_ensemble_scorer(bundle_path: str, device: str) -> EnsembleUCBScorer:
    ckpt = torch.load(bundle_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    models = []
    for sd in ckpt["state_dicts"]:
        has_time = any(k.startswith("time_mlp.") for k in sd.keys())
        m = MultiScaleEGNNScorer(
            node_dim=cfg["node_dim"],
            edge_dim=cfg["edge_dim"],
            scalar_dim=cfg["scalar_dim"],
            vector_dim=cfg["vector_dim"],
            num_layers=cfg["num_layers"],
            timesteps=cfg.get("timesteps", 250) if has_time else 0,
        )
        try:
            m.load_state_dict(sd)
        except RuntimeError:
            m.load_state_dict(sd, strict=False)
        models.append(m)
    return EnsembleUCBScorer(models, ckpt["train_embeddings"], device=device)


# ════════════════════════════════════════════════════════════════════════════════
# 2. EXPANDED MEDICINAL-CHEMISTRY MUTATION & CROSSOVER OPERATORS
# ════════════════════════════════════════════════════════════════════════════════

# Diverse medicinal chemistry R-groups, linkers, and ring systems
FRAGMENTS_R_GROUPS = [
    "F", "Cl", "Br", "C(F)(F)F", "OC(F)(F)F",
    "O", "OC", "OCC", "N", "NC", "N(C)C",
    "C(=O)N", "C(=O)NC", "NC(=O)C", "C(=O)O",
    "C#N", "S(=O)(=O)N", "S(=O)(=O)C", "C1CC1", "C1CCC1",
]

FRAGMENTS_RINGS = [
    "c1ccccc1", "c1ccncc1", "c1cncnc1", "c1cn[nH]c1", "c1ccoc1",
    "c1ccsc1", "C1CCNCC1", "C1CCOCC1", "C1CNCCN1", "c1ccc2[nH]ccc2c1",
]

LINKER_SMILES = ["C", "CC", "O", "N", "NC(=O)", "C(=O)N", "S(=O)(=O)"]


def _finalize_mol(rw: Chem.RWMol, min_atoms: int = 6, max_atoms: int = 45) -> Optional[Chem.Mol]:
    """Sanitizes an RWMol and enforces single-fragment & heavy-atom bounds."""
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    if len(Chem.GetMolFrags(mol)) > 1:
        return None
    n_heavy = mol.GetNumHeavyAtoms()
    if not (min_atoms <= n_heavy <= max_atoms):
        return None
    return mol


def mutate_molecule(mol: Chem.Mol, rng: random.Random) -> Optional[Chem.Mol]:
    """
    Applies 8 chemically valid GraphGA / medicinal-chemistry mutations:
      1. substitute_atom   : C <-> N <-> O <-> S swaps (including aromatic N-walking)
      2. add_r_group       : Attaches halogens, amides, sulfonamides, nitriles, etc.
      3. grow_ring         : Attaches a new aryl/heteroaryl/aliphatic ring
      4. insert_linker     : Splits a single bond and inserts -CH2-, -O-, -NH-, or -C(=O)NH-
      5. close_ring        : Forms a new 5- or 6-membered ring between two atoms 4–5 bonds apart
      6. open_ring         : Breaks a non-aromatic ring bond to increase conformational flexibility
      7. change_bond       : Toggles single <-> double bonds on non-aromatic chains
      8. delete_leaf       : Prunes terminal substituents to escape local size traps
    """
    try:
        base = Chem.RemoveHs(mol)
        if base.GetNumAtoms() == 0:
            return None

        ops = [
            "substitute_atom",
            "add_r_group",
            "grow_ring",
            "insert_linker",
            "close_ring",
            "open_ring",
            "change_bond",
            "delete_leaf",
        ]
        op = rng.choice(ops)
        rw = Chem.RWMol(base)

        # 1. Atom substitution (including aromatic CH <-> N walking)
        if op == "substitute_atom":
            idx = rng.randrange(rw.GetNumAtoms())
            atom = rw.GetAtomWithIdx(idx)
            if atom.GetIsAromatic():
                # Aromatic C-H -> aromatic N (pyridine walk) or aromatic N -> C
                if atom.GetAtomicNum() == 6 and atom.GetTotalNumHs() > 0:
                    atom.SetAtomicNum(7)
                    atom.SetNumExplicitHs(0)
                elif atom.GetAtomicNum() == 7 and atom.GetDegree() == 2:
                    atom.SetAtomicNum(6)
            elif atom.GetAtomicNum() in {6, 7, 8, 16}:
                atom.SetAtomicNum(rng.choice([6, 7, 8, 16]))

        # 2. Attach functional R-group
        elif op == "add_r_group" and rw.GetNumAtoms() < 42:
            candidates = [a.GetIdx() for a in rw.GetAtoms() if a.GetTotalNumHs() > 0]
            if candidates:
                attach_idx = rng.choice(candidates)
                frag = Chem.MolFromSmiles(rng.choice(FRAGMENTS_R_GROUPS))
                if frag is not None:
                    offset = rw.GetNumAtoms()
                    rw = Chem.RWMol(Chem.CombineMols(rw, frag))
                    rw.AddBond(attach_idx, offset, Chem.BondType.SINGLE)

        # 3. Grow a new ring system (biaryl / linked ring growth)
        elif op == "grow_ring" and rw.GetNumAtoms() < 38:
            candidates = [a.GetIdx() for a in rw.GetAtoms() if a.GetTotalNumHs() > 0]
            if candidates:
                attach_idx = rng.choice(candidates)
                ring_frag = Chem.MolFromSmiles(rng.choice(FRAGMENTS_RINGS))
                if ring_frag is not None:
                    # Pick an attachment atom on the new ring that has an available H
                    ring_attach = [
                        a.GetIdx() for a in ring_frag.GetAtoms() if a.GetTotalNumHs() > 0
                    ]
                    if ring_attach:
                        offset = rw.GetNumAtoms()
                        target_in_ring = offset + rng.choice(ring_attach)
                        rw = Chem.RWMol(Chem.CombineMols(rw, ring_frag))
                        rw.AddBond(attach_idx, target_in_ring, Chem.BondType.SINGLE)

        # 4. Linker insertion (splits an acyclic single bond and inserts a spacer)
        elif op == "insert_linker" and rw.GetNumAtoms() < 40:
            acyclic_single = [
                b for b in rw.GetBonds()
                if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE
            ]
            if acyclic_single:
                bond = rng.choice(acyclic_single)
                u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                linker = Chem.MolFromSmiles(rng.choice(LINKER_SMILES))
                if linker is not None:
                    rw.RemoveBond(u, v)
                    offset = rw.GetNumAtoms()
                    l_end = offset + linker.GetNumAtoms() - 1
                    rw = Chem.RWMol(Chem.CombineMols(rw, linker))
                    rw.AddBond(u, offset, Chem.BondType.SINGLE)
                    rw.AddBond(l_end, v, Chem.BondType.SINGLE)

        # 5. Ring closure (connects two atoms 4 or 5 bonds apart to form a 5- or 6-membered ring)
        elif op == "close_ring":
            n = rw.GetNumAtoms()
            valid_pairs = []
            for i in range(n):
                if rw.GetAtomWithIdx(i).GetTotalNumHs() == 0:
                    continue
                for j in range(i + 1, n):
                    if rw.GetAtomWithIdx(j).GetTotalNumHs() == 0:
                        continue
                    if rw.GetBondBetweenAtoms(i, j) is not None:
                        continue
                    path = Chem.rdmolops.GetShortestPath(rw, i, j)
                    if len(path) in (5, 6):  # path length 5 -> 5-ring, 6 -> 6-ring
                        valid_pairs.append((i, j))
            if valid_pairs:
                u, v = rng.choice(valid_pairs)
                rw.AddBond(u, v, Chem.BondType.SINGLE)

        # 6. Ring opening (cleaves a non-aromatic ring single bond to add flexibility)
        elif op == "open_ring":
            ring_single = [
                b for b in rw.GetBonds()
                if b.IsInRing() and not b.GetIsAromatic() and b.GetBondType() == Chem.BondType.SINGLE
            ]
            if ring_single:
                b = rng.choice(ring_single)
                rw.RemoveBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx())

        # 7. Acyclic bond order toggle
        elif op == "change_bond":
            bonds = [b for b in rw.GetBonds() if not b.GetIsAromatic() and not b.IsInRing()]
            if bonds:
                b = rng.choice(bonds)
                b.SetBondType(
                    Chem.BondType.DOUBLE
                    if b.GetBondType() == Chem.BondType.SINGLE
                    else Chem.BondType.SINGLE
                )

        # 8. Prune terminal leaf atom
        elif op == "delete_leaf" and rw.GetNumAtoms() > 7:
            leaves = [a.GetIdx() for a in rw.GetAtoms() if a.GetDegree() == 1]
            if leaves:
                rw.RemoveAtom(rng.choice(leaves))

        return _finalize_mol(rw)

    except Exception:
        return None


def crossover_molecules(mol1: Chem.Mol, mol2: Chem.Mol, rng: random.Random) -> Optional[Chem.Mol]:
    """
    Hybrid BRICS + single-bond cleavage crossover between two parent molecules.
    Falls back to cleaving a random acyclic single bond in each parent and splicing halves.
    """
    m1 = Chem.RemoveHs(mol1)
    m2 = Chem.RemoveHs(mol2)

    # Strategy A: BRICS decomposition & recombination
    try:
        from rdkit.Chem import BRICS
        f1 = list(BRICS.BRICSDecompose(m1))
        f2 = list(BRICS.BRICSDecompose(m2))
        if f1 and f2:
            pool = [
                Chem.MolFromSmiles(s)
                for s in rng.sample(f1, min(2, len(f1))) + rng.sample(f2, min(2, len(f2)))
            ]
            pool = [m for m in pool if m is not None]
            if len(pool) >= 2:
                gen = BRICS.BRICSBuild(pool)
                for _ in range(6):
                    child = next(gen, None)
                    if child is None:
                        break
                    Chem.SanitizeMol(child)
                    if 8 <= child.GetNumHeavyAtoms() <= 45:
                        return child
    except Exception:
        pass

    # Strategy B: Acyclic single-bond splice crossover (works even when BRICS finds no rules)
    try:
        b1 = [b for b in m1.GetBonds() if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE]
        b2 = [b for b in m2.GetBonds() if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE]
        if not b1 or not b2:
            return None

        frag_m1 = Chem.FragmentOnBonds(m1, [rng.choice(b1).GetIdx()], addDummies=True)
        frag_m2 = Chem.FragmentOnBonds(m2, [rng.choice(b2).GetIdx()], addDummies=True)
        halves1 = Chem.GetMolFrags(frag_m1, asMols=True, sanitizeFrags=True)
        halves2 = Chem.GetMolFrags(frag_m2, asMols=True, sanitizeFrags=True)
        if len(halves1) < 2 or len(halves2) < 2:
            return None

        h1 = rng.choice(halves1)
        h2 = rng.choice(halves2)

        # Find dummy attachment atoms (*) and weld them together
        d1 = [a.GetIdx() for a in h1.GetAtoms() if a.GetAtomicNum() == 0]
        d2 = [a.GetIdx() for a in h2.GetAtoms() if a.GetAtomicNum() == 0]
        if not d1 or not d2:
            return None
        n1_idx = h1.GetAtomWithIdx(d1[0]).GetNeighbors()[0].GetIdx()
        n2_idx = h2.GetAtomWithIdx(d2[0]).GetNeighbors()[0].GetIdx()
        combo = Chem.CombineMols(h1, h2)
        rw = Chem.RWMol(combo)
        offset = h1.GetNumAtoms()
        rw.AddBond(n1_idx, offset + n2_idx, Chem.BondType.SINGLE)
        # Remove dummy atoms in descending index order
        for dummy_idx in sorted([d1[0], offset + d2[0]], reverse=True):
            rw.RemoveAtom(dummy_idx)
        return _finalize_mol(rw)
    except Exception:
        return None

# ════════════════════════════════════════════════════════════════════════════════
# 3. 3D CONFORMER ALIGNMENT + GNINA AUTO-DOCKING MINIMIZATION
# ════════════════════════════════════════════════════════════════════════════════

def embed_and_dock_candidates(
    mols: List[Chem.Mol],
    protein_pdb: str,
    pocket_center: Tuple[float, float, float],
    work_dir: Path,
) -> List[Tuple[Chem.Mol, Path]]:
    """
    Generates 3D coordinates for candidate molecules, centers them in the target pocket,
    and minimizes them using GNINA (or RDKit MMFF94 fallback if GNINA is unavailable).
    """
    has_gnina = shutil.which("gnina") is not None
    docked_results: List[Tuple[Chem.Mol, Path]] = []

    for idx, mol in enumerate(mols):
        try:
            mol_h = Chem.AddHs(mol)
            # Generate 3D conformer if molecule does not already carry 3D coordinates
            if mol_h.GetNumConformers() == 0:
                params = AllChem.ETKDGv3()
                params.randomSeed = 42 + idx
                if AllChem.EmbedMolecule(mol_h, params) != 0:
                    continue
                AllChem.MMFFOptimizeMolecule(mol_h, maxIters=200)

                # Translate conformer centroid to target pocket center
                conf = mol_h.GetConformer()
                coords = conf.GetPositions()
                shift = [
                    pocket_center[0] - coords[:, 0].mean(),
                    pocket_center[1] - coords[:, 1].mean(),
                    pocket_center[2] - coords[:, 2].mean(),
                ]
                for a_i in range(mol_h.GetNumAtoms()):
                    p = conf.GetAtomPosition(a_i)
                    conf.SetAtomPosition(a_i, (p.x + shift[0], p.y + shift[1], p.z + shift[2]))

            mol_heavy = Chem.RemoveHs(mol_h)
            raw_sdf = work_dir / f"cand_{idx}_raw.sdf"
            clean_sdf = work_dir / f"cand_{idx}_docked.sdf"
            Chem.MolToMolFile(mol_heavy, str(raw_sdf))

            if has_gnina:
                cmd = [
                    "gnina",
                    "-r", protein_pdb,
                    "-l", str(raw_sdf),
                    "--minimize",
                    "-o", str(clean_sdf),
                ]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                suppl = Chem.SDMolSupplier(str(clean_sdf), removeHs=True)
                docked_mol = next((m for m in suppl if m is not None), None)
                if docked_mol is not None:
                    docked_results.append((docked_mol, clean_sdf))
            else:
                docked_results.append((mol_heavy, raw_sdf))
        except Exception:
            continue

    return docked_results


def build_complex_pdb(protein_pdb: str, ligand_mol: Chem.Mol, out_pdb: Path) -> Path:
    """Combines protein PDB lines with a docked ligand as HETATM residue `LIG` on chain `L`."""
    prot_lines = [
        line for line in Path(protein_pdb).read_text().splitlines()
        if line.startswith(("ATOM  ", "TER"))
    ]
    pdb_block = Chem.MolToPDBBlock(ligand_mol)
    lig_lines = []
    for line in pdb_block.splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            # Force HETATM, residue name LIG, chain L so CompletePDFeaturizer detects it cleanly
            fixed = "HETATM" + line[6:17] + "LIG L   1" + line[26:]
            lig_lines.append(fixed)
    out_pdb.write_text("\n".join(prot_lines + lig_lines + ["END"]) + "\n")
    return out_pdb


# ════════════════════════════════════════════════════════════════════════════════
# 4. MAIN EVOLUTIONARY OPTIMIZATION LOOP
# ════════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Evolutionary Ligand Optimization with Ensemble EGNN")
    parser.add_argument("--protein", type=str, required=True, help="Target receptor PDB path")
    parser.add_argument("--seed-sdf", type=str, default=None, help="Initial .sdf poses from DiffSBDD/TargetDiff")
    parser.add_argument("--seed-smiles", type=str, nargs="*", default=None, help="Optional fallback SMILES seeds")
    parser.add_argument("--pocket-center", type=float, nargs=3, default=None, help="x y z center if using SMILES")
    parser.add_argument("--bundle", type=str, default="checkpoints/egnn_ensemble/ensemble_bundle.pt")
    parser.add_argument("--out-dir", type=str, default="evolution_results")
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--pop-size", type=int, default=48)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--beta-start", type=float, default=0.6, help="Initial uncertainty exploration weight")
    parser.add_argument("--gamma-start", type=float, default=0.4, help="Initial novelty exploration weight")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    scorer = load_ensemble_scorer(args.bundle, args.device)
    featurizer = CompletePDFeaturizer(pocket_cutoff=10.0, edge_cutoff=5.5, minimal_features=True)

    # 1. Load initial seed population (from DiffSBDD/TargetDiff SDF or SMILES)
    population: List[Chem.Mol] = []
    pocket_center = tuple(args.pocket_center) if args.pocket_center else None

    if args.seed_sdf:
        suppl = Chem.SDMolSupplier(args.seed_sdf, removeHs=True)
        for m in suppl:
            if m is not None:
                try:
                    Chem.SanitizeMol(m)
                    population.append(m)
                except Exception:
                    continue
        if population and pocket_center is None:
            pos = population[0].GetConformer().GetPositions()
            pocket_center = (float(pos[:, 0].mean()), float(pos[:, 1].mean()), float(pos[:, 2].mean()))

    if args.seed_smiles:
        for smi in args.seed_smiles:
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                population.append(m)

    if not population:
        raise ValueError("No valid seed molecules loaded. Provide --seed-sdf or --seed-smiles.")
    if pocket_center is None:
        raise ValueError("Provide --pocket-center x y z when initializing from SMILES without 3D SDF.")

    print(f"Starting evolution with {len(population)} valid seeds around pocket center {pocket_center}")
    all_records = []

    for gen in range(1, args.generations + 1):
        # Anneal exploration weights (explore early, exploit later)
        decay = max(0.1, 1.0 - (gen - 1) / max(1, args.generations))
        beta = args.beta_start * decay
        gamma = args.gamma_start * decay

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            docked = embed_and_dock_candidates(population, args.protein, pocket_center, tmp_dir)

            graphs, valid_mols, qed_scores, sdf_paths = [], [], [], []
            for idx, (dmol, sdf_p) in enumerate(docked):
                qed_val = float(QED.qed(dmol))
                if qed_val < 0.35:  # Filter out greasy/non-drug-like molecules
                    continue
                complex_pdb = build_complex_pdb(args.protein, dmol, tmp_dir / f"complex_{idx}.pdb")
                g = featurizer.featurize_pair(str(complex_pdb), ligand_name="LIG", source_pdb=f"gen{gen}_{idx}")
                if g is not None:
                    graphs.append(g)
                    valid_mols.append(dmol)
                    qed_scores.append(qed_val)
                    sdf_paths.append(sdf_p)

            if not graphs:
                print(f"[Gen {gen}] No valid complexes survived sanitization; keeping previous elites.")
                continue

            # Score all candidates in batches with the 5-model EGNN ensemble
            batch = Batch.from_data_list(graphs)
            scores = scorer.score_candidates(batch, beta=beta, gamma=gamma)

            # Combine UCB fitness with QED drug-likeness bonus
            total_fitness = scores["fitness"].cpu() + 1.5 * torch.tensor(qed_scores)
            ranked_idx = torch.argsort(total_fitness, descending=True).tolist()

            elites: List[Chem.Mol] = []
            for rank, i in enumerate(ranked_idx):
                smi = Chem.MolToSmiles(valid_mols[i])
                rec = {
                    "generation": gen,
                    "rank": rank + 1,
                    "smiles": smi,
                    "fitness": round(float(total_fitness[i]), 4),
                    "pred_pKd": round(float(scores["affinity_mean"][i]), 3),
                    "uncertainty": round(float(scores["uncertainty_std"][i]), 3),
                    "pose_conf": round(float(scores["pose_confidence"][i]), 3),
                    "novelty": round(float(scores["novelty"][i]), 3),
                    "qed": round(qed_scores[i], 3),
                }
                all_records.append(rec)

                if rank < args.top_k:
                    elites.append(valid_mols[i])
                # Save top 3 3D poses per generation
                if rank < 3:
                    Chem.MolToMolFile(valid_mols[i], str(out_dir / f"gen{gen:02d}_top{rank+1}.sdf"))

            best = all_records[-len(ranked_idx)]
            print(
                f"[Gen {gen:02d}/{args.generations:02d}] Valid={len(valid_mols)} | "
                f"Best Fitness={best['fitness']:.3f} (pKd={best['pred_pKd']:.2f}, "
                f"Unc={best['uncertainty']:.2f}, Nov={best['novelty']:.2f}, QED={best['qed']:.2f}) | "
                f"SMILES={best['smiles']}"
            )

            # Breed next generation from elites via mutation & crossover
            seen_smiles = {Chem.MolToSmiles(m) for m in elites}
            next_pop = list(elites)
            attempts = 0
            while len(next_pop) < args.pop_size and attempts < args.pop_size * 10:
                attempts += 1
                if len(elites) >= 2 and rng.random() < 0.35:
                    p1, p2 = rng.sample(elites, 2)
                    child = crossover_molecules(p1, p2, rng)
                else:
                    parent = rng.choice(elites)
                    child = mutate_molecule(parent, rng)

                if child is not None:
                    c_smi = Chem.MolToSmiles(child)
                    if c_smi not in seen_smiles:
                        seen_smiles.add(c_smi)
                        next_pop.append(child)

            population = next_pop

    pd.DataFrame(all_records).to_csv(out_dir / "evolution_history.csv", index=False)
    print(f"\nEvolution complete! Saved top 3D poses and history to {out_dir}/")


if __name__ == "__main__":
    main()