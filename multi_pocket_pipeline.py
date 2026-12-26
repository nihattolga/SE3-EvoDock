#!/usr/bin/env python3
"""
Multi-Pocket Full-Scale Protein Drug Discovery Wrapper:
  1. Strips waters/HETATMs to create a clean receptor-only PDB.
  2. Automatically detects all geometric binding pockets on the full-scale protein
     (computes 3D pocket centers AND `--resi_list` strings for DiffSBDD).
  3. Generates initial 3D ligand seeds per pocket via:
       - Priority 1: DiffSBDD (`--diffsbdd-dir` + `--diffsbdd-ckpt`)
       - Priority 2: Your trained ZeroCoMPocketDiffusion (`--zerocom-ckpt`)
       - Priority 3: Fallback starter SMILES (`--seed-smiles`)
  4. Runs `evolve_ligands.py` across each top pocket.
  5. Consolidates all top candidates into a master CSV and a unified multi-pocket complex PDB.

Usage (with your Zero-CoM Diffusion checkpoint):
    python multi_pocket_pipeline.py \
        --protein full_scale_protein.pdb \
        --bundle checkpoints/egnn_ensemble/ensemble_bundle.pt \
        --zerocom-ckpt checkpoints/zero_com_diff.pt \
        --max-pockets 3 --generations 10 --pop-size 32

Usage (with DiffSBDD):
    python multi_pocket_pipeline.py \
        --protein full_scale_protein.pdb \
        --bundle checkpoints/egnn_ensemble/ensemble_bundle.pt \
        --diffsbdd-dir /path/to/DiffSBDD \
        --diffsbdd-ckpt /path/to/DiffSBDD/checkpoints/crossdocked_fullatom_cond.ckpt \
        --diffsbdd-python /path/to/conda/envs/diffsbdd/bin/python \
        --max-pockets 3 --generations 10 --pop-size 48
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from Bio.PDB import PDBParser
from rdkit import Chem
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from guided_sample import load_guided_stack, run_guided_sampling, load_ensemble_models
from evolve_ligands import run_evolution
from egnn_scorer import EnsembleUCBScorer
from zero_com_diffusion import ZeroCoMPocketDiffusion


# ════════════════════════════════════════════════════════════════════════════════
# 1. RECEPTOR CLEANING & PURE-PYTHON GEOMETRIC POCKET DETECTOR
# ════════════════════════════════════════════════════════════════════════════════
def clean_receptor_pdb(raw_pdb: str, clean_pdb: Path) -> Path:
    """Keeps only standard polymer ATOM records (strips waters, ions, and old ligands)."""
    clean_lines = [
        line for line in Path(raw_pdb).read_text().splitlines()
        if line.startswith(("ATOM  ", "TER"))
    ]
    if not clean_lines:
        raise ValueError(f"No ATOM records found in {raw_pdb}")
    clean_pdb.write_text("\n".join(clean_lines + ["END"]) + "\n")
    return clean_pdb

def _parse_pocket_coords(pdb_path: Path) -> Dict[Tuple[str, str, str, str], Tuple[float, float, float]]:
    coords: Dict[Tuple[str, str, str, str], Tuple[float, float, float]] = {}
    for line in Path(pdb_path).read_text().splitlines():
        if not line.startswith("ATOM  "):
            continue
        name = line[12:16].strip()
        chain = line[21]
        resseq = line[22:26].strip()
        icode = line[26]
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        coords[(chain, resseq, icode, name)] = (x, y, z)
    return coords


def _write_spliced_receptor(
    clean_receptor_pdb: str,
    coord_map: Dict[Tuple[str, str, str, str], Tuple[float, float, float]],
    out_path: Path,
) -> Path:
    out_lines: List[str] = []
    for line in Path(clean_receptor_pdb).read_text().splitlines():
        if line.startswith("ATOM  "):
            name = line[12:16].strip()
            chain = line[21]
            resseq = line[22:26].strip()
            icode = line[26]
            key = (chain, resseq, icode, name)
            if key in coord_map:
                x, y, z = coord_map[key]
                line = line[:30] + f"{x:8.3f}{y:8.3f}{z:8.3f}" + line[54:]
            out_lines.append(line)
        elif line.startswith("TER"):
            out_lines.append(line)
    out_path.write_text("\n".join(out_lines + ["END"]) + "\n")
    return out_path


def splice_relaxed_pocket_into_receptor(
    clean_receptor_pdb: str,
    relaxed_pocket_pdb: str,
    out_path: Path,
) -> Path:
    relaxed_coords = _parse_pocket_coords(Path(relaxed_pocket_pdb))
    return _write_spliced_receptor(clean_receptor_pdb, relaxed_coords, out_path)


def combine_relaxed_receptors(
    clean_receptor_pdb: str,
    relaxed_pocket_paths: List[str],
    out_path: Path,
) -> Path:
    combined_coords: Dict[Tuple[str, str, str, str], Tuple[float, float, float]] = {}
    for rp in relaxed_pocket_paths:
        combined_coords.update(_parse_pocket_coords(Path(rp)))
    return _write_spliced_receptor(clean_receptor_pdb, combined_coords, out_path)


def detect_binding_pockets(
    receptor_pdb: str,
    grid_spacing: float = 1.5,
    min_clearance: float = 3.2,
    max_clearance: float = 6.5,
    min_burial_neighbors: int = 38,
    cluster_eps: float = 2.8,
    min_cluster_points: int = 12,
    max_pockets: int = 5,
) -> List[Dict]:
    """
    Detects concave binding cavities on a full-scale protein using 3D grid burial analysis.
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("receptor", receptor_pdb)
    model = structure[0]

    coords_list = []
    res_labels = []
    for chain in model.get_chains():
        for res in chain.get_residues():
            if res.id[0].strip() != "":
                continue
            r_tag = f"{chain.id}:{res.id[1]}"
            for atom in res.get_atoms():
                if (atom.element or "").strip().upper() == "H":
                    continue
                coords_list.append(atom.get_coord())
                res_labels.append(r_tag)

    prot_coords = np.asarray(coords_list, dtype=np.float32)
    tree = cKDTree(prot_coords)

    pad = 4.0
    mins = prot_coords.min(axis=0) - pad
    maxs = prot_coords.max(axis=0) + pad
    xs = np.arange(mins[0], maxs[0], grid_spacing, dtype=np.float32)
    ys = np.arange(mins[1], maxs[1], grid_spacing, dtype=np.float32)
    zs = np.arange(mins[2], maxs[2], grid_spacing, dtype=np.float32)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    grid_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)

    nearest_dists, _ = tree.query(grid_pts, k=1)
    shell_mask = (nearest_dists >= min_clearance) & (nearest_dists <= max_clearance)
    shell_pts = grid_pts[shell_mask]
    if len(shell_pts) == 0:
        return []

    nbr_lists = tree.query_ball_point(shell_pts, r=10.0)
    burial_counts = np.array([len(n) for n in nbr_lists], dtype=np.int32)
    cavity_mask = burial_counts >= min_burial_neighbors
    cavity_pts = shell_pts[cavity_mask]
    cavity_burial = burial_counts[cavity_mask]
    if len(cavity_pts) == 0:
        return []

    cav_tree = cKDTree(cavity_pts)
    adj = cav_tree.sparse_distance_matrix(cav_tree, max_distance=cluster_eps, output_type="coo_matrix")
    n_comp, labels = connected_components(adj, directed=False)

    pockets = []
    for cid in range(n_comp):
        mask = labels == cid
        pts = cavity_pts[mask]
        if len(pts) < min_cluster_points:
            continue

        weights = cavity_burial[mask].astype(np.float32)
        center = np.average(pts, axis=0, weights=weights)
        score = float(len(pts) * weights.mean())

        lining_idx = set()
        for idx_list in tree.query_ball_point(pts, r=6.5):
            lining_idx.update(idx_list)
        resi_list = sorted({res_labels[i] for i in lining_idx})

        pockets.append({
            "pocket_id": f"pocket_{len(pockets) + 1:02d}",
            "center": [round(float(c), 3) for c in center],
            "num_grid_points": int(len(pts)),
            "mean_burial": round(float(weights.mean()), 1),
            "pocket_score": round(score, 1),
            "resi_list": resi_list,
        })

    pockets.sort(key=lambda p: p["pocket_score"], reverse=True)
    for rank, p in enumerate(pockets[:max_pockets], start=1):
        p["pocket_id"] = f"pocket_{rank:02d}"
    return pockets[:max_pockets]

# ════════════════════════════════════════════════════════════════════════════════
# 2. DIFFSBDD & ZERO-COM DIFFUSION SEED GENERATORS
# ════════════════════════════════════════════════════════════════════════════════

def run_diffsbdd_for_pocket(
    diffsbdd_python: str,
    diffsbdd_dir: str,
    diffsbdd_ckpt: str,
    receptor_pdb: Path,
    resi_list: List[str],
    out_sdf: Path,
    n_samples: int = 48,
) -> bool:
    """Calls DiffSBDD's `generate_ligands.py` using its isolated conda Python binary."""
    gen_script = Path(diffsbdd_dir) / "generate_ligands.py"
    if not gen_script.exists():
        raise FileNotFoundError(f"DiffSBDD script not found at {gen_script}")

    cmd = [
        diffsbdd_python,
        str(gen_script),
        diffsbdd_ckpt,
        "--pdbfile", str(receptor_pdb.resolve()),
        "--outfile", str(out_sdf.resolve()),
        "--resi_list", *resi_list,
        "--n_samples", str(n_samples),
        "--sanitize",
    ]
    print(f"  Running DiffSBDD ({n_samples} samples) -> {out_sdf.name}...")
    res = subprocess.run(cmd, cwd=diffsbdd_dir, capture_output=True, text=True)
    if res.returncode != 0 or not out_sdf.exists():
        print(f"  [Warning] DiffSBDD failed: {res.stderr[-300:]}")
        return False
    return True

def run_zerocom_diff_for_pocket(
    zerocom_ckpt: str,
    receptor_pdb: Path,
    pocket_center: List[float],
    out_sdf: Path,
    n_samples: int = 32,
    num_atoms: int = 22,
    device: str = "cpu",
) -> bool:
    """Calls `zero_com_diffusion.py --mode sample` to generate 3D seed poses."""
    diff_script = Path(__file__).parent / "zero_com_diffusion.py"
    if not diff_script.exists():
        raise FileNotFoundError(f"zero_com_diffusion.py not found at {diff_script}")

    cx, cy, cz = pocket_center
    cmd = [
        sys.executable,
        str(diff_script),
        "--mode", "sample",
        "--ckpt", zerocom_ckpt,
        "--protein", str(receptor_pdb.resolve()),
        "--pocket-center", str(cx), str(cy), str(cz),
        "--num-samples", str(n_samples),
        "--num-atoms", str(num_atoms),
        "--out-sdf", str(out_sdf.resolve()),
        "--device", device,
    ]
    print(f"  Running Zero-CoM Diffusion ({n_samples} samples) -> {out_sdf.name}...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not out_sdf.exists():
        print(f"  [Warning] Zero-CoM Diffusion failed: {res.stderr[-300:]}")
        return False

    # Verify at least 1 valid sanitized molecule was written
    try:
        valid_mols = [m for m in Chem.SDMolSupplier(str(out_sdf), removeHs=True) if m is not None]
    except OSError:
        valid_mols = []
    if not valid_mols:
        print("  [Warning] Zero-CoM Diffusion produced 0 chemically valid molecules; falling back to SMILES.")
        return False
    print(f"  Zero-CoM Diffusion yielded {len(valid_mols)} valid 3D seed molecules.")
    return True

# ════════════════════════════════════════════════════════════════════════════════
# 3. MULTI-POCKET ORCHESTRATOR & UNIFIED COMPLEX ASSEMBLER
# ════════════════════════════════════════════════════════════════════════════════

def build_multi_pocket_complex(
    receptor_pdb: Path, pocket_top_sdfs: List[Tuple[str, Path]], out_pdb: Path
):
    """Combines the clean receptor PDB with the #1 evolved ligand from every pocket."""
    prot_lines = [
        line for line in receptor_pdb.read_text().splitlines()
        if line.startswith(("ATOM  ", "TER"))
    ]
    lig_lines = []
    chains = "LMNOPQRSTUVWXYZ"

    for idx, (pocket_id, sdf_path) in enumerate(pocket_top_sdfs):
        if not sdf_path.exists():
            continue
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=True)
        mol = next((m for m in suppl if m is not None), None)
        if mol is None:
            continue
        chain_id = chains[idx % len(chains)]
        res_num = idx + 1
        pdb_block = Chem.MolToPDBBlock(mol)
        for line in pdb_block.splitlines():
            if line.startswith(("ATOM  ", "HETATM")):
                fixed = f"HETATM{line[6:17]}LIG {chain_id}{res_num:4d}{line[26:]}"
                lig_lines.append(fixed)
        lig_lines.append("TER")

    out_pdb.write_text("\n".join(prot_lines + lig_lines + ["END"]) + "\n")
    print(f"Saved multi-pocket holo complex ({len(pocket_top_sdfs)} bound ligands) to: {out_pdb}")


def main():
    parser = argparse.ArgumentParser(description="Multi-Pocket Full-Scale Protein Drug Discovery")
    parser.add_argument("--protein", type=str, required=True, help="Full-scale protein .pdb path")
    parser.add_argument("--bundle", type=str, default="checkpoints/egnn_ensemble/ensemble_bundle.pt")
    parser.add_argument("--out-dir", type=str, default="multi_pocket_results")
    parser.add_argument("--max-pockets", type=int, default=3, help="Top N pockets to explore")

    # Priority 1: Optional DiffSBDD integration
    parser.add_argument("--diffsbdd-dir", type=str, default=None, help="Path to cloned DiffSBDD repo")
    parser.add_argument("--diffsbdd-ckpt", type=str, default=None, help="Path to DiffSBDD .ckpt")
    parser.add_argument("--diffsbdd-python", type=str, default=sys.executable, help="Python binary for DiffSBDD env")

    # Priority 2: Optional custom Zero-CoM EGNN Diffusion integration
    parser.add_argument("--zerocom-ckpt", type=str, default=None, help="Path to trained zero_com_diff.pt")
    parser.add_argument("--zerocom-num-atoms", type=int, default=22, help="Heavy atom count for Zero-CoM sampling")

    # Priority 2b: Ensemble-guided Zero-CoM Diffusion (requires --zerocom-ckpt + scorer bundle)
    parser.add_argument("--guided-scorer-ckpts", type=str, nargs="+", default=None, help="Paths to ensemble scorer checkpoint(s) for guided sampling")
    parser.add_argument("--guidance-scale", type=float, default=0.25, help="Classifier guidance strength")
    parser.add_argument("--uncertainty-penalty", type=float, default=0.5, help="Ensemble disagreement penalty")
    parser.add_argument("--guidance-chunk-size", type=int, default=8, help="Samples per ensemble-guidance chunk")
    parser.add_argument("--physics-weight", type=float, default=0.1, help="Vina-like physics proxy weight")
    parser.add_argument("--physics-cutoff", type=float, default=6.0, help="Ligand-pocket pair cutoff (Angstrom) for physics terms")
    parser.add_argument("--relax-sidechain-weight", type=float, default=1.0, help="Induced-fit side-chain restraint weight for generated seeds (0 disables)")
    parser.add_argument("--relax-iterations", type=int, default=100, help="Gradient steps for seed side-chain relaxation")
    parser.add_argument("--relax-lr", type=float, default=0.02, help="Adam learning rate for seed side-chain relaxation")
    parser.add_argument("--relax-cutoff", type=float, default=6.0, help="Ligand-pocket cutoff (Angstrom) for seed side-chain relaxation")

    # Priority 3: Fallback SMILES seeds
    parser.add_argument(
        "--seed-smiles",
        type=str,
        nargs="*",
        default=[
            "c1ccc(cc1)C(=O)Nc2ccncc2",
            "CN1CCN(CC1)c2ccc(cc2)NC(=O)c3ccccc3",
            "CC(=O)Nc1ccc(cc1)S(=O)(=O)N",
            "COc1ccc(cc1)c2cnc(N)nc2",
        ],
    )

    # Evolutionary parameters passed to evolve_ligands.py
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--pop-size", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Clean receptor PDB
    receptor_pdb = clean_receptor_pdb(args.protein, out_dir / "clean_receptor.pdb")

    # Step 2: Detect all pockets across the full-scale protein
    print(f"Scanning full-scale protein {args.protein} for binding pockets...")
    pockets = detect_binding_pockets(str(receptor_pdb), max_pockets=args.max_pockets)
    if not pockets:
        raise RuntimeError("No concave binding pockets detected. Try lowering --min_burial_neighbors.")

    (out_dir / "detected_pockets.json").write_text(json.dumps(pockets, indent=2))
    print(f"Detected {len(pockets)} candidate pockets:")
    for p in pockets:
        print(f"  - {p['pocket_id']}: center={p['center']}, score={p['pocket_score']}, residues={len(p['resi_list'])}")

    # Step 3: Generate seeds (DiffSBDD -> Zero-CoM Diffusion -> Starter SMILES) & evolve per pocket
    all_summaries = []
    top_sdfs: List[Tuple[str, Path]] = []
    relaxed_receptor_paths: List[str] = []

    # Load the evolution ensemble stack once (reused across every pocket, no reload)
    bundle_ckpt = torch.load(args.bundle, map_location=args.device, weights_only=False)
    evo_models = load_ensemble_models([args.bundle], args.device)
    ucb = EnsembleUCBScorer(evo_models, bundle_ckpt.get("train_embeddings"), device=args.device)

    # Load the guided diffusion stack once (only when guided seeding is enabled)
    diff_model = guided_models = None
    if args.zerocom_ckpt and args.guided_scorer_ckpts:
        diff_model, guided_models = load_guided_stack(
            args.zerocom_ckpt, args.guided_scorer_ckpts, args.device
        )

    for p in pockets:
        pid = p["pocket_id"]
        p_dir = out_dir / pid
        p_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n{'='*65}\nOptimizing Ligands for {pid} | Center={p['center']}\n{'='*65}")

        seed_sdf = p_dir / "generated_seeds.sdf"
        used_sdf = False

        if args.diffsbdd_dir and args.diffsbdd_ckpt:
            used_sdf = run_diffsbdd_for_pocket(
                diffsbdd_python=args.diffsbdd_python,
                diffsbdd_dir=args.diffsbdd_dir,
                diffsbdd_ckpt=args.diffsbdd_ckpt,
                receptor_pdb=receptor_pdb,
                resi_list=p["resi_list"],
                out_sdf=seed_sdf,
                n_samples=args.pop_size,
            )

        if not used_sdf and diff_model is not None and guided_models is not None:
            used_sdf = run_guided_sampling(
                diff_model=diff_model,
                ensemble_models=guided_models,
                protein=str(receptor_pdb),
                pocket_center=tuple(p["center"]),
                out_sdf=str(seed_sdf),
                num_samples=args.pop_size,
                num_atoms=args.zerocom_num_atoms,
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
                relaxed_pocket_pdb=str(p_dir / "relaxed_pocket.pdb"),
            )

        # Splice induced-fit relaxed pocket coordinates back into the full
        # receptor so evolution scores against the relaxed (induced-fit) structure.
        evo_receptor = str(receptor_pdb)
        relaxed_pocket_path = p_dir / "relaxed_pocket.pdb"
        if relaxed_pocket_path.exists():
            relaxed_receptor_path = p_dir / "relaxed_receptor.pdb"
            splice_relaxed_pocket_into_receptor(
                str(receptor_pdb), str(relaxed_pocket_path), relaxed_receptor_path
            )
            evo_receptor = str(relaxed_receptor_path)
            relaxed_receptor_paths.append(str(relaxed_receptor_path))
        else:
            relaxed_receptor_paths.append(str(receptor_pdb))

        if not used_sdf and args.zerocom_ckpt:
            used_sdf = run_zerocom_diff_for_pocket(
                zerocom_ckpt=args.zerocom_ckpt,
                receptor_pdb=receptor_pdb,
                pocket_center=p["center"],
                out_sdf=seed_sdf,
                n_samples=args.pop_size,
                num_atoms=args.zerocom_num_atoms,
                device=args.device,
            )

        # Build the seed population for evolution (in-process, no subprocess)
        evo_out = p_dir / "evolution"
        if used_sdf:
            suppl = Chem.SDMolSupplier(str(seed_sdf), removeHs=True)
            population = [m for m in suppl if m is not None]
            if population:
                pos = population[0].GetConformer().GetPositions()
                evo_center = (float(pos[:, 0].mean()), float(pos[:, 1].mean()), float(pos[:, 2].mean()))
            else:
                population, evo_center = [], tuple(p["center"])
        else:
            population = [m for smi in args.seed_smiles if (m := Chem.MolFromSmiles(smi)) is not None]
            evo_center = tuple(p["center"])

        if len(population) > 0:
            if ucb is not None:
                run_evolution(
                    scorer=ucb,
                    protein_pdb=evo_receptor,
                    pocket_center=evo_center,
                    population=population,
                    generations=args.generations,
                    pop_size=args.pop_size,
                    top_k=args.top_k,
                    out_dir=evo_out,
                    beta_start=0.6,
                    gamma_start=0.4,
                )
            else:
                print(f"  [Warning] No evolution ensemble loaded; cannot evolve {pid} in-process.")

        # Collect final generation results for this pocket
        hist_csv = p_dir / "evolution" / "evolution_history.csv"
        if hist_csv.exists():
            df = pd.read_csv(hist_csv)
            final_gen = df[df["generation"] == df["generation"].max()].copy()
            final_gen.insert(0, "pocket_id", pid)
            final_gen.insert(1, "pocket_center", str(p["center"]))
            all_summaries.append(final_gen)

            best_sdf = p_dir / "evolution" / f"gen{int(df['generation'].max()):02d}_top1.sdf"
            if best_sdf.exists():
                top_sdfs.append((pid, best_sdf))

    # Step 4: Save consolidated leaderboard & multi-pocket 3D complex
    if all_summaries:
        master_df = pd.concat(all_summaries, ignore_index=True)
        master_df = master_df.sort_values(by="fitness", ascending=False)
        master_csv = out_dir / "all_pockets_top_candidates.csv"
        master_df.to_csv(master_csv, index=False)
        print(f"\nSaved master multi-pocket leaderboard to: {master_csv}")

    if top_sdfs:
        final_receptor = receptor_pdb
        if relaxed_receptor_paths:
            combined_relaxed = out_dir / "relaxed_receptor.pdb"
            combine_relaxed_receptors(str(receptor_pdb), relaxed_receptor_paths, combined_relaxed)
            final_receptor = str(combined_relaxed)
        build_multi_pocket_complex(final_receptor, top_sdfs, out_dir / "multi_pocket_bound_complex.pdb")


if __name__ == "__main__":
    main()
