#!/usr/bin/env python3
"""
Dataset preparation script for pocket-conditioned ligand generation.

Discovers pair_* files, reads pairs_manifest.csv, attaches affinity, ligand_name,
source_pdb to PyG Data objects, and saves collated dataset.

Usage:
    python featurize_dataset.py --pairs-root dataset --output featurized_dataset/pyg_dataset_collated.pt \
        --pocket-cutoff 10.0 --minimal-features
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

# Add parent directory to import featurizers
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from featurizers.main import CompletePDFeaturizer


def discover_pair_files(pairs_root: str) -> list:
    """Discover all pair_* files across cluster directories."""
    pair_files = []
    root = Path(pairs_root)

    for cluster_dir in root.glob("cluster100_*"):
        if not cluster_dir.is_dir():
            continue

        # Find all pair_ files
        for pair_file in cluster_dir.glob("pair_*.pdb"):
            pair_files.append(pair_file)
        for pair_file in cluster_dir.glob("pair_*.cif"):
            pair_files.append(pair_file)

    return pair_files


def load_manifest(cluster_dir: Path) -> pd.DataFrame:
    """Load pairs_manifest.csv from cluster directory."""
    manifest_path = cluster_dir / "pairs_manifest.csv"
    if not manifest_path.exists():
        return pd.DataFrame()
    return pd.read_csv(manifest_path)


def main():
    parser = argparse.ArgumentParser(description="Prepare pocket-conditioned ligand generation dataset")
    parser.add_argument("--pairs-root", type=str, default="dataset", help="Root directory containing cluster subdirs")
    parser.add_argument("--output", type=str, default="featurized_dataset/pyg_dataset_collated.pt", help="Output collated file")
    parser.add_argument("--pocket-cutoff", type=float, default=10.0, help="Pocket residue selection cutoff (Å)")
    parser.add_argument("--edge-cutoff", type=float, default=5.5, help="Cross-edge distance cutoff (Å)")
    parser.add_argument("--max-edges", type=int, default=64, help="Max edges per node")
    parser.add_argument("--minimal-features", action="store_true", help="Use minimal SE(3)-invariant features")
    args = parser.parse_args()

    print("=" * 60)
    print("Pocket-Conditioned Ligand Generation Dataset Preparation")
    print("=" * 60)

    # Initialize featurizer
    featurizer = CompletePDFeaturizer(
        pocket_cutoff=args.pocket_cutoff,
        edge_cutoff=args.edge_cutoff,
        max_edges_per_node=args.max_edges,
        minimal_features=args.minimal_features,
    )

    # Discover cluster directories
    pairs_root = Path(args.pairs_root)
    cluster_dirs = sorted([d for d in pairs_root.glob("cluster100_*") if d.is_dir()])
    print(f"Found {len(cluster_dirs)} cluster directories")

    all_data = []
    total_pairs = 0
    processed_pairs = 0
    failed_pairs = 0

    for cluster_dir in cluster_dirs:
        manifest = load_manifest(cluster_dir)
        if manifest.empty:
            print(f"  Skipping {cluster_dir.name}: no manifest")
            continue

        print(f"\nProcessing {cluster_dir.name}: {len(manifest)} pairs in manifest")

        for _, row in manifest.iterrows():
            total_pairs += 1
            pair_path = row["pair_path"]
            ligand_name = row["ligand_name"]
            source_pdb = row["source_pdb"]
            affinity = row["affinity_paff"] if not pd.isna(row["affinity_paff"]) else None

            if not os.path.exists(pair_path):
                print(f"  [Missing] {pair_path}")
                failed_pairs += 1
                continue

            try:
                data = featurizer.featurize_pair(
                    structure_path=pair_path,
                    ligand_name=ligand_name,
                    source_pdb=source_pdb,
                    affinity=affinity,
                )

                if data is not None:
                    # Ensure all metadata is attached
                    data.ligand_name = ligand_name
                    data.source_pdb = source_pdb
                    # Always set affinity (NaN if missing) so collation preserves it
                    aff_val = affinity if affinity is not None else float('nan')
                    data.affinity = torch.tensor([aff_val], dtype=torch.float32)

                    all_data.append(data)
                    processed_pairs += 1
                else:
                    print(f"  [Failed] {ligand_name} from {source_pdb}")
                    failed_pairs += 1

            except Exception as e:
                print(f"  [Error] {ligand_name} from {source_pdb}: {e}")
                failed_pairs += 1

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total pairs in manifests: {total_pairs}")
    print(f"Successfully processed:   {processed_pairs}")
    print(f"Failed:                   {failed_pairs}")
    print(f"Success rate:             {100 * processed_pairs / max(1, total_pairs):.1f}%")
    print(f"Total graphs saved:       {len(all_data)}")

    if len(all_data) == 0:
        print("ERROR: No graphs were successfully featurized!")
        sys.exit(1)

    # Print feature dimensions for verification
    sample = all_data[0]
    print(f"\nSample graph:")
    print(f"  Nodes: {sample.x.shape[0]}")
    print(f"  Node features: {sample.x.shape[1]}")
    print(f"  Edges: {sample.edge_index.shape[1]}")
    print(f"  Edge features: {sample.edge_attr.shape[1]}")
    print(f"  Ligand nodes: {sample.ligand_mask.sum().item()}")
    print(f"  Has affinity: {hasattr(sample, 'affinity')}")

    # Save collated dataset
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    from torch_geometric.data import InMemoryDataset
    collated_data, slices = InMemoryDataset.collate(all_data)
    torch.save((collated_data, slices), output_path)
    print(f"\nSaved collated dataset to: {output_path}")

    # Also save a summary JSON
    summary = {
        "num_graphs": len(all_data),
        "node_feature_dim": sample.x.shape[1],
        "edge_feature_dim": sample.edge_attr.shape[1],
        "pocket_cutoff": args.pocket_cutoff,
        "edge_cutoff": args.edge_cutoff,
        "max_edges_per_node": args.max_edges,
        "minimal_features": args.minimal_features,
        "total_pairs_in_manifests": total_pairs,
        "processed": processed_pairs,
        "failed": failed_pairs,
    }
    summary_path = output_path.with_suffix(".json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to: {summary_path}")


if __name__ == "__main__":
    main()