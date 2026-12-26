#!/usr/bin/env python3
"""
Train summary history reader for the Deep Ensemble EGNN scorer.

Reads checkpoints/egnn_ensemble/ (ensemble_bundle.pt + model_*.pt) and prints
a readable training history summary: per-model best val loss, epoch curves if
available, ensemble stats, and model parameter counts.

Usage:
    python train_summary.py --bundle checkpoints/egnn_ensemble/ensemble_bundle.pt \
        --summary checkpoints/egnn_ensemble/train_summary.json
"""

import argparse
import json
import os
from pathlib import Path

import torch


def load_bundle(bundle_path: str) -> dict:
    bundle = torch.load(bundle_path, weights_only=False)
    return bundle


def count_params(state_dict: dict) -> int:
    return sum(p.numel() for p in state_dict.values())


def main():
    parser = argparse.ArgumentParser(description="Train summary history for EGNN ensemble")
    parser.add_argument("--bundle", type=str, default="checkpoints/egnn_ensemble/ensemble_bundle.pt")
    parser.add_argument("--summary", type=str, default="checkpoints/egnn_ensemble/train_summary.json")
    parser.add_argument("--models-dir", type=str, default="checkpoints/egnn_ensemble")
    args = parser.parse_args()

    bundle_path = Path(args.bundle)
    summary_path = Path(args.summary)

    print("=" * 60)
    print("EGNN Ensemble Train Summary")
    print("=" * 60)

    # Load bundle
    if bundle_path.exists():
        bundle = load_bundle(str(bundle_path))
        config = bundle.get("config", {})
        state_dicts = bundle.get("state_dicts", [])
        train_embeddings = bundle.get("train_embeddings", None)

        print(f"\nBundle: {bundle_path}")
        print(f"Config: {config}")
        print(f"Num models: {len(state_dicts)}")
        print(f"Train embeddings shape: {tuple(train_embeddings.shape) if train_embeddings is not None else 'N/A'}")

        for i, sd in enumerate(state_dicts):
            n_params = count_params(sd)
            print(f"  Model {i}: {n_params:,} parameters")

    # Load summary json
    if summary_path.exists():
        with open(summary_path, "r") as f:
            history = json.load(f)

        print(f"\n--- Per-Model Best Validation Loss ({summary_path}) ---")
        print(f"{'Model':<8} {'Seed':<8} {'Best Val Loss':<16}")
        print("-" * 34)
        best_losses = []
        for entry in history:
            m = entry["model_idx"]
            s = entry["seed"]
            bl = entry["best_val_loss"]
            best_losses.append(bl)
            print(f"{m:<8} {s:<8} {bl:<16.6f}")

        if best_losses:
            print("-" * 34)
            print(f"{'Mean':<8} {'--':<8} {sum(best_losses)/len(best_losses):<16.6f}")
            print(f"{'Min':<8} {'--':<8} {min(best_losses):<16.6f}")
            print(f"{'Max':<8} {'--':<8} {max(best_losses):<16.6f}")
            print(f"{'Std':<8} {'--':<8} {(sum((x - sum(best_losses)/len(best_losses))**2 for x in best_losses) / len(best_losses))**0.5:<16.6f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
