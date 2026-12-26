#!/usr/bin/env python3
"""
Train a 5-model Deep Ensemble of MultiScaleEGNNScorer using semi-supervised learning:
  - Supervised affinity regression (on complexes with experimental pKd/pKi/pIC50)
  - Self-supervised 3D ligand denoising (on 100% of complexes)
  - Self-supervised native vs. decoy pose ranking (on 100% of complexes)

Usage:
    python train_ensemble.py --data featurized_dataset/pyg_dataset_collated.pt \
        --out-dir checkpoints/egnn_ensemble --num-models 5 --epochs 40 --batch-size 16
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from egnn_scorer import (
    MultiScaleEGNNScorer,
    make_perturbed_batch,
    train_one_epoch,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_and_prepare_graphs(collated_path: str) -> List[Data]:
    """
    Loads `pyg_dataset_collated.pt` (tuple of (data, slices) or list of Data)
    and ensures every Data object has a consistent `.affinity` tensor (`NaN` if unlabeled)
    so PyG DataLoader batches mixed labeled/unlabeled graphs without errors.
    """
    raw = torch.load(collated_path, weights_only=False)

    if isinstance(raw, list):
        graphs = raw
    elif isinstance(raw, tuple) and len(raw) == 2:
        data, slices = raw
        num_graphs = int(slices["x"].shape[0]) - 1
        graphs = []
        for i in range(num_graphs):
            g = Data()
            xs, xe = int(slices["x"][i]), int(slices["x"][i + 1])
            es, ee = int(slices["edge_index"][i]), int(slices["edge_index"][i + 1])

            g.x = data.x[xs:xe].contiguous()
            g.pos = data.pos[xs:xe].contiguous()
            g.edge_index = data.edge_index[:, es:ee].contiguous()
            g.edge_attr = data.edge_attr[es:ee].contiguous()

            if hasattr(data, "ligand_mask") and "ligand_mask" in slices:
                g.ligand_mask = data.ligand_mask[xs:xe].contiguous()
            if hasattr(data, "residue_ids") and "residue_ids" in slices:
                g.residue_ids = data.residue_ids[xs:xe].contiguous()

            if hasattr(data, "affinity") and "affinity" in slices:
                as_, ae = int(slices["affinity"][i]), int(slices["affinity"][i + 1])
                g.affinity = data.affinity[as_:ae].clone().float()

            for meta_key in ("ligand_name", "source_pdb", "cluster_id"):
                if hasattr(data, meta_key):
                    val = getattr(data, meta_key)
                    if isinstance(val, list) and i < len(val):
                        setattr(g, meta_key, val[i])
                    elif meta_key in slices and torch.is_tensor(val):
                        ms, me = int(slices[meta_key][i]), int(slices[meta_key][i + 1])
                        setattr(g, meta_key, val[ms:me])

            graphs.append(g)
    else:
        raise ValueError(f"Unsupported collated dataset format in {collated_path}")

    # Normalize attributes across all graphs so DataLoader never crashes on missing keys
    labeled_count = 0
    for g in graphs:
        if not hasattr(g, "affinity") or g.affinity is None or g.affinity.numel() == 0:
            g.affinity = torch.tensor([float("nan")], dtype=torch.float32)
        else:
            g.affinity = g.affinity.view(1).float()
            if not torch.isnan(g.affinity).all():
                labeled_count += 1

        if not hasattr(g, "ligand_mask") or g.ligand_mask is None:
            g.ligand_mask = torch.zeros(g.x.size(0), dtype=torch.bool)
        if not hasattr(g, "residue_ids") or g.residue_ids is None:
            g.residue_ids = torch.zeros(g.x.size(0), dtype=torch.long)

    print(f"Loaded {len(graphs)} graphs ({labeled_count} with experimental affinity labels).")
    return graphs


def group_split_graphs(
    graphs: List[Data], val_ratio: float = 0.15, seed: int = 42
) -> Tuple[List[Data], List[Data]]:
    """
    Splits graphs into train and validation sets grouped by `cluster_id` (or `source_pdb` fallback)
    so identical protein targets do not leak across splits.
    """
    rng = random.Random(seed)
    groups: Dict[str, List[Data]] = {}
    for idx, g in enumerate(graphs):
        grp = getattr(g, "cluster_id", None) or getattr(g, "source_pdb", None) or f"g_{idx}"
        groups.setdefault(str(grp), []).append(g)

    group_keys = list(groups.keys())
    rng.shuffle(group_keys)

    val_target = int(len(graphs) * val_ratio)
    train_graphs, val_graphs = [], []
    for k in group_keys:
        if len(val_graphs) < val_target:
            val_graphs.extend(groups[k])
        else:
            train_graphs.extend(groups[k])

    return train_graphs, val_graphs


@torch.no_grad()
def evaluate(model: MultiScaleEGNNScorer, loader: DataLoader, device: str, amp: bool = False) -> Dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "aff_mae": 0.0, "pose_acc": 0.0, "denoise": 0.0, "steps": 0, "aff_n": 0}

    for batch in loader:
        batch = batch.to(device)
        with torch.amp.autocast("cuda", enabled=amp):
            out_native = model(batch)
            noisy_batch, added_noise = make_perturbed_batch(batch, noise_std=0.8)
            out_noisy = model(noisy_batch)

            lig_mask = batch.ligand_mask.bool()
            loss_denoise = F.mse_loss(out_noisy["denoise_vec"][lig_mask], -added_noise[lig_mask])
            loss_pose = F.softplus(-(out_native["pose_logit"] - out_noisy["pose_logit"])).mean()
            pose_acc = (out_native["pose_logit"] > out_noisy["pose_logit"]).float().mean().item()

            loss_aff = torch.tensor(0.0, device=device)
            if hasattr(batch, "affinity") and batch.affinity is not None:
                aff_target = batch.affinity.view(-1)
                valid = ~torch.isnan(aff_target)
                if valid.any():
                    pred_v = out_native["affinity"][valid]
                    targ_v = aff_target[valid]
                    loss_aff = F.smooth_l1_loss(pred_v, targ_v)
                    totals["aff_mae"] += F.l1_loss(pred_v, targ_v, reduction="sum").item()
                    totals["aff_n"] += int(valid.sum().item())

            total = loss_aff + 0.5 * loss_pose + 0.5 * loss_denoise
            totals["loss"] += total.item()
            totals["pose_acc"] += pose_acc
            totals["denoise"] += loss_denoise.item()
            totals["steps"] += 1

    return {
        "val_loss": totals["loss"] / max(1, totals["steps"]),
        "val_aff_mae": totals["aff_mae"] / max(1, totals["aff_n"]) if totals["aff_n"] > 0 else float("nan"),
        "val_pose_acc": totals["pose_acc"] / max(1, totals["steps"]),
        "val_denoise_mse": totals["denoise"] / max(1, totals["steps"]),
    }


@torch.no_grad()
def extract_embedding_bank(
    models: List[MultiScaleEGNNScorer], loader: DataLoader, device: str, amp: bool = False
) -> torch.Tensor:
    """Computes ensemble-averaged complex embeddings for all training graphs (for Novelty scoring)."""
    for m in models:
        m.eval()

    all_embs = []
    for batch in loader:
        batch = batch.to(device)
        with torch.amp.autocast("cuda", enabled=amp):
            batch_embs = [m(batch)["complex_emb"] for m in models]
        mean_emb = torch.stack(batch_embs, dim=0).mean(dim=0).cpu()
        all_embs.append(mean_emb)
    return torch.cat(all_embs, dim=0)


def main():
    parser = argparse.ArgumentParser(description="Train 5-model MultiScaleEGNNScorer ensemble")
    parser.add_argument("--data", type=str, default="featurized_dataset/pyg_dataset_collated.pt")
    parser.add_argument("--out-dir", type=str, default="checkpoints/egnn_ensemble")
    parser.add_argument("--num-models", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--amp", action="store_true", help="Mixed precision training")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--scalar-dim", type=int, default=64)
    parser.add_argument("--vector-dim", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Training {args.num_models}-model ensemble on device: {args.device}")

    graphs = load_and_prepare_graphs(args.data)
    node_dim = int(graphs[0].x.size(-1))
    edge_dim = int(graphs[0].edge_attr.size(-1))
    print(f"Detected dims -> node_dim={node_dim}, edge_dim={edge_dim}")

    train_graphs, val_graphs = group_split_graphs(graphs, val_ratio=args.val_ratio, seed=42)
    print(f"Split -> train={len(train_graphs)} graphs | val={len(val_graphs)} graphs")

    val_loader = DataLoader(val_graphs, batch_size=args.batch_size, shuffle=False)
    trained_models: List[MultiScaleEGNNScorer] = []
    history_summary = []

    for m_idx in range(args.num_models):
        seed = 1000 + m_idx * 77
        set_seed(seed)
        print(
            f"\n{'='*60}\n"
            f"Training Ensemble Member {m_idx + 1}/{args.num_models} (seed={seed})\n"
            f"{'='*60}"
        )

        train_loader = DataLoader(train_graphs, batch_size=args.batch_size, shuffle=True)
        model = MultiScaleEGNNScorer(
            node_dim=node_dim,
            edge_dim=edge_dim,
            scalar_dim=args.scalar_dim,
            vector_dim=args.vector_dim,
            num_layers=args.num_layers,
        ).to(args.device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-6
        )

        best_val_loss = float("inf")
        best_ckpt_path = out_dir / f"model_{m_idx}.pt"

        for epoch in range(1, args.epochs + 1):
            tr = train_one_epoch(model, train_loader, optimizer, args.device, grad_accum=args.grad_accum, amp=args.amp)
            va = evaluate(model, val_loader, args.device, amp=args.amp)
            scheduler.step()

            if va["val_loss"] < best_val_loss:
                best_val_loss = va["val_loss"]
                torch.save(model.state_dict(), best_ckpt_path)

            if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
                print(
                    f"Epoch {epoch:02d}/{args.epochs:02d} | "
                    f"Train Loss: {tr['total_loss']:.4f} "
                    f"(Aff: {tr['affinity_loss']:.3f}, Pose: {tr['pose_loss']:.3f}, Den: {tr['denoise_loss']:.3f}) | "
                    f"Val Loss: {va['val_loss']:.4f} "
                    f"(Aff MAE: {va['val_aff_mae']:.3f}, Pose Acc: {va['val_pose_acc']:.3f})"
                )

        # Reload best weights for this ensemble member
        model.load_state_dict(
            torch.load(best_ckpt_path, map_location=args.device, weights_only=True)
        )
        trained_models.append(model)
        history_summary.append(
            {"model_idx": m_idx, "seed": seed, "best_val_loss": best_val_loss}
        )

    # Build reference training embedding bank for Novelty exploration in the Evolutionary Loop
    print("\nComputing ensemble training embedding bank for novelty scoring...")
    full_train_loader = DataLoader(train_graphs, batch_size=args.batch_size, shuffle=False)
    train_embeddings = extract_embedding_bank(trained_models, full_train_loader, args.device, amp=args.amp)

    bundle_path = out_dir / "ensemble_bundle.pt"
    torch.save(
        {
            "config": {
                "node_dim": node_dim,
                "edge_dim": edge_dim,
                "scalar_dim": args.scalar_dim,
                "vector_dim": args.vector_dim,
                "num_layers": args.num_layers,
                "num_models": args.num_models,
            },
            "state_dicts": [m.cpu().state_dict() for m in trained_models],
            "train_embeddings": train_embeddings,
        },
        bundle_path,
    )
    (out_dir / "train_summary.json").write_text(json.dumps(history_summary, indent=2))
    print(f"\nSaved complete 5-model ensemble bundle to: {bundle_path}")


if __name__ == "__main__":
    main()