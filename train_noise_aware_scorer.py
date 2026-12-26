#!/usr/bin/env python3
"""
Train a noise-aware 5-model MultiScaleEGNNScorer ensemble.

Unlike the base scorer (trained only on native/one fixed noise level), each member
here is conditioned on a diffusion timestep `t` and trained to predict the CLEAN
binding affinity / pose quality from ligand poses corrupted at that noise level.
This makes classifier guidance in `guided_sample.py` accurate across the full
reverse diffusion trajectory, not just the low-noise tail.

Usage:
    python train_noise_aware_scorer.py \
        --data featurized_dataset/pyg_dataset_collated.pt \
        --out-dir checkpoints/egnn_ensemble_noise_aware \
        --num-models 5 --epochs 40 --batch-size 16 --timesteps 250

Produces `ensemble_bundle.pt` with config flag `noise_aware: True`, loadable by
`guided_sample.py` / `multi_pocket_pipeline.py` alongside `zero_com_diffusion.py`.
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

from egnn_scorer import MultiScaleEGNNScorer, make_perturbed_batch
from train import load_and_prepare_graphs, group_split_graphs, extract_embedding_bank
from zero_com_diffusion import cosine_beta_schedule


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def corrupt_ligand_positions(
    batch: Data,
    t: torch.Tensor,
    sqrt_alphas_cumprod: torch.Tensor,
    sqrt_one_minus_alphas_cumprod: torch.Tensor,
    device: str,
) -> Tuple[Data, torch.Tensor]:
    """
    Forward-diffuse ligand atom positions at per-graph timesteps `t`.
    Pocket atoms stay fixed (noise masked to ligand atoms only).
    Returns (noisy_batch, added_noise).
    """
    b_idx = batch.batch
    lig_mask = batch.ligand_mask.bool()
    sqrt_abar = sqrt_alphas_cumprod[t][b_idx]                 # [N]
    sqrt_one_minus = sqrt_one_minus_alphas_cumprod[t][b_idx]  # [N]

    eps = torch.randn_like(batch.pos)
    eps[~lig_mask] = 0.0  # pocket atoms are not noised

    noisy_batch = batch.clone()
    pos_noisy = batch.pos.clone()
    pos_noisy[lig_mask] = (
        sqrt_abar[lig_mask].unsqueeze(-1) * batch.pos[lig_mask]
        + sqrt_one_minus[lig_mask].unsqueeze(-1) * eps[lig_mask]
    )
    noisy_batch.pos = pos_noisy
    return noisy_batch, eps


def train_one_epoch_noise_aware(
    model: MultiScaleEGNNScorer,
    loader,
    optimizer: torch.optim.Optimizer,
    sqrt_alphas_cumprod: torch.Tensor,
    sqrt_one_minus_alphas_cumprod: torch.Tensor,
    timesteps: int,
    device: str,
    grad_accum: int = 1,
    amp: bool = False,
) -> Dict[str, float]:
    model.train()
    totals = {"loss": 0.0, "aff": 0.0, "pose": 0.0, "denoise": 0.0, "steps": 0, "aff_steps": 0}
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    for i, batch in enumerate(loader):
        batch = batch.to(device)
        num_graphs = int(batch.batch.max().item()) + 1

        # Sample a diffusion timestep per graph
        t = torch.randint(0, timesteps, (num_graphs,), device=device)

        # 1. Native (clean) pose pass at t=0 for pose ranking reference
        t_zero = torch.zeros(num_graphs, device=device, dtype=torch.long)
        out_native = model(batch, t=t_zero)

        # 2. Noisy pose pass at sampled timestep t
        noisy_batch, added_noise = corrupt_ligand_positions(
            batch, t, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod, device
        )
        out_noisy = model(noisy_batch, t=t)

        lig_mask = batch.ligand_mask.bool()

        # Self-supervised 3D denoising: predict the added noise on ligand atoms
        loss_denoise = F.mse_loss(out_noisy["denoise_vec"][lig_mask], -added_noise[lig_mask])

        # Self-supervised pose ranking: native (t=0) score > noisy (t=t) score
        loss_pose = F.softplus(-(out_native["pose_logit"] - out_noisy["pose_logit"])).mean()

        # Supervised affinity: predict CLEAN affinity from the NOISY input at noise level t
        loss_aff = torch.tensor(0.0, device=device)
        if hasattr(batch, "affinity") and batch.affinity is not None:
            aff_target = batch.affinity.view(-1)
            valid = ~torch.isnan(aff_target)
            if valid.any():
                loss_aff = F.smooth_l1_loss(out_noisy["affinity"][valid], aff_target[valid])
                totals["aff"] += loss_aff.item()
                totals["aff_steps"] += 1

        loss = loss_aff + 0.5 * loss_pose + 0.5 * loss_denoise
        loss = loss / grad_accum

        scaler.scale(loss).backward()

        if (i + 1) % grad_accum == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        totals["loss"] += loss.item() * grad_accum
        totals["pose"] += loss_pose.item()
        totals["denoise"] += loss_denoise.item()
        totals["steps"] += 1

    return {
        "total_loss": totals["loss"] / max(1, totals["steps"]),
        "affinity_loss": totals["aff"] / max(1, totals["aff_steps"]),
        "pose_loss": totals["pose"] / max(1, totals["steps"]),
        "denoise_loss": totals["denoise"] / max(1, totals["steps"]),
    }


@torch.no_grad()
def evaluate_noise_aware(
    model: MultiScaleEGNNScorer,
    loader,
    sqrt_alphas_cumprod: torch.Tensor,
    sqrt_one_minus_alphas_cumprod: torch.Tensor,
    timesteps: int,
    device: str,
    amp: bool = False,
) -> Dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "aff_mae": 0.0, "pose_acc": 0.0, "denoise": 0.0, "steps": 0, "aff_n": 0}

    for batch in loader:
        batch = batch.to(device)
        num_graphs = int(batch.batch.max().item()) + 1
        t = torch.randint(0, timesteps, (num_graphs,), device=device)

        t_zero = torch.zeros(num_graphs, device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", enabled=amp):
            out_native = model(batch, t=t_zero)
            noisy_batch, added_noise = corrupt_ligand_positions(
                batch, t, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod, device
            )
            out_noisy = model(noisy_batch, t=t)

            lig_mask = batch.ligand_mask.bool()
            loss_denoise = F.mse_loss(out_noisy["denoise_vec"][lig_mask], -added_noise[lig_mask])
            loss_pose = F.softplus(-(out_native["pose_logit"] - out_noisy["pose_logit"])).mean()
            pose_acc = (out_native["pose_logit"] > out_noisy["pose_logit"]).float().mean().item()

            loss_aff = torch.tensor(0.0, device=device)
            if hasattr(batch, "affinity") and batch.affinity is not None:
                aff_target = batch.affinity.view(-1)
                valid = ~torch.isnan(aff_target)
                if valid.any():
                    pred_v = out_noisy["affinity"][valid]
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


def main():
    parser = argparse.ArgumentParser(description="Train noise-aware MultiScaleEGNNScorer ensemble")
    parser.add_argument("--data", type=str, default="featurized_dataset/pyg_dataset_collated.pt")
    parser.add_argument("--out-dir", type=str, default="checkpoints/egnn_ensemble_noise_aware")
    parser.add_argument("--num-models", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--amp", action="store_true", help="Mixed precision training")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--scalar-dim", type=int, default=64)
    parser.add_argument("--vector-dim", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--timesteps", type=int, default=250, help="Diffusion timesteps (must match zero_com_diffusion)")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Training {args.num_models}-model NOISE-AWARE ensemble on device: {args.device}")

    graphs = load_and_prepare_graphs(args.data)
    node_dim = int(graphs[0].x.size(-1))
    edge_dim = int(graphs[0].edge_attr.size(-1))
    print(f"Detected dims -> node_dim={node_dim}, edge_dim={edge_dim}")

    # Diffusion schedule (identical to zero_com_diffusion.py for guidance consistency)
    betas = cosine_beta_schedule(args.timesteps)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod).to(args.device)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod).to(args.device)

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
            f"Training Noise-Aware Ensemble Member {m_idx + 1}/{args.num_models} (seed={seed})\n"
            f"{'='*60}"
        )

        train_loader = DataLoader(train_graphs, batch_size=args.batch_size, shuffle=True)
        model = MultiScaleEGNNScorer(
            node_dim=node_dim,
            edge_dim=edge_dim,
            scalar_dim=args.scalar_dim,
            vector_dim=args.vector_dim,
            num_layers=args.num_layers,
            timesteps=args.timesteps,
        ).to(args.device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-6
        )

        best_val_loss = float("inf")
        best_ckpt_path = out_dir / f"model_{m_idx}.pt"

        for epoch in range(1, args.epochs + 1):
            tr = train_one_epoch_noise_aware(
                model, train_loader, optimizer,
                sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod,
                args.timesteps, args.device,
                grad_accum=args.grad_accum, amp=args.amp,
            )
            va = evaluate_noise_aware(
                model, val_loader,
                sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod,
                args.timesteps, args.device, amp=args.amp,
            )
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

        model.load_state_dict(
            torch.load(best_ckpt_path, map_location=args.device, weights_only=True)
        )
        trained_models.append(model)
        history_summary.append(
            {"model_idx": m_idx, "seed": seed, "best_val_loss": best_val_loss}
        )

    # Reference embedding bank computed at t=0 (clean) for novelty scoring
    print("\nComputing ensemble training embedding bank (clean, t=0) for novelty scoring...")
    full_train_loader = DataLoader(train_graphs, batch_size=args.batch_size, shuffle=False)
    train_embeddings = extract_embedding_bank(
        trained_models, full_train_loader, args.device, amp=args.amp
    )

    bundle_path = out_dir / "ensemble_bundle_noise_aware.pt"
    torch.save(
        {
            "config": {
                "node_dim": node_dim,
                "edge_dim": edge_dim,
                "scalar_dim": args.scalar_dim,
                "vector_dim": args.vector_dim,
                "num_layers": args.num_layers,
                "num_models": args.num_models,
                "timesteps": args.timesteps,
                "noise_aware": True,
            },
            "state_dicts": [m.cpu().state_dict() for m in trained_models],
            "train_embeddings": train_embeddings,
        },
        bundle_path,
    )
    (out_dir / "train_summary.json").write_text(json.dumps(history_summary, indent=2))
    print(f"\nSaved noise-aware ensemble bundle to: {bundle_path}")


if __name__ == "__main__":
    main()
