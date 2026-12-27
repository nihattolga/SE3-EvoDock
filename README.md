# EquiPocket-Diff: Multi-Scale SE(3)-Equivariant Diffusion & Ensemble Scoring for Multi-Pocket De Novo Drug Design

An end-to-end geometric deep learning pipeline for structure-based drug design (SBDD).

## Architecture Overview

1. **Generative Backbone (`zero_com_diffusion.py`):**
   - Operates in a zero-center-of-mass (CoM) subspace to preserve translational and rotational equivariance during forward noising and reverse denoising of ligand coordinates and atom types.
   - `predict_noise()` wrapped in `torch.amp.autocast("cuda", dtype=torch.bfloat16)` for mixed-precision CUDA inference (no-op on CPU).

2. **Multi-Scale Affinity & Uncertainty Oracle (`MultiScaleEGNNScorer`, `egnn_scorer.py`):**
   - A 5-model deep ensemble trained on cluster-split protein–ligand supergraphs (capturing atomic, residue, and pocket-level interactions while handling missing/NaN affinity labels).
   - Hierarchical Atom → Residue → Global pooling with per-graph residue-ID offsetting so batched graphs never collide.
   - Outputs mean binding affinity ($\mu$), epistemic uncertainty ($\sigma$), pose-confidence logit, and per-atom denoise vector.
   - `EnsembleUCBScorer.score_candidates()` wraps forward passes in bf16 autocast and returns `fitness`, `affinity_mean`, `uncertainty_std`, `pose_confidence`, and `novelty`.

3. **Noise-Aware Affinity & Uncertainty Oracle (`train_noise_aware_scorer.py`):**
   - `MultiScaleEGNNScorer` extended with sinusoidal diffusion-timestep conditioning, so each ensemble member is score-aware across noise levels $t \in [0, T]$.
   - Corrupts ligand poses with the diffusion schedule at a random `t` per graph and trains the scorer to predict clean binding affinity from noisy input, rank native above noisy, and denoise coordinates.
   - Produces `ensemble_bundle.pt` with config flag `noise_aware: True`, loadable by `guided_sample.py` / `multi_pocket_pipeline.py`.

4. **Ensemble-Guided Diffusion Sampler (`guided_sample.py`):**
   - Couples `ZeroCoMPocketDiffusion` to the 5-model ensemble via uncertainty-penalized classifier guidance during the reverse denoising loop.
   - Scores sample chunks through all 5 ensemble models, accumulates the guidance gradient, and shifts predicted noise toward high-affinity, low-uncertainty, pose-valid poses.
   - **Full 51D ligand node features** at inference (matching `CompletePDFeaturizer._featurize_atom(..., is_ligand=True)`): element one-hot (ch 0-16), periodic properties (ch 17-20), pharmacophoric flags (ch 21-26), structural role (ch 27-28: `is_backbone=0`, `is_ligand=1`), residue context LIG one-hot (ch 49). Previously channels 10-49 were zeros — now aligned with the training distribution.
   - **Soft harmonic CoM restraint** during reverse sampling: pulls per-sample ligand CoM toward 0 (pocket CoM in Zero-CoM frame), strongest at early/high-noise steps and tapering to 0 as $t \to 0$ (`--com-restraint-weight`).
   - **Over-sampling by 3x** with RDKit sanitization filtering to compensate for bond-perception dropouts (`coords_to_rdkit_mol`); filters down to exactly `--num-samples` valid molecules before relaxation/reweighting.
   - **Soft covalent bond edge signal** (Gaussian centered at 1.5 Å, width 0.25 Å, ligand-ligand pairs only) replaces the hard `d < 1.9 Å` threshold that created false covalent edges during noisy diffusion steps.
   - **Pocket-tensor reweighting**: `run_guided_sampling` passes `pocket_x`, `pocket_pos_world`, `pocket_res_ids` to `MultiObjectiveReweighter`, using in-memory `_affinity_scores_fast` instead of writing temporary PDBs.
   - Writes sanitized guided ligands with `Pred_pKd_Mean`, `Pred_pKd_Std`, and `Pose_Confidence` properties to an SDF.

5. **Multi-Pocket Pipeline (`multi_pocket_pipeline.py`):**
   - Cleans the receptor PDB, automatically detects all geometric binding pockets (center + residue list), and ranks them.
   - Generates seeds per pocket in priority order: **DiffSBDD → Ensemble-Guided Zero-CoM → Plain Zero-CoM → Starter SMILES**.
   - **Induced-fit side-chain relaxation spliced into full receptor:** relaxed pocket coordinates (`relaxed_pocket.pdb`) are spliced back into `clean_receptor.pdb` → `relaxed_receptor.pdb` per pocket; the combined multi-pocket relaxed receptor is used for evolution scoring and for the final `multi_pocket_bound_complex.pdb`.
   - Runs `evolve_ligands.py` across each top pocket and consolidates results into a master CSV and a unified multi-pocket complex PDB.
   - **In-process execution:** loads the diffusion backbone + ensemble scorers once via `load_guided_stack`, then calls `run_guided_sampling` and `run_evolution` directly per pocket — PyTorch/CUDA/EGNN weights are loaded a single time for the whole run instead of once per pocket.

6. **Evolutionary Optimization (`evolve_ligands.py`):**
   - **In-memory tensor batching** replaces per-candidate temp-PDB + `featurize_pair`: `_mols_to_batched_tensors` + `build_differentiable_complex_batch`, grouped by heavy-atom count and chunked at 16, scored by `EnsembleUCBScorer`.
   - UC fitness = ensemble mean affinity + QED bonus, balanced against epistemic uncertainty and pose confidence, with annealed exploration/exploitation weights across generations.
   - Saves top-3 3D poses per generation and an `evolution_history.csv` per pocket.

7. **Differentiable Physics / Vina Proxy (`physics_proxy.py`):**
   - Vina-like energy evaluated on every guidance chunk: Lennard-Jones 12-6 (type-weighted van der Waals contact + steric repulsion) plus a hydrogen-bond distance well for donor–acceptor pairs.
   - Differentiable w.r.t. ligand coordinates and subtracted from the guidance objective, so steered poses avoid clashes and favor physical contacts.
   - Controlled via `--physics-weight` (overall strength) and `--physics-cutoff` (pair cutoff in Å).

8. **Multi-Objective Trajectory Re-weighting (`trajectory_reweighting.py`):**
   - Importance-reweights generated ligands with a multi-objective score: $w_{\text{aff}} \cdot \text{affinity} + w_{\text{qed}} \cdot \text{QED} + w_{\text{sa}} \cdot \text{SA}$.
   - Each objective min-max normalized across the batch, then softmax with temperature for importance weights.
   - SA via `rdkit.Contrib.SA_Score.sascorer.calculateScore` normalized as $(10-\text{raw})/9$; QED via RDKit QED.
   - `--reweight`, `--reweight-w-affinity`, `--reweight-w-qed`, `--reweight-w-sa`, `--reweight-temperature`, `--reweight-top-k`.

---

## Usage

### 1. Train the Zero-CoM Diffusion backbone
```bash
python zero_com_diffusion.py --mode train \
    --data featurized_dataset/pyg_dataset_collated.pt \
    --out checkpoints/zero_com_diff.pt --epochs 30 --batch-size 8
```

### 2. Train the 5-model EGNN ensemble scorer
```bash
python train.py \
    --data featurized_dataset/pyg_dataset_collated.pt \
    --out checkpoints/egnn_ensemble --epochs 50 --batch-size 8 \
    --num-models 5 --scalar-dim 128 --vector-dim 16 --num-layers 4
```
This writes `checkpoints/egnn_ensemble/ensemble_bundle.pt` (`config` + `state_dicts` + `train_embeddings`).

### 2b. Train the noise-aware EGNN ensemble scorer (`train_noise_aware_scorer.py`)
Conditions each scorer on the diffusion timestep so guidance stays accurate in high-noise regimes:
```bash
python train_noise_aware_scorer.py \
    --data featurized_dataset/pyg_dataset_collated.pt \
    --out-dir checkpoints/egnn_ensemble_noise_aware \
    --num-models 5 --epochs 40 --batch-size 16 --timesteps 250
```
Produces `checkpoints/egnn_ensemble_noise_aware/ensemble_bundle.pt` with `noise_aware: True` in config. Pass this bundle as `--scorer-ckpts` to `guided_sample.py` or `--guided-scorer-ckpts` to `multi_pocket_pipeline.py` to enable noise-conditioned guidance across the full reverse trajectory.

### 3. Ensemble-guided single-pocket sampling (`guided_sample.py`)
Generates guided 3D seed poses inside one pocket, steered by the full ensemble:
```bash
python guided_sample.py \
    --diff-ckpt checkpoints/zero_com_diff.pt \
    --scorer-ckpts checkpoints/egnn_ensemble/ensemble_bundle.pt \
    --protein multi_pocket_results/clean_receptor.pdb \
    --pocket-center 12.5 -4.2 18.0 \
    --num-samples 32 --num-atoms 22 \
    --guidance-scale 0.25 --uncertainty-penalty 0.5 \
    --guidance-chunk-size 8 \
    --physics-weight 0.1 --physics-cutoff 6.0 \
    --out-sdf guided_zero_com_seeds.sdf
```

Key flags:
- `--guidance-scale`: classifier-guidance strength (0.0 disables guidance).
- `--uncertainty-penalty`: penalizes ensemble disagreement (epistemic uncertainty).
- `--guidance-chunk-size`: bounds GPU memory by scoring samples in chunks.
- `--physics-weight`: Vina-like physics proxy strength (steric + vdW + H-bond; 0.0 disables).
- `--physics-cutoff`: ligand–pocket pair cutoff in Å for physics terms.
- `--com-restraint-weight`: soft harmonic CoM restraint strength during reverse sampling (default 0.1; 0.0 disables).
- `--reweight`: enable multi-objective trajectory re-weighting (Affinity + QED + SA) at inference time.
- `--reweight-w-affinity`: weight for predicted affinity (default 0.5).
- `--reweight-w-qed`: weight for QED drug-likeness (default 0.25).
- `--reweight-w-sa`: weight for synthetic accessibility (default 0.25).
- `--reweight-temperature`: softmax temperature for importance weights; lower = sharper selection (default 1.0).
- `--reweight-top-k`: keep only top-K re-weighted samples (default: keep all, re-ordered).

When `--reweight` is enabled, `guided_sample.py` scores every generated ligand on predicted pKd (EGNN ensemble), QED (RDKit), and SA (RDKit), min-max normalizes each across the batch, combines them with user weights, computes softmax importance weights, and writes the re-ranked top-K ligands to the output SDF with `MO_Score`, `MO_Weight`, `MO_QED`, `MO_SA`, and `MO_Affinity` properties.

### 4. Induced-fit side-chain relaxation (`guided_sample.py`)
Relaxation moves only flexible pocket atoms (non-backbone heavy atoms) around each fixed ligand pose using a differentiable LJ + H-bond objective with restraints to the input side-chain coordinates:
```bash
python guided_sample.py \
    --diff-ckpt checkpoints/zero_com_diff.pt \
    --scorer-ckpts checkpoints/egnn_ensemble/ensemble_bundle.pt \
    --protein multi_pocket_results/clean_receptor.pdb \
    --pocket-center 172.202 162.699 112.382 \
    --num-samples 32 --num-atoms 22 \
    --guidance-scale 0.25 --uncertainty-penalty 0.5 \
    --guidance-chunk-size 8 \
    --physics-weight 0.1 --physics-cutoff 6.0 \
    --relax-sidechain-weight 1.0 --relax-iterations 100 --relax-lr 0.02 \
    --relax-cutoff 6.0 \
    --relaxed-pocket-pdb relaxed_pocket.pdb \
    --out-sdf guided_zero_com_seeds.sdf
```
- `--relax-sidechain-weight`: induced-fit restraint weight (default 1.0; 0.0 disables).
- `--relax-iterations` / `--relax-lr`: gradient steps / Adam lr (default 100 / 0.02).
- `--relax-cutoff`: ligand–pocket cutoff in Å (default 6.0).
- `--relaxed-pocket-pdb`: optional path to write the relaxed induced-fit pocket (best-scoring pose).

The loader auto-detects legacy ensembles trained before diffusion-time conditioning (missing `time_mlp` keys) and calls those models with `t=None`, while noise-aware bundles receive the timestep per model. Mixed/legacy bundles work without retraining.

### 5. Full multi-pocket pipeline (`multi_pocket_pipeline.py`)
Detects pockets, generates and evolves ligands per pocket, and consolidates:

**With ensemble-guided Zero-CoM seeding:**
```bash
python multi_pocket_pipeline.py \
    --protein full_scale_protein.pdb \
    --bundle checkpoints/egnn_ensemble/ensemble_bundle.pt \
    --zerocom-ckpt checkpoints/zero_com_diff.pt \
    --guided-scorer-ckpts checkpoints/egnn_ensemble/ensemble_bundle.pt \
    --guidance-scale 0.25 --uncertainty-penalty 0.5 --guidance-chunk-size 8 \
    --physics-weight 0.1 --physics-cutoff 6.0 \
    --max-pockets 3 --generations 10 --pop-size 32
```

**With DiffSBDD (Priority 1, takes precedence):**
```bash
python multi_pocket_pipeline.py \
    --protein full_scale_protein.pdb \
    --bundle checkpoints/egnn_ensemble/ensemble_bundle.pt \
    --diffsbdd-dir /path/to/DiffSBDD \
    --diffsbdd-ckpt /path/to/DiffSBDD/checkpoints/crossdocked_fullatom_cond.ckpt \
    --max-pockets 3 --generations 10 --pop-size 48
```

**Seed priority per pocket:** DiffSBDD → Ensemble-Guided Zero-CoM (if `--guided-scorer-ckpts`) → Plain Zero-CoM → SMILES fallback.

Guided seeding performs induced-fit side-chain relaxation by default and writes `<out-dir>/pocket_XX/relaxed_pocket.pdb` for the best-scoring seed pose. Relaxed pocket coordinates are spliced into `clean_receptor.pdb` → `relaxed_receptor.pdb` per pocket; evolution scores against the relaxed receptor and the final `multi_pocket_bound_complex.pdb` uses the combined multi-pocket relaxed receptor.

Outputs per pocket under `<out-dir>/pocket_XX/`, plus `<out-dir>/all_pockets_top_candidates.csv` and `<out-dir>/multi_pocket_bound_complex.pdb`.

> If guided seeding yields 0 perceptible molecules (`coords_to_rdkit_mol` rejects the poses), the pipeline falls back to the starter SMILES seeds for that pocket. Guided output is sparse with the current `zero_com_diff.pt` checkpoint on some receptors — inspect `<pocket>/generated_seeds.sdf` before relying on it.

### 6. Evolve guided seeds further (`evolve_ligands.py`)
Feed guided seeds into the evolutionary optimizer:
```bash
python evolve_ligands.py \
    --protein multi_pocket_results/clean_receptor.pdb \
    --bundle checkpoints/egnn_ensemble/ensemble_bundle.pt \
    --seed-sdf guided_zero_com_seeds.sdf \
    --out-dir evolution_results \
    --generations 10 --pop-size 32 --top-k 8
```

## TODO

- [ ] Cloud GPU Scaling (DDP) for multi-GPU training
- [ ] Epistemic Uncertainty-Driven Active Learning Loop

---

## License
MIT License. See LICENSE for details.
