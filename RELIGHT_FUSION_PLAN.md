# Relighting Fusion Plan for ms_l Branch

## 1. Current baseline (this repo)

- Training entry is in `ms_l/train.py` and still optimizes view-dependent SH color with image reconstruction loss.
- Core render path uses `render_imp` and consumes only geometry + SH features + opacity.
- Gaussian attributes are currently geometry + SH + opacity (+ exposure), no explicit PBR material decomposition.

Key anchors:
- Training loop: `ms_l/train.py`
- Renderer entry: `gaussian_renderer/__init__.py`
- Gaussian parameter definition: `scene/gaussian_model.py`

## 2. Fast feature comparison

### 2.1 Your current branch (ms_l)

- Representation:
  - Per-Gaussian: xyz, scaling, rotation, opacity, SH(dc+rest).
  - No per-point normal/base_color/roughness/incident_light/visibility.
- Rendering:
  - Standard SH-based radiance rendering.
  - `render_imp` / `render_simp` / `render_depth` are designed for culling + densification support.
- Training objective:
  - L1 + DSSIM image supervision.
  - No decomposition losses for albedo/roughness/light smoothness.

### 2.2 Relightable3DGaussian (NJU-3DV)

- Representation (PBR-aware):
  - Adds normal, base_color, roughness, incident light SH, visibility SH.
- Rendering:
  - Dedicated neilf pipeline and rendering equation with GGX-like specular branch.
  - Supports global/direct env light and relighting-time environment replacement.
- Training:
  - Multi-term objective: image + pbr + depth/normal + smoothness terms on base color/roughness/light/env.
- Inference:
  - Explicit relighting pipeline (`relighting.py`) and evaluation scripts for relighting.

### 2.3 SSD-GS (ICLR 2026)

- Representation (material and light decomposition):
  - Adds kd/ks/ksss/phase and neural material codes.
- Rendering:
  - Explicit diffuse/specular/scatter/shadow decomposition.
  - Point-light-aware shadow splatting branch and physically-inspired composition.
- Training:
  - Stage/phase freeze strategy and additional controls for specular/scatter/shadow branches.

## 3. What is easiest to merge first

### Priority A (lowest risk, high value)

1. Add relighting-time environment control without full material decomposition.
- Keep current SH radiance model.
- Add optional post-composite env replacement at transparent/background regions.
- Benefit: immediate relighting-like controllability with minimal retraining changes.

2. Add normal channel as a geometric auxiliary variable.
- Extend Gaussian state with normal and lightweight regularization.
- Benefit: creates bridge toward PBR and visibility estimation, while preserving current ms_l training stability.

### Priority B (moderate risk)

3. Add base_color + roughness branches.
- Extend Gaussian attributes and optimizer groups.
- Implement simple BRDF branch in Python first (for correctness), then migrate to CUDA path later.

4. Add incident light SH + visibility SH.
- Start with low SH degree and low sample count to control memory/time.

### Priority C (highest complexity)

5. Add SSD-GS scatter/shadow decomposition and neural phase function.
- Requires larger renderer rework and more fragile scheduling.
- Best after Priority A/B stabilizes.

## 4. Concrete integration map to your code

### Step 1: parameter/model extension

- File: `scene/gaussian_model.py`
- Add optional fields (gated by a new flag, default off):
  - `_normal`, `_base_color`, `_roughness`, `_incidents_dc`, `_incidents_rest`, `_visibility_dc`, `_visibility_rest`
- Add optimizer groups in `training_setup` for each new attribute.
- Extend checkpoint capture/restore and densification copy logic to include new tensors.

### Step 2: renderer API extension

- File: `gaussian_renderer/__init__.py`
- Keep current `render_imp` output unchanged for backward compatibility.
- Add optional `render_relight(...)` path that returns:
  - `render`, `pbr`, `normal`, `base_color`, `roughness`, `opacity`, `depth`
- Start with Python-side BRDF verification before custom CUDA fusion.

### Step 3: training pipeline extension

- File: `ms_l/train.py`
- Add a mode switch:
  - `--render_type {sh,pbr}`
- Keep old loss as default.
- For `pbr` mode, add weighted losses:
  - image reconstruction
  - pbr image reconstruction
  - optional smoothness (base_color/roughness/light)
- Keep densification logic unchanged in first phase.

### Step 4: relighting inference script

- New file suggestion:
  - `ms_l/relight.py`
- Inputs:
  - checkpoint path
  - env map path
  - sample num
  - output folder
- Outputs:
  - render, pbr, normal, base_color, roughness images.

## 5. Suggested milestone plan

- M1 (1-2 days):
  - Add `render_type` switch + normal field + no-op compatibility path.
- M2 (3-5 days):
  - Add base_color/roughness and simple BRDF forward + losses.
- M3 (3-5 days):
  - Add incident/visibility SH and relighting script.
- M4 (optional, 1-2 weeks):
  - Add SSD-style scatter/shadow decomposition and tuning schedule.

## 6. Licensing note (important)

- Your current base and Relightable3DGaussian are under Gaussian-Splatting non-commercial style terms.
- SSD-GS is GPL-3.0. Direct code copy into this repo can trigger copyleft obligations.
- Safer strategy:
  - Re-implement ideas from paper/math level, avoid copying GPL source verbatim.
  - Keep a clean-room style record of design decisions.

## 7. Immediate next coding target

If you want fastest practical progress with low break risk, implement in this exact order:

1. Add `--render_type` and keep current behavior as default.
2. Extend `GaussianModel` with optional normal tensor only.
3. Add `render_relight` stub returning extra channels (can initially mirror SH output).
4. Wire `ms_l/train.py` to branch by render type without changing existing densification/culling flow.

This gives a safe scaffold for progressively dropping in R3DG/SSD-GS components.
