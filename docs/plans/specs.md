# Nerfstudio Vancouver Project — Full Context Spec

## Project Overview

We're using nerfstudio to reconstruct indoor rooms from video (Vancouver office/condo). The scenes have symmetric rooms and low-texture walls that cause perceptual aliasing — the model confuses visually similar but spatially distinct parts of the room.

Long-term goal: Zip-NeRF → SMERF pipeline for real-time browser-based 3D walkthroughs.

## Repository

- **Fork:** https://github.com/bezh7/nerfstudio
- **Branch:** `bezh7/debug-colmap-low-match`
- **Upstream:** https://github.com/nerfstudio-project/nerfstudio
- **Local path:** `/Users/bezh/conductor/workspaces/nerfstudio/vancouver`
- **Git remotes:**
  - `origin` → bezh7/nerfstudio (fork, pushable)
  - `upstream` → nerfstudio-project/nerfstudio (read-only)

## Commit History (our changes)

```
d46519c5 Fix Docker build: add --no-build-isolation for tiny-cuda-nn and gsplat
44163071 Pin numpy<2 and pycolmap during hloc install to fix torch compatibility
fc981bcf fix: sequential matching, lightglue default, relaxed pose opt, geometric verification
```

All three commits are pushed to `origin/bezh7/debug-colmap-low-match`.

---

## What We Changed and Why

### Problem: Perceptual Aliasing in Symmetric Rooms

When processing video of symmetric indoor rooms, the NeRF model confuses different parts of the room that look similar. Root cause: the hloc sequential matching mode was **broken** — it silently fell through to NetVLAD retrieval-based matching, which matches images by visual similarity regardless of temporal order.

### Code Changes (commit fc981bcf)

#### 1. Fixed sequential matching in hloc (`nerfstudio/process_data/hloc_utils.py`)
- **Root cause:** Lines 114-119 only checked for `"exhaustive"` — everything else fell through to NetVLAD retrieval
- **Fix:** Added `_generate_sequential_pairs()` function with sliding window + quadratic overlap (based on hloc PR #441)
- **Fix:** Added explicit `elif matching_method == "sequential"` branch
- **Fix:** Added `window_size` parameter to `run_hloc()` signature
- **Fix:** Changed default `matcher_type` from `"superglue"` to `"superpoint+lightglue"` (better false-match rejection)

#### 2. Exposed CLI parameters (`nerfstudio/process_data/colmap_converter_to_nerfstudio_dataset.py`)
- Added `num_matched: int = 50` and `window_size: int = 10` to the dataclass
- Passed them through to `hloc_utils.run_hloc()`

#### 3. Relaxed camera pose optimizer (`nerfstudio/configs/method_configs.py`)
- **Scoped to nerfacto only** (not global defaults)
- Changed camera_optimizer: `CameraOptimizerConfig(mode="SO3xR3", trans_l2_penalty=1e-3, rot_l2_penalty=1e-4)`
- Changed optimizer schedule: `lr=6e-4`, `lr_final=1e-5`, `max_steps=15000`
- Global defaults in `camera_optimizers.py` left unchanged: `trans_l2_penalty=1e-2`, `rot_l2_penalty=1e-3`

#### 4. Dockerfile changes
- Restored `min_inlier_ratio=0.1` in hloc triangulation sed patch (geometric verification)
- Added SuperGluePretrainedNetwork clone + COPY to runtime stage
- Added `PYTHONPATH="/opt:${PYTHONPATH}"` for SuperGlue/hloc imports

### Dockerfile Bug Fixes (commits 44163071, d46519c5)

#### Bug 1: pip 26.x build isolation (PRIMARY)
- **Symptom:** `ModuleNotFoundError: No module named 'torch'` when building tiny-cuda-nn
- **Root cause:** pip 25.3+ removed legacy `setup.py` install. PEP 517 build isolation creates a fresh env without torch. tiny-cuda-nn and gsplat both `import torch` in setup.py.
- **Fix:** Added `--no-build-isolation` to both tiny-cuda-nn (line 88) and gsplat (line 104) pip install commands
- **Reference:** tiny-cuda-nn#214, gsplat#842 — this is a well-known issue

#### Bug 2: numpy 2.x ABI break (SECONDARY)
- **Symptom:** hloc v1.4 pulls numpy 2.2.6, which is ABI-incompatible with torch 2.1.2
- **Root cause:** hloc declares `numpy` with no upper bound; pip resolved to latest (2.x)
- **Fix:** Added `'numpy<2.0.0' 'pycolmap==0.6.1'` constraints to the hloc install line (line 87)

---

## EC2 Infrastructure

### Active Instance
- **g5.12xlarge** at IP `3.86.231.54`
  - 4x NVIDIA A10G GPUs (24GB each, sm_86)
  - 48 vCPUs, 192 GB RAM
  - Amazon Linux 2023, Deep Learning AMI
  - NVIDIA driver 580.126.09, CUDA 13.0
  - Docker + nvidia-container-toolkit installed
  - SSH: `ssh -i ~/.ssh/nerfstudio-key.pem ec2-user@3.86.231.54`
  - Security groups: SSH (22), nerfstudio viewer (7007), SMERF viewer (8000), TensorBoard (6006)

### Terminated
- g5.xlarge at 13.219.250.98 — no longer needed

### vCPU Quota
- Current: 64 vCPUs (g5.12xlarge uses 48)
- Requested: 256 vCPUs on friend's account (pending approval)
- Future: p5.48xlarge (8x H100) for faster SMERF training if approved

### Video File
- `~/IMG_6922.MOV` — needs to be SCP'd to EC2:
  ```bash
  scp -i ~/.ssh/nerfstudio-key.pem ~/IMG_6922.MOV ec2-user@3.86.231.54:~/
  ```

---

## Current State: Docker Build Not Yet Complete

The Docker image has NOT been successfully built yet. Multiple build attempts failed due to the pip build isolation bug and deployment process issues (Docker cache, uncommitted changes, wrong git remote).

### What Needs to Happen Next

**Immediate: Build Docker on g5.12xlarge**

See `docs/plans/2026-02-08-ec2-docker-build-from-scratch.md` for the full step-by-step plan. Summary:

1. SSH to g5.12xlarge
2. `rm -rf ~/nerfstudio` (remove old clone with stale sed edits)
3. `git clone https://github.com/bezh7/nerfstudio.git ~/nerfstudio`
4. `cd ~/nerfstudio && git checkout bezh7/debug-colmap-low-match`
5. Verify commit is `d46519c5` and all three fixes are present via grep
6. Apply `-j8` speedup via sed: `sed -i 's/ninja install -j1/ninja install -j8/g' Dockerfile`
7. Build: `docker build --no-cache . -t nerfstudio --build-arg CUDA_ARCHITECTURES="86" 2>&1 | tee ~/build.log`
8. Smoke test: `docker run --rm --gpus all nerfstudio ns-train --help`

**Estimated build time:** ~30-40 min with `-j8`

**After Build: Run COLMAP + Train**

```bash
mkdir -p ~/data/vancouver

docker run --rm --gpus all \
  -v ~/IMG_6922.MOV:/data/video.MOV \
  -v ~/data/vancouver:/data/output \
  nerfstudio \
  ns-process-data video \
    --data /data/video.MOV \
    --output-dir /data/output \
    --matching-method sequential \
    --sfm-tool hloc \
    --feature-type superpoint_aachen \
    --matcher-type superpoint+lightglue \
    --window-size 10

docker run --rm --gpus all \
  -v ~/data/vancouver:/data/vancouver \
  nerfstudio \
  ns-train nerfacto \
    --data /data/vancouver \
    --output-dir /data/vancouver/outputs \
    --max-num-iterations 30000
```

---

## Future Pipeline: SMERF (Not Started)

The user wants real-time browser-based 3D walkthroughs using SMERF (Google Research).

### Pipeline Design

```
Video → COLMAP (nerfstudio) → Zip-NeRF teacher (JAX) → SMERF distillation → Baked web demo
```

- **COLMAP + nerfacto:** nerfstudio fork (current work)
- **Zip-NeRF:** google-research/camp_zipnerf (JAX, separate codebase)
- **SMERF:** google-research/smerf (JAX, separate codebase)
- **Web viewer:** SMERF serves on port 8000 via http-server

### Estimated Training Times

| Instance | Zip-NeRF | SMERF Distill | Total |
|----------|----------|---------------|-------|
| g5.12xlarge (4x A10G) | 4-6 hrs | 8-14 hrs | 12-20 hrs |
| p5.48xlarge (8x H100) | 30-60 min | 1-3 hrs | 2-4 hrs |

SMERF was designed for 16x A100 equivalent hardware. 4x A10G works but is slow. p5.48xlarge (if quota approved) would be ideal.

The user has ~$10k in AWS credits. Cost is not a constraint.

**splatfacto** (3D Gaussian Splatting) is available as a fallback if SMERF quality is insufficient — much simpler to train and render.

---

## Critical Lessons Learned

### Docker/pip
- pip 26.x enforces PEP 517 build isolation — packages importing torch in setup.py need `--no-build-isolation`
- hloc v1.4 has no numpy upper bound — must constrain `numpy<2.0.0` during install
- Docker build cache is aggressive — use `docker system prune -a -f` + `--no-cache` for clean builds
- Don't trust `docker builder prune` alone

### Git/Deployment
- ALWAYS commit + push + verify on remote BEFORE telling user to rebuild
- NEVER `git pull` on EC2 if local sed edits exist — use fresh `rm -rf && git clone`
- Always verify Dockerfile content with `grep` on EC2 BEFORE starting a build
- EC2-only tweaks (like `-j8`) applied via sed AFTER git operations and verification

### Debugging
- Read error tracebacks COMPLETELY — `/tmp/pip-build-env-*` means build isolation
- `ModuleNotFoundError` in build isolation env ≠ missing package in main env
- Don't blame numpy when the traceback says build isolation

---

## Key Files Modified

| File | What Changed |
|------|-------------|
| `nerfstudio/process_data/hloc_utils.py` | Added `_generate_sequential_pairs()`, fixed matching branching, added `window_size` param, changed default matcher to `superpoint+lightglue` |
| `nerfstudio/process_data/colmap_converter_to_nerfstudio_dataset.py` | Added `num_matched` and `window_size` CLI params |
| `nerfstudio/configs/method_configs.py` | Relaxed nerfacto-only pose optimizer (L2 penalties, schedule) |
| `nerfstudio/cameras/camera_optimizers.py` | Global defaults UNCHANGED (reverted earlier accidental global change) |
| `Dockerfile` | `--no-build-isolation` for tiny-cuda-nn + gsplat, numpy/pycolmap constraints on hloc, restored min_inlier_ratio, SuperGlue clone + PYTHONPATH |

## Related Plan Documents
- `docs/plans/2026-02-07-fix-symmetric-room-aliasing.md` — original implementation plan for the aliasing fix
- `docs/plans/2026-02-08-ec2-docker-build-from-scratch.md` — step-by-step EC2 build plan with verification gates
