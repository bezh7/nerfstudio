# EC2 Docker Build From Scratch

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build the nerfstudio Docker image on g5.12xlarge (3.86.231.54) with all fixes applied, from a completely clean state.

**Architecture:** Single atomic script that clones fresh, verifies content, and builds. No manual git operations that can get out of sync. The `-j8` speedup is applied via sed AFTER git pull, and we verify every critical line before building.

**Tech Stack:** Docker, git, bash

---

## Root Cause of Previous Failures

| Bug | Description | Fix in Dockerfile |
|-----|-------------|-------------------|
| pip 26.x build isolation | pip creates isolated env without torch; tiny-cuda-nn and gsplat import torch in setup.py | `--no-build-isolation` on lines 88, 104 |
| numpy 2.x ABI break | hloc v1.4 upgrades numpy to 2.x, breaking torch C extensions | `'numpy<2.0.0' 'pycolmap==0.6.1'` constraints on line 87 |

| Deployment Bug | Description | Fix in This Plan |
|----------------|-------------|------------------|
| Forgot to commit | Edited file but didn't `git add && commit && push` | Script verifies commit hash on EC2 matches expected |
| Git pull conflicts | Local sed edits block `git pull` | Fresh clone instead of pull |
| Docker cache | Old cached layers used despite Dockerfile changes | `docker system prune -a -f` already done; `--no-cache` flag |
| Wrong remote | `origin` points to upstream, not fork | Script uses explicit fork URL |

## Pre-Conditions

- [x] g5.12xlarge running at 3.86.231.54
- [x] Docker + nvidia-container-toolkit installed
- [x] Docker cache cleared (`docker system prune -a -f`)
- [x] All fixes committed and pushed to `fork` (commit d46519c5)
- [x] SSH key at `~/.ssh/nerfstudio-key.pem`

## Expected Commit: d46519c5

This commit contains ALL three Dockerfile fixes:
1. `'numpy<2.0.0' 'pycolmap==0.6.1'` on hloc install (line 87)
2. `--no-build-isolation` on tiny-cuda-nn (line 88)
3. `--no-build-isolation` on gsplat (line 104)

---

### Task 1: Fresh clone on EC2

**Why:** Avoids all git pull conflicts from previous sed edits.

**Step 1: SSH to EC2**

```bash
ssh -i ~/.ssh/nerfstudio-key.pem ec2-user@3.86.231.54
```

**Step 2: Remove old repo and clone fresh**

```bash
rm -rf ~/nerfstudio
git clone https://github.com/bezh7/nerfstudio.git ~/nerfstudio
cd ~/nerfstudio
git checkout bezh7/debug-colmap-low-match
```

**Step 3: Verify correct commit**

```bash
git log --oneline -1
```

Expected output: `d46519c5 Fix Docker build: add --no-build-isolation for tiny-cuda-nn and gsplat`

**If the commit hash does NOT match d46519c5, STOP. Do not proceed.**

---

### Task 2: Verify Dockerfile content

**Why:** We verify every critical fix is present BEFORE building. No assumptions.

**Step 1: Check all three fixes**

```bash
echo "=== FIX 1: numpy constraint on hloc install ===" && \
grep "numpy.*pycolmap" ~/nerfstudio/Dockerfile && \
echo "" && \
echo "=== FIX 2: no-build-isolation on tiny-cuda-nn ===" && \
grep "no-build-isolation.*tiny-cuda-nn" ~/nerfstudio/Dockerfile && \
echo "" && \
echo "=== FIX 3: no-build-isolation on gsplat ===" && \
grep "no-build-isolation.*gsplat" ~/nerfstudio/Dockerfile
```

Expected output — ALL THREE lines must appear:
```
=== FIX 1: numpy constraint on hloc install ===
    cd /opt/hloc && git checkout v1.4 && python3.10 -m pip install --no-cache-dir . 'numpy<2.0.0' 'pycolmap==0.6.1' && cd ~ && \

=== FIX 2: no-build-isolation on tiny-cuda-nn ===
    TCNN_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" pip install --no-cache-dir --no-build-isolation "git+https://github.com/NVlabs/tiny-cuda-nn.git@b3473c81396fe927293bdfd5a6be32df8769927c#subdirectory=bindings/torch" && \

=== FIX 3: no-build-isolation on gsplat ===
    pip install --no-cache-dir --no-build-isolation git+https://github.com/nerfstudio-project/gsplat.git@v${GSPLAT_VERSION} && \
```

**If ANY of these are missing, STOP. Do not proceed.**

---

### Task 3: Apply -j8 build speedup and build

**Why:** The -j8 flag is an EC2-only optimization (48 vCPUs, 192GB RAM). It's safe to apply via sed since we've already verified the critical fixes.

**Step 1: Apply -j8**

```bash
cd ~/nerfstudio
sed -i 's/ninja install -j1/ninja install -j8/g' Dockerfile
```

**Step 2: Verify -j8 applied (and didn't break anything)**

```bash
grep "ninja install" ~/nerfstudio/Dockerfile
```

Expected: two lines both showing `ninja install -j8`

**Step 3: Build with --no-cache in foreground**

```bash
cd ~/nerfstudio
docker build --no-cache . -t nerfstudio --build-arg CUDA_ARCHITECTURES="86" 2>&1 | tee ~/build.log
```

Running in foreground with `tee` so you see output live AND it's saved to build.log.

**Expected build time:** ~30-40 min total:
- Steps 1-3 (apt, cmake): ~3 min
- Steps 4-5 (GLOMAP + COLMAP with -j8): ~15 min
- Step 6 (pip installs, tiny-cuda-nn compile): ~10-15 min
- Step 7 (gsplat + nerfstudio): ~5-10 min
- Steps 8-9 (copy, permissions, runtime): ~2 min

**Step 4: Verify build success**

```bash
docker images | grep nerfstudio
```

Expected: `nerfstudio` image listed with a recent timestamp.

**Step 5: Smoke test**

```bash
docker run --rm --gpus all nerfstudio ns-train --help
```

Expected: nerfstudio help output showing available training methods.

---

### Task 4: Upload video and run COLMAP extraction

**Step 1: Upload video (from local Mac, separate terminal)**

```bash
scp -i ~/.ssh/nerfstudio-key.pem ~/IMG_6922.MOV ec2-user@3.86.231.54:~/
```

**Step 2: Run COLMAP extraction with our fixed pipeline**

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
```

**Expected:** COLMAP extraction completes with camera poses in ~/data/vancouver/

---

## Checklist Summary

Before building, ALL must be true:
- [ ] Fresh clone (not git pull on dirty repo)
- [ ] Commit hash is d46519c5
- [ ] grep shows numpy constraint on hloc line
- [ ] grep shows --no-build-isolation on tiny-cuda-nn line
- [ ] grep shows --no-build-isolation on gsplat line
- [ ] Docker cache is clean
- [ ] -j8 applied via sed
