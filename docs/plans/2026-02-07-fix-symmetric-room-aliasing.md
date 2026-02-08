# Fix Perceptual Aliasing in Symmetric/Repetitive Indoor Rooms

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Fix the broken sequential matching in hloc mode, switch to SuperPoint+LightGlue, relax pose optimization, and expose `num_matched` — so that video captures of symmetric indoor rooms reconstruct correctly instead of aliasing.

**Architecture:** The hloc sequential matching path is broken — it silently falls back to NetVLAD retrieval, which is the primary cause of perceptual aliasing. We fix this by implementing true sequential pair generation in hloc_utils.py (based on the proven design from hloc PR #441), switching the default matcher to SuperPoint+LightGlue (better at rejecting false matches), lowering pose optimizer regularization to allow drift correction, and exposing `num_matched` as a CLI parameter. We also restore the `min_inlier_ratio` geometric verification that the Dockerfile currently patches out.

**Tech Stack:** Python, hloc v1.4, pycolmap, Docker, nerfstudio config system (tyro dataclasses)

**Reference Implementation:** [hloc PR #441](https://github.com/cvg/Hierarchical-Localization/pull/441) — `pairs_from_sequential` by pablovela5620 (unmerged, tested on South Building dataset: 1,543 pairs in 9min vs 8,000 pairs in 20min for exhaustive)

---

## Root Cause Analysis

The user's `matching_method="sequential"` with `sfm_tool=hloc` has been silently falling back to **NetVLAD retrieval-based matching** (hloc_utils.py:114-119). The code only checks for `"exhaustive"` — everything else falls through to `pairs_from_retrieval`. NetVLAD retrieves visually similar images regardless of temporal order, so in symmetric rooms it matches images from different parts of the room that look alike, corrupting camera poses. This is the primary source of aliasing.

## Frame Naming Verification

Confirmed that filename sorting = temporal ordering for video input:
- `ns-process-data video` extracts frames as `frame_XXXXX.png` (5-digit zero-padded via ffmpeg `%05d`)
- `process_data_utils.py:77` — `list_images()` explicitly sorts: `sorted([p for p in data.glob(...)])`
- `process_data_utils.py:272` — `copy_images_list()` re-indexes sequentially: `f"{image_prefix}{idx + 1:05d}{suffix}"`
- `nerfstudio_dataparser.py:124-131` — dataparser re-sorts by filename with `np.argsort(fnames)`

**Conclusion:** `sorted(image_list)` will produce correct temporal order for video-extracted frames.

## Alternatives Considered and Why They're Not Chosen

### Alternative A: Use COLMAP's native sequential matcher instead of hloc
- **Pros:** COLMAP's `sequential_matcher` actually does sequential matching correctly.
- **Cons:** Forces SIFT features + NN matching, which are weaker on low-texture walls. We lose SuperPoint+LightGlue's superior feature detection on indistinct surfaces. The whole reason we use hloc is for better features.
- **Verdict:** Rejected. We need hloc's modern features for the low-texture problem.

### Alternative B: Use exhaustive matching with hloc
- **Pros:** Simple, tests all pairs.
- **Cons:** O(n^2) matching time, even slower with LightGlue. For a 500-frame video, that's 124,750 pairs. More importantly, exhaustive matching **maximizes** the chance of cross-room false matches in symmetric rooms — every similar-looking pair will be matched.
- **Verdict:** Rejected. Makes aliasing worse, not better.

### Alternative C: Only reduce `num_matched` for vocab_tree retrieval
- **Pros:** Fewer retrieval candidates = less aliasing.
- **Cons:** Doesn't fix the root cause (still using appearance-based retrieval that confuses symmetric regions). Even with num_matched=10, NetVLAD will preferentially retrieve the wrong symmetric matches.
- **Verdict:** Partially useful as a supplement, but insufficient alone.

### Alternative D: Only relax pose optimization
- **Pros:** Allows the NeRF to correct drifted poses during training.
- **Cons:** Pose optimization can only fix small errors. If the SfM gave fundamentally wrong topology (matching the wrong parts of the room), no amount of pose refinement fixes it. Garbage in, garbage out.
- **Verdict:** Necessary supplement, but not sufficient alone.

### Alternative E: Implement true sequential pairs in hloc + LightGlue + relaxed pose opt (CHOSEN)
- **Pros:** Fixes the root cause (broken sequential matching). Based on proven hloc PR #441 design with quadratic overlap for drift reduction. LightGlue is better at rejecting false matches than SuperGlue. Relaxed pose optimization compensates for sequential-only drift. Exposing `num_matched` allows controlled loop closure.
- **Cons:** More code changes. Sequential-only means no loop closure by default (acceptable tradeoff — wrong loop closure is worse than none). Optional loop closure available via flag.
- **Verdict:** Chosen. Addresses all three layers: matching, verification, and training.

### Alternative F: Upgrade hloc to a newer version with pairs_from_sequential built in
- **Pros:** Would use the upstream module directly.
- **Cons:** PR #441 is still unmerged in hloc. Upgrading hloc could break other things (pycolmap API changes, dependency conflicts). The implementation is small enough to port directly.
- **Verdict:** Rejected for now. We port the logic from PR #441 instead.

---

## Task 1: Fix Sequential Matching in hloc_utils.py

**Files:**
- Modify: `nerfstudio/process_data/hloc_utils.py`

**Step 1: Write the sequential pair generation function**

Add a `_generate_sequential_pairs` helper based on the design from [hloc PR #441](https://github.com/cvg/Hierarchical-Localization/pull/441). This includes both linear window pairing AND quadratic overlap (pairs at exponentially increasing offsets: 2, 4, 8, 16...) which helps reduce accumulated drift by providing broader triangulation baselines without exhaustive matching.

In `hloc_utils.py`, before the `run_hloc` function, add:

```python
def _generate_sequential_pairs(
    pair_file: Path,
    image_list: list,
    window_size: int = 10,
    quadratic_overlap: bool = True,
) -> None:
    """Generate pairs from sequential frames within a sliding window.

    Based on the design from hloc PR #441 (pairs_from_sequential).
    Nerfstudio video extraction names frames as frame_XXXXX.png,
    so sorted order = temporal order.

    Args:
        pair_file: Output path for the pairs file.
        image_list: List of image names (will be sorted internally).
        window_size: Number of neighboring frames to match against in the
            linear window. For 2fps video, 10 covers ~5 seconds of overlap.
        quadratic_overlap: If True, also add pairs at exponentially increasing
            offsets (2, 4, 8, 16, ...) beyond the linear window. This provides
            broader baselines for triangulation and reduces drift accumulation.
    """
    sorted_images = sorted(image_list)
    pairs = []
    n = len(sorted_images)

    for i in range(n - 1):
        for j in range(i + 1, min(i + window_size + 1, n)):
            pairs.append((sorted_images[i], sorted_images[j]))

            if quadratic_overlap:
                q = 2 ** (j - i)
                if q > window_size and i + q < n:
                    pairs.append((sorted_images[i], sorted_images[i + q]))

    with open(pair_file, "w") as f:
        f.write("\n".join(" ".join([a, b]) for a, b in pairs))
```

**Why quadratic overlap matters:** With only a linear window of 10, frame 0 pairs with frames 1-10. With quadratic overlap, it also pairs with frames 16, 32, 64, etc. — providing the broader baselines needed for accurate triangulation while still being O(n log n) not O(n^2).

**Pairs file format:** Plain text, one pair per line, space-separated image names. This is the same format used by `pairs_from_exhaustive` and `pairs_from_retrieval`. Confirmed by reading hloc source and the PR #441 write code: `"\n".join(" ".join([a, b]) for a, b in pairs)`.

**Step 2: Update the matching method branching**

Replace lines 114-119 in `run_hloc`:

```python
    if matching_method == "exhaustive":
        pairs_from_exhaustive.main(sfm_pairs, image_list=references)  # type: ignore
    elif matching_method == "sequential":
        _generate_sequential_pairs(sfm_pairs, references, window_size=window_size)
    else:
        retrieval_path = extract_features.main(retrieval_conf, image_dir, outputs)  # type: ignore
        num_matched = min(len(references), num_matched)
        pairs_from_retrieval.main(retrieval_path, sfm_pairs, num_matched=num_matched)  # type: ignore
```

**Step 3: Add `window_size` parameter to `run_hloc` signature**

Add after `num_matched`:

```python
def run_hloc(
    image_dir: Path,
    colmap_dir: Path,
    camera_model: CameraModel,
    verbose: bool = False,
    matching_method: Literal["vocab_tree", "exhaustive", "sequential"] = "vocab_tree",
    feature_type: Literal[
        "sift", "superpoint_aachen", "superpoint_max", "superpoint_inloc", "r2d2", "d2net-ss", "sosnet", "disk"
    ] = "superpoint_aachen",
    matcher_type: Literal[
        "superglue",
        "superglue-fast",
        "NN-superpoint",
        "NN-ratio",
        "NN-mutual",
        "adalam",
        "disk+lightglue",
        "superpoint+lightglue",
    ] = "superglue",
    num_matched: int = 50,
    window_size: int = 10,
    refine_pixsfm: bool = False,
    use_single_camera_mode: bool = True,
) -> None:
```

**Step 4: Verify the change compiles**

Run: `python -c "from nerfstudio.process_data.hloc_utils import run_hloc; print('OK')"`
Expected: `OK`

**Step 5: Commit**

```bash
git add nerfstudio/process_data/hloc_utils.py
git commit -m "fix: implement true sequential pair generation in hloc mode

The sequential matching_method was silently falling back to NetVLAD
retrieval-based matching, causing perceptual aliasing in symmetric rooms.
Now generates actual frame-to-frame sequential pairs with a configurable
sliding window and quadratic overlap (based on hloc PR #441 design)."
```

---

## Task 2: Switch Default Matcher to SuperPoint+LightGlue

**Files:**
- Modify: `nerfstudio/process_data/hloc_utils.py:39-48`

**Step 1: Change the default matcher_type**

Change the default value of `matcher_type` from `"superglue"` to `"superpoint+lightglue"`:

```python
    matcher_type: Literal[
        "superglue",
        "superglue-fast",
        "NN-superpoint",
        "NN-ratio",
        "NN-mutual",
        "adalam",
        "disk+lightglue",
        "superpoint+lightglue",
    ] = "superpoint+lightglue",
```

LightGlue has better false-match rejection than SuperGlue, which is critical for symmetric rooms. It's also faster.

**Step 2: Verify the change compiles**

Run: `python -c "from nerfstudio.process_data.hloc_utils import run_hloc; print('OK')"`
Expected: `OK`

**Step 3: Commit**

```bash
git add nerfstudio/process_data/hloc_utils.py
git commit -m "feat: switch default hloc matcher to superpoint+lightglue

LightGlue has better false-match rejection than SuperGlue, especially
important for scenes with repetitive/symmetric features."
```

---

## Task 3: Expose `num_matched` and `window_size` to the CLI

**Files:**
- Modify: `nerfstudio/process_data/colmap_converter_to_nerfstudio_dataset.py`

**Step 1: Add the new parameters to the dataclass**

In the `ColmapConverterToNerfstudioDataset` dataclass, add:

```python
    num_matched: int = 50
    """Number of image pairs for retrieval-based matching. Lower values reduce
    aliasing risk in symmetric scenes but may miss valid loop closures."""

    window_size: int = 10
    """Number of neighboring frames to match in sequential mode. Higher values
    improve robustness but increase matching time. For 2fps video, 10 covers
    ~5 seconds of temporal overlap."""
```

**Step 2: Pass the parameters through to `run_hloc`**

Find where `hloc_utils.run_hloc()` is called and add the new parameters:

```python
hloc_utils.run_hloc(
    ...,
    num_matched=self.num_matched,
    window_size=self.window_size,
)
```

**Step 3: Verify the change compiles**

Run: `python -c "from nerfstudio.process_data.colmap_converter_to_nerfstudio_dataset import ColmapConverterToNerfstudioDataset; print('OK')"`
Expected: `OK`

**Step 4: Commit**

```bash
git add nerfstudio/process_data/colmap_converter_to_nerfstudio_dataset.py
git commit -m "feat: expose num_matched and window_size as CLI parameters

These were previously hardcoded. num_matched controls retrieval-based
matching breadth, window_size controls sequential matching range."
```

---

## Task 4: Relax Camera Pose Optimizer for Drift Compensation

**Files:**
- Modify: `nerfstudio/cameras/camera_optimizers.py:50-53`
- Modify: `nerfstudio/configs/method_configs.py:114-117`

**Step 1: Lower the default L2 penalties**

In `camera_optimizers.py`, change the defaults:

```python
    trans_l2_penalty: float = 1e-3  # was 1e-2
    """L2 penalty on translation parameters."""

    rot_l2_penalty: float = 1e-4  # was 1e-3
    """L2 penalty on rotation parameters."""
```

This allows 10x larger pose corrections, which is needed to compensate for accumulated drift in sequential matching.

**Step 2: Extend the optimizer schedule to allow corrections over more steps**

In `method_configs.py`, for the nerfacto config, change:

```python
        "camera_opt": {
            "optimizer": AdamOptimizerConfig(lr=6e-4, eps=1e-15),
            "scheduler": ExponentialDecaySchedulerConfig(lr_final=1e-5, max_steps=15000),
        },
```

Changes: lr 1e-3 -> 6e-4 (slightly lower start to prevent early overshoot), max_steps 5000 -> 15000 (3x longer optimization window), lr_final 1e-4 -> 1e-5 (continues refining longer).

**Step 3: Verify the change compiles**

Run: `python -c "from nerfstudio.configs.method_configs import method_configs; print('camera_opt:', method_configs['nerfacto'].optimizers['camera_opt'])"`
Expected: Shows the updated optimizer config.

**Step 4: Commit**

```bash
git add nerfstudio/cameras/camera_optimizers.py nerfstudio/configs/method_configs.py
git commit -m "feat: relax camera pose optimizer for sequential matching drift

Lower L2 penalties (10x) and extend optimization schedule (3x) to allow
the NeRF to compensate for accumulated drift when using sequential-only
matching without loop closure."
```

---

## Task 5: Fix Dockerfile — Restore Geometric Verification

**Files:**
- Modify: `Dockerfile:86-92`

**Step 1: Fix the sed patch to keep min_inlier_ratio**

The current Dockerfile (line 91-92) patches out the geometric verification:
```dockerfile
sed -i 's/pycolmap.verify_matches(database_path, pairs_path, max_num_trials=20000, min_inlier_ratio=0.1)/pycolmap.verify_matches(str(database_path), str(pairs_path))/'
```

This removes `min_inlier_ratio=0.1`, which is a critical filter for rejecting bad matches in symmetric rooms. **Keep the str() cast fix but restore the verification parameters:**

```dockerfile
    sed -i 's/pycolmap.verify_matches(database_path, pairs_path, max_num_trials=20000, min_inlier_ratio=0.1)/pycolmap.verify_matches(str(database_path), str(pairs_path), max_num_trials=20000, min_inlier_ratio=0.1)/' \
        /usr/local/lib/python3.10/dist-packages/hloc/triangulation.py
```

This fixes the str() type issue while keeping geometric verification with the inlier ratio threshold.

**Step 2: Verify Dockerfile syntax**

Manual review — ensure the sed command is a single valid substitution.

**Step 3: Commit**

```bash
git add Dockerfile
git commit -m "fix: restore min_inlier_ratio in hloc geometric verification

The previous sed patch removed the inlier ratio threshold along with
fixing the str() type issue. This rejects false matches in symmetric
rooms during triangulation."
```

---

## Task 6: Verify End-to-End

**Step 1: Run the data processing pipeline with new settings**

```bash
ns-process-data video \
    --data <path-to-video> \
    --output-dir <output-dir> \
    --sfm-tool hloc \
    --feature-type superpoint_aachen \
    --matcher-type superpoint+lightglue \
    --matching-method sequential \
    --window-size 10
```

**Step 2: Inspect the generated pairs file**

```bash
# Check pair count and format
wc -l <output-dir>/colmap/pairs-netvlad.txt
head -20 <output-dir>/colmap/pairs-netvlad.txt
```

Verify that:
- Pairs are between sequentially-named frames (frame_00001 with frame_00002, etc.)
- Quadratic overlap pairs exist (frame_00001 with frame_00016, frame_00032, etc.)
- No cross-room pairs between distant non-sequential frames

**Step 3: Inspect the COLMAP reconstruction**

Check that the sparse reconstruction looks reasonable — camera poses should form a smooth path without jumps or folds.

**Step 4: Train nerfacto and verify**

```bash
ns-train nerfacto --data <output-dir>
```

Check the viewer for ghosting/aliasing artifacts in symmetric regions.

**Step 5: Compare against previous run**

Run the same video with the old settings (vocab_tree + superglue) and visually compare reconstruction quality.

---

## Summary of All Changes

| File | Change | Why |
|------|--------|-----|
| `hloc_utils.py` | Add `_generate_sequential_pairs()` with quadratic overlap, fix branching, add `window_size` param | Root cause fix — sequential was broken. Design from hloc PR #441. |
| `hloc_utils.py` | Default matcher -> `superpoint+lightglue` | Better false-match rejection |
| `colmap_converter_to_nerfstudio_dataset.py` | Expose `num_matched` and `window_size` | User control over matching |
| `camera_optimizers.py` | Lower L2 penalties 10x | Allow drift compensation |
| `method_configs.py` | Extend camera_opt schedule 3x | Longer pose refinement window |
| `Dockerfile` | Restore `min_inlier_ratio=0.1` | Reject bad matches in geometric verification |
