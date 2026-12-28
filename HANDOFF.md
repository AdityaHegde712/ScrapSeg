# Project Handoff

> Schema version: 1

## Handoff metadata

- **Project:** `C:/Users/hifia/Projects/ScrapSeg`
- **Last updated:** `2026-12-28 15:21 -08:00`
- **Status:** `In progress`
- **Evidence boundary:** Read-only inspection of Git state, `gh pr view 8`, `.agent-tasks/PLAN.md`, `.agent-tasks/DECISIONS.md`, `.agent-tasks/RISKS.md`, `docs/*.json`, source/test file listing, checkpoint file presence, and `pytest -v tests/` execution. No `.env` files were inspected or searched. No source, test, Git, or `.agent-tasks` files were modified.

## Mission and scope

- **Goal:** Build a reproducible end-to-end real-time vision, tracking, compute-admission, and simulated targeting demonstrator for shredded steel vs. copper separation on SteelDS `a3`.
- **In scope:** Track A (perception, runtime, profiling, tiling, admission gate, targeting evaluation) and Track B (replay clock, mock backend, `a3` adapter, offline crossing ledger, dense copy-paste scenes, simulator, evidence policies, Pareto evaluation) per [.agent-tasks/PLAN.md](file:///C:/Users/hifia/Projects/ScrapSeg/.agent-tasks/PLAN.md).
- **Out of scope:** Physical hardware, chemical ID from RGB, new neural architecture, yard deployment, production certification, and vNext items (mixed-waste datasets, ONNX/TensorRT optimization, DINOv2 fusion, ROS 2, yard discovery, value-aware actuator scheduling).

## Current state

- **Workspace-confirmed:** Repository is on branch `fix/pr-review-followups` at commit `29ce215` (tracking `origin/fix/pr-review-followups`), ahead of `main` (`ce159de`, Merge PR #7) by 2 commits (`0bf411c`, `29ce215`).
- **Workspace-confirmed:** Working tree has one uncommitted modification: `M .agent-tasks/PLAN.md` (checkbox and status updates reflecting PRs #3–#8). No `HANDOFF.md` existed prior to this file.
- **Workspace-confirmed:** PR #8 (`fix(track-a): resolve PR 3-7 review bugs, contract additions, and eval updates`, https://github.com/AdityaHegde712/ScrapSeg/pull/8) is `OPEN`, `isDraft: false`, `mergeable: MERGEABLE`, with empty `statusCheckRollup` and empty `reviewDecision` (collaborator `hjain3004` commented "Good to merge from me" after `29ce215`, but no formal GitHub approval review state is recorded).
- **Workspace-confirmed:** All 22 unit and regression tests pass (`pytest -v tests/` → `22 passed in 0.81s`).
- **Workspace-confirmed:** Both trained baseline checkpoints exist locally at `runs/segment/yolo26n_seg_a3_baseline/weights/last.pt` and `best.pt`.
- **Workspace-confirmed:** Track B directories (`src/scrapseg/replay/`, `src/scrapseg/sim/`, `src/scrapseg/policy/`, `src/scrapseg/mock.py`, `src/scrapseg/data/steelds_adapter.py`) are not yet present on disk.

## Completed work

- **Workspace-confirmed:** PR #3–#7 merged to `main` (`ce159de`): core contracts & config (`src/scrapseg/contracts.py`, `src/scrapseg/config.py`), headroom spike (`scripts/headroom_spike.py`, [docs/headroom_profile.json](file:///C:/Users/hifia/Projects/ScrapSeg/docs/headroom_profile.json)), 10-epoch `YOLO26n-seg` baseline (`scripts/train_yolo_baseline.py`, [docs/yolo_baseline_summary.json](file:///C:/Users/hifia/Projects/ScrapSeg/docs/yolo_baseline_summary.json)), `ComputeAdmissionGate` & tiler (`src/scrapseg/runtime/admission.py`, `src/scrapseg/runtime/tiler.py`), and box-vs-mask evaluator (`src/scrapseg/runtime/targeting.py`, `scripts/eval_box_vs_mask.py`, [docs/box_vs_mask_eval.json](file:///C:/Users/hifia/Projects/ScrapSeg/docs/box_vs_mask_eval.json)).
- **Workspace-confirmed:** PR #8 commits (`0bf411c`, `29ce215`) resolved PR #3–#7 review bugs and follow-ups: FIFO `OutstandingJob` queue, per-`job_kind` histories, JSONL logging, delayed `reserve()` fix, `+3` border padding and centroid tie-break in `targeting.py`, required `stream_id`/`job_kind` with `VALID_JOB_KINDS` validation, removal of duplicate tiler and `cpu_resize_640` double-count in `scripts/headroom_spike.py`, and regenerated `docs/box_vs_mask_eval.json` and `docs/yolo_baseline_summary.json` metadata.
- **Workspace-confirmed:** Key recorded metrics (summaries; inspect JSON files directly for full fields):
  - [docs/yolo_baseline_summary.json](file:///C:/Users/hifia/Projects/ScrapSeg/docs/yolo_baseline_summary.json): `last.pt` (epoch 10, SHA256 `7ee06cfdc39179402e201129371a5fa67e0fa52c0d5627c2630d8f0f9d7850b2`, recommended frozen checkpoint) Mask mAP50 `0.95948` / mAP50-95 `0.78162`; `best.pt` (epoch 9, SHA256 `89aabc01...9a7382`) Mask mAP50 `0.96172` / mAP50-95 `0.78404`; peak VRAM `4677.3 MB`; elapsed `2079.9 s`; `train_commit: 9fb7d77`.
  - [docs/box_vs_mask_eval.json](file:///C:/Users/hifia/Projects/ScrapSeg/docs/box_vs_mask_eval.json) (300 `a3/val` frames, `3840×2160`): `steel` (7,296 inst) `8.14%` outside mask, P50 `19.87 px`, P95 `131.34 px`, max `362.33 px`; `copper` (1,506 inst) `0.60%` outside mask, P50 `12.04 px`, P95 `59.61 px`, max `101.41 px`.
  - [docs/headroom_profile.json](file:///C:/Users/hifia/Projects/ScrapSeg/docs/headroom_profile.json) (30 frames, `yolo26n-seg.pt`, 28 tiles): `cpu_jpeg_decode` P50 `35.845 ms`, `gpu_infer_640_fp16` P50 `13.658 ms`, `end_to_end_640_frame` P50 `51.199 ms`, `gpu_infer_all_tiles_fp16` P50 `114.15 ms`. Note: superseded by PR #8 cleanup and pending 1,000-sample `last.pt` rerun.

## In-flight work

- **Workspace-confirmed:** Uncommitted edits in [.agent-tasks/PLAN.md](file:///C:/Users/hifia/Projects/ScrapSeg/.agent-tasks/PLAN.md) updating Phase 1–4 checkboxes for PRs #3–#8 (not yet committed or pushed).
- **Workspace-confirmed:** PR #8 (`fix/pr-review-followups` → `main`) is open and awaiting owner merge.
- **Proposed (PR #8 comment from `hjain3004`, 2026-12-28T01:51:33Z):** Before running the 1,000-sample `last.pt` raw latency trace and caching predictions for 3,127 frames, align implementation with:
  - `tile_1`: snap crop corner to nearest `160 px` step (`21×11 = 231` crops/frame grid covering `tile_1`, `tile_row`, and `tiles_all`).
  - `tile_row`: keep 1 row of 8 tiles for line-scan baseline.
  - `tiles_all`: `160 px` overlap (40 tiles instead of 28) with overlap-area matching instead of plain box IoU 0.5.
  - Timing script: measure `frame_640`, `tile_1`, `tile_row`, and `tiles_all` separately with `last.pt` and save raw per-sample times in order (not yet implemented in `scripts/headroom_spike.py`).

## Decisions to preserve

- **Owner-confirmed (ADR-001):** SteelDS `a3` is the sole labeled benchmark for Phases 1–4; `a4` is strictly unlabeled. See [.agent-tasks/DECISIONS.md](file:///C:/Users/hifia/Projects/ScrapSeg/.agent-tasks/DECISIONS.md).
- **Owner-confirmed (ADR-002):** All official benchmarks run on the single fixed host (RTX 5060 Laptop GPU, 32 GB DDR5, Ryzen 9 8950HX).
- **Owner-confirmed (ADR-003):** Fixed EDF actuator scheduler and hard boundary between Evidence Policy and Compute Admission.
- **Owner-confirmed (ADR-004):** Yard discovery and field interviews deferred to vNext.
- **Owner-confirmed (ADR-005):** Reduced Full-Mode Git workflow (`main` only; feature branches off `main`, rebase onto `origin/main`, PRs targeting `main`; agent never merges locally or remotely).
- **Owner-confirmed (ADR-006):** Engineering-first systems/CV demonstrator; honest compute scarcity via native-res tiling and/or 100 fps replay; parallel async Tracks A and B.

## Verification evidence

| Check                       | Command or manual procedure                                                                                                                                    | Result                                                                                                                                   | Evidence level      |
| --------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | ------------------- |
| Git branch, status, and log | `git status -sb; git branch -vv; git log -n 10 --oneline --decorate; git worktree list`                                                                        | On `fix/pr-review-followups` (`29ce215`), synced with origin; only `M .agent-tasks/PLAN.md` dirty                                        | Workspace-confirmed |
| PR #8 state and reviews     | `gh pr view 8 --json number,title,state,isDraft,baseRefName,headRefName,headRefOid,url,statusCheckRollup,mergeable,reviewDecision,body` and `reviews,comments` | `OPEN`, `MERGEABLE`, `headRefOid: 29ce215...`, empty `statusCheckRollup`/`reviewDecision`; `hjain3004` commented "Good to merge from me" | Workspace-confirmed |
| Test suite                  | `pytest -v tests/`                                                                                                                                             | `22 passed in 0.81s`                                                                                                                     | Workspace-confirmed |
| Uncommitted diff            | `git diff .agent-tasks/PLAN.md`                                                                                                                                | Only checkbox/status updates for PRs #3–#8                                                                                               | Workspace-confirmed |
| Baseline checkpoints        | `Test-Path runs/segment/yolo26n_seg_a3_baseline/weights/last.pt` and `best.pt`                                                                                 | Both `True`                                                                                                                              | Workspace-confirmed |

## Relevant files and durable state

- [.agent-tasks/PLAN.md](file:///C:/Users/hifia/Projects/ScrapSeg/.agent-tasks/PLAN.md) — Phased execution blueprint (v0.3; currently has uncommitted updates).
- [.agent-tasks/DECISIONS.md](file:///C:/Users/hifia/Projects/ScrapSeg/.agent-tasks/DECISIONS.md) — ADR-001 through ADR-006.
- [.agent-tasks/RISKS.md](file:///C:/Users/hifia/Projects/ScrapSeg/.agent-tasks/RISKS.md) — Risk stress test (compute scarcity, `a3` ease, novelty, small `a3/test` copper pool).
- [docs/headroom_profile.json](file:///C:/Users/hifia/Projects/ScrapSeg/docs/headroom_profile.json) — Initial 30-frame `yolo26n-seg.pt` timing profile (stale after PR #8 cleanup).
- [docs/yolo_baseline_summary.json](file:///C:/Users/hifia/Projects/ScrapSeg/docs/yolo_baseline_summary.json) — 10-epoch `YOLO26n-seg` metrics, `last.pt`/`best.pt` SHA256 hashes, per-class val metrics, timing caveat.
- [docs/box_vs_mask_eval.json](file:///C:/Users/hifia/Projects/ScrapSeg/docs/box_vs_mask_eval.json) — 300-frame `a3/val` box-center vs. interior-mask evaluation.
- `src/scrapseg/` — `contracts.py`, `config.py`, `data/prep_steelds_yolo.py`, `runtime/admission.py`, `runtime/targeting.py`, `runtime/tiler.py`.
- `scripts/` — `audit_and_render_steelds.py`, `download_steelds.py`, `eval_box_vs_mask.py`, `headroom_spike.py`, `train_yolo_baseline.py`.
- `tests/` — `test_admission_and_tiler.py`, `test_contracts.py`, `test_targeting.py`.
- `.agent-tasks/TASKS.md` — Not present in this repository.

## Blockers, conflicts, and assumptions

- **Blockers:** None for code/test work; PR #8 merge is owner-controlled (ADR-005).
- **Conflicts:**
  - Frame width mismatch: `.agent-tasks/PLAN.md` §2/§2.2/§3 still cites `3680×2160` (from `data/steelds/readme.md`), while `docs/headroom_profile.json`, `docs/box_vs_mask_eval.json`, the uncommitted `PLAN.md` Phase 1 edit, and PR #8's `tests/test_contracts.py` fix use `3840×2160`.
  - `docs/headroom_profile.json` still includes `cpu_resize_640` and 30-frame `yolo26n-seg.pt` timings, even though PR #8 removed `cpu_resize_640` from `scripts/headroom_spike.py`.
  - `.agent-tasks/PLAN.md` marks Merge Gate #2 (`last.pt` freeze) `[x]` with "(pending PR #8 merge)", while PR #8 is still `OPEN`.
  - `hjain3004` commented "Good to merge from me" on PR #8, but GitHub `reviewDecision` is empty and no formal `APPROVED` review or CI check (`statusCheckRollup: []`) exists.
- **Assumptions:**
  - Track A timing/caching will follow `hjain3004`'s PR #8 comment (`160 px` snapped grid, `tile_row` of 8 tiles, 40-tile `tiles_all` with overlap-area merge, and separate raw 1,000-sample `last.pt` timings) once confirmed by the owner.
  - Track B components are being developed in parallel elsewhere or have not yet been opened as PRs to this repo.

## Owner-only actions

- Merge PR #8 (`fix/pr-review-followups` → `main`) on GitHub (per ADR-005, the agent never merges).
- Decide whether to commit/revert the uncommitted `.agent-tasks/PLAN.md` update before or after merging PR #8, and confirm the `3680×2160` vs. `3840×2160` doc wording.
- Confirm the `hjain3004` tile-layout revisions (`160 px` snapped `21×11` grid, 8-tile `tile_row`, 40-tile `tiles_all`, overlap-area merge) before running the ~50-minute prediction cache job.

## Deferred work

- **vNext scope** (listed in [.agent-tasks/PLAN.md](file:///C:/Users/hifia/Projects/ScrapSeg/.agent-tasks/PLAN.md) §7): mixed-waste datasets, ONNX/TensorRT/FP16/INT8 optimization, YOLO26 `nms=False` head ablation, DINOv2 fusion, robotics/ROS 2/Gazebo, yard discovery, value-aware actuator scheduling.
- **Predicted-mask box-vs-mask rerun:** Re-run `eval_box_vs_mask.py` on cached model predictions once Track A caches them.
- **1,000-sample `last.pt` raw latency trace & prediction cache:** Deferred until tile layout confirmation and PR #8 merge.

## Immediate next action

> Owner merges PR #8 (`https://github.com/AdityaHegde712/ScrapSeg/pull/8`) and confirms `hjain3004`'s tile-layout adjustments (`160 px` snapped grid, 8-tile `tile_row`, 40-tile `tiles_all`), then start a new branch off `origin/main` to update `scripts/headroom_spike.py` and `src/scrapseg/runtime/tiler.py` for the 1,000-sample `last.pt` raw timing trace across `frame_640`, `tile_1`, `tile_row`, and `tiles_all`.
