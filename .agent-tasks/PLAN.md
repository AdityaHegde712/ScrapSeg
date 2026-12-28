# Execution Blueprint: ScrapSeg (Real-Time Vision & Targeting System)

> **Status:** Draft v0.3 (integrates `RISKS.md`, engineering-focused mitigations, and parallel async tracks). Merges RFC 001 (`material_recovery_proposal.md`) and RFC 003 (`RFC-003-Material-Recovery-and-Scrap-Inspection.md`).
> **Goal:** Build an impressive, reproducible end-to-end systems and CV engineering demonstrator (not a novel research-paper claim).
> **Verified Data Reality:** `a3` masks are visually accurate, gap-free, and contain zero malformed rows. Row indices are **not** persistent object IDs. `a4` is strictly **unlabeled**.

## 1. Project Goal & Research Question
Build a real-time perception, tracking, and simulated targeting system for shredded steel and copper fragments on a conveyor.

**Primary Experiment (from RFC 003):**
At a fixed compute budget and minimum output purity, does scene-aware inference refresh recover more copper-labelled fragments than tuned fixed-rate or uncertainty-only policies?

**System Contribution (from RFC 001 + RFC 003):**
Integrate perception, persistent track state, evidence-request policy, compute admission, and discrete-event actuation behind modular interfaces.

## 2. Locked Parameters & Constraints
| Parameter | Value |
|---|---|
| Primary benchmark | Steel vs. copper separation on SteelDS `a3` (`train`: 6,715 / `val`: 1,528 / `test`: 1,599 images, all gap-free) |
| Dense replay subset | SteelDS `a4` is **unlabeled** (`train`: 1,025 / `val`: 549 / `test`: 555 images). Use for qualitative replay / SSL only, never as a labeled test split. |
| Sensor specs (from `data/steelds/readme.md`) | GoPro Hero 11 nadir view, 0.5 m height, 1.0 m belt, 0.4–0.5 m/s, 3680×2160, 100 fps raw / 20 fps extracted (50 ms interval) |
| Class mapping (verified on `a3`) | No class `0` background polygons exist. Remap `1 → 0 (steel)` and `2 → 1 (copper)` in the adapter. |
| Label hygiene (verified on `a3`) | 45 missing label files (`train`: 34, `val`: 6, `test`: 5); 69 slightly out-of-bounds polygon rows (`train`: 68, `val`: 1, `test`: 0) to clip to `[0.0, 1.0]`. |
| Object ID reality (verified visually) | YOLO polygon rows swap order across frames. An independent offline crossing ledger is mandatory for scoring. |
| Benchmark hardware | RTX 5060 Laptop GPU, 32 GB DDR5, Ryzen 9 8950HX (single fixed host for all official runs) |
| Actuator scheduler | Fixed earliest-deadline-first (EDF) policy during all perception comparisons |
| Non-goals | Physical hardware, chemical ID from RGB, new neural architecture, yard deployment, production certification |

### 2.1 Verified SteelDS Audit Summary
Audited with [audit_and_render_steelds.py](file:///C:/Users/hifia/Projects/ScrapSeg/scripts/audit_and_render_steelds.py). Masks visually verified via `scratch/a3_train_overlay.mp4`.

| Split | Images | Labels | Missing Labels | Orphan Labels | Frame Gaps | Class 1 (`steel`) | Class 2 (`copper`) | Out-of-bounds Rows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `a3/train` | 6,715 | 6,681 | 34 | 0 | 0 | 193,719 | 49,637 | 68 (`[-0.0185, 1.0366]`) |
| `a3/val` | 1,528 | 1,522 | 6 | 0 | 0 | 36,563 | 7,535 | 1 (`[-0.0125, 1.0000]`) |
| `a3/test` | 1,599 | 1,594 | 5 | 0 | 0 | 36,453 | 6,644 | 0 |
| `a4/train` | 1,025 | — | — | — | 0 | — | — | — |
| `a4/val` | 549 | — | — | — | 0 | — | — | — |
| `a4/test` | 555 | — | — | — | 0 | — | — | — |

### 2.2 Known Risks & Engineering Mitigations (from [RISKS.md](RISKS.md))
| Risk | Rating (Eng. Goal) | Mitigation Integrated into Plan |
|---|---|---|
| **Compute not scarce** (640 px @ 20 fps likely leaves 15–50× headroom) | **High** | Move full-path latency profiling to **Phase 1**. Add **native-resolution tiling** (3680×2160 in 640 px tiles) and/or **100 fps raw video** replay so bounded queues, drops, and admission actually fire. |
| **`a3` too easy / sparse** (copper mask mAP50 = 94.76) | **Medium** | Generate **copy-paste dense scenes** from `a3` masks for contention/clutter stress tests, plus qualitative `a4` dense replay. |
| **Thin research novelty** (close to Albireo / Chameleon / VARS) | **Low (Not a blocker)** | Scope targets an **end-to-end systems engineering project**, not a novel algorithm paper. Keep focus on measurable real-time engineering. |
| **Small `a3/test` pool** (16 distinct copper pieces) | **Low (Reporting)** | Report raw counts and per-run deltas; cross-fit `val`/`test` (32 pieces) and use dense synthetic scenes for load stress. |

**Timing warning:** On CPU, decoding and resizing `3680×2160` JPEG frames may dominate `YOLO26n-seg` GPU time. Phase 1 profiles the **entire** path (decode → resize → inference → postprocess).

## 3. Architecture & Module Boundaries
```mermaid
flowchart TD
    S[Timestamped Replay] --> Q[Bounded Buffer]
    Q --> E[Inference Worker: YOLO26n-seg]
    E --> T[Tracker & Persistent State]
    T --> D[Evidence Policy]
    D -->|Request refresh| J[Compute Admission]
    J -->|Accepted| Q
    D -->|Act or pass| P[Material Policy & Fixed EDF Dispatch]
    P --> I[Target Interface]
    I --> A[Discrete-Event Conveyor Simulator]
    A --> V[Outcome Evaluator]
    G[Independent Crossing Ledger] --> V
```

**Hard Boundary (RFC 003 §10):**
- **Evidence Policy** proposes a refresh with reason, affected tracks, latest useful completion, and fallback.
- **Compute Admission** estimates achievable completion time from profiled service-time quantiles, accepts or rejects the job, and logs actual cost.
- Neither side bypasses the other.

**Core Data Contracts (Python dataclasses, stdlib-first):**
- `Frame`, `InstanceObservation`, `TrackState`, `SortTarget`, `SortResult` (from RFC 001 §5.2)
- `ResourceSnapshot`, `EvidenceRequest`, `Admission`, `EvidenceResult`, `CrossingTruth` (from RFC 003 §5.2)

## 4. Engineering Standards
- **Git Workflow (Reduced Full Mode):**
  - `main` is the single canonical branch (no `dev` branch).
  - Create short-lived feature branches directly off `main` (`feat/<name>`, `fix/<name>`, `docs/<name>`).
  - Rebase active feature branches onto `origin/main` before PRs.
  - Open PRs targeting `main`. The agent never merges locally or remotely.
  - Use conventional commit prefixes (`feat:`, `fix:`, `test:`, `refactor:`, `docs:`, `chore:`).
- **Python Clean Code:**
  - Use `pathlib.Path` relative to `__file__` or repo root; never hardcode drive paths or use `os.path.join`.
  - Follow PEP 8 spacing (2 blank lines between imports/top-level defs; 1 blank line between methods/blocks).
  - Add explicit type annotations on every parameter and return value (`-> None` for void).
  - Prefer Python stdlib (`pathlib`, `dataclasses`, `json`, `typing`, `subprocess`) before adding third-party packages.
  - On Windows, run blocking subprocesses via `subprocess.run` inside `asyncio.to_thread` (never `asyncio.create_subprocess_exec`).

## 5. Parallel Execution Tracks & Async PR Workflow
Work runs in two decoupled tracks that sync only at merged PR contracts on `main`. Each task uses its own feature branch off `main` (`feat/<scope>`), rebased onto `origin/main` before PR.

| Track | Owner Role | Owns | Feature Branch Examples | Sync Contract |
|---|---|---|---|---|
| **Track A** | **Perception & Runtime** | Model training, full-path profiling, tiled inference, `Compute Admission` gate, calibration, box-vs-mask ablation | `feat/headroom-spike`, `feat/yolo-baseline`, `feat/admission-gate`, `feat/tiled-inference` | Emits `InstanceObservation` & `ResourceSnapshot`; consumes `Frame` & `EvidenceRequest` |
| **Track B** | **Systems & Evaluation** | Contracts, replay clock, mock backend, `a3` adapter, crossing ledger, copy-paste density generator, simulator, `Evidence Policy`, Pareto plots | `feat/contracts-sim`, `feat/steelds-adapter`, `feat/evidence-policy`, `feat/eval-harness` | Emits `Frame`, `EvidenceRequest`, `SortTarget`; consumes `InstanceObservation` & `Admission` |

**Rule:** Never block Track B on trained weights. Track B develops and passes all tests against `src/scrapseg/mock.py` until Track A merges a frozen checkpoint PR to `main`.

## 6. Phased Execution Blueprint

### Phase 1: Environment, Headroom Spike & Scoring Prototype (Days 1–5)
- [x] `[Shared]` Verify `a3`/`a4` archives and visually confirm mask accuracy via [audit_and_render_steelds.py](file:///C:/Users/hifia/Projects/ScrapSeg/scripts/audit_and_render_steelds.py) and `scratch/a3_train_overlay.mp4`.
- [x] `[Shared]` Define core dataclass contracts in `src/scrapseg/contracts.py` and config loader using `pathlib.Path` (**Merge Gate #1** — merged in PR #3; follow-up fields in PR #8).
- [x] `[Perception — Track A]` **Week-1 Full-Path Headroom Spike:** Timed CPU decode (`3840×2160`) → GPU `YOLO26n-seg` (640 px AND 28 native-res tiles) on RTX 5060 Laptop ([docs/headroom_profile.json](file:///C:/Users/hifia/Projects/ScrapSeg/docs/headroom_profile.json), PR #4; duplicate tiler & resize double-count fixed in PR #8).
- [ ] `[Systems — Track B]` Implement deterministic replay clock and mock inference backend (`src/scrapseg/replay/`, `src/scrapseg/mock.py`).
- [ ] `[Systems — Track B]` Build minimal discrete-event crossing scorer and independent `CrossingTruth` ledger (`src/scrapseg/sim/`).
- [ ] `[Systems — Track B]` Write and pass the 5 frozen sanity tests (RFC 003 §7.2 & §13.7):
  1. Isolated copper diverted on time → 1 recovery.
  2. Delayed perfect prediction → 1 miss.
  3. Steel inside pulse footprint → purity drops.
  4. Split track → piece still counted once.
  5. Identical seed replay → identical event sequence.
- **Exit Criteria:** `pytest tests/test_sim_sanity.py` passes 100%; full-path latency profile recorded; Merge Gate #1 PR merged to `main`.

### Phase 2: Perception Baseline & Architecture A (Weeks 1–2)
- [ ] `[Systems — Track B]` Build SteelDS `a3` adapter (`src/scrapseg/data/steelds_adapter.py`):
  - Include **only** paired, labeled `a3` samples for training (never `a4`).
  - Discard any image without a matching label file **and** any label file without a matching image file; log all discarded paths in the manifest.
  - Remap classes `1 → 0 (steel)` and `2 → 1 (copper)`.
  - Clip all polygon coordinates to `[0.0, 1.0]` (handles the 69 out-of-bounds rows in `train`/`val`).
  - Emit a versioned manifest preserving sequence IDs (`a3_train1..5`, `a3_val`, `a3_test`) and discard counts.
- [ ] `[Systems — Track B]` Build independent offline crossing ledger for `a3/val` and `a3/test` using motion-assisted mask linking + manual review (never score against the runtime tracker's own IDs).
- [x] `[Perception — Track A]` Run small overfit/smoke check (2 epochs, 32/32 imgs), then fine-tune pretrained `YOLO26n-seg` on `a3/train` (10 epochs, `MuSGD`, RTX 5060 Laptop GPU); logged VRAM (4.68 GB) and val metrics ([docs/yolo_baseline_summary.json](file:///C:/Users/hifia/Projects/ScrapSeg/docs/yolo_baseline_summary.json), PR #5; `last.pt` hash & per-class metrics added in PR #8).
- [x] `[Perception — Track A]` Freeze model checkpoint (`last.pt` recommended to keep `val` un-peeked; SHA256 `7ee06cfdc39179402e201129371a5fa67e0fa52c0d5627c2630d8f0f9d7850b2`) (**Merge Gate #2** — pending PR #8 merge).
- [ ] `[Shared]` Integrate real timed predictions into Architecture A: replay → bounded queue → inference worker → motion+IoU tracker → material policy → fixed EDF dispatch → watch-only event log.
- **Exit Criteria:** End-to-end Architecture A replays one verified `a3/val` clip and assigns every crossing in the ledger a single outcome (hit, miss, abstain, or collateral).

### Phase 3: Architecture B — Real Scarcity, Evidence Policy & Admission (Weeks 3–5)
- [x] `[Perception — Track A]` Implement `ResourceSnapshot` profiling and `Compute Admission` gate (`src/scrapseg/runtime/admission.py`) with per-`job_kind` histories, explicit outstanding-job queue, and JSONL logging (PR #6; 3 review bugs + delayed `reserve()` fixed in PR #8).
- [x] `[Perception — Track A]` Add **native-resolution tile inference** worker mode (`src/scrapseg/runtime/tiler.py` updated on PR #8 with `160 px` snapped `21×11 = 231` grid, 8-tile `tile_row`, 40-tile `tiles_all`, and overlap-area merge; 1,000-sample `last.pt` raw latency trace recorded in [docs/headroom_profile.json](file:///C:/Users/hifia/Projects/ScrapSeg/docs/headroom_profile.json) and [docs/headroom_raw_samples.json](file:///C:/Users/hifia/Projects/ScrapSeg/docs/headroom_raw_samples.json); intentional compute scarcity and latency spike rationale documented in [docs/compute_scarcity_and_latency.md](file:///C:/Users/hifia/Projects/ScrapSeg/docs/compute_scarcity_and_latency.md)).
- [ ] `[Systems — Track B]` Build **copy-paste dense scene generator** from `a3` masks to test crowding and occlusion under controlled arrival rates (plus qualitative `a4` replay).
- [ ] `[Systems — Track B]` Implement 4 comparable refresh policies behind one interface (`src/scrapseg/policy/`):
  1. Every-frame (bounded FIFO, then latest-frame-wins).
  2. Tuned fixed stride with belt motion propagation.
  3. Uncertainty trigger + slack check + periodic discovery guard.
  4. Scene-aware expected-benefit policy (with and without blocking opportunity cost via paired branch replays).
- [ ] `[Shared]` Run controlled workload sweeps on the RTX 5060 host (nominal, near-saturation, overloaded, burst, stall) across both sparse `a3` and dense synthetic streams.
- **Exit Criteria:** Reproducible CSV/JSON traces and recovery-vs-compute Pareto plots generated for all 4 policies under genuine compute scarcity (**Merge Gate #3**).

### Phase 4: Held-Out Evaluation, Demo & Closure (Weeks 6–8)
- [ ] `[Shared]` Freeze configs, compute budgets, purity floor, and seeds. Audit `a3` train/val/test sequences for leakage (`a4` excluded from labeled test metrics).
- [ ] `[Shared]` Run final paired held-out evaluation; report raw crossing counts, distinct-piece counts (`a3/val` + `a3/test` cross-fit = 32 copper pieces), and mass-weighted recovery note where supported.
- [ ] `[Systems — Track B]` Report single first-failure attribution per missed target (discovery, association, classification/abstain, latency, actuator conflict, targeting error).
- [x] `[Perception — Track A]` Compare box-center vs. interior-mask targeting (`src/scrapseg/runtime/targeting.py`, [docs/box_vs_mask_eval.json](file:///C:/Users/hifia/Projects/ScrapSeg/docs/box_vs_mask_eval.json), PR #7; `+3` padding & centroid tie-break fixed in PR #8). **Open:** repeat on predicted masks once cached.
- [ ] `[Shared]` Build side-by-side paired replay demo (uncertainty trigger vs. scene-aware policy) and finalize benchmark report with explicit limitations.
- **Exit Criteria:** Reproducible benchmark report and demo run from a single documented command; all results traceable to git commit, checkpoint hash, and config.

## 7. vNext Proposed Additions (Deferred Scope)
Keep these outside Phases 1–4 until baseline failure analysis justifies them:
- [ ] **Mixed-waste datasets** (from RFC 001): ZeroWaste, TACO, SortWaste, WS² adapters and taxonomy expansion.
- [ ] **Inference runtime optimization** (from RFC 001): ONNX Runtime, TensorRT, FP16/INT8 quantization, CUDA stream overlap.
- [ ] **YOLO26 head ablation** (from RFC 001/003): compare NMS default vs. `nms=False` one-to-one head at matched operating points.
- [ ] **Secondary attribute classifier & fusion** (from RFC 001): DINOv2 crop classifier, ROI feature reuse, cross-model fusion.
- [ ] **Robotics & middleware** (from RFC 001): homography calibration, ROS 2 adapter, arm vs. air-jet service comparison, Gazebo/Isaac Sim.
- [ ] **Scrap intake / yard discovery** (from RFC 003): lot/view records, Indian scrap processor interviews, field validation.
- [ ] **Advanced actuator scheduling** (from RFC 001): value-aware EDF alternatives (beyond fixed EDF).
