# Execution Blueprint: ScrapSeg (Real-Time Vision & Targeting System)

> **Status:** Draft v0.2 (updated with verified `a3`/`a4` audit results) for re-review. Merges RFC 001 (`material_recovery_proposal.md`) and RFC 003 (`RFC-003-Material-Recovery-and-Scrap-Inspection.md`).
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

**Key Data Insights:**
- `a3` has 0 malformed rows, 0 empty label files, 0 orphan labels, and 0 frame gaps across all splits.
- Class `0` (background) never appears in `a3` label files; only `1` (`steel`) and `2` (`copper`) exist.
- Row order swaps between consecutive frames (`a3_train1_00001.txt` vs. `00002.txt`), confirming no persistent object IDs exist.
- `a4` contains no `labels/` directory in any split, matching `data/steelds/readme.md` (unlabeled).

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

## 5. Phased Execution Blueprint

### Phase 1: Environment & Scoring Prototype (Days 1–3)
- [x] `[Shared]` Verify `a3`/`a4` archives and visually confirm mask accuracy via [audit_and_render_steelds.py](file:///C:/Users/hifia/Projects/ScrapSeg/scripts/audit_and_render_steelds.py) and `scratch/a3_train_overlay.mp4`.
- [ ] `[Shared]` Define core dataclass contracts in `src/scrapseg/contracts.py` and configuration loader using `pathlib.Path`.
- [ ] `[Systems]` Implement deterministic replay clock and mock inference backend (`src/scrapseg/replay/`, `src/scrapseg/mock.py`).
- [ ] `[Systems]` Build minimal discrete-event crossing scorer and independent `CrossingTruth` ledger (`src/scrapseg/sim/`).
- [ ] `[Systems]` Write and pass the 5 frozen sanity tests (RFC 003 §7.2 & §13.7):
  1. Isolated copper diverted on time → 1 recovery.
  2. Delayed perfect prediction → 1 miss.
  3. Steel inside pulse footprint → purity drops.
  4. Split track → piece still counted once.
  5. Identical seed replay → identical event sequence.
- **Exit Criteria:** `pytest tests/test_sim_sanity.py` passes with 100% assertions green.

### Phase 2: Perception Baseline & Architecture A (Weeks 1–2)
- [ ] `[Systems]` Build SteelDS `a3` adapter (`src/scrapseg/data/steelds_adapter.py`):
  - Include **only** paired, labeled `a3` samples for training (never `a4`).
  - Discard any image without a matching label file **and** any label file without a matching image file; log all discarded paths in the manifest.
  - Remap classes `1 → 0 (steel)` and `2 → 1 (copper)`.
  - Clip all polygon coordinates to `[0.0, 1.0]` (handles the 69 out-of-bounds rows in `train`/`val`).
  - Emit a versioned manifest preserving sequence IDs (`a3_train1..5`, `a3_val`, `a3_test`) and discard counts.
- [ ] `[Systems]` Build independent offline crossing ledger for `a3/val` and `a3/test` using motion-assisted mask linking + manual review (never score against the runtime tracker's own IDs).
- [ ] `[Perception]` Run small overfit sanity check, then fine-tune pretrained `YOLO26n-seg` on `a3/train` on the RTX 5060 Laptop GPU; log VRAM and wall-clock latency.
- [ ] `[Shared]` Integrate real timed predictions into Architecture A: replay → bounded queue → inference worker → motion+IoU tracker → material policy → fixed EDF dispatch → watch-only event log.
- [ ] `[Perception]` Freeze model checkpoint and thresholds before scheduling experiments.
- **Exit Criteria:** End-to-end Architecture A replays one verified `a3/val` clip and assigns every crossing in the ledger a single outcome (hit, miss, abstain, or collateral).

### Phase 3: Architecture B — Evidence Policy & Compute Admission (Weeks 3–5)
- [ ] `[Perception]` Run development headroom diagnostic: compare earliest feasible decision vs. best feasible later observation (separate class vs. geometry gains).
- [ ] `[Perception]` Implement `ResourceSnapshot` profiling and compute admission gate (`src/scrapseg/runtime/admission.py`).
- [ ] `[Systems]` Implement 4 comparable refresh policies behind one interface (`src/scrapseg/policy/`):
  1. Every-frame (bounded FIFO, then latest-frame-wins).
  2. Tuned fixed stride with belt motion propagation.
  3. Uncertainty trigger + slack check + periodic discovery guard.
  4. Scene-aware expected-benefit policy (with and without blocking opportunity cost via paired branch replays).
- [ ] `[Shared]` Run controlled workload sweeps on the RTX 5060 host (nominal, near-saturation, overloaded, burst, stall).
- **Exit Criteria:** Reproducible CSV/JSON traces and recovery-vs-compute Pareto plots generated for all 4 policies on development runs.

### Phase 4: Held-Out Evaluation, Demo & Closure (Weeks 6–8)
- [ ] `[Shared]` Freeze configs, compute budgets, purity floor, and seeds. Note: `a4` is unlabeled and excluded from labeled test metrics; audit `a3` train/val/test sequences for any leakage.
- [ ] `[Shared]` Run final paired held-out evaluation; report raw crossing counts and distinct-piece counts (respecting `a3` test's 16 distinct copper pieces).
- [ ] `[Systems]` Report single first-failure attribution per missed target (discovery, association, classification/abstain, latency, actuator conflict, targeting error).
- [ ] `[Perception]` Compare box-center vs. interior-mask targeting on identical predictions.
- [ ] `[Shared]` Build side-by-side paired replay demo (uncertainty trigger vs. scene-aware policy) and finalize benchmark report with explicit limitations.
- **Exit Criteria:** Reproducible benchmark report and demo run from a single documented command; all results traceable to git commit, checkpoint hash, and config.

## 6. vNext Proposed Additions (Deferred Scope)
Keep these outside Phases 1–4 until baseline failure analysis justifies them:
- [ ] **Mixed-waste datasets** (from RFC 001): ZeroWaste, TACO, SortWaste, WS² adapters and taxonomy expansion.
- [ ] **Inference runtime optimization** (from RFC 001): ONNX Runtime, TensorRT, FP16/INT8 quantization, CUDA stream overlap.
- [ ] **YOLO26 head ablation** (from RFC 001/003): compare NMS default vs. `nms=False` one-to-one head at matched operating points.
- [ ] **Secondary attribute classifier & fusion** (from RFC 001): DINOv2 crop classifier, ROI feature reuse, cross-model fusion.
- [ ] **Robotics & middleware** (from RFC 001): homography calibration, ROS 2 adapter, arm vs. air-jet service comparison, Gazebo/Isaac Sim.
- [ ] **Scrap intake / yard discovery** (from RFC 003): lot/view records, Indian scrap processor interviews, field validation.
- [ ] **Advanced actuator scheduling** (from RFC 001): value-aware EDF alternatives (beyond fixed EDF).
