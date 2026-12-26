# Architecture Decision Records (ADRs) — ScrapSeg

# ADR-001: Primary Benchmark Domain — Steel vs. Copper on SteelDS

## Status
Accepted

## Context
- RFC 001 proposed general mixed waste using ZeroWaste, TACO, SortWaste, and WS².
- Reconciling incompatible taxonomies delays the core systems and scheduling experiments.
- RFC 003 proposed shredded steel vs. copper on SteelDS as one cohesive benchmark.

## Decision
- Use SteelDS `a3` (steel vs. copper) as the sole labeled benchmark for Phases 1–4.
- Treat `a4` as unlabeled (qualitative dense replay or SSL only).
- Defer mixed-waste datasets (ZeroWaste, TACO, SortWaste, WS²) to vNext.

## Consequences

### Positive
- Eliminates multi-dataset taxonomy friction before Phase 1.
- Provides controlled conveyor video, 20 fps frames, and polygon masks in one CC BY 4.0 release.

### Negative & Trade-Offs
- `a3` test contains only 16 distinct copper pieces (6.25% per piece).
- `a3` YOLO polygon rows lack persistent object IDs, requiring an offline crossing ledger for evaluation.
- Population-level claims require reporting raw counts and paired run differences.

## Discarded Alternatives
- **Mixed waste first (RFC 001)**: Rejected for v1 due to label incompatibility and missing temporal tracking IDs across mixed sources.

---

# ADR-002: Single Fixed Host for Latency & Compute Benchmarks

## Status
Accepted

## Context
- No edge hardware (e.g., Jetson) is available for the project.
- Comparing latencies across two contributors' different machines introduces confounding noise.
- Commercial vendor specs use custom sensors, ASICs, and closed pipelines.

## Decision
- Run all official benchmarks on one host: RTX 5060 Laptop GPU, 32 GB DDR5, Ryzen 9 8950HX.
- Compare scheduling policies against each other under identical compute budgets on this host.
- Use published industry specs only to sanity-check realistic deadline budgets.

## Consequences

### Positive
- Ensures apples-to-apples latency and recovery comparisons across policies.
- Removes cross-machine calibration overhead.

### Negative & Trade-Offs
- Results reflect desktop/laptop GPU behavior, not Jetson thermal or memory-bandwidth limits.

## Discarded Alternatives
- **Cross-machine benchmarking**: Rejected because hardware differences obscure policy differences.
- **Direct speed comparison to commercial sorters**: Rejected because vendor pipelines are not comparable.

---

# ADR-003: Fixed Actuator Scheduler & Hard Policy/Admission Boundary

## Status
Accepted

## Context
- Varying both perception timing and actuator scheduling confounds experimental attribution.
- Conditional compute needs a clean ownership split between two contributors.

## Decision
- Hold the actuator scheduler fixed at earliest-deadline-first (EDF) during all primary experiments.
- Split perception control into two interfaces: Evidence Policy (requests refreshes) and Compute Admission (accepts or rejects based on worker slack).

## Consequences

### Positive
- Isolates the impact of upstream inference scheduling on copper recovery.
- Lets both contributors develop and test against mocks independently.

### Negative & Trade-Offs
- Value-aware actuator scheduling is deferred to vNext.

## Discarded Alternatives
- **Joint perception + value-aware actuator optimization**: Rejected for v1 because it confounds attribution and duplicates prior work (VARS).

---

# ADR-004: Defer Yard Discovery & Commercial Field Track

## Status
Accepted

## Context
- RFC 003 proposed parallel interviews with Indian scrap processors and suppliers.
- Immediate team priority is the public-data conveyor systems and CV demonstrator.

## Decision
- Build Phases 1–4 solely on public online datasets (SteelDS).
- Defer scrap-yard interviews, lot records, and field validation to vNext.

## Consequences

### Positive
- Keeps engineering focused on shipping the reproducible benchmark and demo.

### Negative & Trade-Offs
- Makes no claims about Indian scrap-yard dispute economics or bulk-load grading.

## Discarded Alternatives
- **Immediate parallel yard discovery**: Rejected as out of scope for the current sprint.

---

# ADR-005: Reduced Full-Mode Git Workflow (`main` Only)

## Status
Accepted

## Context
- Full-mode Git workflow requires both `main` and `dev` branches.
- A two-contributor research repo benefits from feature branches and PRs without `dev` ceremony.

## Decision
- Use `main` as the single canonical branch (no `dev` branch).
- Create short-lived feature branches (`feat/*`, `fix/*`, `docs/*`) directly off `main`.
- Rebase onto `origin/main`, open PRs targeting `main`, and enforce conventional commits.
- The agent never executes local or remote merges.

## Consequences

### Positive
- Preserves PR review, clean linear history, and branch isolation with lower overhead.

### Negative & Trade-Offs
- No staging `dev` integration branch between feature PRs and `main`.

## Discarded Alternatives
- **Standard 3-tier Full Mode (`main` + `dev` + feature)**: Rejected as unnecessary overhead for this team size.
- **Quick Mode (direct commits to `main`)**: Rejected because two contributors need PR-based integration.
