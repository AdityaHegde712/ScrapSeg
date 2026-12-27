## 7. Known Risks (see [RISKS.md](../docs/RISKS.md))
The primary experiment may end in a tie because the bench has slack everywhere the policies compete. Full evidence, sources and power estimates are in `docs/RISKS.md`.

| Risk | Rating | Mitigation |
|---|---|---|
| Compute is not scarce: YOLO26n-seg at 640 px likely uses ~1–3 ms of a 50 ms frame (est. 15–50x headroom); each piece is visible for ~25–45 frames | High | Measure full-path latency in week 1; make looks scarce via native-resolution tiles, 100 fps raw video, or a profiled edge-device service-time model |
| Steel vs copper is too easy in sparse `a3` (copper mask mAP50 94.76 in the SteelDS paper); hard cases (thin wire, insulated/mixed pieces, small pieces, clusters) are a minority or in unlabeled `a4` | Medium | Log per-track confidence and first-view-wrong/later-right counts; build a crossing ledger for `a4` val/test; copy-paste density sweeps |
| Novelty is thin as "refresh or not": close to Albireo, Chameleon/Reducto, Detect-or-Track; VARS covers value-aware sorting | Medium–High | Widen Evidence Policy actions per track (refresh, full-res recheck, human check station, simulated second sensor, let pass); score on physical deadlines and copper recovered by piece and by mass |
| Too few copper pieces: `a3` test has 16 pieces (a1/a2 are subsets, not new pieces); est. power for a +10 pt gain ~15% | High | Cross-fit val/test (32 pieces), add a1/a2 crossings as within-piece scenes, piece-level paired tests, fix the target effect size before running |

**Action:** move the Phase 3 headroom diagnostic into Phase 1 (week 1), since its result decides whether the mitigations above are needed.
