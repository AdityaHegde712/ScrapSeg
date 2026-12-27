# RISKS: ScrapSeg plan stress test

> Companion to PLAN.md v0.2. Research review dated Dec 27, 2026. Ratings are judgement; figures marked as estimates are not measured.

## Verdict

As written, the core experiment is likely to end in a tie: all four refresh policies would recover about the same copper, because the test bench has slack in every dimension that the policies compete on. This is a problem with the test bench, not with the idea, and it can be fixed without throwing away Aditya’s pipeline.

Four things point to a tie:

| Risk | Rating | Why, in one line |
| --- | --- | --- |
| Compute is not scarce | High | At the baseline 640 px input, YOLO26n-seg on an RTX 5060 Laptop very likely uses a small fraction of a 50 ms frame budget, and each piece stays in view for roughly 25 to 40 frames. |
| Steel vs copper is too easy in a3 | Medium | Pieces sit at least 1 cm apart under lab lighting; the hard cases (thin wire, insulated or mixed pieces, small pieces, dense clusters) are a minority or sit in the unlabeled a4 subset. |
| Novelty is thin as framed | Medium to high | When-to-rerun-the-detector, deadline-driven perception and value-aware sorting under sensor uncertainty all have published work; the join of the three on a real conveyor dataset does not, as far as I found. |
| Too few copper pieces to tell policies apart | High | The a3 test split has 16 physical copper pieces (48 crossings over 3 runs). A rough simulation puts the power to detect a 5 to 10 point recovery gain at about 5 to 20%. |

The fixes that matter most, in order: run the headroom and confusion check in week 1; move the experiment to a regime where looks are genuinely scarce (native-resolution tiles, 100 fps, or an edge device budget) and scenes are dense (a4, copy-paste); widen the Evidence Policy from “refresh or not” to real evidence actions per track (look again at full resolution, send to a human check station, use a second sensor, let it pass); and pool evaluation pieces. The third fix is also where Himanshu’s agentic decision layer comes back, inside the existing Evidence Policy and Compute Admission boundary.

Ratings are my judgement from the evidence below. Figures marked as estimates are not measured.

## Risk 1: compute is not scarce (rating: high)

At the input size the SteelDS baselines use, the nano model has roughly 15 to 50 times more GPU time than a 20 fps stream needs, so a refresh policy has little to save. Scarcity becomes real only at native resolution, at 100 fps with heavier input, or on an edge-class device.

What is measured:

- YOLO26n-seg at 640 px runs in 0.506 ms with TensorRT FP16 on an RTX PRO 6000; detection-only YOLO26n runs in 0.447 ms ([Ultralytics YOLO26 docs](https://docs.ultralytics.com/models/yolo26/)).
- YOLO26n at 640 px runs in 3.80 to 4.57 ms with TensorRT FP16, and 15.6 to 23.1 ms in PyTorch, on a Jetson Orin Nano Super ([Ultralytics Jetson guide](https://docs.ultralytics.com/guides/nvidia-jetson)).
- The RTX 5060 Laptop has 3,328 CUDA cores, 8 GB GDDR7, 572 INT8 TOPS and 45 to 100 W TGP ([Notebookcheck](https://www.notebookcheck.net/Nvidia-GeForce-RTX-5060-Laptop-Benchmarks-and-Specs.934941.0.html)), between those two devices.
- The SteelDS baselines train and evaluate at imgsz 640 ([SteelDS\_Baseline code](https://github.com/MelanieNeubauer/SteelDS_Baseline)); frames are 3680 x 2160 at 0.026 cm per pixel ([SteelDS paper](https://arxiv.org/pdf/2605.26682)).
- The same Leoben group already runs YOLO copper ejection in industry: about 5 ms per image for YOLOv8n and about 75 FPS with TensorRT on a Jetson Orin, on a 0.8 m/s belt ([Koinig et al. 2026, Processes](https://mdpi-res.com/d_attachment/processes/processes-14-00746/article_deploy/processes-14-00746.pdf)).

What that implies (estimates, not measured on the RTX 5060 Laptop):

| Regime | Frame budget | Model time per frame (estimate) | Headroom |
| --- | --- | --- | --- |
| 640 px, 20 fps, TensorRT FP16 | 50 ms | about 1 to 3 ms | about 15 to 50x |
| 640 px, 20 fps, PyTorch eager | 50 ms | about 5 to 15 ms | about 3 to 10x |
| 640 px, 100 fps raw video, TensorRT | 10 ms | about 1 to 3 ms | about 3 to 10x |
| Native resolution in 640 px tiles (about 40 tiles), 20 fps | 50 ms | about 40 to 120 ms | none: scarce |
| Jetson Orin Nano Super, 640 px, 20 fps | 50 ms | about 4 to 5 ms | about 10x |
| Jetson Orin Nano Super, native tiles, 20 fps | 50 ms | about 150 to 200 ms | none: scarce |

The second problem is views. The image covers about 96 x 56 cm of belt (derived from 0.026 cm per pixel). At 0.4 to 0.5 m/s, a piece stays in view for about 1.1 to 2.4 s, or about 25 to 45 frames at 20 fps, depending on which image axis runs along the belt. Even a stride of 5 gives each piece 5 or more looks before it leaves, so a fixed-stride baseline will rarely miss a piece for lack of a look.

Why native resolution is the honest way to make compute scarce: at 640 px, one pixel covers about 1.5 mm of belt, so a thin copper wire is one pixel wide, and the paper reports that very small pieces approach the resolution limit ([SteelDS paper](https://arxiv.org/pdf/2605.26682)). Choosing which regions get full-resolution tiles is a real budget with a physical reason, not a cap set by hand.

One thing to measure, not assume: decoding and resizing a 3680 x 2160 frame on the CPU may cost more than the nano model itself. The headroom check should time the whole path from frame arrival to mask.

## Risk 2: steel vs copper is too easy in a3 (rating: medium)

Copper is usually easy to recognise in SteelDS a3, so uncertainty-triggered and scene-aware policies may rarely fire. But the dataset does contain hard cases, and they are exactly the ones a smarter policy should help with, so this risk is about where the experiment points, not a dead end.

Evidence that it is easy:

- In a3, pieces are spaced at least 1 cm apart under controlled lab conditions; dense clusters with occlusion are only in a4, which is unlabeled ([SteelDS paper](https://arxiv.org/pdf/2605.26682)).
- Mask R-CNN on a3 reaches copper mask mAP50 of 94.76 and mAP50-95 of 91.15, against 98.62 and 92.72 for steel ([SteelDS paper](https://arxiv.org/pdf/2605.26682), Table 8).
- Box mAP50-95 for copper, averaged over all baselines, is 84.77 on a3; mask mAP50-95 is 75.53 ([SteelDS paper](https://arxiv.org/pdf/2605.26682), Table 6). Detection works; precise outlines are what is hard.
- On real post-shredder scrap, a pruned YOLOv8n identified 89% of copper particles and 86% of iron particles correctly on an independent test set ([Koinig et al. 2025, Cleaner Engineering and Technology](https://pure.unileoben.ac.at/en/publications/detection-of-copper-containing-scrap-in-a-post-shredder-fraction-/)), and an industrial trial reached 99.9 wt.% iron-fraction purity ([Koinig et al. 2026, Processes](https://mdpi-res.com/d_attachment/processes/processes-14-00746/article_deploy/processes-14-00746.pdf)).

Evidence that hard cases exist:

- The paper names specular copper, thin multidirectional wire, plastic-insulated copper, mixed pieces (steel pins in copper nets, copper wire inside steel) and copper on the hidden underside as failure modes ([SteelDS paper](https://arxiv.org/pdf/2605.26682)).
- Small pieces are weak: YOLO26n mask mAP for medium objects on a3 is 38.19, against 76.20 for large ones (Table 8; the table is partly garbled in the text I read, so treat these as approximate).
- On weathered industrial scrap, a model trained without rusty particles called up to 26% of iron particles copper ([Koinig et al. 2026](https://mdpi-res.com/d_attachment/processes/processes-14-00746/article_deploy/processes-14-00746.pdf)). SteelDS steel shows reddish oxidation, but the paper does not report it as a failure mode.

What is unknown: the paper reports no steel-copper confusion matrix and no per-class recall, so nobody yet knows how often a track’s class is genuinely uncertain.

Mass matters here. Copper groups total 15.0 kg for 17 large pieces, 8.5 kg for 47 medium and 1.0 kg for 37 small ([SteelDS paper](https://arxiv.org/pdf/2605.26682)), so a large piece weighs roughly 30 times a small one (derived). Recovery counted by mass will be dominated by large, easy pieces; recovery counted by piece will expose the hard small ones. The plan should report both.

## Risk 3: novelty is thin as framed (rating: medium to high)

Each ingredient of the plan has published work behind it. Deciding when to rerun a detector is a mature video-analytics topic, deadline-driven perception exists for autonomous driving, and value-aware sorting under sensor uncertainty was published in 2026. What I did not find is the join: per-track evidence decisions under a compute budget, scored by physical ejection deadlines and copper actually recovered, on a public conveyor dataset.

| Area | Closest work | What it already covers | What it leaves open for ScrapSeg |
| --- | --- | --- | --- |
| When to run the detector | [Detect or Track (Luo et al., AAAI 2019)](https://www.microsoft.com/en-us/research/wp-content/uploads/2019/02/AAAI-LuoH.pdf) | A learned scheduler picks detect or track per frame; about 54 fps at mAP near a slow tracker | Scored on mAP, no deadlines or physical outcome |
| Uncertainty-triggered refresh | [Albireo (arXiv 2609.29648, 2026)](https://arxiv.org/abs/2609.29648) | Runs the detector only when Kalman-filter uncertainty passes a threshold; AP50 within 1.2 points, 12 to 18% less energy on Jetson | This is close to plan policy 3. Energy and AP, not deadlines or recovery |
| Content-aware configuration | [Chameleon (Jiang et al., SIGCOMM)](https://www.microsoft.com/en-us/research/?p=486414); [Reducto (Li et al., SIGCOMM 2020)](https://www.cs.princeton.edu/~ravian/publications/reducto_sigcomm20.pdf) | Pick resolution and frame rate from scene content; filter 51 to 97% of frames at a 90% accuracy target | Close to plan policy 4 in spirit. Query accuracy, not actuation |
| Latency-aware evaluation | [Towards Streaming Perception (Li, Wang, Ramanan, ECCV 2020)](https://arxiv.org/abs/2005.10420v2); [Chanakya (Ghosh et al., NeurIPS 2023)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/ae2d574d2c309f3a45880e4460efd176-Abstract.html) | Accuracy judged at the moment the world has moved on; learned runtime choices from scene and system load | Abstract streaming accuracy; no physical deadline or object that must be acted on |
| Deadline-driven perception | [D3 (EuroSys 2022)](https://par.nsf.gov/biblio/10325774-d3-dynamic-deadline-driven-approach-building-autonomous-vehicles) | Dynamic deadlines managed centrally; 68% fewer collisions in simulation | Driving, not sorting; no per-object evidence choice |
| Value-aware sorting | [VARS (Kokkalis et al., Autonomous Robots 2026)](https://scholarbro.com/p/496975-vars-value-aware-robotic-sorting-of-waste-streams-via-orienteering-wi) | Picks to maximise recovered value and purity, models sensor uncertainty, time windows, discrete-event simulation plus a Delta robot | Takes perception as given; does not decide when or how to look |
| Active perception on a conveyor | [Mezei et al., Sensors 2020](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7249059/) | POMDP chooses “observe again from another viewpoint” vs “decide class”, with an information-gain reward | One object at a time, robot-arm viewpoints, no compute budget, no real scrap |
| Learning to defer | [Mozannar and Sontag, ICML 2020](https://proceedings.mlr.press/v119/mozannar20b.html) | Classifier plus rejector that hands cases to a human expert, cost-sensitive | Static images; no deadlines, capacity or physical flow |
| Human knowledge in sorting | [Borges et al., SSRN 2026](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7103023) | Operator knowledge as a prior over robot picks; 5 to 7 times fewer decisions needing correction (synthetic) | Simulation only; no perception budget |
| Verify before acting in waste sorting | Touch to Trust (arXiv 2612.27750, Dec 2026) | Checks vision-language claims by touch before acting in glovebox sorting (title only; I could not open the paper) | Unverified: read before citing |

Where a contribution could be genuinely new (judgement):

1. **Evidence decisions tied to physical deadlines.** Each track has a last useful moment set by the ejector position. A decision is worth something only if its evidence arrives before that moment. None of the work above scores perception this way on a sorting line.
2. **More than one kind of evidence.** Refresh the frame, recheck one track at full resolution, send it to a downstream human check, or use a slower second sensor, each with its own cost, latency and capacity. This is active feature acquisition and learning to defer, but with shared capacity and deadlines.
3. **Scored on physical outcome.** Copper recovered by piece and by mass, and purity at the ejector, against compute and human time spent.

If the paper keeps only “refresh or not” and scores policies on recovery at a budget, reviewers can fairly say it is Albireo or Chameleon on a new dataset. Leading with points 1 to 3 is what makes it a sorting paper.

## Risk 4: too few copper pieces to tell policies apart (rating: high)

The a3 test split has 16 physical copper pieces, each passing once per run over 3 runs, so 48 copper crossings; one piece is 6.25% of the copper. Crossings of the same piece are not independent, so the honest sample size is close to 16, and a 5 to 10 point difference between policies will usually not be distinguishable from chance.

The split facts: a3 test has 3 runs, 75 steel and 16 copper pieces; val has the same counts with different pieces; train has 5 runs, 246 steel and 69 copper. Pieces are never shared between splits, and each run passes the full set once ([SteelDS paper](https://arxiv.org/pdf/2605.26682), Table 3).

**a1 and a2 do not add new copper pieces.** The subsets are cumulative: a2 holds all of a1’s pieces plus more, and a3 holds all of a2’s. So a1 test (3 copper) and a2 test (10 copper) are the same physical pieces as part of a3 test. They add about 39 extra copper crossings in sparser scenes (3 x 3 + 3 x 10, derived), not new pieces. a5 is a test-only recording of all 101 copper pieces, including training pieces, and the dataset readme lists a5 as unlabeled.

A rough simulation (mine, illustrative): paired policies, a random difficulty per piece, recovery 80 to 90% for the weaker policy, piece-level sign-flip test at 5%.

| Copper pieces x runs | Base recovery | True gain | Power (approx.) |
| --- | --- | --- | --- |
| 16 x 3 (a3 test as planned) | 80% | +5 points | about 4% |
| 16 x 3 | 80% | +10 points | about 15% |
| 32 x 3 (val and test cross-fitted) | 80% | +10 points | about 43% |
| 32 x 3 | 90% | +5 points | about 22% |
| 101 x 3 (all pieces, if labeled crossings existed) | 80% | +10 points | about 92% |

The model behind these numbers is simple and the exact values will move with its assumptions; the direction will not. Two cheap moves help: tune policy thresholds on val and test on test, then swap (cross-fitting), which doubles the distinct pieces to 32; and add the a1, a2 and a4 crossings of the same pieces as extra scenes, reported as a within-piece result. Beyond that, more pieces need either new recordings or synthetic copy-paste scenes.

## Ranked fixes

The first fix decides which of the others are needed; the fourth is what brings back Himanshu’s agentic layer without touching Aditya’s training or compute admission.

| Rank | Fix | What changes | Payoff | Effort | Owner |
| --- | --- | --- | --- | --- | --- |
| 1 | Run the headroom and confusion check in week 1, not week 3 | Train YOLO26n-seg at 640 px with the SteelDS baseline recipe; time the whole path per frame; log per-track class confidence; count crossings wrong at the first view but right at a later one | Decides whether risks 1 and 2 hold before anything is built | 2 to 3 days | Aditya, with Himanshu’s replay |
| 2 | Make looks genuinely scarce | Native-resolution tiles (budget in tiles per second), or the 100 fps raw video, or a profiled edge-device service-time model in Compute Admission | Removes the “artificial cap” objection; ties the budget to small copper | 1 to 2 weeks | Aditya (runtime), Himanshu (replay) |
| 3 | Make scenes hard | Build the crossing ledger for a4 val and test (class and crossing time per piece only, no masks); add copy-paste density sweeps from a3 instances | Puts the experiment where occlusion and crowding make decisions matter | 1 to 2 weeks | Himanshu |
| 4 | Widen the Evidence Policy’s actions per track | Refresh frame; recheck one track at full resolution; send to a downstream human check station; use a simulated second sensor; let pass | Restores the agentic decision layer and is the most defensible novelty | 2 to 3 weeks | Himanshu |
| 5 | Fix the statistics | Cross-fit val and test (32 pieces); add a1 and a2 crossings; piece-level paired tests; fix the effect size worth reporting before running | Turns a likely null into an interpretable result | 2 days | Shared |
| 6 | Lead with physical outcomes | Report copper recovered by piece and by mass, purity at the ejector, and compute and human time spent; position against D3, streaming perception and VARS | Makes the paper a sorting paper, not a scheduling paper | Writing only | Shared |

How fix 4 fits the existing boundary. The Evidence Policy already proposes a request with a reason, affected tracks, latest useful completion and a fallback; Compute Admission already accepts or rejects using profiled service times (PLAN.md, section 3). Each new action is just another request type with its own cost and capacity:

- **Refresh frame:** today’s request; costs one inference.
- **Recheck one track at full resolution:** crop the track’s region from the native frame; costs one tile; answers thin wire and small pieces.
- **Send to human check:** a downstream station with limited capacity per minute and a fixed delay; costs human time; answers mixed and insulated pieces.
- **Second sensor:** an XRF-style check with slot capacity, latency and an error rate taken from published vendor or paper figures; costs belt position; answers copper inside steel.
- **Let pass:** no cost now; the piece’s value is lost or its contamination accepted.

The agent’s job is then the one Himanshu wanted: for each track, before its deadline, pick the cheapest evidence that is likely to change the eject decision. The baselines stay the four plan policies plus an oracle, so the comparison is still clean. The simulated human and sensor are assumptions and must be stated as such; their numbers should come from cited sources and be swept, not fixed.

## Sources and what is unverified

Sources opened for this review, December 27, 2026:

- [ScrapSeg PR 1](https://github.com/AdityaHegde712/ScrapSeg/pull/1): PLAN.md v0.2, DECISIONS.md ADR-001 to 005, data readme
- [SteelDS paper (Neubauer et al., arXiv 2605.26682)](https://arxiv.org/pdf/2605.26682) and [SteelDS\_Baseline code](https://github.com/MelanieNeubauer/SteelDS_Baseline)
- [Ultralytics YOLO26 docs](https://docs.ultralytics.com/models/yolo26/), [Ultralytics Jetson guide](https://docs.ultralytics.com/guides/nvidia-jetson), [Notebookcheck RTX 5060 Laptop](https://www.notebookcheck.net/Nvidia-GeForce-RTX-5060-Laptop-Benchmarks-and-Specs.934941.0.html)
- [Koinig et al. 2025, copper detection in post-shredder scrap](https://pure.unileoben.ac.at/en/publications/detection-of-copper-containing-scrap-in-a-post-shredder-fraction-/); [Koinig et al. 2026, YOLO copper ejection in corroded scrap](https://mdpi-res.com/d_attachment/processes/processes-14-00746/article_deploy/processes-14-00746.pdf)
- [Jurtsch et al. 2024, Waste Management](https://www.sciencedirect.com/science/article/pii/S0956053X24004495): RGB detection of cartridge shells in copper scrap at 2.5 m/s, 98.03% accuracy
- Prior-work papers as linked in the Risk 3 table

Not verified:

- RTX 5060 Laptop latency for YOLO26n-seg: estimated from the RTX PRO 6000 and Jetson figures, not measured. Fix 1 measures it.
- Which image axis runs along the belt, so views per piece are a range (about 25 to 45 at 20 fps).
- SteelDS Table 8 values for small and medium objects: the table is partly garbled in the text I read.
- Touch to Trust (arXiv 2612.27750): title only; the paper page was rate-limited both times I tried.
- Power figures: from my own simulation with assumed piece difficulty and noise; illustrative only.
- The steel-copper confusion rate on a3: not published anywhere I found.
