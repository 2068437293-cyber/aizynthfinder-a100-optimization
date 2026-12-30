# AiZynthFinder Throughput Optimization (v1–v5)

A five-round optimization study of [AiZynthFinder](https://github.com/MolecularAI/aizynthfinder)
4.4.1 retrosynthesis search, taking end-to-end throughput from a serial baseline of
**0.075 molecules/s to 2.50 molecules/s (33.4×)** on the same 100 target molecules,
with no loss in solve quality: **44/100 solved** before and after, at an identical
search budget.

The headline result is not a model change. Profiling showed the neural networks
account for only 4–6% of runtime; the real cost sits in CPU-side RDKit template
application and Python object construction inside the MCTS loop. Every round below
therefore targets repeated work — parallelizing across molecules, removing pandas
from the hot path, and caching exact-match results — and each change is reported
with its own ablation so the gain can be attributed, not just claimed.

Two later rounds are included for honesty rather than marketing: a template-pruning
experiment that trades quality for speed (v4, reported separately and never merged
into the main comparison), and a Cython rewrite pilot that produced no measurable
gain (v5).

## Results at a glance

All numbers are end-to-end (E2E), including preload, on the fixed benchmark
described below. Speedup is relative to the same-machine serial baseline (A0).

| Version | What changed | E2E (s) | Throughput (mol/s) | Speedup vs A0 | Solved |
|---|---|---:|---:|---:|---:|
| A0 (baseline) | Serial, stock AiZynthFinder | 1336.3 | 0.0748 | 1.0× | 44/100 |
| v1 | 11-worker parallelism + de-pandas hot path + exact-match caches | 88.8 | 1.13 | 15.0× | 44/100 |
| v2 | Early apply cache, object/inference caches, warm stock cache, 12 workers | 41.6 | 2.40 | 32.1× | 44/100 |
| v3 | TreeMolecule template cloning + stock pickle cache | 40.0 | 2.50 | **33.4×** | 44/100 |
| v4 ⚠️ | Template pruning (top-K 50→20) — quality trade-off, see below | 34.7 | 2.89 | 38.6× | 44/100* |
| v5 | Cython rewrite of the hottest block — no measurable gain | 39.9 | 2.50 | 33.5× | 44/100 |

\* v4 keeps the solved *count* at K=20 but changes *which* molecules are solved
(96/100 per-molecule agreement). It is a speed/quality trade-off arm and is not
part of the clean 33.4× result.

For reference, an earlier historical run of the same benchmark measured
12.975 s/molecule (0.0771 molecules/s); the same-machine A0 baseline used for all
speedups here is 0.0748 molecules/s.

## Benchmark definition

Fixed across every arm in every round — nothing below was relaxed to buy speed:

- **Targets:** first 100 molecules of PaRoutes 2.0 `targets_n1`
  (targets file sha256 `94bb1911…c22d`)
- **Models:** USPTO expansion + filter policies
- **Stock:** ZINC stock (17.4M InChIKeys)
- **Search:** `iteration_limit=100`, `time_limit=120s`, `max_transforms=6`,
  `cutoff_number=50`, `filter_cutoff=0.05`
- **Seeds:** `20261229 + index` per molecule
- **Budget check:** every arm ran `iterations_total = 10000` (100 molecules × 100
  iterations); iterations were never cut
- **Inference:** ONNX Runtime, CPU provider, `OMP_NUM_THREADS=1` in parallel arms

Because the stock is ZINC rather than the PaRoutes n1 stock, the 44% solve rate is
**not directly comparable** to official PaRoutes numbers. Analysis of the 56
unsolved targets showed 49 of them had a top route missing only a single precursor
from ZINC stock — the solve rate is mostly bounded by the stock definition, not by
search failure.

## Environment

| Item | Detail |
|---|---|
| Cloud GPU instance | Matpool (矩池云), NVIDIA A100-PCIE-40GB, 40 GiB VRAM |
| CPU | Intel Xeon Gold 6248R @ 3.00 GHz, container limited to 12 cores |
| Memory | 90 GiB |
| OS / image | Ubuntu 22.04, PyTorch 2.6.0 image |
| Python | 3.11.4 |
| Key packages | aizynthfinder 4.4.1, onnxruntime-gpu 1.26.0, rdkit 2023.9.6, numpy 1.26.4, pandas 2.3.3 |

Note on the GPU: in v1–v5 the ONNX models ran on the CPU provider and GPU
utilization stayed at 0% throughout. That is the point of the study — the
bottleneck was never the neural network. Resource sampling (1 s interval) for the
v3 full arm: CPU mean 80.4% / max 100% (12-core container basis), memory max
11.7 GiB, GPU 0% / 0 MiB.

## How each version got its gain

### v1 — Parallelize, de-pandas, cache exact repeats (15.0×)

Profiling the serial baseline showed RDKit template application dominating, with
the same template repeatedly applied to the same molecule across MCTS iterations.

| Change | Effect |
|---|---|
| Cross-molecule parallelism, 11 workers (fork + copy-on-write, dynamic dispatch, 1 thread each) | 11.1× on its own; per-molecule latency also fell 13.25s → 11.17s because the baseline's thread contention disappeared |
| `fast_actions`: remove pandas from the action-building hot path | 120.7s → 97.5s in parallel (1.24×); 1.18× serially |
| Persistent cross-target expansion cache | No measurable E2E gain — it only skips NN prediction (4–6% of runtime) while fingerprinting remains |
| RDKit template-apply exact cache (key = template SMARTS + mapped molecule SMILES) | 97.5s → 88.8s (1.10×), 77.8% hit rate |

Combined: **88.8s, 1.13 molecules/s, 15.0×**, solved 44/100, Top-1 score within
0.001 of baseline.

### v2 — Cache earlier, construct less (32.1×)

Re-profiling the v1 combination found the cache was buried too deep: the underlying
reaction call was mostly cache hits, yet the reaction and product-wrapper objects
were still rebuilt on every one of ~50k calls in a 5-molecule profile.

| Change | Effect |
|---|---|
| Early apply cache (hit skips reaction + wrapper reconstruction entirely) | 88.8s → 67.1s, 77.7% hit rate |
| Reaction/wrapper reuse on the miss path + global InChIKey/fingerprint caches + metadata handling | 67.1s → 56.3s |
| 12 workers (full container cores) | 56.3s → 53.2s |
| Lazy metadata, exact filter-feasibility cache (72.8% hit), deterministic top-50 cutoff selection, warm stock text cache | search 40.9s → 34.2s; warm E2E 41.6s |

Combined: **41.6s, 2.40 molecules/s, 32.1× vs A0 (2.13× vs v1)**, solved 44/100.
A length-based scheduling variant gave no gain over dynamic dispatch and was
dropped. Cold-start (first stock-cache build) E2E was 51.1s; the warm-cache number
is the one reported, with the cache verified set-equal to the source stock.

### v3 — Small, real, and close to the ceiling (33.4×)

| Change | Effect |
|---|---|
| TreeMolecule template cloning (cache sanitized template per reactant SMILES, clone per instance; mapping callback and semantics unchanged) | search 34.07s → 33.24s, 72.1% template hit rate |
| Lazy metadata (shared base dict, copy on materialization) | No measurable gain — dict copying was already cheap |
| Stock pickle cache (set equality verified) | preload −0.8s vs text cache |

Combined: **40.0s, 2.50 molecules/s, 33.4×**, solved 44/100, Top-1 within 0.004
of baseline. The v2 combination was already near the practical ceiling of this
architecture (12 CPU cores, exact-match caching, zero quality loss); v3's gains are
real but small, and a rerun (41.1s) sits within run-to-run noise. Single-request
latency averaged ~3.7–3.9s per molecule under 12-way parallelism, reported
separately from the 0.40 s/molecule amortized throughput.

Remaining hotspots at this point: template-apply cache misses (~82k), ONNX CPU
prediction, and MCTS Python object overhead.

### v4 — Template pruning: a trade-off arm, kept separate ⚠️

This round asks what speed is available if quality is allowed to move. The rule is
cheap and uses existing scores: after the expansion model ranks templates, keep
only the top-K (baseline K=50) for reaction application and MCTS expansion.

| Arm | E2E (s) | Throughput (mol/s) | Speedup | Solved | Per-molecule agreement vs v3 |
|---|---:|---:|---:|---:|---:|
| K=50 (no pruning) | 40.0 | 2.50 | 33.4× | 44 | — |
| K=30 | 37.2 | 2.69 | 35.9× | 43 | 97/100 |
| K=20 | 34.7 | 2.89 | 38.6× | 44 | 96/100 |
| K=10 | 29.7 | 3.37 | 45.0× | 37 | 91/100 |

K=20 is the knee of the curve: solved count holds at 44, but the composition
changes (two molecules lost, two gained) — equal count is not equal quality. K=10
clearly damages quality (−7 solved). Pruning is therefore **not** recommended as
the headline result; it is documented here as a measured speed/quality curve for
anyone whose application can accept ~4% of results changing in exchange for ~15%
speed at K=20.

### v5 — Cython pilot: a negative result, reported as such

The hottest self-written code (`get_actions`, lazy-metadata length, reaction
construction — ~306k constructions in profile) was rewritten in Cython 3.3.2 with
identical semantics.

Result: **39.9s, 2.50 molecules/s, 33.5×**, solved 44/100, agreement 98–99/100 —
quality unchanged, speed gain indistinguishable from noise. The loop body is
fundamentally Python object construction plus RDKit calls; compiling the loop
skeleton does not remove the construction itself, and serial profile time is
further diluted across 12 workers. Conclusion: single-block native rewriting is
not a lever here; further gains would require moving the search core and object
model out of Python wholesale, which is a different scale of engineering.

## Quality criteria

Speed was only accepted if all of the following held, per arm:

1. **Same budget:** `iterations_total = 10000`, identical search parameters, seeds,
   models, stock, and target set.
2. **Solved count:** 44/100, allowing the observed ±1 process-level
   non-determinism (the same seed occasionally flips one molecule between runs;
   this was verified to exist even in the pure-parallelism arm, so 44–45 is the
   noise band, not a quality change).
3. **Top-1 score:** mean within ~0.004 of the A0 baseline (0.8596).
4. **Per-molecule agreement:** solved/unsolved status matched A0 on 99–100 of 100
   molecules in the clean arms.
5. **Latency vs throughput:** single-molecule wall-clock latency and amortized
   parallel throughput are reported separately, never conflated.

## Reproducing

1. Install AiZynthFinder 4.4.1 with the USPTO expansion/filter models and ZINC
   stock from the project's official downloads.
2. Prepare the target list (PaRoutes 2.0 `targets_n1`, first 100) and fix the
   search configuration exactly as in *Benchmark definition* above.
3. Run the serial baseline first and confirm ~0.075 molecules/s and 44/100 solved
   on comparable hardware; absolute times will vary with CPU, so compare ratios
   and quality, not raw seconds.
4. Apply the rounds in order — parallelism and exact-match caching (v1), early
   caching and warm stock (v2), template cloning (v3) — re-running the full
   100-molecule benchmark and the quality criteria after each step.
5. Treat v4 pruning as an opt-in trade-off only, and expect v5-style single-block
   native rewrites to be neutral.

Warm-cache numbers assume the stock cache already exists; budget one cold run
(~10s extra preload at v2 scale) to build it.

## Caveats

- Results are for 100 molecules on one 12-core container; larger target sets
  amortize preload better but may shift cache hit rates.
- The 44% solve rate reflects the ZINC stock definition and is not comparable to
  official PaRoutes figures.
- Solved counts carry ±1 run-to-run non-determinism at fixed seed; conclusions
  above rely on agreement rates and Top-1 scores, not single-run counts.
- v4 numbers must not be quoted as zero-loss speedups.

## References & license

- AiZynthFinder: MolecularAI — <https://github.com/MolecularAI/aizynthfinder>
  (see upstream repository for its license; model and stock downloads are subject
  to their own terms)
- PaRoutes benchmark data via Zenodo (record 7341155); USPTO models via Zenodo
  (record 7797465)

This write-up documents an independent optimization study; it is not affiliated
with the AiZynthFinder project. Please respect the upstream license and data terms
when reusing code, models, or benchmark data.
