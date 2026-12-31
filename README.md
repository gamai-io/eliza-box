# ELIZA-BOX: Deterministic Oracle Boxes, Looped Depth, and Sleep Consolidation for Small Language Models

[![Paper PDF](https://img.shields.io/badge/paper-PDF-red)](paper/ELIZA_BOX_REPORT.pdf)
[![License: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue)](LICENSE)
[![License: CC BY 4.0](https://img.shields.io/badge/report-CC%20BY%204.0-lightgrey)](paper/ELIZA_BOX_REPORT.md)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25799763.svg)](https://doi.org/10.5281/zenodo.25799763)

**v1.1.0 version DOI:** [10.5281/zenodo.25839404](https://doi.org/10.5281/zenodo.25839404) · **Release:** [v1.1.0](https://github.com/gamai-io/eliza-box/releases/tag/v1.1.0)

Technical report + reproducible prototypes + raw results for making very small language models (8M–1B) disproportionately
useful by combining **deterministic external computation** with **looped depth** and **sleep-style consolidation**.

**Article:** [https://dev.to/renatoschustdot/eliza-box-deterministic-oracle-boxes-looped-depth-and-sleep-consolidation-for-small-language-k0n](https://dev.to/renatoschustdot/eliza-box-deterministic-oracle-boxes-looped-depth-and-sleep-consolidation-for-small-language-k0n) · **Paper:** [`paper/ELIZA_BOX_REPORT.pdf`](paper/ELIZA_BOX_REPORT.pdf) (9 pages) · [`paper/ELIZA_BOX_REPORT.md`](paper/ELIZA_BOX_REPORT.md) · **Zenodo DOI:** [10.5281/zenodo.25799763](https://doi.org/10.5281/zenodo.25799763)

## What is in this repository

- **`paper/`** — technical report (PDF + Markdown): evidence, negative results, limitations, references
- **`oracle/`** — deterministic ELIZA-BOX prototype: 12-rule Bosnian ELIZA YAML, normalizer, exact solvers (PDV 17%, percentages, units, dates, arithmetic), extractive citation QA, tool-name extractor, 230 frozen synthetic eval cases and per-item trace hashes
- **`loop/`** — matched-compute sweep scripts and raw results (`loop/results/summary.json`, per-run `eval_passes.json`), sleep/consolidation pilot scripts and metrics
- **`circuit/`** — 808-parameter exact 3-bit adder MLP demo (64/64 fp32 and int8)
- **`docs/qwenpu_vs_eliza_box.md`** — comparison with QwenPU weight-embedded RISC-V circuits

## Key results (all measured in this project)

### Looped vs thin matched-compute sweep (Bosnian BPE-4096, 33.5M tokens/run, 3 seeds)
| Arm | Block apps/token | Best dev loss (pass) | PPL |
|---|---:|---:|---:|
| `fixed3` (looped, equal compute) | 12 | **3.7761 (3)** | 43.65 |
| `thin` (12 blocks, equal compute) | 12 | 3.8447 (1) | 46.74 |
| `rand3` (2–4 passes + loss-all) | 12 | 3.8336 (3) | 46.23 |
| `fixed4` (looped, 1.33× compute) | 16 | **3.7569 (4)** | 42.82 |
| `rand4` (2–6 passes + loss-all) | 16 | 3.8229 (3) | 45.74 |

Looped beats thin by 0.0686 nats at equal compute; passes 5–8 degrade after fixed-depth training; random K + per-pass loss
flattens pass-response at the cost of peak.

### Sleep/consolidation pilot (old = Bosnian/wiki, new = code)
| Arm | Δ old loss | Δ new loss |
|---|---:|---:|
| `naive` (new domain CE only) | +1.4585 | −0.0091 |
| `replay` (old CE) | −0.5491 | +0.1037 |
| `sleep_kl` (frozen teacher KL) | **+0.0100** | +0.0464 |
| `sleep_prio` (hard-window KL) | +0.0250 | +0.0480 |

Frozen-teacher KL retains the old domain nearly exactly while allowing adaptation.

### Deterministic oracle prototype (230 frozen synthetic cases)
| Set | Metric | Result |
|---|---|---:|
| `bs_exact` (80) | exact match | 80/80 = 100% |
| `bs_script` (40) | acceptable ELIZA label | 40/40 = 100% |
| `bs_toolcall` (50) | tool-name extraction | 50/50 = 100% |
| `bs_techqa` (60) | extractive exact / citation recall | 60/60 / 60/60 |

**Caveats:** sets are small/synthetic, ELIZA rules were tuned on the same 40 items after a first 34/40 run; results prove
exactness/traceability of the oracle layer, not general-world accuracy. A held-out human-written split is required.

### Circuit-in-weights illustration
808-parameter MLP computes 3-bit addition mod 8: **64/64 exact in fp32 and after int8 weight quantization**.

## Quickstart

```bash
# deterministic oracle (Python 3 + PyYAML; no GPU)
cd oracle && python3 oracle_box.py

# neural circuit demo (needs PyTorch, CPU)
cd circuit && python3 neural_circuit_demo.py
```

The loop scripts require the external [Schleife](https://github.com/Me-Daniel/Schleife) implementation on `PYTHONPATH`
(`SCHLEIFE_PATH`) and the data packs described in the report; raw results are included so every number can be checked
without retraining.

## What this does not claim

No 8M–1B model from scratch equals a 9B general model; no peer-reviewed validation; loop and sleep experiments are small-scale
(33.5M tokens/run, 512 sleep steps, one dominant dataset/domain); several 2026 literature references are unreplicated preprints.
See Section 5 of the report.

## Licenses and citation

Code: Apache-2.0 (`LICENSE`). Report/paper: CC BY 4.0. If you cite this work, use `CITATION.cff` or the BibTeX below
(Zenodo DOI added after deposit):

```bibtex
@misc{elizabox2026,
  title = {ELIZA-BOX: Deterministic Oracle Boxes, Looped Depth, and Sleep Consolidation for Small Language Models},
  author = {\v{S}uster, Renato},
  year = {2026},
  note = {Technical report v1.0.0, GAMA TRADE d.o.o.},
  url = {https://github.com/gamai-io/eliza-box},
  doi = {10.5281/zenodo.25799763}
}
```

## v1.1.0 — deterministic verifier package (2026-12-31)

Adds a standalone, testable `eliza_box` package (`eliza_box/verifier.py`, `oracle.py`, `tool_schema.py`, `rules.py`, `normalizer.py`, `cli.py`, `api.py`) with **fuzzy citation repair** for RAG answers:

- citation `[ID]` must exist and match the provided chunk; common model typos (leading zero, 1-char difference) are repaired deterministically
- answer must be grounded in the provided context (content-word overlap >= 0.5); otherwise fail-closed: `"Nema odgovora u tekstu."`
- oracle: PDV 17%, percentages, units, dates, arithmetic; JSON tool-call schema validation
- 17/17 unit tests pass (`python3 -m unittest discover -s tests -q`)

Measured on frozen sets (same logic as v1.0.0):

| Check | Result |
|---|---:|
| `bs_exact` / `bs_script` / `bs_toolcall` / `bs_techqa` | 80/80 · 40/40 · 50/50 · 60/60 (identical trace hashes to v1.0.0) |
| DocQA dev200 (2.4B RAG v3 raw outputs, passage given) | 153/200 = 76.5% → **159/200 = 79.5%** after verifier (7 changed, 6 fixed, 0 broken) |
| Tool JSON schema tests | gold 20/20 and 50/50; 6/6 corrupted inputs rejected |

Caveats: oracle sets are synthetic/template-based; verifier is a safety layer, not a general reasoning solution.
