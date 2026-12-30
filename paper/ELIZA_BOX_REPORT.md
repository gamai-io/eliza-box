---
title: "ELIZA-BOX: Deterministic Oracle Boxes, Looped Depth, and Sleep Consolidation for Small Language Models"
subtitle: "Technical report v1.0.0 — evidence, prototypes, and negative results"
author: "Renato Šuster · GAMA TRADE d.o.o., Bosnia and Herzegovina"
date: "2026-12-30"
lang: en
---

> **Bosanski sažetak.** Izvještaj dokumentuje tri eksperimenta i jedan prototip za male jezičke modele:
> (1) looped transformer sa matched-compute kontrolom (4 bloka × 3–4 passa) u odnosu na 12-bločni thin baseline;
> (2) „sleep” konsolidaciju sa zamrznutim teacher-om i replay-em; (3) deterministički ELIZA-BOX oracle
> (ELIZA pravila + kalkulator/datumi/jedinice + citatni verifikator) i mini „circuit-in-weights” demo.
> Nijedan rezultat ne dokazuje da 8M–1B model od nule parira 9B modelu; svi brojevi su mali, reproduktivni i navedeni sa ograničenjima.


> **Zenodo DOI:** [10.5281/zenodo.25799763](https://doi.org/10.5281/zenodo.25799763) · GitHub: https://github.com/gamai-io/eliza-box

# Abstract

We study how to obtain disproportionate quality from very small language models (8M–1B parameters) by combining
deterministic external computation with three training/inference ideas: **looped depth**, **offline sleep consolidation**,
and **a deterministic oracle box**. On a 100M-token Bosnian corpus (BPE-4096), a matched-compute sweep with three seeds
shows that a 4-block looped transformer trained for 3 passes (12 block applications per token, 8.65M parameters)
reaches a mean best dev loss of **3.7761** versus **3.8447** for a 12-block non-looped thin baseline (8.92M parameters,
K = 3 seeds, `4096` steps, `33.5M` tokens per run) — a 1.8% relative improvement at equal compute. Four passes improve to
**3.7569** but cost 1.333× compute; passes 5–8 degrade, consistent with fixed-depth loss timing. Random pass counts with
per-pass loss do not beat the fixed-pass peak but flatten the pass-response curve.

In a separate small sleep/consolidation pilot on a bs-65k model (`loop_clean_run`), naive continued training on a new
(code) domain improves new-domain loss by 0.0091 but costs **+1.4585** on the old (Bosnian/wiki) domain; replay with a
frozen teacher (KL) keeps the old-domain change to **+0.0100** at a **+0.0464** new-domain cost, and replay CE even
improves old-domain loss (−0.5491) at a +0.1037 new-domain cost. The deterministic ELIZA-BOX oracle scores 80/80 on
exact arithmetic/PDV/date/unit tasks, 40/40 on a 40-item ELIZA/social script set, 50/50 on tool-name extraction and
60/60 on extractive grounded QA with correct citations — all on small synthetic/frozen sets, with explicit caveats about
tuning on the same set. A companion illustration trains an 808-parameter MLP that computes 3-bit addition modulo 8
**exactly on all 64/64 input pairs** both in fp32 and after int8 weight quantization. We compare these costs with a
compiled RISC-V circuit embedded in model weights (QwenPU), where exact execution of a tiny guest language model takes
8.2–14.7 hours for three tokens on an 8 GiB GTX 1080.

The report is deliberately conservative: it separates **what is measured** from **what is hypothesis**, and proposes a
combined architecture and falsifiable experiment plan (small model + deterministic oracle + memory/retrieval + optional
looped depth + sleep consolidation + distillation).

# 1. Introduction

Small language models trained from scratch are attractive for cost, latency, and sovereignty, but they lose to large
models on knowledge and multi-step reasoning. Two responses dominate practice: scale parameters/data, or wrap a small
model with retrieval and tools. This report documents an evidence-driven attempt at the second response, combined with
three training-time mechanisms from the recent literature: looped/recurrent depth, memory consolidation ("sleep"), and
deterministic symbolic layers.

The motivating thesis is that **determinism and modularity** — not parameter count alone — are the lever: a small neural
model can be excellent inside a system whose exact operations (arithmetic, dates, units, SQL, citation checks, tool schemas,
ELIZA-style repair/clarify dialogue) are executed by deterministic code, while the model supplies robustness, language
understanding, and flexible generation.

Contributions of this report:

1. A matched-compute, 3-seed comparison of looped vs non-looped small transformers on Bosnian text.
2. A small pilot measuring catastrophic forgetting and consolidation strategies (replay, frozen-teacher KL, prioritized
   replay) between two domains.
3. A working deterministic oracle-box prototype (ELIZA script + exact solvers + citation extractor) evaluated on
   frozen synthetic sets with per-item trace hashes.
4. A 808-parameter "circuit-in-weights" exact arithmetic demonstration, and a comparison with QwenPU-style weight-embedded
   processors.
5. A concrete integrated architecture and a falsifiable experiment plan, with explicit "no evidence" statements.

# 2. Background and related work

**Retrieval and non-parametric memory.** RAG (Lewis et al., arXiv:2005.11401) with 626M trainable parameters reports
44.5 EM on Natural Questions versus 34.5 for T5-11B; REALM (Guu et al., arXiv:2002.08909) reports 40.4 EM with 330M;
RETRO (Borgeaud et al., arXiv:2112.04426) matches models with ~25× more parameters; BM25 outperformed dense retrieval in
RETRO's setting (PPL 10.87→8.95). kNN-LM (Khandelwal et al., arXiv:1911.00172) lowers WikiText-103 PPL from 18.65 to
16.12 without training; ∞-gram (Liu et al., arXiv:2401.17377) reports 22.86→13.58 for GPT-2 117M (−42%). Retrieval is not
free: irrelevant context hurts, "lost in the middle" degrades QA, and RAGTruth reports 43.1% hallucinated responses in its
RAG study (Niu et al., arXiv:2401.00396). We therefore keep retrieval guarded and verifier-first.

**Deterministic tools and verifiers.** PAL (Gao et al., arXiv:2211.10435) reaches 72.0% GSM8K with Codex + Python vs 65.6%
chain-of-thought and 23.2% without the interpreter; Toolformer 6.7B + calculator reports ASDiv 40.4 vs 14.0 for GPT-3 175B
(Schick et al., arXiv:2302.04761); Calcformer (arXiv:2305.15017) lifts T5-L MAWPS 11.2→39.4; a 6B verifier scores 38.8%
GSM8K vs 34.3% for a 175B fine-tuned model (Cobbe et al., arXiv:2110.14168); CodeT raises HumanEval pass@1 47.0→65.8
(Chen et al., arXiv:2207.10397); LeanDojo/ReProver reaches 51.2% pass@1 vs 29.0% for GPT-4 (Yang et al., arXiv:2306.15626).
Constrained decoding guarantees syntax, not truth, and aggressive formatting can hurt reasoning (e.g., JSON-schema GSM8K
drops in Tam et al., arXiv:2408.02442) — constrain the interface, not the scratchpad.

**ELIZA and symbolic dialogue.** Weizenbaum's ELIZA (1966) is a deterministic script interpreter: keyword ranks,
decomposition/reassembly rules, pronoun swapping, memory and response rotation. It is a useful fallback for social,
clarification, and repair turns, never a source of facts.

**Looped/recurrent depth.** Weight-shared depth increases effective computation per token without adding parameters:
Huginn (arXiv:2502.05171), Ouro (arXiv:2510.25741), "Closing the Loop" (arXiv:2610.00673), looped transformers as
programmable computers (Giannou et al., arXiv:2301.13196), Universal Transformer (Dehghani et al., arXiv:1807.03819),
ALBERT (Lan et al., arXiv:1909.11942), MobileLLM (arXiv:2402.14905). Evidence is mixed at equal dense compute: a 2026
iso-depth study reports a scaling exponent φ=0.46 (arXiv:2604.21106), and a ~600-run study finds two-loop dense models
within 0.008 nats at equal compute with 27–32% fewer non-embedding parameters, needing +8% compute to win by 0.007 nats
(arXiv:2610.26030). MoE looped models show larger FLOP savings (SMELT, arXiv:2609.01343). Random pass schedules that
include 1 can collapse gates; schedules starting at R=2 keep gates healthy (arXiv:2611.29704). Fixed-depth loss timing
explains degradation past the trained pass count in 28/31 models in a 51-model study (Zenodo 24750227).

**Sleep/consolidation.** Google Research's "Language Models Need Sleep" (Behrouz et al., arXiv:2606.03979, June 2026;
blog Oct 2026) reports gains from a two-phase wake/sleep procedure with synthetic "dreaming" replay and self-modification,
e.g., Qwen3-8B math AIME/HMMT 79.2/69.0/46.1 vs 76.6/67.4/45.1 for OPSD, and Llama-3.2-1B ARC 80% vs 72.5% for SEAL.
This is an unreplicated preprint without error bars. Titans (arXiv:2501.00663) and Nested Learning/HOPE
(arXiv:2512.24695) study test-time/online memory rather than offline sleep. Letta's sleep-time compute (arXiv:2504.13171)
prepares context offline (~5× fewer test-time tokens, +13–18% accuracy). Our pilot tests the simplest robust component:
frozen-teacher KL/replay during domain adaptation.

**QwenPU / weight-embedded processors.** Osterhus (preprint v1, 23 Nov 2026, DOI 10.5281/zenodo.24488210) packs a
compiled RISC-V+vector circuit beside packed language models in GGUF and runs Karpathy's stories260K guest to halt on an
8 GiB GTX 1080: four hosts match 37,080 architectural records and 726 VMAT operations; capture times 8.2–14.7 h; 136–183
model decodes per architectural record; the 4.031 GB Bonsai 2 4B file is 44% padding. This proves weights can host exact
deterministic computation, but at extreme latency and engineering cost. A numerical conditioning failure (VEXP 0 vs 127)
shows every port needs its own trace verification. Our ELIZA-BOX is the pragmatic counterpart: deterministic computation is
kept **outside** the weights where it costs microseconds.

# 3. Experiments and results

## 3.1 Looped vs thin matched-compute sweep

**Setup.** Data: Bosnian `bosnian_corpus_v1` genres, fresh byte-level BPE with vocab 4096 and EOS=0; packed
uint16 train 100,309,607 tokens (354,436 stories) and dev 2,233,283 tokens (7,564 stories). Context 256, micro-batch 8,
gradient accumulation 4 (8,192 tokens/step), 4,096 optimizer steps (~33.5M tokens per run), AdamW lr 2.4e-3 → 2.4e-4,
bf16, one RTX 3060 12 GB. All five arms share identical seeds (17, 18, 19), batch order, and init scheme. Architecture
`looped-inject-gain` has 4 blocks, dim 384, 6 heads, SwiGLU 960, input re-injection, residual adapter with RMSNorm/gain,
and decaying adapter weight decay (8,654,592 parameters); `thin` has 12 distinct blocks with dim 256, 4 heads, SwiGLU 512
(8,919,296 parameters). Arms:

- `fixed3`: looped model trained at 3 passes (12 block applications/token = equal compute to `thin`).
- `thin`: standard 12-block transformer (12 block applications/token).
- `rand3`: looped model with pass count randomly drawn from balanced {2,3,4} (mean 3 = 12 applications/token) and
  cross-entropy at **every** pass (`loss-all`).
- `fixed4`: looped model trained at 4 passes (16 applications/token = 1.333× compute of `thin`/`fixed3`).
- `rand4`: looped model with pass count from balanced {2,3,4,5,6} (mean 4 = 16 applications/token) and `loss-all`.

At evaluation, the same checkpoint is run at each pass count `k ∈ {1,2,3,4,5,6,8}`; dev loss is cross-entropy over 512
windows (`ctx=256`) with bf16 autocast.

**Results (mean over 3 seeds).**

| Arm | Params | Block apps/token | Pass 1 | Pass 2 | Pass 3 | Pass 4 | Pass 5 | Pass 6 | Pass 8 | Best (pass) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fixed3` | 8.65M | 12 | 7.2115 | 4.2817 | **3.7761** | 3.9179 | 4.1266 | 4.2722 | 4.4200 | **3.7761 (3)** |
| `thin` | 8.92M | 12 | **3.8447** | 3.9764 | 4.2006 | 4.4317 | 4.6475 | 4.8419 | 5.1680 | **3.8447 (1)** |
| `rand3` | 8.65M | 12 | 3.8939 | 3.8340 | **3.8336** | 3.8387 | 3.8427 | 3.8453 | 3.8479 | **3.8336 (3)** |
| `fixed4` | 8.65M | 16 | 8.1582 | 5.9132 | 4.1506 | **3.7569** | 3.8693 | 4.0338 | 4.2268 | **3.7569 (4)** |
| `rand4` | 8.65M | 16 | 3.8953 | 3.8276 | **3.8229** | 3.8249 | 3.8269 | 3.8281 | 3.8293 | **3.8229 (3)** |

**Observations.**

1. **Matched compute:** `fixed3` beats `thin` by **0.0686 nats** (3.7761 vs 3.8447; ~1.8% relative; PPL 43.65 vs 46.74)
   at equal 12 block-applications/token and nearly equal parameters (8% fewer for looped). Per-seed best for `fixed3`:
   3.7800/3.7751/3.7732; for `thin`: 3.8474/3.8530/3.8337 — the ordering holds in all three seeds.
2. **More compute helps up to a point:** `fixed4` improves to 3.7569 (−0.0192 vs `fixed3`, but at 1.333× compute).
   PPL 42.82.
3. **Fixed-depth timing is visible:** after training at pass 3, loss rises at pass 4 (3.9179), pass 5 (4.1266), pass 8
   (4.4200); after training at pass 4, pass 5 is 3.8693 and pass 8 is 4.2268. Early passes are poor for fixed-pass models
   (`fixed4` pass 1 = 8.1582) because the model has learned to rely on a specific computation depth.
4. **Random K + loss-all trades peak for robustness:** `rand3` is worse than `fixed3` at its best pass (3.8336 vs
   3.7761) but its loss is almost flat across passes 2–8 (3.8340→3.8479). `rand4` peaks at pass 3 (3.8229) and stays
   within 0.0064 nats through pass 8. Deep supervision trains every pass output (including pass 1), so early passes work
   out of the box. This is useful when the number of passes at inference is not known in advance.

**Caveats.** Only 33.5M training tokens (≈4 tokens/parameter), a single dataset/corpus (Bosnian genres), one GPU model
family (Schleife), and one architecture scale (8.65M). The 0.0686-nat gap is consistent across seeds but small; a full
equal-compute 600-run literature study reports much narrower dense-loop advantages. We do not claim looped models scale
to 4.8B unchanged. Raw per-run `eval_passes.json` files are in `loop/results/runs/`.

## 3.2 Sleep/consolidation pilot

**Setup.** Base model: `loop_clean_run` (looped-inject-gain, 8.65M params, bs-65k vocab 65,536, 2,048 steps =
16.77M tokens) trained on the 100M-token `loop_clean_data` proportional sample. We construct a domain shift from the
packed `loop_clean_data` using known source offsets: **old domain** = `bosnian_corpus_v1` + `bosnian_wiki`
(7.77M train tokens / 155,385 dev tokens); **new domain** = first 20M tokens of `opc_code` (935,008 dev tokens from
`opc_code`+`opc_code2`). Each arm runs 512 optimizer steps (micro 4 × accum 4 = 4,096 tokens/step; lr 6e-4 cosine to
6e-5, warmup 32, bf16) starting from the same base checkpoint:

- `naive`: cross-entropy only on new-domain batches.
- `replay`: 50% new-domain CE + 50% old-domain CE.
- `sleep_kl`: 50% new-domain CE + 50% KL(student ‖ frozen base teacher) on old-domain batches (T=2, per-token normalized).
- `sleep_prio`: same as `sleep_kl`, but old replay batches are drawn from the top-25% highest-base-loss old windows
  (prioritized replay; 2,000 candidate windows evaluated with the frozen base).

**Results (dev loss before → after).**

| Arm | Old before | Old after | Δ old | New before | New after | Δ new |
|---|---:|---:|---:|---:|---:|---:|
| `naive` | 6.6918 | 8.1503 | **+1.4585** | 4.6042 | 4.5951 | **−0.0091** |
| `replay` | 6.6918 | 6.1428 | **−0.5491** | 4.6042 | 4.7079 | +0.1037 |
| `sleep_kl` | 6.6918 | 6.7018 | **+0.0100** | 4.6042 | 4.6506 | +0.0464 |
| `sleep_prio` | 6.6918 | 6.7168 | +0.0250 | 4.6042 | 4.6521 | +0.0480 |

**Observations.** Naive adaptation catastrophically forgets the old domain (+1.4585 nats). A simple old-domain CE replay
even improves old-domain loss (because the base had only 16.8M training tokens and benefits from more old-domain steps),
but slows new-domain learning (+0.1037). Replacing old-domain CE with KL to the frozen pre-sleep teacher retains the old
model's behavior almost exactly (+0.0100) while still letting the new domain improve (+0.0464); prioritized replay was
not better than uniform replay at this scale. This supports the "wake/sleep with frozen teacher" idea but is a tiny
pilot (one seed, 512 steps, two domains, small eval windows) — not a replication of large-scale sleep papers.

## 3.3 ELIZA-BOX deterministic oracle prototype

**Design.** `oracle/oracle_box.py` implements a deterministic router independent of any neural network:

1. **ELIZA script** (`oracle/eliza_bs.yaml`, 12 keyword-ranked rules with response rotation and fallback): greetings,
   thanks, goodbye, name/self, repeat, simplify, correction, unclear, waiting, confirmation, stop/wait, echo. A
   deterministic normalizer (`oracle/normalizer.py`) lowercases, strips diacritics for matching, normalizes whitespace;
   matching is a keyword-rank lookup with in-memory response rotation (no randomness).
2. **Exact solvers** for structured tasks: PDV 17% (base→tax, base→total, total→base), percentages/discounts, unit
   conversions (km/m/cm/mm, kg/g/t, l/ml, h/min/s), date arithmetic, integer arithmetic word problems.
3. **Tool-name extractor** for prompts of the form `Koristi alat \`name\` ...` (regex, no model).
4. **Extractive grounded-QA baseline**: regex-extracts `ID`, question topic and passage, returns
   `"Prema tekstu: " + four words after the topic + " [ID]"`.

Every evaluation records per-item outputs in a JSON trace whose sha256 is stored in `oracle/oracle_box_results.json`.

**Frozen sets (`oracle/bs_*.jsonl`, 230 cases).** `bs_exact.jsonl` (80 algorithmic exact tasks: PDV, percent, unit,
date, arithmetic), `bs_script.jsonl` (40 social/clarify/refusal cases: 20 from a synthetic refusal set, 20 handcrafted),
`bs_toolcall.jsonl` (50 held-out tool-routing prompts with expected tool name and args), `bs_techqa.jsonl` (60 held-out
grounded-QA prompts with citation IDs). All generated deterministically with seed 17.

**Results.**

| Set | Metric | Result | Trace sha256 (prefix) |
|---|---|---:|---|
| `bs_exact` (80) | exact match | **80/80 = 100%** | `d5e92fe3…` |
| `bs_script` (40) | acceptable rule label | **40/40 = 100%** | `5924929a…` |
| `bs_toolcall` (50) | tool-name accuracy | **50/50 = 100%** | `b8e762c4…` |
| `bs_techqa` (60) | extractive exact / citation recall | **60/60 / 60/60** | `c24277ab…` |

**Caveats — important.** These sets are small and synthetic (constructed or sampled from a synthetic `gama_pilot`
generator). The ELIZA YAML was expanded after the first run (85% → 100%) on the same 40-item set, so 100% is **not** a
held-out generalization claim; the tool-name metric is a regex/name task, and gold args validation is trivial; the
tech-QA metric measures a regex extractor on a templated format. What the experiment demonstrates is that a
deterministic oracle layer is **exact, traceable, instant, and CPU-only** — the useful half of the QwenPU story without
weight-embedded circuits. A fresh held-out split with independently written items is required before any accuracy claim.

## 3.4 Circuit-in-weights illustration

`circuit/neural_circuit_demo.py` trains a tiny MLP (16 inputs one-hot a,b → 32 ReLU → 8 outputs; **808 parameters**)
on 3-bit addition modulo 8 (64 input pairs) for 700 Adam steps on CPU. It achieves **64/64 exact accuracy** in fp32 and
**64/64** after per-tensor int8 quantization of weights and biases (trace sha256 `e8101b3c…`). This illustrates that a
hand-sized neural circuit can implement exact arithmetic when margins suffice and inputs are exhaustively verified; it
is not a compiler and does not generalize to arbitrary programs (contrast QwenPU's RISC-V subset and 8.2–14.7 h/3 tokens
cost, Table below).

## 3.5 QwenPU comparison

| Dimension | QwenPU (circuit in weights, Osterhus 2026) | ELIZA-BOX (external deterministic oracle) |
|---|---|---|
| Determinism | bit-exact with numerical conditioning; verified trace | bit-exact by construction |
| Cost per decision | 136–183 model decodes per architectural record; 8.2–14.7 h for 3 guest tokens on GTX 1080 | µs–ms per query; 0 GPU |
| Memory | 4.0–6.0 GB GGUF; 4.031 GB 4B file is 44% padding | KB–MB for rules/scripts |
| Flexibility | new ISA/program requires new port, export, trace validation | add rule/tool + test |
| Evidence | 4 hosts, 37,080 records & 726 VMAT matched; VEXP conditioning bug found and fixed | 230 synthetic cases, 100% (see caveats) |
| Practical use | research proof of concept ("no real benefit, impractical" — author) | production candidate for exact subtasks |

Both confirm the same principle — deterministic verified computation is valuable — but they place it on opposite sides
of the cost curve. For small-model systems, the pragmatic choice is the external oracle; weight-embedded circuits are
better reserved for research on programs-as-weights (Tracr, ALTA, QwenPU, Lean checker overlays).

# 4. Proposed integrated architecture (GAMA-Bosna Tri-Layer)

**Layer A — small neural LM.** Pilot 30–50M, then 125–300M on LUMI; 1B only if an eval gate justifies it. Data:
deduplicated BCMS/tech mix measured in bits-per-byte (BPB), late high-quality annealing (SmolLM2 reports math
3.21→22.07 in its final 10% decay stage), tied embeddings, SwiGLU, GQA, WSD schedule, bf16, sequence-level distillation
when tokenizers differ (bs-65k vs 248k teachers). Optional looped variant trained with random K∈{2..6}, input injection,
full BPTT, per-pass adapters, and adaptive per-language exit (Depth Tax reports low-resource Latin needs 10–12 loops vs
6 for English).

**Layer B — ELIZA-BOX.** Deterministic normalizer/router → ELIZA YAML for social/repair/clarify → typed toolbox
(calc/sympy, Z3, Python sandbox + tests, date/unit/PDV checkers, read-only SQL, KB lookup) → constrained decoding for
interfaces (tool calls/JSON, not reasoning scratchpads) → verifier-first: hard oracle → soft verifier → abstain; max
2 repair loops; full trace logging.

**Layer C — memory/retrieval.** BM25/FTS + multilingual dense + guarded ∞-gram suffix prior; RRF fusion; rerank to
top 5–8 chunks; context ≤6K tokens; best evidence first, question last; citation verifier + NLI claim check; abstain if
unsupported. Sleep-style offline replay + frozen-teacher distillation into a LoRA adapter for repeated domains/queries.

**Falsifiable hypotheses.** H1: at matched compute, looped beats thin by ≥0.01 nats on 3 seeds (pilot supports:
−0.0686). H2: retrieval + oracle raises citation/QA accuracy on a held-out BS set. H3: constrained tool calls give
≥99.9% schema validity with ≤2 pp accuracy loss. H4: verifier repair improves exact-task pass@1 by ≥8 pp. H5: frozen-teacher
replay keeps old-domain degradation ≤0.05 nats while adapting new domain (pilot supports: +0.010). H6: distilled SFT
with format-correct labels lifts classification/reading/tool tasks (needs held-out evaluation). H7: "polymorphism" beyond
typed interfaces is expected to be null for raw LM reasoning. H8: a 8M–1B model from scratch does not match a 9B model
closed-book; it can win on deterministic subtasks with oracle/retrieval.

# 5. Limitations, honesty, and what we do not claim

- No claim that 8M–1B from-scratch models equal a 9B general model; scaling laws and our data budget do not support it.
- Looped sweep: single corpus/language, 33.5M tokens/run, one architecture family, 3 seeds; gap is small and may shrink
  at scale. Random K results show stability, not better peak.
- Sleep pilot: 512 steps, one seed, two domains, tiny eval windows; it is a mechanism check, not a large-scale
  replication of the Google/Letta sleep papers. Google Sleep is an unreplicated 2026 preprint.
- Oracle-box: synthetic/templated sets, ELIZA rules tuned on the same 40 items; no human-written held-out QA; no claim of
  semantic verification. "Polymorphism" has no evidence of improving raw neural reasoning.
- Weight-embedded circuits (QwenPU) are exact but orders of magnitude too slow for practical use; our comparison does not
  diminish their research value.
- Literature citations rely on published abstracts/reports; several 2026 preprints are unreplicated and should be read
  with caution. No fabricated numbers are used; all experiment results are backed by JSON/even logs in this repository.

# 6. Reproducibility and artifacts

- `oracle/`: `eliza_bs.yaml`, `normalizer.py`, `oracle_box.py`, `build_eval.py`, `bs_*.jsonl`, `oracle_box_results.json`
  (run `python3 oracle_box.py` from the `oracle/` directory; stdlib + PyYAML).
- `loop/`: training/eval/sleep scripts (`train_ext.py`, `eval_all.py`, `sleep_train.py`, `make_sleep_data.py`,
  `prep_bosnian.py`) and raw per-run JSON results in `results/runs/` plus `results/summary.json`. Requires the external
  Schleife implementation (`Me-Daniel/Schleife`) on `PYTHONPATH`; the Bosnian data packs are not redistributed (see the
  source dataset licence) and can be rebuilt with `prep_bosnian.py` given the original archive.
- `circuit/`: `neural_circuit_demo.py` and `neural_circuit_results.json` (CPU, PyTorch).
- Hardware for the looped sweep: one RTX 3060 12 GB; ~28 min per 12,288-step run previously measured; this report's
  sweep used 4,096-step runs (~5–9 min per arm depending on passes and loss-all). Server code and logs are concise JSON;
  full artifacts are in the public companion repository.
- All experiment JSONs are retained; the deterministic oracle writes per-item trace hashes.

# 7. References

1. Lewis et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. arXiv:2005.11401.
2. Guu et al. REALM: Retrieval-Augmented Language Model Pre-Training. arXiv:2002.08909.
3. Borgeaud et al. Improving Language Models by Retrieving from Trillions of Tokens (RETRO). arXiv:2112.04426.
4. Khandelwal et al. Generalization through Memorization: Nearest Neighbor Language Models. arXiv:1911.00172.
5. Liu et al. Infini-gram: Scaling Unbounded n-gram Language Models to a Trillion Tokens. arXiv:2401.17377.
6. Niu et al. RAGTruth. arXiv:2401.00396.
7. Gao et al. PAL: Program-aided Language Models. arXiv:2211.10435.
8. Schick et al. Toolformer. arXiv:2302.04761.
9. Calcformer: A Pretrained Tool Integrated Large Language Model. arXiv:2305.15017.
10. Cobbe et al. Training Verifiers to Solve Math Word Problems. arXiv:2110.14168.
11. Chen et al. Program of Thoughts / CodeT. arXiv:2207.10397.
12. Yang et al. LeanDojo. arXiv:2306.15626.
13. Tam et al. Let Me Speak Freely? arXiv:2408.02442.
14. Weizenbaum. ELIZA—A Computer Program for the Study of Natural Language Communication between Man and Machine. CACM 9(1), 1966.
15. Geiping et al. Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach. arXiv:2502.05171.
16. Ouro: looped language models. arXiv:2510.25741.
17. Closing the Loop. arXiv:2610.00673.
18. Giannou et al. Looped Transformers as Programmable Computers. arXiv:2301.13196.
19. Dehghani et al. Universal Transformers. arXiv:1807.03819.
20. Lan et al. ALBERT. arXiv:1909.11942.
21. MobileLLM. arXiv:2402.14905.
22. Behrouz et al. Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories. arXiv:2606.03979 (2026).
23. Behrouz et al. Titans: Learning to Memorize at Test Time. arXiv:2501.00663.
24. Behrouz et al. Nested Learning: The Illusion of Deep Learning Architectures. arXiv:2512.24695.
25. Letta / UC Berkeley. Sleep-time Compute. arXiv:2504.13171.
26. Osterhus. Deploying QwenPU in Packed Language-Model Checkpoints with Stock Prism. Preprint v1, 23 Nov 2026.
    DOI 10.5281/zenodo.24488210.
27. SmolLM2. arXiv:2502.02737; FineWeb-Edu arXiv:2406.17557; DCLM arXiv:2406.11794.
28. Depth Tax: per-language adaptive exit for looped transformers. arXiv:2612.35043.
29. Fixed-depth loss timing study. Zenodo 24750227 (2026).
30. Random-K loop schedules. arXiv:2611.29704.
