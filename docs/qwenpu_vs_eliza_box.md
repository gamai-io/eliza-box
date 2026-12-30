# QwenPU (Bonsai) vs naš ELIZA-BOX — poređenje i mini eksperiment

Datum: 2026-12-30 UTC
Izvor: Tim Osterhus, „Deploying QwenPU in Packed Language-Model Checkpoints with Stock Prism", Preprint v1, 23.11.2026, DOI 10.5281/zenodo.24488210; repo `tim-osterhus/qwenpu-bonsai`, `qwen-it-run-doom`; PDF u the QwenPU preprint at https://research.millrace.ai/bonsai-qwenpu/.

## 1. Šta QwenPU tvrdi (sa brojevima iz rada)
- U isti GGUF checkpoint (Bonsai-27B / Bonsai 2 9B / 4B / Qwen3.5-4B UD-IQ2_M) upakovan je **kompajlirani RISC-V procesor + vektorska jedinica kao težine** (QwenPU circuit), pored jezičkog modela.
- Kroz taj „procesor u težinama" pokrenut je gost **Karpathy stories260K** (~260k parametara mali LM) do halta; ispisao `Once upon a`.
- Rezultati na **8 GiB GTX 1080** (stock Windows Prism b12128):
  - sva 4 hosta: **37.080 arhitektonskih zapisa i 726 VMAT operacija** odgovaraju CPU referenci; provjereno i **55.375 uređenih upisa** za 4B/Qwen3.5
  - **capture vreme 8.2–14.7 h** (27B 14:41:39, 9B 10:10:31, 4B 8:48:59, Qwen3.5-4B 8:13:40)
  - **136–183 model decodes po arhitektonskom zapisu** (~183 za 27B, 172 za 9B, 136 za 4B)
  - 4B GGUF 4.031 GB: 1.135 GB jezički payload, **1.771 GB padding (44%)**, 1.113 GB circuit payload
  - numerički conditioning je stvaran problem: neuvježban 4B je dao 0 umjesto 127 na VEXP (record 2005) → popravljen gate gain; svaki port treba trace provjeru
  - ograničenja: fixni raspored akcija, subset RV32IM/Zba + vektorski extension, jedan workload, nema autonomnog dispatch-a, general ISA konformnost nije testirana
- Povezani radovi: Tracr (kompajlira programe u transformer težine), ALTA (programi sa petljama), Loop Transformers, Tracr-Injection, A Tool in the Forward Pass, Sah (deterministički circuiti u pretrained težine bez gradijenta), Lean checker overlay (QLean), itd.

## 2. Poređenje sa našim pristupom (ELIZA-BOX / GAMA-Bosna Tri-Sloj)

| Dimenzija | QwenPU (circuit u težinama) | ELIZA-BOX (spoljni deterministički oracle) |
|---|---|---|
| Determinizam | bit-exact uz pažljiv numerički conditioning; trace vs CPU referenca | bit-exact po definiciji (Python/sympy/Z3/rule engine) |
| Cijena po odluci | 136–183 neural decodes; 8–15 h za 3 tokena gosta | µs–ms po upitu; 0 GPU |
| Memorija | 4–6 GB GGUF, 44% padding na 4B | par KB–MB za pravila/skriptu |
| Skalabilnost | novi ISA/program → novi port, export, trace validacija | dodaj pravilo/alat i test |
| Fleksibilnost | usko vezan za host MTP/runtime i kvantizaciju | radi sa bilo kojim modelom/hostom |
| Vrijednost za naš projekat | dokaz principa „težine mogu biti deterministički računar" + metodologija verifikacije | produkcijski upotrebljiv sloj za mali model (matematika, kod, SQL, PDV, ELIZA, citati) |
| Glavni rizik | numerička greška u conditioning-u; neodrživo sporo | pravila se mogu preoptimizovati na test; treba frozen held-out |

**Zaključak:** QwenPU potvrđuje našu tezu o determinizmu kao ključu, ali pokazuje i njenu cijenu kada se radi *unutar težina*. Za proizvodnju je **spoljni oracle box** (naš ELIZA-BOX) 10^5–10^6× jeftiniji i fleksibilniji; QwenPU je vrijedan kao istraživački dokaz i izvor metodologije (trace hash, reference, numeričke margine).

## 3. Šta uzimamo iz QwenPU
1. **Trace-first verifikacija:** svaka odluka oracle-a loguje ulaz/izlaz + sha256 trace-a (mi to već radimo u `oracle_box_results.json`).
2. **Stroga separacija:** jezički model (host) i deterministički circuit (oracle) su odvojeni; model zove oracle, ne simulira ga u sebi.
3. **Numeričke margine:** gdje se deterministička funkcija ipak izvršava kroz neuralne slojeve (npr. kvantizovane težine), provjeriti sve moguće ulaze ili garanciju margine; kvantizacija može oboriti tačnost.
4. **Mali gost model:** stories260K pokazuje da je ~260k model dovoljan za neku korisnu determinističku ulogu; za nas to znači da 30–50M pilot ima smisla za usku ulogu, ali ne kao opšti 9B zamjena.
5. **Reference/trace ugovor:** uvijek uporedi sa nezavisnom implementacijom (naš `bs_exact` solver vs Python formula), ne samo sam sa sobom.

## 4. Naš mini eksperiment (uprkos tome što je QwenPU nepraktičan)
### 4.1 Deterministički oracle-box na našim frozen setovima
Fajl: `oracle/oracle_box.py`; rezultati: `oracle/oracle_box_results.json`.
- `bs_exact`: **80/80 = 100%** (PDV 17%, procenti, unit, datumi, aritmetika) — trace sha256 `d5e92fe3…`
- `bs_script`: **40/40 = 100%** (ELIZA YAML 12 pravila; dodati su „o sebi", „šta si rekao", „sto puta", „kako da te pozovem", echo rank 12) — trace `5924929a…`
- `bs_toolcall`: **tool name 50/50 = 100%**, gold schema valid 50/50 — trace `b8e762c4…`
- `bs_techqa`: **extractive exact 60/60 = 100%**, citation recall 60/60 = 100% — trace `c24277ab…`
- **Caveat:** svi setovi su mali/sintetički ili generisani pravilima (gama_pilot), a ELIZA pravila su dorađena na istom setu — ovo pokazuje da deterministički oracle može biti egzaktan, ne da generalizuje na otvoreni svijet. Za tvrdnju treba novi held-out split i ljudski pisani upiti.

### 4.2 „Circuit in weights" mini-demo (analog QwenPU principa, CPU)
Fajl: `circuit/neural_circuit_demo.py`; rezultat: `circuit/neural_circuit_results.json`.
- Zadatak: egzaktno sabiranje 3-bitnih brojeva mod 8 (64 para ulaza)
- Model: MLP 16→32→8, **808 parametara**, 700 Adam koraka
- **fp32 tačnost 64/64 = 100%**; **int8 kvantizovane težine takođe 64/64 = 100%**; trace sha256 `e8101b3c…`
- Značenje: čak i 808 parametara mogu biti deterministički aritmetički circuit ako su margine dovoljne i ako se verifikuje exhaustivno. Ali to je za 1 tabelu; generalni program/ISA zahtijeva QwenPU-ovu mašineriju i sate po tokenu.

## 5. Predlog sljedećih koraka
1. **Ne ulagati u weights-as-CPU** za proizvodnju; nastaviti ELIZA-BOX kao spoljni oracle.
2. Napraviti **novi held-out BS eval split** (npr. 50% novih primera koje pravila nisu vidjela) i izmjeriti oracle-box + neural model hybrid.
3. Integrisati oracle-box u GAMA harness kao „verifier-first" sloj: `exact/calc` → `sympy/Z3/Python` → `retrieval+cite` → `ELIZA social` → fallback neural model.
4. Ako želimo QwenPU-like istraživanje: samo kao demo „mali deterministički program u težinama" (npr. DFA/ALU) sa trace hash-om, ne kao trening metod.
