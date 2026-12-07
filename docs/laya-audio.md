# Laya Audio Adapter & Tooling

Technical reference for the audio front end that feeds live speech into frozen
`brolm::Laya` as soft tokens, together with the `brosoundml_laya_audio_*`
alignment, caching, training, evaluation, and streaming tools.

## Architecture

The adapter follows a LLaVA / Qwen-Audio early-fusion layout rather than
cross-attention:

```text
16 kHz stream ──► 3 s sliding window (30 ms hop)
                     │
                     ▼
  Qwen3-ASR AuT encoder (0.6B audio tower, FP16)          ~7.5 ms
    18 layers, d=896, block-windowed attention, 12.5 Hz
    + built-in projector ──► (39, 1024) latents
                     │
                     ▼
  Projector MLP: 1024 → 1024 → GELU → 1024 (2.1M params)  ~0.3 ms
    projected into Laya's embedding space as FP16 soft rows
                     │
                     ▼
  Frozen Laya (`brolm::Laya::forward_items` with soft rows)
    [CLS] noul question: <instructions> [SEP] [MASK] no [MASK] yes [SEP]
    <39 soft rows in state span> [SEP]
                     │
                     ▼
  per question: p = sigmoid((logit_yes − logit_no) / T)
```

- **Shared compute across questions:** All registered questions in a hop pack
  into one `forward_items()` call referencing the same 39 soft rows.
- **Training path:** `brolm::LayaGrad` backpropagates `dLoss/dlogits` through
  frozen Laya (using `brotensor`'s `flash_attention_packed_qkv_backward`) into
  the projector's FP32 master weights (Adam, cosine schedule, dynamic loss
  scaling in FP16). Everything runs in pure C++20 on `brotensor`.
- **Supported Laya backbones:**
  - Multilingual `mmBERT-base` (`T = 1.0`, recommended default — lower hop
    latency, stronger multilingual and unseen-word recall).
  - English `ModernBERT-large` (`T = 1.9834`, slight edge on English far-field
    meetings).

## Positioning & Findings

Every signal below is measured on an RTX 4090 against streaming Parakeet-TDT
ASR, ASR → text Laya, PhonemeSpotter, a 2-layer latent probe, and an energy
gate.

| Task / signal | Recommended structure | Key findings |
|---|---|---|
| **Known-vocabulary keywords** | Laya adapter (early/interactive) or streaming ASR + string match (strict FPR) | Adapter reaches 0.992–0.993 AUC on clean English, 0.971–0.977 on far-field AMI meetings, 0.95–0.97 on de/es/fr (VoxPopuli), and fires ~100–180 ms before word end on permissive thresholds. At ≤ 1 % FPR on *unseen* words, ASR string match stays stronger (0.90 vs 0.35–0.51 recall). |
| **Someone speaking** | Dedicated VAD / 2-layer latent head | 2-layer MLP on the last 2 AuT frames reaches 0.995 AUC at negligible cost; adapter matches (0.994–0.995) and stays quiet on noise/music (< 1 % false yes at p ≥ 0.5). |
| **Word just ended** | Dedicated small latent head | Probe (0.904) and adapter (0.909) are both bounded by the 80 ms ASR alignment grid. |
| **In-domain intents & entities** (timer, alarm, math, numbers, times) | Laya adapter (always-on pre-filter / early trigger) | With in-domain audio + transcript distillation, reaches 0.89–0.97 real-label AUC (matching or beating ASR → text Laya) and crosses p = 0.5 a median 1.6–2.4 s *before* speech ends. |
| **Open-ended / unseen semantic questions** | ASR → text Laya | Text Laya on ASR transcripts agrees with gold-transcript Laya at 0.85–0.99 AUC vs 0.69–0.82 for the adapter on new question families. |
| **Dialogue acts (3 s window)** | Longer context | Even gold-transcript text Laya caps at 0.62–0.66 AUC on 3 s AMI windows. |
| **Tone of voice / emotion** | Not supported | Near chance (0.46–0.60 AUC on CREMA-D) for both text routes and transcript-distilled audio adapters; training requires a commercially licensed emotion dataset. |

**Product guidance:** Use one shared AuT encoder per stream feeding tiny
speaking/word-end heads every hop, gating the Laya adapter to run only during
speech as an always-on pre-filter / early trigger for known intents and
keywords, and routing open-ended semantic questions (or wake-word-grade
confirmation) to ASR → text Laya / string match.

## Benchmarks (RTX 4090)

### Per-Hop Latency (30 ms hop, idle GPU)

| Backbone | 1 question | 10 questions | 18-question panel | AuT encode + project | Laya forward (1 / 10 / 18 q) |
|---|---|---|---|---|---|
| `mm` (mmBERT-base) | 9.2 ms p50 / 10.8 ms p95 | 12.5 / 14.1 ms | 15.4–15.5 / 17.4–17.7 ms | 7.5–7.7 ms | 1.4 / 4.5 / 7.8 ms |
| `en` (ModernBERT-large) | 9.9 / 11.5 ms | 15.8 / 17.4 ms | — | 7.8 ms | 2.1 / 8.1 / — ms |

For comparison, running offline Parakeet-TDT over a 3 s window or utterance
prefix costs 73–152 ms per call. The AuT encoder currently re-encodes the full
3 s window each hop; block-streaming only the partial last 1 s block is the
primary remaining latency optimization (~3 ms encode target).

### Multi-Domain Keyword & Streaming Accuracy (`mm` / `en`)

Evaluated on held-out unseen-speaker splits (AUC / TPR at 1 % FPR):

| Split | `en` (ModernBERT-large) | `mm` (mmBERT-base) |
|---|---|---|
| LibriTTS-R `dev-clean` | 0.993 / 0.840 | 0.992 / 0.856 |
| AMI test (far-field meetings) | 0.977 / 0.687 | 0.971 / 0.643 |
| VoxPopuli en / de / es / fr | 0.982 / 0.958 / 0.963 / 0.949 | 0.978 / 0.959 / 0.967 / 0.955 |
| MSWC en (speaker-disjoint) | 0.962 / 0.473 | 0.960 / 0.465 |
| Non-speech noise / music (`speaking` p ≥ 0.5) | 0.9 % / 0.1 % | 0.9 % / 0.0 % |

**Streaming early-fire ("boop / unboop"):** Because the adapter recognizes words
from early syllables, permissive single-hop thresholds (`mm` p ≥ 0.90) fire a
median 80 ms *before* word end on clean speech (92.5 % recall), and a 150 ms
(5-hop) hold retracts 80–88 % of false triggers (confirmed fire at +60 ms).
Under strict false-alarm budgets (≤ 10 false boops/keyword-hour), `mm` retains
~0.51–0.56 recall on clean/parliament speech; wake-word-grade precision requires
either a strict threshold + hold or a confirming ASR stage.

### Free-Form Question Distillation (`mm`, 131-question bank)

Fine-tuning the multilingual projector with soft-target BCE against an English
text-Laya teacher (with empty transcripts forced to logit −12 so silence never
triggers content questions) preserves keyword, speaking, and word-end metrics
while lifting free-form agreement against gold-transcript Laya:

| Metric (across eval domains) | Keyword-only projector | Distilled projector | ASR → text Laya |
|---|---|---|---|
| Trained family + phrasing (vs gold text) | 0.63–0.76 | 0.82–0.93 | 0.85–1.00 |
| Trained family, new phrasing | 0.65–0.72 | 0.73–0.81 | 0.85–1.00 |
| Unseen question family | 0.53–0.70 | 0.69–0.82 | 0.85–1.00 |
| Timers & Such real labels (timer/alarm/math/number/time) | 0.50–0.98 | **0.89–0.97** | 0.85–0.98 |
| SLURP intents without in-domain audio | 0.59–0.78 | 0.64–0.82 | **0.81–0.97** |
| CREMA-D tone of voice | 0.44–0.64 | 0.46–0.60 | 0.39–0.56 |

Because probabilities are calibrated conservatively on terse commands, products
should apply per-question thresholds and gate content questions on the speaking
detector.

## CLI Tools (`tools/laya_audio_*`)

Built automatically when `BROSOUNDML_TOOLS=ON` (standalone default). Optional
`.opus` and `.flac` decoding enables automatically when `libopus`/`libogg` and
`dr_flac.h` are found at CMake configure time.

| Binary | Purpose |
|---|---|
| `brosoundml_laya_audio_prep` | Cuts AMI meeting chunks from XML annotations and extracts annotated VoxPopuli segments (`pcmselect`) |
| `brosoundml_laya_audio_align` | Runs Parakeet-TDT over utterances and transfers 80 ms word timings onto reference transcripts via Levenshtein alignment |
| `brosoundml_laya_audio_cache` | Applies optional RIR / noise / music augmentation, extracts 3 s windows, and caches FP16 AuT latents (`.lac`) |
| `brosoundml_laya_audio_train` | Trains the projector MLP through `brolm::LayaGrad` (keyword + speaking + word-end + optional text-Laya distillation) or trains a standalone latent head (`--probe`) |
| `brosoundml_laya_audio_eval` | Evaluates projector, probe, energy gate, phoneme spotter, and Parakeet baselines on identical window probes |
| `brosoundml_laya_audio_listen` | Streams utterances hop-by-hop (30 ms) to measure keyword recall, trigger delay, hold retraction, and per-hop latency |
| `brosoundml_laya_audio_labels` | Builds real-label span tables for question evaluation corpora (Timers & Such, SLURP, AMI, CREMA-D) |
| `brosoundml_laya_audio_ask` | Evaluates the 131-question bank (`tools/laya_audio_questions.tsv`) across audio adapter, gold text ceiling, and ASR → text Laya |
| `brosoundml_laya_audio_stream` | Streams short command utterances (`utts`) or long AMI meetings (`meeting`, using `tools/laya_audio_panel.txt`) and emits per-hop traces |

Orchestration scripts for fetching datasets, building mixes, training, and
running sweeps live under `tools/laya_audio_fetch/` (POSIX shell + C++ tools,
zero Python).

### Typical Workflow

```bash
# 1. Align transcripts and cache FP16 AuT window latents
brosoundml_laya_audio_align --manifest <libritts_manifest> --subset train-clean-100 --out $OUT/align_train.tsv
brosoundml_laya_audio_cache --align $OUT/align_train.tsv --out $OUT/train.lac --per-utt 3 --seed 21

# 2. Train projector (or pass --probe for a 2-layer speaking/word-end head)
brosoundml_laya_audio_train \
    --align-train $OUT/align_train.tsv --cache-train $OUT/train.lac \
    --align-dev $OUT/align_dev.tsv --cache-dev $OUT/dev.lac \
    --steps 24000 --out $OUT/proj_mm.mlp

# 3. Evaluate window probes, free-form questions, and streaming hops
brosoundml_laya_audio_eval --vocab-align $OUT/align_train.tsv --train-align $OUT/align_train.tsv \
    --set dev,$OUT/align_dev.tsv,$OUT/dev.lac --proj $OUT/proj_mm.mlp --temperature 1.0 --asr
brosoundml_laya_audio_ask --proj $OUT/proj_mm.mlp --bank tools/laya_audio_questions.tsv ...
brosoundml_laya_audio_stream meeting --proj $OUT/proj_mm.mlp --panel tools/laya_audio_panel.txt ...
```

## Training Data & Licensing

Training uses license-screened real recordings suitable for Apache-2.0 adapter
release (LibriTTS-R, AMI SDM, VoxPopuli en/de/es/fr, speaker-disjoint MSWC,
Timers and Such train-real, OpenSLR 28 simulated RIRs/noises, and
PD/CC-BY-filtered instrumental MUSAN); non-commercial / ODbL sets (SLURP,
CREMA-D) are evaluation-only. Full dataset provenance, per-file MUSAN
attributions, and release notices are maintained in
[`docs/laya-audio-release/`](laya-audio-release/) (`DATA_LICENSES.md`,
`NOTICE`, `ATTRIBUTIONS.tsv`).

## Known Limitations

- **Unseen-word strict recall:** Broadening training vocabulary alone leaves
  unseen-word recall at 1 % FPR around 0.35–0.51; closing that gap likely
  requires LoRA on Laya's lower layers or an ASR confirmation pass.
- **Acoustic coverage:** Children's speech, phone-band audio, languages beyond
  en/de/es/fr, and speech over vocal music are outside the training mix.
- **GPU requirement:** Running a frozen encoder + Laya every 30 ms requires a
  dedicated desktop GPU (not CPU or shared heavy GPU workloads).
- **Checkpoint coupling:** Each trained `.mlp` projector is tied to the specific
  Laya checkpoint hidden space it was trained against.
