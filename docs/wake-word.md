# Wake-word

A small streaming convolutional keyword spotter that fires once when a single
target keyword (`"computer"` is the first target) is spoken. It is designed for
an always-on mic loop — feature extract and forward pass are each a
low-millisecond per-frame cost — and `WakeWord::feed()` buffers arbitrary chunk
sizes, advancing the streaming front-end and model one 10 ms frame at a time,
returning true exactly once per detected event. Detector policy (threshold /
smoothing / refractory) is caller-tunable at runtime; the front-end and model
hyperparameters come from the weights file.

For an *open-vocabulary* spotter — enroll any word by typing it, no per-keyword
training — see [phoneme-spotter.md](phoneme-spotter.md).

Public surface: `include/brosoundml/wake.h` (the `WakeWord` detector — front-end
+ model + policy), `include/brosoundml/bc_resnet2d.h` (the shipped 2D BC-ResNet
model: forward, streaming, `train_step`), `include/brosoundml/mel.h` (the shared
log-mel/PCEN front-end), `include/brosoundml/wake_data.h` (the training-dataset
binary format).

## Model — 2D BC-ResNet on PCEN features

The detector is a 2D Broadcasted-Residual network (Kim et al., Interspeech 2021)
using the `'BWK2'` checkpoint format (`WakeWord::load()` requires `'BWK2'` and
rejects unsupported formats).

- **Front-end.** A **PCEN** mel front-end (per-channel energy normalization that
  cancels mic/channel spectral tilt), not plain log-mel — the runtime front-end
  is forced to PCEN to match how the 2D recipe is trained (`wake.cpp`).
- **Trunk.** The input is a single-channel (freq × time) image; convolutions
  slide over both axes with weights shared across frequency. Each Broadcasted-
  Residual block splits into `f2` (frequency-depthwise conv2d + SubSpectralNorm +
  ReLU) and `f1` (frequency-average-pool → causal temporal-depthwise conv + BN →
  broadcast back over frequency), summed with a residual and mixed by a 1×1
  pointwise conv. Time convolutions are strictly causal (left-pad only), so a
  streaming forward emits a logit the moment a frame arrives (≤30 ms
  end-of-word→fire budget).
- **Head.** Frequency-average-pool → temporal global-average-pool over the
  receptive-field window → `Linear(C_last → 1)` → a single logit.

`BcResnet2d` is device-neutral: `WakeWord::load()` takes a `brotensor::Device`
(default CPU) and the trunk runs on CPU or CUDA.

## Detection policy

`feed()` buffers arbitrary chunk sizes and advances the front-end and model one
10 ms frame at a time. A fire requires: the streaming GAP ring to be warmed up
(suppressed until it fills — `gap_window_frames()` frames after a reset), then a
2-of-3 smoother over the per-frame logit, then a `refractory_ms` debounce — and
returns true at most once per `feed()` call. Threshold, smoothing window, and
refractory are caller-tunable at runtime (`set_threshold` / `set_smoothing` /
`set_refractory_ms`, mirrored into relaxed atomics for the audio thread).

## Training toolchain

The full Kokoro-driven training toolchain lives in `tools/`:

**AGC-free recipe.** Every dataset clip is written at a random presentation
level (peak uniform in dB over [-45, -3], `brosoundml::random_level`, drawn
after the channel sim's level-sensitive DRC and the SNR mix) — never at a
fixed normalized peak. The model is therefore level-invariant and consumes the
listen bus's raw (no-AGC) stream directly; PCEN cancels static gain while the
level draw covers the quiet regime where PCEN's normalization fades toward
`pcen_eps`. Measured on 46.5k streaming clips: FRR 0.57% / FPR 1.99% at
threshold 0.55, and FRR 0.71% / FPR 1.19% at threshold 0.95; a positive clip
rendered across -3 to -40 dBFS fires at score 1.0000 at every level
(`bronze run scripts/level_probe.js`).

| Tool | Role |
|---|---|
| `brosoundml_wake_synth` | Kokoro-driven dataset builder (positive/negative clips) |
| `brosoundml_wake_inspect` | dataset validator |
| `brosoundml_wake_train` | backward + Adam + BCE-with-logits |
| `brosoundml_wake_test` | held-out evaluation |
| `brosoundml_wake_probe` / `_melcmp` | front-end / mel diagnostics |

## brotensor op coverage

The PCEN mel front-end (`stft` + `complex_abs` + mel matmul + PCEN), `conv2d`
(depthwise `f2`/`f1` + pointwise mix) + `batch_norm` + `relu`, frequency-average
and temporal global-average pools, and a `linear` head. SubSpectralNorm is the
one module with a hand-rolled backward; everything else reuses brotensor's
conv2d / batch_norm / relu / linear forward+backward. Batch norm is fused into
the preceding conv at inference (`fuse_bn()`), so it costs no runtime op; the
training toolchain composes BN inline and uses a fused BCE-with-logits and Adam.
