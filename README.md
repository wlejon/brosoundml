# brosoundml

[![CI](https://github.com/wlejon/brosoundml/actions/workflows/ci.yml/badge.svg)](https://github.com/wlejon/brosoundml/actions/workflows/ci.yml)
[![CodeQL](https://github.com/wlejon/brosoundml/actions/workflows/codeql.yml/badge.svg)](https://github.com/wlejon/brosoundml/actions/workflows/codeql.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

C++ neural audio inference for the
[bro ecosystem](https://github.com/wlejon/bro/blob/main/docs/ecosystem.md) —
TTS, STT, diarization, neural codecs, stem separation, audio-text scoring, and
keyword spotting in a single `brosoundml::` namespace (plus `brosoundml::g2p::`
for English G2P).

Every model is a graph of [`brotensor`](https://github.com/wlejon/brotensor)
ops with no GPU kernels of its own. Inside [bro](https://github.com/wlejon/bro),
`brosoundml_api` backs `bro.tts`, `bro.stt`, `bro.diar`, `bro.rave`,
`bro.music`, `bro.ear`, `bro.soundml` (`VoiceAgent` / `bro.createVoiceAgent`),
`bro.wake`, `bro.kws`, `bro.sense`, `bro.gesture`, and `bro.listen`.

## Models

Every model runs FP32 on CPU; device-neutral models dispatch through
`brotensor` onto CUDA, Vulkan, or Metal (Device column notes verified GPU
parity).

| Model | Task | Device | Highlights |
|---|---|---|---|
| [Kokoro-82M](docs/kokoro.md) | text → speech | CPU + CUDA | StyleTTS 2 derivative, 24 kHz; in-tree English [G2P](docs/g2p.md) |
| [Qwen3-TTS](docs/qwen-tts.md) | text → speech | CPU + CUDA | 12 Hz multi-codebook, 24 kHz; presets, VoiceDesign, zero-shot clone |
| [OmniVoice](docs/omnivoice.md) | text → speech | CUDA | 600-language masked-diffusion TTS over Higgs codec; duration control |
| [Whisper](docs/whisper.md) | speech → text | CPU + CUDA | Encoder-decoder; HF checkpoints tiny → large-v3 |
| [Parakeet-TDT](docs/parakeet.md) | speech → text | CPU + CUDA | FastConformer + TDT transducer; multilingual 0.6B-v3 + timestamps |
| [Qwen3-ASR](docs/qwen-asr.md) | speech → text | CPU + CUDA | AuT encoder + Qwen3 decoder; 52 languages, language ID, biasing |
| [Sortformer](docs/sortformer.md) | diarization | CPU + CUDA | NEST FastConformer + 18L transformer; streaming 4-speaker cache |
| [HiggsAudio v2](docs/higgs-codec.md) | audio ⇄ codes | CPU + CUDA | 25 Hz × 8-codebook RVQ (DAC + HuBERT semantic); bit-exact codes |
| [RAVE](docs/rave.md) | audio ⇄ latent | CPU + CUDA + Metal + Vulkan | ACIDS/IRCAM v2 neural audio autoencoder; editable PCA latent |
| [YuE2](include/brosoundml/yue2.h) | lyrics + style → song | CUDA | AR–NAR Mixture-of-Transformers (`yue2*.h`, `yue2_vae.h`) + endless streaming (`bro.music`) |
| [CLAP](docs/clap.md) | audio ⇄ text | CPU + CUDA | `laion/larger_clap_general` (HTSAT + RoBERTa, 512-d) |
| [HTDemucs](include/brosoundml/htdemucs.h) | music → stems | CUDA | Demucs v4 `htdemucs_ft` (drums/bass/other/vocals, ~100 dB SDR) |
| [Wake-word](docs/wake-word.md) | spotting | CPU + CUDA | 2D BC-ResNet (PCEN) single-keyword streaming spotter + trainer |
| [Phoneme spotter](docs/phoneme-spotter.md) | open-vocab | CPU + CUDA | PhonemeNet posteriors + streaming template matcher |

Additional modules (`supertonic.h`, `beat.h`, `speaker_encoder.h`,
`cluster_diarizer.h`, `word_align.h`, listening stack, `voice_agent.h`,
`decoder_lora.h`) are listed in
[docs/overview.md](docs/overview.md#additional-library-modules).

## Quick Start

Fetch packed runtime assets from
[`brosoundml-data`](https://huggingface.co/datasets/wlejon/brosoundml-data) via
`scripts/download-brosoundml-data.sh --kokoro` (or convert upstream weights
into `"weights/kokoro"` via
`scripts/download-kokoro.sh && bronze run scripts/convert-kokoro.js`), then
synthesize speech to a 24 kHz mono WAV:

```cpp
#include "brosoundml/kokoro.h"

brosoundml::Kokoro tts;
tts.load("../brosoundml-data/kokoro", brotensor::Device::CPU);
auto voice = tts.load_voice("../brosoundml-data/kokoro/voices/af_heart.bin");

brosoundml::AudioBuffer audio = tts.synthesize(phoneme_ids, voice);
audio.write_wav("out.wav");
```

Use the in-tree English [G2P](docs/g2p.md) (`brosoundml::g2p::Phonemizer`) or
the `brosoundml_synth` CLI to convert raw text into `phoneme_ids` with no
Python dependency.

## Building

A plain clone resolves sibling dependencies (`brotensor`, `brolm`, `broaudio`,
`bromath`, `broimage`, `bronze`, `brass`) from `../<name>` or fetches them at
configure:

```bash
# CPU-only
cmake -B build && cmake --build build --config Release
ctest --test-dir build -C Release

# CUDA or Vulkan (AMD default GPU backend); also -DBROTENSOR_WITH_METAL=ON
cmake -B build -DBROTENSOR_WITH_CUDA=ON
cmake -B build_vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DBROTENSOR_WITH_VULKAN=ON
```

Key CMake options:

| Option | Default | Effect |
|---|---|---|
| `BROTENSOR_WITH_CUDA` / `_METAL` / `_VULKAN` | `OFF` | Enable GPU backend in `brotensor` |
| `BROSOUNDML_ENABLE_API` | `ON` | Build `brosoundml_api` Bronze JavaScript binding |
| `BROSOUNDML_TOOLS` | `ON` standalone | Build CLI tools under `tools/` |
| `BROSOUNDML_TESTS` | `ON` standalone | Build test suite under `tests/` |
| `BROSOUNDML_COVERAGE` | `OFF` | Instrument build for gcov coverage (`--coverage -O0 -g`, GCC/Clang top-level only) |
| `BROSOUNDML_INSTALL` | `OFF` | Install static lib + headers (prefer `add_subdirectory`) |

CI covers CPU builds on Linux (GCC, Clang), Windows (MSVC), and macOS (arm64);
weight-dependent tests skip when checkpoints are absent.

## Documentation

- [docs/overview.md](docs/overview.md) — device parity, additional modules,
  dependencies, `brosoundml-data` lookup, `AudioBuffer` conventions, CI, and
  versioning.
- [docs/g2p.md](docs/g2p.md) — English G2P pipeline and specs:
  [pos_tagger](docs/pos_tagger.md), [lexicon](docs/lexicon.md),
  [morphology](docs/morphology.md), [special_cases](docs/special_cases.md),
  [phonemizer](docs/phonemizer.md).
- Reference & extras: [Qwen3-TTS weights](docs/qwen-tts-weights.md),
  [perf baselines](docs/perf-baselines.md),
  [multi-stream sessions](docs/multi-stream-sessions.md), and every model guide
  under [`docs/`](docs).

## License

[MIT](LICENSE)
