# AGENTS.md: brosoundml

## Role & Boundaries

`brosoundml` is the pure C++20 neural audio inference library for the **bro** ecosystem, exposing one flat `brosoundml::` namespace (plus `brosoundml::g2p::` for the in-tree English G2P pipeline).

- **Zero GPU kernels in `brosoundml`.** Every model composes `<brotensor/ops.h>` (FFT/STFT, conv1d/2d, vocoder/codec activations, VQ, resampling, sampling, graph capture on CUDA/Vulkan). If an op is missing, add it to `../brotensor`.
- **Models & modules:**
  - **TTS:** Kokoro-82M (`kokoro.h`, `decoder_lora.h`, in-tree English `g2p/`), Qwen3-TTS (`qwen_tts.h`, `speaker_encoder.h`), OmniVoice (`omnivoice.h`), Supertonic-3 (`supertonic.h`).
  - **STT & alignment:** Whisper (`whisper.h`), Parakeet-TDT (`parakeet.h`, `fastconformer.h`), Qwen3-ASR (`qwen_asr.h`), forced word alignment (`word_align.h`).
  - **Diarization:** Sortformer streaming diarizer (`sortformer.h`), embedding/AHC diarizer (`cluster_diarizer.h`).
  - **Codecs, music & audio-text:** HiggsAudio v2 codec (`higgs_codec.h`), RAVE (`rave.h`), YuE2 song generation + endless streaming (`yue2.h`, `yue2_vae.h`, `yue2_stream.h`, `yue2_endless.h`), beat-phase sensors (`beat.h`), HTDemucs stem separation (`htdemucs.h`), CLAP (`clap.h`).
  - **Always-on listening & voice agent:** Wake-word 2D BC-ResNet (`wake.h`, `bc_resnet2d.h`), open-vocab PhonemeSpotter (`phoneme_spotter.h`, `phoneme_model.h`), shared listening stack (`listen_bus.h`, `sensor_hub.h`, `gesture_spotter.h`), duplex voice agent (`voice_agent.h`).
- **JavaScript binding (`brosoundml_api`):** Mounts `bro.tts`, `bro.stt`, `bro.diar`, `bro.rave`, `bro.music`, `bro.ear`, `bro.soundml` (`VoiceAgent`, `BcResnet2d`, `createVoiceAgent`), `bro.createVoiceAgent`, `bro.wake`, `bro.kws`, `bro.sense`, `bro.gesture`, and `bro.listen`.
- **Sibling dependencies** (`cmake/bro_deps.cmake`, tracking `main`): `bromath`, `bronze` (+ `brass`), `brotensor`, `broimage` (via `brolm`), `brolm`, `broaudio`. Standalone MSVC builds also fetch third-party `SDL` (`SDL3-static`) at its pinned commit for `/MT` CRT parity.

## Build & Test

```bash
# Linux / macOS (Ninja, single-config)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure

# GPU backends (forward to brotensor)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBROTENSOR_WITH_CUDA=ON
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBROTENSOR_WITH_METAL=ON
cmake -B build_vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DBROTENSOR_WITH_VULKAN=ON

# Windows (MSVC multi-config)
cmake -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

- **Device selection:** Tools use `tools/tool_device.h` (`--device auto|cpu|gpu|cuda|vulkan|vk|metal`); tests use `tests/test_device.h` (`brosoundml_test::preferred_gpu()`). Never hard-code `Device::CUDA`.
- **Weight-gated tests** skip cleanly when checkpoints are absent.

## CMake Options & Targets

| Option | Default | Effect |
|---|---|---|
| `BROTENSOR_WITH_CUDA` / `_METAL` / `_VULKAN` | `OFF` | Forward GPU backend selection to `brotensor` |
| `BROSOUNDML_ENABLE_API` | `ON` | Build `brosoundml_api` Bronze JS binding |
| `BROSOUNDML_TOOLS` | `ON` standalone | Build CLI drivers under `tools/` (incl. `brosoundml_laya_audio_*`) |
| `BROSOUNDML_TESTS` | `ON` standalone | Build ctest suite under `tests/` |
| `BROSOUNDML_COVERAGE` | `OFF` | Instrument build for gcov (`--coverage -O0 -g`, GCC/Clang top-level only) |
| `BROSOUNDML_INSTALL` | `OFF` | Install static lib + headers (prefer `add_subdirectory`, no package config) |

**Library targets:** `brosoundml` (`brosoundml::brosoundml`), `brosoundml_api` (`src/api/`).

## Weights & Data Paths

- Runtime data assets (G2P lexicon, POS tagger, wake-word and phoneme models, optional Kokoro) live in the Hugging Face dataset [`wlejon/brosoundml-data`](https://huggingface.co/datasets/wlejon/brosoundml-data); fetch with `scripts/download-brosoundml-data.sh [--out-dir D] [--kokoro]`.
- Path resolution convention for tools/apps: **caller-supplied path > `BROSOUNDML_DATA_DIR` > `../brosoundml-data`**. The library itself only reads explicit paths passed to `load()`.
- Upstream model checkpoints live under gitignored `weights/` via `scripts/download-*.sh` + Bronze JS converters (`scripts/convert-*.js`).

## Directory Map

```
include/brosoundml/     Public headers (pImpl pipelines, AudioBuffer, modules, g2p/, api.h)
src/                    Implementations + src/g2p/
src/api/                brosoundml_api Bronze JS binding (bro.tts/stt/diar/rave/music/ear/voiceAgent/listen/...)
tools/                  CLI drivers, trainers, benchmarks, laya_audio_* tools, tool_device.h
tests/                  Unit, parity & session tests (ctest) + test_device.h
scripts/                Weight/data downloaders (shell) and offline converters (Bronze JS)
docs/                   Architecture/model guides + docs/laya-audio-release/ (legal/license files)
weights/                Local checkpoints (gitignored)
```

## Load-Bearing Invariants

- **File size:** Keep all source files strictly `< 1,000` lines; decompose before crossing.
- **Sibling edits:** Edit sibling repos in `../<name>`, never in `_deps/<name>-src`.
- **Dependencies track `main`:** Ecosystem siblings resolve via `cmake/bro_deps.cmake` (existing target → `../<name>` → GitHub `main`); only third-party `SDL` on standalone MSVC is pinned.
- **Zero Python:** Pure C++20 runtime/build/tests; scripts use POSIX shell and Bronze JS only.
- **Multi-stream sessions & API rules:** `AudioBuffer` (mono FP32 PCM) + `CancelCheck`, heavy state behind pImpl, throw `std::runtime_error("brosoundml: <where>: <reason>")`, and follow the load-once `shared_ptr<const Model>` + per-stream `<Model>Session` contract (`docs/multi-stream-sessions.md`).
- **Legal files:** Never edit or delete `docs/laya-audio-release/` (`NOTICE`, `DATA_LICENSES.md`, `ATTRIBUTIONS.tsv`).
