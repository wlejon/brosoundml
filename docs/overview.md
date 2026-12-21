# brosoundml Overview, Dependencies & Conventions

Global reference for `brosoundml`: device execution, additional header-documented
modules, dependencies, data/weight lookup, API conventions, CI, and versioning.

## Device Dispatch & Parity

Every model runs FP32 on CPU. Device-neutral models place weights on the chosen
backend and dispatch the entire forward pass through `brotensor` device ops, so
a CUDA build reproduces the CPU result (a bit-identical token stream for
discrete-token models, and ~1e-5 for continuous codec/vocoder tails).

The same dispatch reaches `brotensor`'s Vulkan and Metal backends (loaders and
tools accept `cuda|vulkan|metal`); the Device column in [README.md](../README.md)
records where each model has been verified against CPU output.

## Additional Library Modules

Beyond the architectures with dedicated guides in `docs/`, these modules are
documented in their public headers under `include/brosoundml/`:

| Header | What |
|---|---|
| `yue2.h`, `yue2_vae.h`, `yue2_stream.h`, `yue2_endless.h` | YuE2-3B AR-NAR Mixture-of-Transformers song generation, 48 kHz stereo VAE decoder, streaming synthesis, and endless radio mode (`bro.music`) |
| `beat.h` | Spectral- and energy-flux onset envelopes + comb beat-phase fitting (`bro.music.beat`) |
| `htdemucs.h` | Demucs v4 `htdemucs_ft` music stem separation (drums / bass / other / vocals), one fine-tuned hybrid-transformer network per stem; `apply_model` segmenting + `torchaudio` resampling; ~100 dB SDR vs reference (CUDA) |
| `supertonic.h` | Supertonic-3, a ~99M flow-matching multilingual TTS recomposed from its ONNX graphs as `brotensor` ops |
| `speaker_encoder.h` | Qwen3-TTS's ECAPA-TDNN speaker encoder on its own (~18 MB) for fast voice-clone enrolment |
| `cluster_diarizer.h` | Embedding + cosine-AHC diarization for similar voices and an unknown speaker count |
| `word_align.h` | Word timings for a known text by forced alignment over Parakeet |
| `listen_bus.h`, `sensor_hub.h`, `gesture_spotter.h` | The listening stack: one shared streaming front-end, model-free acoustic sensors (VAD, onset, tonality), and non-speech gesture matching |
| `voice_agent.h` | Streaming duplex voice-agent harness coordinating the pieces above (`bro.soundml.VoiceAgent` / `bro.createVoiceAgent`) |
| `decoder_lora.h` | Trainable LoRA over Kokoro's decoder style projections |

## Dependencies & Build Details

`brosoundml` ships no GPU kernels of its own. All compute (and all GPU work)
runs inside `brotensor` (FFT/STFT, 1D/2D convolution, vocoder/codec
activations, codec quantization, resampling, autoregressive sampling).

| Library | Role |
|---|---|
| [`brotensor`](https://github.com/wlejon/brotensor) | Unified `Tensor` + device-neutral op surface (including the audio op family) where every model runs |
| [`brolm`](https://github.com/wlejon/brolm) | Tokenizers used by speech models (`brolm::whisper::Tokenizer`, Qwen BPE, `brolm::t5::Tokenizer`) |
| [`broaudio`](https://github.com/wlejon/broaudio) | Audio engine the listening stack's host runs on (needs SDL3) |
| [`bromath`](https://github.com/wlejon/bromath) | Header-only math (Vec/Quat/Mat, easing) |
| [`broimage`](https://github.com/wlejon/broimage) | Not used directly; `brolm` needs it, so it is resolved here too |

A plain clone is all it takes. Each ecosystem dependency is declared via
`bro_dependency()` in `CMakeLists.txt` (`cmake/bro_deps.cmake`) and resolves in
ecosystem order:

1. A target that already exists (a superbuild such as `bro` added it) wins.
2. A working tree beside this repo, `../<name>` (override with
   `-DFETCHCONTENT_SOURCE_DIR_<NAME>=<path>`).
3. The head of its `main` branch (or the commit named by a release tag's
   `cmake/bro_lock.cmake`), fetched at configure.

The configure log reports where each dependency came from.
[bronze](https://github.com/wlejon/bronze) and
[brass](https://github.com/wlejon/brass) compile inside this build tree because
`brosoundml_api` (the JavaScript binding `bro` links) binds across `bronze`'s
C++ embed boundary and must compile against the same `bronze` as the host
program. Only third-party `SDL` (`SDL3-static`, fetched on standalone MSVC
builds for static-CRT `/MT` parity) is pinned to a specific commit in
`CMakeLists.txt`.

### CMake Options & Platform Build Notes

| Option | Default | Effect |
|---|---|---|
| `BROTENSOR_WITH_CUDA` / `_METAL` / `_VULKAN` | `OFF` | Forward GPU backend selection to `brotensor` (Vulkan is the AMD path) |
| `BROSOUNDML_ENABLE_API` | `ON` | Build `brosoundml_api` (`bronze` JS binding) |
| `BROSOUNDML_TOOLS` | `ON` standalone | Build CLI drivers under `tools/` |
| `BROSOUNDML_TESTS` | `ON` standalone | Build ctest suite under `tests/` |
| `BROSOUNDML_COVERAGE` | `OFF` | Instrument build for gcov coverage (`--coverage -O0 -g`, GCC/Clang top-level only) |
| `BROSOUNDML_INSTALL` | `OFF` | Install static lib and public headers (prefer `add_subdirectory`, no package config) |

- On Windows, use the Visual Studio multi-config generator (`--config` picks
  the config); on Linux/macOS, use a separate build dir per config.

## Data and Weights

`brosoundml` ships **code only** (no trained weights, packed data, or voice
packs are checked into this repo). Built assets (POS tagger weights, packed
English lexicon, Kokoro voice packs, wake-word and phoneme checkpoints) live in
[`brosoundml-data`](https://huggingface.co/datasets/wlejon/brosoundml-data) and
are fetched with `scripts/download-brosoundml-data.sh [--out-dir D] [--kokoro]`.

Loaders take explicit file paths; the application or CLI tools resolve them
using the convention: caller-supplied path > `BROSOUNDML_DATA_DIR` env var >
`../brosoundml-data`. The library never touches the filesystem beyond the paths
handed to it. `scripts/` holds upstream-checkpoint converters and downloaders
(`convert-kokoro.js`, `convert-clap.js`, `download-qwen-tts.sh`, …).

## API Conventions

- **`AudioBuffer` is the waveform currency:** mono FP32 PCM nominally in
  `[-1, 1]` carrying its `sample_rate`. Synthesis returns one; file I/O
  consumes one. Long-running loops poll a `CancelCheck` (see
  `include/brosoundml/audio.h`).
- **Heavy model state lives behind a pImpl** so public headers stay free of
  `brotensor` module internals.
- **Errors throw `std::runtime_error`** with a
  `"brosoundml: <where>: <reason>"` message matching `brotensor`.

## CI & Versioning

CI (`pull_request` and `workflow_dispatch`) builds and tests a plain clone on
Linux (GCC + Clang), Windows (MSVC), and macOS/arm64 against each sibling's
`main` branch. CI has no GPU and runs the CPU backend only; CUDA, Vulkan, and
Metal are verified on real hardware.

Trained weights are not checked in, so model tests gate on checkpoints being
present and skip real-weight paths when absent. A green CI run therefore
confirms compilation across platforms and weight-free tests (DSP, G2P chain,
tokenizer adapters, module shape/finiteness checks), while real-weight audio
quality is checked on hardware holding the weights.

Coverage of `src/` + `include/brosoundml/` lands in each run's job summary
(`-DBROSOUNDML_COVERAGE=ON` locally; GCC/Clang only), understating model
forward passes for the same reason. [CodeQL](../.github/workflows/codeql.yml)
runs weekly, on pull requests, and on manual dispatch, targeting decoders and
parsers (PCM buffers, safetensors checkpoints, and packed lexicon / voice-pack /
tagger blobs).

**Versioning:** Pre-1.0. Consumers vendor this repo via `add_subdirectory` and
build from source, so a tag is a pin point rather than a compatibility promise.
