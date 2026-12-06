# Whisper

OpenAI's encoder-decoder speech-to-text model. brosoundml targets the HF
transformers checkpoints (`whisper-tiny` / `-base` / `-small` / `-medium` /
`-large-v3`) — `config.json` + `model.safetensors` in a model directory.
Tokenization is delegated to `brolm::whisper::Tokenizer`; brosoundml itself
takes already-tokenized prompts and emits token ids.

Public surface: `include/brosoundml/whisper.h` (`WhisperConfig`, the
encoder/decoder pipeline), `include/brosoundml/whisper_modules.h` (conv stems,
the cross-attention decoder).

## Pipeline

```
   1. Log-mel front-end  16 kHz mono PCM ─▶ log-mel spectrogram
                         (num_mel_bins × 3000 frames, 30 s padded/truncated).
                         stft + mel-filterbank matmul + log.
   2. Encoder            two conv1d stems (the second strided ×2) + sinusoidal
                         positional embeddings + a pre-LN Transformer stack.
   3. Decoder            cross-attention Transformer with a KV cache,
                         autoregressive greedy decode.
   4. Tokenizer          brolm::whisper::Tokenizer (external) maps id ─▶ text.
```

## Streaming and long-form

`transcribe()` has a `TranscribeOptions` overload for realtime use:

- **`on_token`** fires per decoded id so a caller can emit partial text
  mid-utterance instead of waiting for the whole clip.
- **`timestamp_begin_id`** opts into sequential long-form decode — audio past the
  fixed 30 s log-mel window is split into 30 s segments and advanced by each
  segment's last emitted timestamp (falling back to full-30 s hops) instead of
  being truncated. Only that single int crosses the tokenizer boundary; the
  caller still owns `build_prompt` / `decode`
  (`brolm::whisper::Tokenizer::first_timestamp_id()` supplies it).
- **`no_timestamps_id`** forbids the greedy loop from ever selecting
  `<|notimestamps|>`. Pass it (`Tokenizer::no_timestamps_id()`) whenever you
  want timings at all. Building the prompt with `with_timestamps=true` only
  *omits* the token from the prefix — it does not stop the decoder generating
  it, and whisper-tiny does exactly that on a clean 11 s clip, after which the
  segment carries no timestamp and seek degrades to blind 30 s hops. HF's
  Whisper names the same token in `generation_config.json`
  (`no_timestamps_token_id`) and forces its logit to -inf when timestamps are
  requested; brosoundml reads no generation_config, so the id comes from the
  caller. The suppression is free — the greedy argmax already materialises the
  logits row on the host, so it is one skipped index rather than a masking
  kernel per token.

Measured on an RTX 4090, large-v3, an 11 s clip: without `no_timestamps_id` the
run returns 0 timestamps; with it, `<|0.00|> … <|11.00|>`.

The CLI's `--stream` flag and its automatic long-form for >30 s clips drive
both.

The timestamps a segment emits are **window-relative** — every 30 s window
restarts at `<|0.00|>` — so absolute time needs to know which window a token
fell in. Two things answer that, and a long-form caller placing timestamps needs
one of them:

- **`Transcription::windows`** — `{start_seconds, first_token}` per window,
  indexing the returned id stream. Enough to place every timestamp after the
  fact.
- **`TranscribeOptions::on_window`** — the same offset, delivered as each window
  opens and before any of its tokens reach `on_token`. For a caller emitting
  text live.

Without either, a `<|10.38|>` in the flat stream is 10.38 s into *some* window
and there is nothing to say which.

### Inputs longer than memory

The `AudioBuffer` overloads hold the whole input: mono 16 kHz float is ~115 MB
an hour, so a six-hour recording is a 690 MB allocation before the model sees a
sample. `TranscribeOptions`' sibling overload takes an **`AudioReader`** —
`(from_sample, dst, frames) -> written` — and holds one 30 s window (1.9 MB) at
a time, so the length of the input stops being a limit.

It is *seekable* rather than a pull because Whisper's sequential long-form decode
re-reads: each window advances by the last timestamp the decoder emitted, which
is usually less than a full 30 s, so consecutive windows overlap. A source that
could only go forwards could not serve the algorithm.

The buffer overloads are implemented as a reader over the buffer, so there is one
windowing body and one piece of seek arithmetic rather than two that can drift.

## brotensor op coverage

`stft` + a host power loop + `matmul` (mel front-end), `conv1d`, `gelu`,
`layer_norm`, `embedding_lookup`. Encoder self-attention uses brosoundml's FP32
`MHA` module (`modules.h`); the decoder's causal self-attention and cross-
attention are free functions over a KV cache — `flash_attention_forward` on
CPU, FP32 `flash_attention_windowed_forward` on GPU so the cached K/V never
round-trips through FP16. Device-neutral CPU + CUDA: weights load to the
requested device and the encoder/decoder forwards stay on-device (one logits
download per decode step). On a GPU every projection weight (attention, MLP,
the LM head) stays 16 bit (BF16 from a BF16 checkpoint, else FP16), read by
`linear_forward_batched` against the FP32 activations; norms, biases,
embeddings and the convolutions are FP32. large-v3 transcribes the 11 s test
clip in 1.25 s end to end on a 4090, load included. Greedy token selection is a host argmax, not a
`sample_logits` op.

## Tools

- `brosoundml_transcribe` — WAV → text (also `--stream`).

Weights are validated/converted by `bronze run scripts/convert-whisper.js` and fetched by
`scripts/download-whisper.sh`.
