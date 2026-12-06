// Build a real two-speaker clip from two distinct Kokoro voices and report the
// ground-truth turn spans for Sortformer diarization checks.
// Usage: bronze run scripts/sortformer_twospk_probe.js -- [--voice-a DIR] [--voice-b DIR] [--voice-c DIR] [--turns N] [--gap SEC] [--out WAV]

import { readWavPcm16Mono, scriptRepoRoot, writeWavPcm16Mono } from './lib/torch_safetensors.js';

function readWavMono16k(path) {
  const { sampleRate: sr, samples } = readWavPcm16Mono(path, { allowDownmix: true });
  const mono = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i++) mono[i] = samples[i] / 32768.0;
  if (sr === 16000) return mono;
  const ratio = 16000 / sr;
  const m = Math.floor(mono.length * ratio);
  const out = new Float32Array(m);
  for (let i = 0; i < m; i++) {
    const t = i / ratio;
    const j = Math.floor(t);
    const f = t - j;
    const a0 = j < mono.length ? mono[j] : 0.0;
    const a1 = j + 1 < mono.length ? mono[j + 1] : a0;
    out[i] = a0 * (1 - f) + a1 * f;
  }
  return out;
}

function listSynthWavs(dir) {
  if (!Bronze.fs.isDir(dir)) return [];
  return Bronze.fs.listDir(dir)
    .filter((f) => f.startsWith('synth_') && f.endsWith('.wav'))
    .sort()
    .map((f) => Bronze.path.join(dir, f));
}

function parseArgs(argv, repo) {
  const out = {
    voiceA: Bronze.path.join(repo, 'weights/kokoro/out/af_bella'),
    voiceB: Bronze.path.join(repo, 'weights/kokoro/out/bf_emma'),
    voiceC: '',
    turns: 3,
    gap: 0.4,
    out: Bronze.path.join(repo, 'weights/sortformer/4spk-v2.1/twospk.wav'),
    help: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '-h' || a === '--help') out.help = true;
    else if (a === '--voice-a' && i + 1 < argv.length) out.voiceA = argv[++i];
    else if (a === '--voice-b' && i + 1 < argv.length) out.voiceB = argv[++i];
    else if (a === '--voice-c' && i + 1 < argv.length) out.voiceC = argv[++i];
    else if (a === '--turns' && i + 1 < argv.length) out.turns = parseInt(argv[++i], 10);
    else if (a === '--gap' && i + 1 < argv.length) out.gap = parseFloat(argv[++i]);
    else if (a === '--out' && i + 1 < argv.length) out.out = argv[++i];
    else { console.error(`error: unknown argument: ${a}`); Bronze.exit(2); }
  }
  return out;
}

function main() {
  const repo = scriptRepoRoot(import.meta.url);
  const args = parseArgs(Bronze.args, repo);
  if (args.help) {
    console.log('Build a multi-speaker 16 kHz mono WAV probe and print ground-truth turn spans.\n');
    console.log('Usage: bronze run scripts/sortformer_twospk_probe.js -- [options]');
    console.log(`  --voice-a DIR   first voice dir (default: ${args.voiceA})`);
    console.log(`  --voice-b DIR   second voice dir (default: ${args.voiceB})`);
    console.log('  --voice-c DIR   optional third voice dir');
    console.log('  --turns N       turns per speaker (default: 3)');
    console.log('  --gap SEC       silence between turns in seconds (default: 0.4)');
    console.log(`  --out WAV       output path (default: ${args.out})`);
    return 0;
  }

  const aClips = listSynthWavs(args.voiceA);
  const bClips = listSynthWavs(args.voiceB);
  if (aClips.length === 0 || bClips.length === 0) {
    console.error(`no synth_*.wav under ${args.voiceA} or ${args.voiceB}`);
    return 1;
  }

  const voices = [
    [`A:${Bronze.path.basename(args.voiceA)}`, aClips],
    [`B:${Bronze.path.basename(args.voiceB)}`, bClips],
  ];
  if (args.voiceC) {
    const cClips = listSynthWavs(args.voiceC);
    if (cClips.length > 0) voices.push([`C:${Bronze.path.basename(args.voiceC)}`, cClips]);
  }

  const gapLen = Math.floor(args.gap * 16000);
  const chunks = [];
  const spans = [];
  let totalSamples = 0;
  for (let k = 0; k < args.turns; k++) {
    for (const [label, clips] of voices) {
      const clip = clips[k % clips.length];
      const pcm = readWavMono16k(clip);
      const start = totalSamples / 16000;
      chunks.push(pcm);
      totalSamples += pcm.length;
      const end = totalSamples / 16000;
      spans.push([label, start, end, Bronze.path.basename(clip)]);
      if (gapLen > 0) {
        chunks.push(new Float32Array(gapLen));
        totalSamples += gapLen;
      }
    }
  }

  const pcm16 = new Int16Array(totalSamples);
  let off = 0;
  for (const ch of chunks) {
    for (let i = 0; i < ch.length; i++) {
      pcm16[off++] = Math.max(-32768, Math.min(32767, Math.trunc(ch[i] * 32767)));
    }
  }

  Bronze.fs.mkdir(Bronze.path.dirname(args.out));
  writeWavPcm16Mono(args.out, 16000, pcm16);
  console.log(`wrote ${args.out}  (${(totalSamples / 16000).toFixed(2)}s, 16 kHz mono)`);
  console.log('ground-truth turns (speaker A = voice-a, B = voice-b):');
  for (const [label, s, e, name] of spans) {
    console.log(`  [${s.toFixed(2).padStart(6)}, ${e.toFixed(2).padStart(6)})  ${label.padEnd(18)}  ${name}`);
  }
  return 0;
}

Bronze.exit(main());
