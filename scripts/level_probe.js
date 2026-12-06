// Level-invariance probe: write copies of one WAV peak-normalized to a set
// of dBFS targets, for wake_test --wav. 16-bit mono PCM in/out.
// Usage: bronze run scripts/level_probe.js -- <src.wav> <out_prefix> [db1 db2 ...]

import { readWavPcm16Mono, writeWavPcm16Mono } from './lib/torch_safetensors.js';

function main() {
  const argv = Bronze.args;
  if (argv.length < 2 || argv.includes('-h') || argv.includes('--help')) {
    console.log('Level-invariance probe: peak-normalize a 16-bit mono PCM WAV to dBFS targets.\n');
    console.log('Usage: bronze run scripts/level_probe.js -- <src.wav> <out_prefix> [db1 db2 ...]');
    console.log('  Default targets: -40 -20 -6');
    return argv.includes('-h') || argv.includes('--help') ? 0 : 2;
  }

  const src = argv[0];
  const outPrefix = argv[1];
  const targetsDb = argv.length > 2 ? argv.slice(2).map(Number) : [-40.0, -20.0, -6.0];

  const { sampleRate, samples } = readWavPcm16Mono(src);
  let maxAbs = 0;
  for (let i = 0; i < samples.length; i++) {
    const a = Math.abs(samples[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const peak = maxAbs / 32768.0;
  if (peak <= 0) {
    console.error(`error: ${src} is silent (peak = 0)`);
    return 1;
  }

  const scaled = new Int16Array(samples.length);
  for (const db of targetsDb) {
    const g = (10.0 ** (db / 20.0)) / peak;
    for (let i = 0; i < samples.length; i++) {
      scaled[i] = Math.max(-32768, Math.min(32767, Math.round(samples[i] * g)));
    }
    const outPath = `${outPrefix}_${Math.trunc(-db)}db.wav`;
    writeWavPcm16Mono(outPath, sampleRate, scaled);
    console.log(outPath);
  }
  return 0;
}

Bronze.exit(main());
