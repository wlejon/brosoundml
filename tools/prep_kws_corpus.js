// Decode a transcribed speech corpus (LibriSpeech / VCTK) into 16 kHz mono
// PCM16 WAVs + manifest.tsv (wav<TAB>text<TAB>tag) using ffmpeg via Bronze.exec.
// Usage: bronze run tools/prep_kws_corpus.js -- <librispeech|vctk> --src DIR --out DIR [options]

const TARGET_SR = 16000;

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffleSeeded(arr, rng) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
  }
}

function walkSuffix(dir, suffix, out = []) {
  for (const name of Bronze.fs.listDir(dir)) {
    const full = Bronze.path.join(dir, name);
    if (Bronze.fs.isDir(full)) walkSuffix(full, suffix, out);
    else if (name.endsWith(suffix)) out.push(full);
  }
  return out;
}

function decodeToWav16k(srcPath, dstPath) {
  Bronze.fs.mkdir(Bronze.path.dirname(dstPath));
  const r = Bronze.exec([
    'ffmpeg', '-v', 'error', '-y', '-i', srcPath,
    '-ac', '1', '-ar', String(TARGET_SR), '-c:a', 'pcm_s16le', dstPath,
  ]);
  if (r.status !== 0) return -1;
  const st = Bronze.fs.stat(dstPath);
  if (!st || !st.isFile || st.size <= 44) return -1;
  return (st.size - 44) / (TARGET_SR * 2);
}

function collectLibriSpeech(args) {
  const subsets = args.subsets.split(',').map((s) => s.trim()).filter(Boolean);
  const perSpeaker = {};
  for (const sub of subsets) {
    const root = Bronze.path.join(args.src, sub);
    if (!Bronze.fs.isDir(root)) { console.error(`missing subset dir: ${root}`); Bronze.exit(1); }
    for (const trans of walkSuffix(root, '.trans.txt')) {
      const chapDir = Bronze.path.dirname(trans);
      const spk = Bronze.path.basename(Bronze.path.dirname(chapDir));
      for (const raw of Bronze.fs.readText(trans).split(/\r?\n/)) {
        const line = raw.trim();
        if (!line) continue;
        const sp = line.indexOf(' ');
        if (sp < 0) continue;
        const uttId = line.slice(0, sp);
        const text = line.slice(sp + 1).trim();
        const flac = Bronze.path.join(chapDir, `${uttId}.flac`);
        if (!text || !Bronze.fs.isFile(flac)) continue;
        (perSpeaker[spk] ||= []).push([flac, text.toLowerCase(), spk]);
      }
    }
  }
  return perSpeaker;
}

function collectVctk(args) {
  const wavRoot = Bronze.path.join(args.src, 'wav48_silence_trimmed');
  const txtRoot = Bronze.path.join(args.src, 'txt');
  if (!Bronze.fs.isDir(wavRoot) || !Bronze.fs.isDir(txtRoot)) {
    console.error(`missing wav48_silence_trimmed/ or txt/ under ${args.src}`);
    Bronze.exit(1);
  }
  const perSpeaker = {};
  for (const txt of walkSuffix(txtRoot, '.txt')) {
    const utt = Bronze.path.stem(txt);
    const spk = Bronze.path.basename(Bronze.path.dirname(txt));
    let flac = Bronze.path.join(wavRoot, spk, `${utt}_mic1.flac`);
    if (!Bronze.fs.isFile(flac)) flac = Bronze.path.join(wavRoot, spk, `${utt}_mic2.flac`);
    if (!Bronze.fs.isFile(flac)) continue;
    const text = Bronze.fs.readText(txt).trim();
    if (!text) continue;
    (perSpeaker[spk] ||= []).push([flac, text, spk]);
  }
  return perSpeaker;
}

function convertCorpus(args, perSpeaker, tagPrefix) {
  const rng = mulberry32(args.seed);
  const rows = [];
  let skipped = 0, totalDur = 0.0;
  const maxUtts = args.maxUtts > 0 ? args.maxUtts : Infinity;

  for (const spk of Object.keys(perSpeaker).sort()) {
    const utts = perSpeaker[spk];
    shuffleSeeded(utts, rng);
    const limit = args.capPerSpeaker > 0 ? Math.min(args.capPerSpeaker, utts.length) : utts.length;
    for (let i = 0; i < limit; i++) {
      if (rows.length >= maxUtts) break;
      const [flac, text, speaker] = utts[i];
      const stem = Bronze.path.stem(flac);
      const rel = `wav/${speaker}/${stem}.wav`;
      const dst = Bronze.path.join(args.out, 'wav', speaker, `${stem}.wav`);
      const dur = decodeToWav16k(flac, dst);
      if (dur < 0 || dur < args.minDur || dur > args.maxDur) {
        if (Bronze.fs.exists(dst)) Bronze.fs.unlink(dst);
        skipped++;
        continue;
      }
      totalDur += dur;
      rows.push(`${rel}\t${text}\t${tagPrefix}-${speaker}`);
      if (rows.length % 2000 === 0) {
        console.log(`  ${rows.length} converted (${(totalDur / 3600.0).toFixed(1)} h) ...`);
      }
    }
    if (rows.length >= maxUtts) break;
  }

  Bronze.fs.mkdir(args.out);
  const manPath = Bronze.path.join(args.out, 'manifest.tsv');
  Bronze.fs.writeText(manPath, rows.length > 0 ? `${rows.join('\n')}\n` : '');
  console.log(`wrote ${rows.length} entries -> ${manPath}`);
  console.log(`done: ${rows.length} utts, ${(totalDur / 3600.0).toFixed(2)} h, skipped ${skipped}, ${Object.keys(perSpeaker).length} speakers`);
}

function printHelp() {
  console.log('Decode a transcribed speech corpus into 16 kHz mono PCM16 WAVs + manifest.tsv (requires ffmpeg).\n');
  console.log('Usage: bronze run tools/prep_kws_corpus.js -- <librispeech|vctk> --src DIR --out DIR [options]');
  console.log('  --src DIR                 corpus root directory (required)');
  console.log('  --out DIR                 output directory (required)');
  console.log('  --subsets LIST            LibriSpeech subsets (default: train-clean-100,train-clean-360)');
  console.log('  --cap-per-speaker INT     max utterances per speaker (default: 100, 0 = no cap)');
  console.log('  --max-utts INT            max total utterances (default: 0 = no cap)');
  console.log('  --min-dur FLOAT           min duration in seconds (default: 1.0)');
  console.log('  --max-dur FLOAT           max duration in seconds (default: 20.0)');
  console.log('  --seed INT                RNG seed (default: 1234)');
}

function parseArgs(argv) {
  const out = {
    cmd: null, src: null, out: null,
    subsets: 'train-clean-100,train-clean-360',
    capPerSpeaker: 100, maxUtts: 0, minDur: 1.0, maxDur: 20.0, seed: 1234, help: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '-h' || a === '--help') out.help = true;
    else if (!out.cmd && (a === 'librispeech' || a === 'vctk')) out.cmd = a;
    else if (a === '--src' && i + 1 < argv.length) out.src = argv[++i];
    else if (a === '--out' && i + 1 < argv.length) out.out = argv[++i];
    else if (a === '--subsets' && i + 1 < argv.length) out.subsets = argv[++i];
    else if (a === '--cap-per-speaker' && i + 1 < argv.length) out.capPerSpeaker = parseInt(argv[++i], 10);
    else if (a === '--max-utts' && i + 1 < argv.length) out.maxUtts = parseInt(argv[++i], 10);
    else if (a === '--min-dur' && i + 1 < argv.length) out.minDur = parseFloat(argv[++i]);
    else if (a === '--max-dur' && i + 1 < argv.length) out.maxDur = parseFloat(argv[++i]);
    else if (a === '--seed' && i + 1 < argv.length) out.seed = parseInt(argv[++i], 10);
    else { console.error(`error: unknown argument: ${a}`); Bronze.exit(2); }
  }
  return out;
}

function main() {
  const args = parseArgs(Bronze.args);
  if (args.help) { printHelp(); return 0; }
  if (!args.cmd || !args.src || !args.out) {
    console.error('error: subcommand (librispeech|vctk), --src, and --out are required');
    return 2;
  }
  if (args.cmd === 'librispeech') convertCorpus(args, collectLibriSpeech(args), 'ls');
  else convertCorpus(args, collectVctk(args), 'vctk');
  return 0;
}

Bronze.exit(main());
