// Convert an upstream Kokoro-82M checkpoint to brosoundml's expected layout.
// Usage: bronze run scripts/convert-kokoro.js -- [--src DIR] [--dst DIR] [--dump-keys] [--force]

import {
  fmtInt, fmtShape, isTensor, loadTorchStateDict,
  scriptRepoRoot, tensorNumel, toFloat32Array, writeSafetensors,
} from './lib/torch_safetensors.js';

function isPlainDict(v) {
  return Boolean(v && typeof v === 'object' && !Array.isArray(v) && !isTensor(v) && !v.__obj__);
}

function flattenStateDict(blob) {
  if (!isPlainDict(blob)) return blob;
  const vals = Object.values(blob);
  if (vals.length > 0 && vals.every((v) => isPlainDict(v))) {
    const flat = {};
    for (const [group, sd] of Object.entries(blob)) {
      for (const [name, tensor] of Object.entries(sd)) flat[`${group}.${name}`] = tensor;
    }
    return flat;
  }
  if (isPlainDict(blob.state_dict)) return blob.state_dict;
  if (isPlainDict(blob.model)) return blob.model;
  return blob;
}

function fuseWeightNorm(state, metaOnly) {
  const fused = {};
  const pairs = {};
  for (const [name, value] of Object.entries(state)) {
    if (!isTensor(value)) { fused[name] = value; continue; }
    if (name.endsWith('.weight_g')) {
      const stem = name.slice(0, -'.weight_g'.length);
      (pairs[stem] ||= {}).g = value;
    } else if (name.endsWith('.weight_v')) {
      const stem = name.slice(0, -'.weight_v'.length);
      (pairs[stem] ||= {}).v = value;
    } else {
      fused[name] = value;
    }
  }
  for (const [stem, parts] of Object.entries(pairs)) {
    if (!parts.g || !parts.v) {
      for (const [half, t] of Object.entries(parts)) fused[`${stem}.weight_${half}`] = t;
      continue;
    }
    const { g, v } = parts;
    if (metaOnly) {
      fused[`${stem}.weight`] = { __tensor__: true, dtype: 'F32', shape: v.shape, data: null };
      continue;
    }
    const gF32 = toFloat32Array(g);
    const vF32 = toFloat32Array(v);
    const total = tensorNumel(v.shape);
    const outer = v.shape.length > 0 ? v.shape[0] : 1;
    const inner = outer > 0 ? total / outer : 0;
    const out = new Float32Array(total);
    for (let o = 0; o < outer; o++) {
      let sq = 0;
      const base = o * inner;
      for (let i = 0; i < inner; i++) { const x = vF32[base + i]; sq += x * x; }
      const denom = Math.max(Math.sqrt(sq), 1e-12);
      const scale = (gF32.length === 1 ? gF32[0] : gF32[o]) / denom;
      for (let i = 0; i < inner; i++) out[base + i] = vF32[base + i] * scale;
    }
    fused[`${stem}.weight`] = { __tensor__: true, dtype: 'F32', shape: v.shape, data: out };
  }
  return fused;
}

function dumpKeys(state) {
  const rows = [];
  for (const [name, t] of Object.entries(state)) {
    if (isTensor(t)) rows.push([name, t.shape, t.dtype]);
  }
  rows.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
  let width = 0;
  for (const [n] of rows) if (n.length > width) width = n.length;
  for (const [name, shape, dtype] of rows) {
    console.log(`  ${name.padEnd(width)}  ${fmtShape(shape)}  ${dtype}`);
  }
  console.log(`\n${rows.length} tensors`);
}

function writeVoiceBin(ptPath, binPath) {
  const voice = loadTorchStateDict(ptPath);
  if (!isTensor(voice)) throw new Error(`voice ${Bronze.path.basename(ptPath)} is not a tensor`);
  let shape = voice.shape.slice();
  if (shape.length === 3 && shape[1] === 1) shape = [shape[0], shape[2]];
  if (shape.length !== 2) {
    throw new Error(`voice ${Bronze.path.basename(ptPath)} has unexpected shape ${fmtShape(voice.shape)} (want 2D after squeezing singleton middle dim)`);
  }
  const f32 = toFloat32Array(voice);
  Bronze.fs.mkdir(Bronze.path.dirname(binPath));
  Bronze.fs.writeBytes(binPath, new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength));
  return [shape[0], shape[1]];
}

function parseArgs(argv, defaultSrc) {
  const out = { src: defaultSrc, dst: null, dumpKeys: false, force: false, help: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '-h' || a === '--help') out.help = true;
    else if (a === '--dump-keys') out.dumpKeys = true;
    else if (a === '--force') out.force = true;
    else if (a === '--src' && i + 1 < argv.length) out.src = argv[++i];
    else if (a === '--dst' && i + 1 < argv.length) out.dst = argv[++i];
    else { console.error(`error: unknown argument: ${a}`); Bronze.exit(2); }
  }
  return out;
}

function main() {
  const repoRoot = scriptRepoRoot(import.meta.url);
  const defaultSrc = Bronze.path.join(repoRoot, 'weights', 'kokoro');
  const args = parseArgs(Bronze.args, defaultSrc);
  if (args.help) {
    console.log('Convert an upstream Kokoro-82M checkpoint to brosoundml\'s expected layout.\n');
    console.log('Usage: bronze run scripts/convert-kokoro.js -- [--src DIR] [--dst DIR] [--dump-keys] [--force]');
    console.log(`  --src DIR       upstream directory (default: ${defaultSrc})`);
    console.log('  --dst DIR       output directory (default: same as --src)');
    console.log('  --dump-keys     print every (name, shape, dtype) row and exit');
    console.log('  --force         overwrite existing model.safetensors / voices/*.bin');
    return 0;
  }

  const src = args.src;
  const dst = args.dst || args.src;
  if (!Bronze.fs.exists(src)) {
    console.error(`error: source dir ${src} does not exist — run scripts/download-kokoro.sh first`);
    return 2;
  }
  const pth = Bronze.path.join(src, 'kokoro-v1_0.pth');
  if (!Bronze.fs.isFile(pth)) {
    console.error(`error: no kokoro-v1_0.pth under ${src}`);
    return 2;
  }

  console.log(`Loading ${pth} ...`);
  const rawBlob = loadTorchStateDict(pth, { metaOnly: args.dumpKeys });
  let state = flattenStateDict(rawBlob);
  const nRaw = Object.values(state).filter(isTensor).length;
  console.log(`  ${nRaw} tensors (raw)`);

  state = fuseWeightNorm(state, args.dumpKeys);
  const nAfter = Object.values(state).filter(isTensor).length;
  console.log(`  ${nAfter} tensors (after weight-norm fusion)`);

  if (args.dumpKeys) { dumpKeys(state); return 0; }

  const srcCfg = Bronze.path.join(src, 'config.json');
  const dstCfg = Bronze.path.join(dst, 'config.json');
  if (Bronze.path.resolve(srcCfg) !== Bronze.path.resolve(dstCfg)) {
    Bronze.fs.mkdir(Bronze.path.dirname(dstCfg));
    Bronze.fs.writeBytes(dstCfg, Bronze.fs.readBytes(srcCfg));
  }
  const cfg = JSON.parse(Bronze.fs.readText(srcCfg));
  console.log(`  config: n_token=${cfg.n_token} hidden_dim=${cfg.hidden_dim} style_dim=${cfg.style_dim}`);

  const outSt = Bronze.path.join(dst, 'model.safetensors');
  if (Bronze.fs.exists(outSt) && !args.force) {
    console.log(`  ${Bronze.path.basename(outSt)} exists — skipping (use --force to overwrite)`);
  } else {
    const tensors = {};
    const skipped = [];
    for (const [name, value] of Object.entries(state)) {
      if (isTensor(value)) {
        tensors[name] = { dtype: 'F32', shape: value.shape, data: toFloat32Array(value) };
      } else {
        skipped.push(name);
      }
    }
    if (skipped.length > 0) {
      const preview = skipped.slice(0, 5).join(', ') + (skipped.length > 5 ? '...' : '');
      console.log(`  (skipping ${skipped.length} non-tensor entries: ${preview})`);
    }
    Bronze.fs.mkdir(dst);
    const size = writeSafetensors(outSt, tensors);
    console.log(`  wrote ${outSt} (${fmtInt(size)} bytes)`);
  }

  const srcVoices = Bronze.path.join(src, 'voices');
  const dstVoices = Bronze.path.join(dst, 'voices');
  if (!Bronze.fs.isDir(srcVoices)) {
    console.log(`warning: no voices/ dir under ${src} — skipping voice conversion`);
    return 0;
  }
  const ptFiles = Bronze.fs.listDir(srcVoices).filter((f) => f.endsWith('.pt')).sort();
  if (ptFiles.length === 0) {
    console.log('warning: no .pt voice packs found — skipping voice conversion');
    return 0;
  }
  const shapesSeen = new Set();
  for (const name of ptFiles) {
    const pt = Bronze.path.join(srcVoices, name);
    const outBin = Bronze.path.join(dstVoices, `${Bronze.path.stem(name)}.bin`);
    if (Bronze.fs.exists(outBin) && !args.force) continue;
    const [rows, voiceDim] = writeVoiceBin(pt, outBin);
    shapesSeen.add(`(${rows}, ${voiceDim})`);
  }
  console.log(`  voices: ${ptFiles.length} converted; shapes seen: [${[...shapesSeen].sort().join(', ')}]`);
  console.log('\nDone.');
  return 0;
}

Bronze.exit(main());
