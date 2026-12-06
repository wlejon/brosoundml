// Validate an upstream Whisper checkpoint for brosoundml's expected layout.
// Usage: bronze run scripts/convert-whisper.js -- [--src DIR] [--dump-keys] [--force-fp32]

import {
  fmtInt, fmtShape, readSafetensors, readSafetensorsMeta,
  scriptRepoRoot, toFloat32Array, writeSafetensors,
} from './lib/torch_safetensors.js';

const REQUIRED_CONFIG_KEYS = [
  'vocab_size', 'num_mel_bins', 'd_model',
  'max_source_positions', 'max_target_positions',
  'encoder_layers', 'encoder_attention_heads', 'encoder_ffn_dim',
  'decoder_layers', 'decoder_attention_heads', 'decoder_ffn_dim',
];

function shapesEqual(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function expectedTensorKeys(cfg) {
  const d = cfg.d_model, ne = cfg.encoder_layers, nd = cfg.decoder_layers;
  const eff = cfg.encoder_ffn_dim, dff = cfg.decoder_ffn_dim;
  const mb = cfg.num_mel_bins, msp = cfg.max_source_positions;
  const mtp = cfg.max_target_positions, vs = cfg.vocab_size;

  const keys = [
    ['model.encoder.conv1.weight', [d, mb, 3]],
    ['model.encoder.conv1.bias', [d]],
    ['model.encoder.conv2.weight', [d, d, 3]],
    ['model.encoder.conv2.bias', [d]],
    ['model.encoder.embed_positions.weight', [msp, d]],
  ];
  for (let i = 0; i < ne; i++) {
    const p = `model.encoder.layers.${i}`;
    keys.push(
      [`${p}.self_attn.q_proj.weight`, [d, d]], [`${p}.self_attn.q_proj.bias`, [d]],
      [`${p}.self_attn.k_proj.weight`, [d, d]],
      [`${p}.self_attn.v_proj.weight`, [d, d]], [`${p}.self_attn.v_proj.bias`, [d]],
      [`${p}.self_attn.out_proj.weight`, [d, d]], [`${p}.self_attn.out_proj.bias`, [d]],
      [`${p}.self_attn_layer_norm.weight`, [d]], [`${p}.self_attn_layer_norm.bias`, [d]],
      [`${p}.fc1.weight`, [eff, d]], [`${p}.fc1.bias`, [eff]],
      [`${p}.fc2.weight`, [d, eff]], [`${p}.fc2.bias`, [d]],
      [`${p}.final_layer_norm.weight`, [d]], [`${p}.final_layer_norm.bias`, [d]],
    );
  }
  keys.push(
    ['model.encoder.layer_norm.weight', [d]], ['model.encoder.layer_norm.bias', [d]],
    ['model.decoder.embed_tokens.weight', [vs, d]],
    ['model.decoder.embed_positions.weight', [mtp, d]],
  );
  for (let i = 0; i < nd; i++) {
    const p = `model.decoder.layers.${i}`;
    keys.push(
      [`${p}.self_attn.q_proj.weight`, [d, d]], [`${p}.self_attn.q_proj.bias`, [d]],
      [`${p}.self_attn.k_proj.weight`, [d, d]],
      [`${p}.self_attn.v_proj.weight`, [d, d]], [`${p}.self_attn.v_proj.bias`, [d]],
      [`${p}.self_attn.out_proj.weight`, [d, d]], [`${p}.self_attn.out_proj.bias`, [d]],
      [`${p}.self_attn_layer_norm.weight`, [d]], [`${p}.self_attn_layer_norm.bias`, [d]],
      [`${p}.encoder_attn.q_proj.weight`, [d, d]], [`${p}.encoder_attn.q_proj.bias`, [d]],
      [`${p}.encoder_attn.k_proj.weight`, [d, d]],
      [`${p}.encoder_attn.v_proj.weight`, [d, d]], [`${p}.encoder_attn.v_proj.bias`, [d]],
      [`${p}.encoder_attn.out_proj.weight`, [d, d]], [`${p}.encoder_attn.out_proj.bias`, [d]],
      [`${p}.encoder_attn_layer_norm.weight`, [d]], [`${p}.encoder_attn_layer_norm.bias`, [d]],
      [`${p}.fc1.weight`, [dff, d]], [`${p}.fc1.bias`, [dff]],
      [`${p}.fc2.weight`, [d, dff]], [`${p}.fc2.bias`, [d]],
      [`${p}.final_layer_norm.weight`, [d]], [`${p}.final_layer_norm.bias`, [d]],
    );
  }
  keys.push(
    ['model.decoder.layer_norm.weight', [d]], ['model.decoder.layer_norm.bias', [d]],
  );
  return keys;
}

function dumpKeys(tensors) {
  const rows = Object.entries(tensors).sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
  let width = 0;
  for (const [n] of rows) if (n.length > width) width = n.length;
  for (const [name, t] of rows) {
    console.log(`  ${name.padEnd(width)}  ${fmtShape(t.shape)}  ${t.dtype}`);
  }
  console.log(`\n${rows.length} tensors`);
}

function parseArgs(argv, defaultSrc) {
  const out = { src: defaultSrc, dumpKeys: false, forceFp32: false, help: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '-h' || a === '--help') out.help = true;
    else if (a === '--dump-keys') out.dumpKeys = true;
    else if (a === '--force-fp32') out.forceFp32 = true;
    else if (a === '--src' && i + 1 < argv.length) out.src = argv[++i];
    else { console.error(`error: unknown argument: ${a}`); Bronze.exit(2); }
  }
  return out;
}

function main() {
  const repoRoot = scriptRepoRoot(import.meta.url);
  const defaultSrc = Bronze.path.join(repoRoot, 'weights', 'whisper');
  const args = parseArgs(Bronze.args, defaultSrc);
  if (args.help) {
    console.log('Validate an upstream Whisper checkpoint for brosoundml\'s expected layout.\n');
    console.log('Usage: bronze run scripts/convert-whisper.js -- [--src DIR] [--dump-keys] [--force-fp32]');
    console.log(`  --src DIR       checkpoint dir (default: ${defaultSrc})`);
    console.log('  --dump-keys     print every (name, shape, dtype) row and exit');
    console.log('  --force-fp32    rewrite model.safetensors in FP32 even if already FP32');
    return 0;
  }

  const src = args.src;
  if (!Bronze.fs.exists(src)) {
    console.error(`error: source dir ${src} does not exist — run scripts/download-whisper.sh first`);
    return 2;
  }
  const cfgPath = Bronze.path.join(src, 'config.json');
  const stPath = Bronze.path.join(src, 'model.safetensors');
  const vocabPath = Bronze.path.join(src, 'vocab.json');
  const addedPath = Bronze.path.join(src, 'added_tokens.json');
  if (!Bronze.fs.isFile(cfgPath)) { console.error(`error: no config.json under ${src}`); return 2; }
  if (!Bronze.fs.isFile(stPath)) { console.error(`error: no model.safetensors under ${src}`); return 2; }

  if (Bronze.fs.isFile(vocabPath) && Bronze.fs.isFile(addedPath)) {
    const vocab = JSON.parse(Bronze.fs.readText(vocabPath));
    const added = JSON.parse(Bronze.fs.readText(addedPath));
    const newKeys = Object.keys(added).filter((k) => !(k in vocab));
    if (newKeys.length > 0) {
      const existingIds = new Set(Object.values(vocab));
      for (const k of newKeys) {
        if (existingIds.has(added[k])) {
          console.error(`error: added token '${k}' id ${added[k]} collides with an existing vocab entry`);
          return 2;
        }
      }
      for (const k of newKeys) vocab[k] = added[k];
      Bronze.fs.writeText(vocabPath, JSON.stringify(vocab));
      console.log(`merged ${newKeys.length} special tokens from added_tokens.json into vocab.json (vocab is now ${Object.keys(vocab).length} entries)`);
    } else {
      console.log(`vocab.json already contains all added_tokens entries (${Object.keys(vocab).length} entries) — no merge needed`);
    }
  } else if (Bronze.fs.isFile(vocabPath) && !Bronze.fs.isFile(addedPath)) {
    console.error('warning: vocab.json present but no added_tokens.json — special tokens like <|startoftranscript|> may be missing');
  }

  const cfg = JSON.parse(Bronze.fs.readText(cfgPath));
  const missing = REQUIRED_CONFIG_KEYS.filter((k) => !(k in cfg));
  if (missing.length > 0) {
    console.error(`error: config.json missing required keys: ${JSON.stringify(missing)}`);
    return 2;
  }
  console.log('config.json OK');
  console.log(`  vocab_size=${cfg.vocab_size}  num_mel_bins=${cfg.num_mel_bins}  d_model=${cfg.d_model}`);
  console.log(`  encoder: layers=${cfg.encoder_layers} heads=${cfg.encoder_attention_heads} ffn=${cfg.encoder_ffn_dim}`);
  console.log(`  decoder: layers=${cfg.decoder_layers} heads=${cfg.decoder_attention_heads} ffn=${cfg.decoder_ffn_dim}`);
  console.log(`  positions: source=${cfg.max_source_positions} target=${cfg.max_target_positions}`);

  const { tensors: meta } = readSafetensorsMeta(stPath);
  if (args.dumpKeys) { dumpKeys(meta); return 0; }

  const expected = expectedTensorKeys(cfg);
  const presentNames = new Set(Object.keys(meta));
  const expectedNames = new Set(expected.map(([n]) => n));
  const missingKeys = expected.filter(([n]) => !presentNames.has(n)).map(([n]) => n);
  const badShapes = [];
  for (const [name, want] of expected) {
    const got = meta[name];
    if (got && !shapesEqual(got.shape, want)) badShapes.push([name, want, got.shape]);
  }
  const noisyExtras = [...presentNames].filter((n) => !expectedNames.has(n) && n !== 'proj_out.weight').sort();

  console.log(`\nmodel.safetensors: ${presentNames.size} tensors`);
  if (presentNames.has('proj_out.weight')) console.log('  proj_out.weight: explicit (C++ loader will use it)');
  else console.log('  proj_out.weight: absent — C++ loader will tie to decoder.embed_tokens');

  if (missingKeys.length > 0) {
    console.error(`\nMISSING (${missingKeys.length}) expected tensors:`);
    for (const k of missingKeys.slice(0, 20)) console.error(`  - ${k}`);
    if (missingKeys.length > 20) console.error(`  ...and ${missingKeys.length - 20} more`);
  }
  if (badShapes.length > 0) {
    console.error(`\nWRONG SHAPE (${badShapes.length}) tensors:`);
    for (const [name, want, got] of badShapes.slice(0, 20)) {
      console.error(`  - ${name}: want ${fmtShape(want)} got ${fmtShape(got)}`);
    }
  }
  if (noisyExtras.length > 0) {
    console.log(`\nUnexpected extras (${noisyExtras.length}):`);
    for (const k of noisyExtras.slice(0, 10)) {
      console.log(`  + ${k}  shape=${fmtShape(meta[k].shape)}  dtype=${meta[k].dtype}`);
    }
    if (noisyExtras.length > 10) console.log(`  ...and ${noisyExtras.length - 10} more`);
  }
  if (missingKeys.length > 0 || badShapes.length > 0) return 1;

  const allFp32 = Object.values(meta).every((t) => t.dtype === 'F32');
  if (args.forceFp32 || !allFp32) {
    const action = args.forceFp32 ? 'force-rewriting' : 're-casting non-FP32 tensors';
    console.log(`\n${action} ${Bronze.path.basename(stPath)} in FP32 ...`);
    const { tensors } = readSafetensors(stPath);
    const out = {};
    for (const [name, t] of Object.entries(tensors)) {
      out[name] = { dtype: 'F32', shape: t.shape, data: toFloat32Array(t) };
    }
    const size = writeSafetensors(stPath, out);
    console.log(`  wrote ${Object.keys(out).length} tensors (${fmtInt(size)} bytes)`);
  } else {
    console.log('\nall tensors already FP32 — no rewrite needed');
  }

  console.log('\nDone. The checkpoint is ready for brosoundml::Whisper::load().');
  return 0;
}

Bronze.exit(main());
