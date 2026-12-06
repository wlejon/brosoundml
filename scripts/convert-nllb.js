// Convert an upstream NLLB-200 (M2M-100) checkpoint to brolm's layout.
// Usage: bronze run scripts/convert-nllb.js -- [--src DIR] [--dst DIR] [--dump-keys] [--force]

import {
  fmtInt, fmtShape, isTensor, loadTorchStateDict,
  scriptRepoRoot, toFloat32Array, writeSafetensors,
} from './lib/torch_safetensors.js';

const REQUIRED_CONFIG_KEYS = [
  'd_model', 'encoder_layers', 'decoder_layers',
  'encoder_attention_heads', 'decoder_attention_heads',
  'encoder_ffn_dim', 'decoder_ffn_dim', 'vocab_size',
  'max_position_embeddings',
];

const TIE_ALIASES = [
  'model.shared.weight',
  'model.encoder.embed_tokens.weight',
  'model.decoder.embed_tokens.weight',
  'lm_head.weight',
];

function shapesEqual(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function attnKeys(prefix, name, d) {
  const out = [];
  for (const proj of ['q_proj', 'k_proj', 'v_proj', 'out_proj']) {
    out.push([`${prefix}.${name}.${proj}.weight`, [d, d]], [`${prefix}.${name}.${proj}.bias`, [d]]);
  }
  return out;
}

function lnKeys(name, d) {
  return [[`${name}.weight`, [d]], [`${name}.bias`, [d]]];
}

function expectedTensorKeys(cfg) {
  const d = cfg.d_model, ne = cfg.encoder_layers, nd = cfg.decoder_layers;
  const eff = cfg.encoder_ffn_dim, dff = cfg.decoder_ffn_dim, vs = cfg.vocab_size;
  const keys = [['model.shared.weight', [vs, d]]];
  for (let i = 0; i < ne; i++) {
    const p = `model.encoder.layers.${i}`;
    keys.push(
      ...attnKeys(p, 'self_attn', d),
      ...lnKeys(`${p}.self_attn_layer_norm`, d),
      [`${p}.fc1.weight`, [eff, d]], [`${p}.fc1.bias`, [eff]],
      [`${p}.fc2.weight`, [d, eff]], [`${p}.fc2.bias`, [d]],
      ...lnKeys(`${p}.final_layer_norm`, d),
    );
  }
  keys.push(...lnKeys('model.encoder.layer_norm', d));
  for (let i = 0; i < nd; i++) {
    const p = `model.decoder.layers.${i}`;
    keys.push(
      ...attnKeys(p, 'self_attn', d),
      ...lnKeys(`${p}.self_attn_layer_norm`, d),
      ...attnKeys(p, 'encoder_attn', d),
      ...lnKeys(`${p}.encoder_attn_layer_norm`, d),
      [`${p}.fc1.weight`, [dff, d]], [`${p}.fc1.bias`, [dff]],
      [`${p}.fc2.weight`, [d, dff]], [`${p}.fc2.bias`, [d]],
      ...lnKeys(`${p}.final_layer_norm`, d),
    );
  }
  keys.push(...lnKeys('model.decoder.layer_norm', d));
  return keys;
}

function unwrapStateDict(blob) {
  if (blob && typeof blob === 'object' && !isTensor(blob)) {
    if (blob.state_dict && typeof blob.state_dict === 'object' && !isTensor(blob.state_dict)) return blob.state_dict;
    if (blob.model && typeof blob.model === 'object' && !isTensor(blob.model)) return blob.model;
  }
  return blob;
}

function isDroppable(name) {
  return name.includes('.embed_positions.') || name.endsWith('.embed_positions.weights');
}

function dumpKeys(sd) {
  const rows = Object.entries(sd)
    .filter(([, t]) => isTensor(t))
    .sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
  let width = 0;
  for (const [n] of rows) if (n.length > width) width = n.length;
  for (const [name, t] of rows) console.log(`  ${name.padEnd(width)}  ${fmtShape(t.shape)}  ${t.dtype}`);
  console.log(`\n${rows.length} tensors`);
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
  const defaultSrc = Bronze.path.join(repoRoot, 'weights', 'nllb');
  const args = parseArgs(Bronze.args, defaultSrc);
  if (args.help) {
    console.log('Convert an upstream NLLB-200 (M2M-100) checkpoint to brolm\'s layout.\n');
    console.log('Usage: bronze run scripts/convert-nllb.js -- [--src DIR] [--dst DIR] [--dump-keys] [--force]');
    console.log(`  --src DIR       checkpoint dir (default: ${defaultSrc})`);
    console.log('  --dst DIR       output dir (default: same as --src)');
    console.log('  --dump-keys     print every (name, shape, dtype) row and exit');
    console.log('  --force         overwrite an existing model.safetensors');
    return 0;
  }

  const src = args.src, dst = args.dst || src;
  if (!Bronze.fs.exists(src)) {
    console.error(`error: source dir ${src} does not exist — run scripts/download-nllb.sh first`);
    return 2;
  }
  const cfgPath = Bronze.path.join(src, 'config.json');
  const binPath = Bronze.path.join(src, 'pytorch_model.bin');
  if (!Bronze.fs.isFile(cfgPath)) { console.error(`error: no config.json under ${src}`); return 2; }
  if (!Bronze.fs.isFile(binPath)) { console.error(`error: no pytorch_model.bin under ${src}`); return 2; }

  const cfg = JSON.parse(Bronze.fs.readText(cfgPath));
  const missing = REQUIRED_CONFIG_KEYS.filter((k) => !(k in cfg));
  if (missing.length > 0) {
    console.error(`error: config.json missing required keys: ${JSON.stringify(missing)}`);
    return 2;
  }
  console.log('config.json OK');
  console.log(`  d_model=${cfg.d_model}  vocab_size=${cfg.vocab_size}  max_pos=${cfg.max_position_embeddings}  scale_embedding=${cfg.scale_embedding}  activation=${cfg.activation_function}`);
  console.log(`  encoder: layers=${cfg.encoder_layers} heads=${cfg.encoder_attention_heads} ffn=${cfg.encoder_ffn_dim}`);
  console.log(`  decoder: layers=${cfg.decoder_layers} heads=${cfg.decoder_attention_heads} ffn=${cfg.decoder_ffn_dim}`);

  const binStat = Bronze.fs.stat(binPath);
  console.log(`\nloading ${Bronze.path.basename(binPath)} (${fmtInt(binStat.size)} bytes) ...`);
  const metaSd = unwrapStateDict(loadTorchStateDict(binPath, { metaOnly: true }));
  const dropped = Object.keys(metaSd).filter(isDroppable);
  for (const n of dropped) delete metaSd[n];
  if (dropped.length > 0) {
    console.log(`  dropped ${dropped.length} sinusoidal position buffer(s) (recomputed in C++)`);
  }
  if (args.dumpKeys) { dumpKeys(metaSd); return 0; }

  const expected = expectedTensorKeys(cfg);
  const present = {};
  for (const [n, t] of Object.entries(metaSd)) if (isTensor(t)) present[n] = t.shape;
  const haveEmbed = TIE_ALIASES.find((a) => a in present) || null;
  if (haveEmbed && !('model.shared.weight' in present)) {
    present['model.shared.weight'] = present[haveEmbed];
    console.log(`  tied embedding sourced from '${haveEmbed}'`);
  }

  const expectedNames = new Set(expected.map(([n]) => n));
  const tieSet = new Set(TIE_ALIASES);
  const missingKeys = expected.filter(([n]) => !(n in present)).map(([n]) => n);
  const badShapes = [];
  for (const [name, want] of expected) {
    if (name in present && !shapesEqual(present[name], want)) badShapes.push([name, want, present[name]]);
  }
  const extras = Object.keys(present).filter((n) => !expectedNames.has(n) && !tieSet.has(n)).sort();

  console.log(`\ntensors: ${Object.keys(present).length}`);
  if (missingKeys.length > 0) {
    console.error(`\nMISSING (${missingKeys.length}) expected tensors:`);
    for (const k of missingKeys.slice(0, 20)) console.error(`  - ${k}`);
    if (missingKeys.length > 20) console.error(`  ...and ${missingKeys.length - 20} more`);
  }
  if (badShapes.length > 0) {
    console.error(`\nWRONG SHAPE (${badShapes.length}):`);
    for (const [name, want, got] of badShapes.slice(0, 20)) {
      console.error(`  - ${name}: want ${fmtShape(want)} got ${fmtShape(got)}`);
    }
  }
  if (extras.length > 0) {
    console.log(`\nUnexpected extras (${extras.length}) — kept but worth a look:`);
    for (const k of extras.slice(0, 10)) console.log(`  + ${k}  shape=${fmtShape(present[k])}`);
    if (extras.length > 10) console.log(`  ...and ${extras.length - 10} more`);
  }
  if (missingKeys.length > 0 || badShapes.length > 0) return 1;

  Bronze.fs.mkdir(dst);
  const outPath = Bronze.path.join(dst, 'model.safetensors');
  if (Bronze.fs.exists(outPath) && !args.force) {
    console.error(`\nerror: ${outPath} exists — pass --force to overwrite`);
    return 2;
  }

  const keepEmbedKey = ('model.shared.weight' in metaSd) ? 'model.shared.weight' : haveEmbed;
  const redundant = new Set(TIE_ALIASES.filter((a) => a !== keepEmbedKey));
  const droppedAliases = Object.keys(metaSd).filter((n) => redundant.has(n)).sort();
  const fullSd = unwrapStateDict(loadTorchStateDict(binPath, {
    filter: (n) => !isDroppable(n) && !redundant.has(n),
  }));
  if (keepEmbedKey && keepEmbedKey !== 'model.shared.weight' && fullSd[keepEmbedKey]) {
    fullSd['model.shared.weight'] = fullSd[keepEmbedKey];
    delete fullSd[keepEmbedKey];
  }
  if (droppedAliases.length > 0) {
    console.log(`  dropped ${droppedAliases.length} tied embedding alias(es) (brolm reads model.shared.weight):`);
    for (const n of droppedAliases) console.log(`    - ${n}`);
  }
  const tensors = {};
  for (const [n, t] of Object.entries(fullSd)) {
    if (isTensor(t)) tensors[n] = { dtype: 'F32', shape: t.shape, data: toFloat32Array(t) };
  }
  const outSize = writeSafetensors(outPath, tensors);
  console.log(`\nwrote ${Object.keys(tensors).length} tensors -> ${outPath} (${fmtInt(outSize)} bytes)`);

  if (Bronze.path.resolve(dst) !== Bronze.path.resolve(src)) {
    const sidecars = [
      'config.json', 'generation_config.json', 'sentencepiece.bpe.model',
      'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
    ];
    for (const fname of sidecars) {
      const srcf = Bronze.path.join(src, fname);
      if (Bronze.fs.isFile(srcf)) {
        Bronze.fs.writeBytes(Bronze.path.join(dst, fname), Bronze.fs.readBytes(srcf));
        console.log(`  copied ${fname}`);
      }
    }
  }
  console.log('\nDone. Publish the dst directory to brosoundml-data and point brolm\'s loader at it.');
  return 0;
}

Bronze.exit(main());
