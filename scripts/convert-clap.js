// Convert the upstream LAION CLAP checkpoint (pytorch_model.bin) to model.safetensors.
// Usage: bronze run scripts/convert-clap.js -- [--src DIR] [--force] [--dump-keys]

import {
  fmtInt, fmtShape, isTensor, loadTorchStateDict,
  scriptRepoRoot, toFloat32Array, writeSafetensors,
} from './lib/torch_safetensors.js';

const DROP_SUFFIXES = [
  'embeddings.position_ids',
  'embeddings.token_type_ids',
  'relative_position_index',
  'num_batches_tracked',
];

function shapesEqual(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function expectedKeys(cfg) {
  const a = cfg.audio_config || {};
  const depths = a.depths || [2, 2, 12, 2];
  const heads = a.num_attention_heads || [4, 8, 16, 32];
  const e0 = a.patch_embeds_hidden_size ?? 128;
  const win = a.window_size ?? 8;
  const mels = a.num_mel_bins ?? 64;
  const P = cfg.projection_dim ?? 512;
  const keys = [['logit_scale_a', []], ['logit_scale_t', []]];

  const A = 'audio_model.audio_encoder.';
  keys.push(
    [`${A}patch_embed.proj.weight`, [e0, 1, 4, 4]], [`${A}patch_embed.proj.bias`, [e0]],
    [`${A}patch_embed.norm.weight`, [e0]], [`${A}patch_embed.norm.bias`, [e0]],
  );
  for (const n of ['weight', 'bias', 'running_mean', 'running_var']) {
    keys.push([`${A}batch_norm.${n}`, [mels]]);
  }
  for (let s = 0; s < depths.length; s++) {
    const d = e0 * (2 ** s);
    for (let b = 0; b < depths[s]; b++) {
      const p = `${A}layers.${s}.blocks.${b}.`;
      keys.push(
        [`${p}layernorm_before.weight`, [d]], [`${p}layernorm_before.bias`, [d]],
        [`${p}attention.self.relative_position_bias_table`, [(2 * win - 1) ** 2, heads[s]]],
      );
      for (const m of ['query', 'key', 'value']) {
        keys.push([`${p}attention.self.${m}.weight`, [d, d]], [`${p}attention.self.${m}.bias`, [d]]);
      }
      keys.push(
        [`${p}attention.output.dense.weight`, [d, d]], [`${p}attention.output.dense.bias`, [d]],
        [`${p}layernorm_after.weight`, [d]], [`${p}layernorm_after.bias`, [d]],
        [`${p}intermediate.dense.weight`, [4 * d, d]], [`${p}intermediate.dense.bias`, [4 * d]],
        [`${p}output.dense.weight`, [d, 4 * d]], [`${p}output.dense.bias`, [d]],
      );
    }
    if (s + 1 < depths.length) {
      const p = `${A}layers.${s}.downsample.`;
      keys.push(
        [`${p}reduction.weight`, [2 * d, 4 * d]],
        [`${p}norm.weight`, [4 * d]], [`${p}norm.bias`, [4 * d]],
      );
    }
  }
  const top = e0 * (2 ** (depths.length - 1));
  keys.push(
    [`${A}norm.weight`, [top]], [`${A}norm.bias`, [top]],
    ['audio_projection.linear1.weight', [P, top]], ['audio_projection.linear1.bias', [P]],
    ['audio_projection.linear2.weight', [P, P]], ['audio_projection.linear2.bias', [P]],
  );

  const t = cfg.text_config || {};
  const D = t.hidden_size ?? 768;
  const I = t.intermediate_size ?? 3072;
  const V = t.vocab_size ?? 50265;
  const L = t.num_hidden_layers ?? 12;
  const T = 'text_model.';
  keys.push(
    [`${T}embeddings.word_embeddings.weight`, [V, D]],
    [`${T}embeddings.position_embeddings.weight`, [t.max_position_embeddings ?? 514, D]],
    [`${T}embeddings.token_type_embeddings.weight`, [t.type_vocab_size ?? 1, D]],
    [`${T}embeddings.LayerNorm.weight`, [D]], [`${T}embeddings.LayerNorm.bias`, [D]],
  );
  for (let i = 0; i < L; i++) {
    const p = `${T}encoder.layer.${i}.`;
    for (const m of ['query', 'key', 'value']) {
      keys.push([`${p}attention.self.${m}.weight`, [D, D]], [`${p}attention.self.${m}.bias`, [D]]);
    }
    keys.push(
      [`${p}attention.output.dense.weight`, [D, D]], [`${p}attention.output.dense.bias`, [D]],
      [`${p}attention.output.LayerNorm.weight`, [D]], [`${p}attention.output.LayerNorm.bias`, [D]],
      [`${p}intermediate.dense.weight`, [I, D]], [`${p}intermediate.dense.bias`, [I]],
      [`${p}output.dense.weight`, [D, I]], [`${p}output.dense.bias`, [D]],
      [`${p}output.LayerNorm.weight`, [D]], [`${p}output.LayerNorm.bias`, [D]],
    );
  }
  keys.push(
    [`${T}pooler.dense.weight`, [D, D]], [`${T}pooler.dense.bias`, [D]],
    ['text_projection.linear1.weight', [P, D]], ['text_projection.linear1.bias', [P]],
    ['text_projection.linear2.weight', [P, P]], ['text_projection.linear2.bias', [P]],
  );
  return keys;
}

function parseArgs(argv, defaultSrc) {
  const out = { src: defaultSrc, force: false, dumpKeys: false, help: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '-h' || a === '--help') out.help = true;
    else if (a === '--force') out.force = true;
    else if (a === '--dump-keys') out.dumpKeys = true;
    else if (a === '--src' && i + 1 < argv.length) out.src = argv[++i];
    else { console.error(`error: unknown argument: ${a}`); Bronze.exit(2); }
  }
  return out;
}

function main() {
  const repo = scriptRepoRoot(import.meta.url);
  const defaultSrc = Bronze.path.join(repo, 'weights', 'clap');
  const args = parseArgs(Bronze.args, defaultSrc);
  if (args.help) {
    console.log('Convert the upstream LAION CLAP checkpoint to brosoundml\'s layout.\n');
    console.log('Usage: bronze run scripts/convert-clap.js -- [--src DIR] [--force] [--dump-keys]');
    console.log(`  --src DIR     checkpoint dir (default: ${defaultSrc})`);
    console.log('  --force       overwrite an existing model.safetensors');
    console.log('  --dump-keys   print every (name, shape, dtype) row and exit');
    return 0;
  }

  const src = args.src;
  const cfgPath = Bronze.path.join(src, 'config.json');
  const binPath = Bronze.path.join(src, 'pytorch_model.bin');
  for (const p of [cfgPath, binPath]) {
    if (!Bronze.fs.isFile(p)) {
      console.error(`error: ${p} missing — run scripts/download-clap.sh first`);
      return 2;
    }
  }
  const cfg = JSON.parse(Bronze.fs.readText(cfgPath));
  if (cfg.audio_config && cfg.audio_config.enable_fusion) {
    console.error('error: fused CLAP checkpoints are not supported (unfused HTSAT only)');
    return 2;
  }

  if (args.dumpKeys) {
    const sd = loadTorchStateDict(binPath, { metaOnly: true });
    for (const [n, t] of Object.entries(sd).sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))) {
      if (isTensor(t)) console.log(`  ${n}  ${fmtShape(t.shape)}  ${t.dtype}`);
    }
    return 0;
  }

  const dst = Bronze.path.join(src, 'model.safetensors');
  if (Bronze.fs.exists(dst) && !args.force) {
    console.error(`error: ${dst} exists — pass --force to overwrite`);
    return 2;
  }

  let totalLoaded = 0, dropped = 0;
  const sd = loadTorchStateDict(binPath, {
    filter: (n) => {
      totalLoaded++;
      if (DROP_SUFFIXES.some((suf) => n.endsWith(suf))) { dropped++; return false; }
      return true;
    },
  });
  const out = {};
  for (const [n, t] of Object.entries(sd)) {
    if (!isTensor(t)) continue;
    out[n] = { dtype: 'F32', shape: t.shape, data: toFloat32Array(t) };
  }
  console.log(`loaded ${totalLoaded} tensors, dropped ${dropped} integer buffers`);

  const exp = expectedKeys(cfg);
  let bad = false;
  for (const [name, shape] of exp) {
    if (!(name in out)) {
      console.error(`MISSING ${name}`);
      bad = true;
    } else if (!shapesEqual(out[name].shape, shape)) {
      console.error(`WRONG SHAPE ${name}: want ${fmtShape(shape)} got ${fmtShape(out[name].shape)}`);
      bad = true;
    }
  }
  const expSet = new Set(exp.map(([n]) => n));
  for (const n of Object.keys(out).filter((k) => !expSet.has(k)).sort()) {
    console.log(`  extra (kept): ${n} ${fmtShape(out[n].shape)}`);
  }
  if (bad) return 1;

  const size = writeSafetensors(dst, out);
  console.log(`wrote ${Object.keys(out).length} tensors -> ${dst} (${fmtInt(size)} bytes)`);
  return 0;
}

Bronze.exit(main());
