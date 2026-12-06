// Convert an NVIDIA Streaming Sortformer `.nemo` checkpoint for brosoundml.
// Usage: bronze run scripts/convert-sortformer.js -- [--src DIR] [--out DIR] [--dump-keys]

import {
  fmtInt, fmtShape, isTensor, loadTorchStateDict,
  scriptRepoRoot, tensorNumel, toFloat32Array, writeSafetensors,
} from './lib/torch_safetensors.js';

const ATTN_MAP = {
  linear_q: 'q_proj', linear_k: 'k_proj', linear_v: 'v_proj',
  linear_out: 'o_proj', linear_pos: 'relative_k_proj',
};
const TF_ATTN_MAP = {
  query_net: 'attn.q', key_net: 'attn.k',
  value_net: 'attn.v', out_projection: 'attn.o',
};
const KEEP_SM = new Set(['encoder_proj', 'first_hidden_to_hidden', 'single_hidden_to_spks']);

function parseYamlScalar(raw) {
  let s = raw.trim();
  if (!s) return null;
  if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith('\'') && s.endsWith('\''))) return s.slice(1, -1);
  const hashIdx = s.indexOf(' #');
  if (hashIdx >= 0) s = s.slice(0, hashIdx).trim();
  if (s === 'null' || s === '~' || s === 'Null' || s === 'NULL') return null;
  if (s === 'true' || s === 'True' || s === 'TRUE') return true;
  if (s === 'false' || s === 'False' || s === 'FALSE') return false;
  if (s.startsWith('[') && s.endsWith(']')) {
    const inner = s.slice(1, -1).trim();
    return inner ? inner.split(',').map(parseYamlScalar) : [];
  }
  if (/^[+-]?\d+$/.test(s)) return parseInt(s, 10);
  if (/^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$/.test(s)) return parseFloat(s);
  return s;
}

function parseSimpleYaml(text) {
  const root = {};
  const stack = [{ indent: -1, obj: root }];
  for (const rawLine of text.split(/\r?\n/)) {
    const trimmed = rawLine.trim();
    if (!trimmed || trimmed.startsWith('#') || trimmed === '---' || trimmed === '...') continue;
    const indent = rawLine.length - rawLine.trimStart().length;
    while (stack.length > 1 && indent <= stack[stack.length - 1].indent) stack.pop();
    const cur = stack[stack.length - 1];
    if (trimmed.startsWith('- ')) {
      if (Array.isArray(cur.obj)) cur.obj.push(parseYamlScalar(trimmed.slice(2)));
      continue;
    }
    const colon = trimmed.indexOf(':');
    if (colon < 0) continue;
    const key = trimmed.slice(0, colon).trim().replace(/^['"]|['"]$/g, '');
    const rest = trimmed.slice(colon + 1).trim();
    if (!rest || rest.startsWith('#')) {
      const child = {};
      cur.obj[key] = child;
      stack.push({ indent, obj: child });
    } else {
      cur.obj[key] = parseYamlScalar(rest);
    }
  }
  return root;
}

function remapEncoderKey(k) {
  if (k.startsWith('encoder.pre_encode.conv.')) {
    return 'encoder.subsampling.layers.' + k.slice('encoder.pre_encode.conv.'.length);
  }
  if (k.startsWith('encoder.pre_encode.out.')) {
    return 'encoder.subsampling.linear.' + k.slice('encoder.pre_encode.out.'.length);
  }
  if (k.startsWith('encoder.layers.')) {
    const rest = k.slice('encoder.layers.'.length);
    const dot = rest.indexOf('.');
    const idx = rest.slice(0, dot), tail = rest.slice(dot + 1);
    const p = `encoder.layers.${idx}.`;
    if (tail.startsWith('self_attn.')) {
      const sub = tail.slice('self_attn.'.length);
      if (sub === 'pos_bias_u') return `${p}self_attn.bias_u`;
      if (sub === 'pos_bias_v') return `${p}self_attn.bias_v`;
      for (const [nemo, hf] of Object.entries(ATTN_MAP)) {
        if (sub.startsWith(`${nemo}.`)) return `${p}self_attn.${hf}.${sub.slice(nemo.length + 1)}`;
      }
      return `${p}self_attn.${sub}`;
    }
    if (tail.startsWith('conv.')) {
      const sub = tail.slice('conv.'.length);
      if (sub.startsWith('batch_norm.')) {
        const bn = sub.slice('batch_norm.'.length);
        return bn === 'num_batches_tracked' ? null : `${p}conv.norm.${bn}`;
      }
      return `${p}conv.${sub}`;
    }
    return `${p}${tail}`;
  }
  return null;
}

function remapHeadKey(k) {
  if (k.startsWith('transformer_encoder.layers.')) {
    const rest = k.slice('transformer_encoder.layers.'.length);
    const dot = rest.indexOf('.');
    const idx = rest.slice(0, dot), tail = rest.slice(dot + 1);
    const p = `transformer.layers.${idx}.`;
    if (tail.startsWith('layer_norm_1.')) return `${p}norm1.${tail.slice('layer_norm_1.'.length)}`;
    if (tail.startsWith('layer_norm_2.')) return `${p}norm2.${tail.slice('layer_norm_2.'.length)}`;
    if (tail.startsWith('first_sub_layer.')) {
      const sub = tail.slice('first_sub_layer.'.length);
      for (const [nemo, hf] of Object.entries(TF_ATTN_MAP)) {
        if (sub.startsWith(`${nemo}.`)) return `${p}${hf}.${sub.slice(nemo.length + 1)}`;
      }
    }
    if (tail.startsWith('second_sub_layer.')) {
      const sub = tail.slice('second_sub_layer.'.length);
      if (sub.startsWith('dense_in.')) return `${p}ff.in.${sub.slice('dense_in.'.length)}`;
      if (sub.startsWith('dense_out.')) return `${p}ff.out.${sub.slice('dense_out.'.length)}`;
    }
    return null;
  }
  if (k.startsWith('sortformer_modules.')) {
    const sub = k.slice('sortformer_modules.'.length);
    return KEEP_SM.has(sub.split('.')[0]) ? `sortformer.${sub}` : null;
  }
  return null;
}

function buildConfig(cfg) {
  const enc = cfg.encoder, tf = cfg.transformer_encoder;
  const sm = cfg.sortformer_modules, pp = cfg.preprocessor;
  const ffExp = enc.ff_expansion_factor ?? 4, dModel = enc.d_model;
  const normStr = String(pp.normalize ?? 'NA').toLowerCase();
  return {
    model_type: 'sortformer_diar',
    sample_rate: cfg.sample_rate ?? 16000,
    num_spks: cfg.max_num_of_spks ?? sm.num_spks ?? 4,
    fc_d_model: cfg.model_defaults.fc_d_model,
    tf_d_model: cfg.model_defaults.tf_d_model,
    encoder_config: {
      num_mel_bins: pp.features,
      hidden_size: dModel,
      num_hidden_layers: enc.n_layers,
      num_attention_heads: enc.n_heads,
      intermediate_size: dModel * ffExp,
      conv_kernel_size: enc.conv_kernel_size,
      subsampling_factor: enc.subsampling_factor,
      subsampling_conv_channels: enc.subsampling_conv_channels,
      subsampling_conv_kernel_size: 3,
      subsampling_conv_stride: 2,
      max_position_embeddings: enc.pos_emb_max_len ?? 5000,
      scale_input: Boolean(enc.xscaling ?? false),
      attention_bias: true,
      convolution_bias: true,
      normalize_features: normStr !== 'na' && normStr !== 'none' && normStr !== '',
    },
    transformer_config: {
      num_layers: tf.num_layers,
      hidden_size: tf.hidden_size,
      inner_size: tf.inner_size,
      num_attention_heads: tf.num_attention_heads,
      hidden_act: tf.hidden_act ?? 'relu',
      pre_ln: Boolean(tf.pre_ln ?? false),
    },
    streaming_config: {
      spkcache_len: sm.spkcache_len,
      fifo_len: sm.fifo_len,
      chunk_len: sm.chunk_len,
      spkcache_update_period: sm.spkcache_update_period,
      chunk_left_context: sm.chunk_left_context,
      chunk_right_context: sm.chunk_right_context,
      spkcache_sil_frames_per_spk: sm.spkcache_sil_frames_per_spk,
      pred_score_threshold: sm.pred_score_threshold,
      scores_boost_latest: sm.scores_boost_latest,
      sil_threshold: sm.sil_threshold,
      strong_boost_rate: sm.strong_boost_rate,
      weak_boost_rate: sm.weak_boost_rate,
      min_pos_scores_rate: sm.min_pos_scores_rate,
    },
  };
}

function findBySuffix(dir, suffix) {
  for (const name of Bronze.fs.listDir(dir)) {
    const full = Bronze.path.join(dir, name);
    if (Bronze.fs.isFile(full) && name.endsWith(suffix)) return full;
    if (Bronze.fs.isDir(full)) { const hit = findBySuffix(full, suffix); if (hit) return hit; }
  }
  return null;
}

function parseArgs(argv, defaultSrc) {
  const out = { src: defaultSrc, out: null, dumpKeys: false, help: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '-h' || a === '--help') out.help = true;
    else if (a === '--dump-keys') out.dumpKeys = true;
    else if (a === '--src' && i + 1 < argv.length) out.src = argv[++i];
    else if (a === '--out' && i + 1 < argv.length) out.out = argv[++i];
    else { console.error(`error: unknown argument: ${a}`); Bronze.exit(2); }
  }
  return out;
}

function main() {
  const repoRoot = scriptRepoRoot(import.meta.url);
  const defaultSrc = Bronze.path.join(repoRoot, 'weights', 'sortformer', '4spk-v2.1');
  const args = parseArgs(Bronze.args, defaultSrc);
  if (args.help) {
    console.log('Convert an NVIDIA Streaming Sortformer `.nemo` checkpoint for brosoundml.\n');
    console.log('Usage: bronze run scripts/convert-sortformer.js -- [--src DIR] [--out DIR] [--dump-keys]');
    console.log(`  --src DIR     directory holding the .nemo (default: ${defaultSrc})`);
    console.log('  --out DIR     where to write config.json + model.safetensors (default: --src)');
    console.log('  --dump-keys   print every source (name, shape, dtype) and exit');
    return 0;
  }

  const src = args.src, outDir = args.out || src;
  if (!Bronze.fs.exists(src)) {
    console.error(`error: src ${src} does not exist — run download-sortformer.sh first`);
    return 2;
  }
  const nemoFiles = Bronze.fs.listDir(src).filter((f) => f.endsWith('.nemo')).sort();
  if (nemoFiles.length === 0) {
    console.error(`error: no .nemo archive under ${src}`);
    return 2;
  }
  const nemoPath = Bronze.path.join(src, nemoFiles[0]);
  console.log(`source: ${nemoPath}`);

  const td = Bronze.path.join(Bronze.fs.tempDir(), `sortformer_${Date.now()}_${Math.floor(Math.random() * 1e9)}`);
  Bronze.fs.mkdir(td);
  let cfg, sd;
  try {
    const tr = Bronze.exec(['tar', '-xf', nemoPath, '-C', td]);
    if (tr.status !== 0) { console.error(`error: tar failed: ${tr.stderr}`); return 2; }
    const yamlPath = findBySuffix(td, 'model_config.yaml') || findBySuffix(td, '.yaml');
    const ckptPath = findBySuffix(td, 'model_weights.ckpt') || findBySuffix(td, '.ckpt');
    if (!yamlPath || !ckptPath) { console.error('error: missing model_config.yaml or model_weights.ckpt in .nemo'); return 2; }
    cfg = parseSimpleYaml(Bronze.fs.readText(yamlPath));
    sd = loadTorchStateDict(ckptPath, { metaOnly: args.dumpKeys });
    if (sd && sd.state_dict && typeof sd.state_dict === 'object') sd = sd.state_dict;
  } finally {
    Bronze.fs.rm(td);
  }

  if (args.dumpKeys) {
    const keys = Object.keys(sd).filter((k) => isTensor(sd[k])).sort();
    for (const k of keys) console.log(`  ${k.padEnd(60)} ${fmtShape(sd[k].shape)} ${sd[k].dtype}`);
    console.log(`\n${keys.length} tensors`);
    return 0;
  }

  const config = buildConfig(cfg);
  const tensors = {};
  const dropped = [], unmapped = [];
  for (const [k, v] of Object.entries(sd)) {
    if (!isTensor(v)) continue;
    let nk = null;
    if (k.startsWith('encoder.')) nk = remapEncoderKey(k);
    else if (k.startsWith('transformer_encoder.') || k.startsWith('sortformer_modules.')) nk = remapHeadKey(k);
    else if (k.startsWith('preprocessor.')) nk = null;
    else unmapped.push(k);
    if (nk === null) { dropped.push(k); continue; }
    let shape = v.shape;
    if (nk.endsWith('self_attn.bias_u') || nk.endsWith('self_attn.bias_v')) shape = [tensorNumel(shape)];
    tensors[nk] = { dtype: 'F32', shape, data: toFloat32Array(v) };
  }
  if (unmapped.length > 0) {
    console.error(`warning: ${unmapped.length} unexpected top-level keys (dropped):`);
    for (const k of unmapped.slice(0, 8)) console.error(`  ? ${k}`);
  }

  const ec = config.encoder_config;
  const nl = ec.num_hidden_layers, tnl = config.transformer_config.num_layers;
  const maxEnc = Object.keys(tensors).filter((k) => k.startsWith('encoder.layers.')).reduce((m, k) => Math.max(m, parseInt(k.split('.')[2], 10)), -1) + 1;
  const maxTf = Object.keys(tensors).filter((k) => k.startsWith('transformer.layers.')).reduce((m, k) => Math.max(m, parseInt(k.split('.')[2], 10)), -1) + 1;
  if (maxEnc !== nl) throw new Error(`encoder layers ${maxEnc} != config ${nl}`);
  if (maxTf !== tnl) throw new Error(`transformer layers ${maxTf} != config ${tnl}`);
  for (const req of ['sortformer.encoder_proj.weight', 'sortformer.first_hidden_to_hidden.weight', 'sortformer.single_hidden_to_spks.weight', 'encoder.subsampling.linear.weight']) {
    if (!(req in tensors)) throw new Error(`missing expected tensor ${req}`);
  }

  Bronze.fs.mkdir(outDir);
  const cfgPath = Bronze.path.join(outDir, 'config.json');
  const stPath = Bronze.path.join(outDir, 'model.safetensors');
  Bronze.fs.writeText(cfgPath, JSON.stringify(config, null, 2));
  const stSize = writeSafetensors(stPath, tensors);

  console.log(`\nwrote ${cfgPath}`);
  console.log(`wrote ${stPath}  (${Object.keys(tensors).length} tensors, ${fmtInt(stSize)} bytes; dropped ${dropped.length})`);
  console.log(`  encoder: ${nl} layers d_model=${ec.hidden_size} heads=${ec.num_attention_heads} xscale=${ec.scale_input} normalize=${ec.normalize_features}`);
  console.log(`  head: ${tnl} transformer layers hidden=${config.transformer_config.hidden_size} spks=${config.num_spks}`);
  console.log('\nDone. Ready for brosoundml::Sortformer::load().');
  return 0;
}

Bronze.exit(main());
