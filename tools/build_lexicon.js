// Builder for brosoundml's packed English lexicon (BSLX v1 format).
// Fetches misaki us_gold.json + us_silver.json at a pinned commit via curl,
// merges/sanitizes POS variants, and writes lexicon_en_us.bin.
// Usage: bronze run tools/build_lexicon.js -- [--out PATH] [--commit SHA]

const teUtf8 = new TextEncoder();
const DEFAULT_COMMIT = 'fba1236595f2d2bf21d414ba6e57d25256afada3';
const GOLD_PATH = 'misaki/data/us_gold.json';
const SILVER_PATH = 'misaki/data/us_silver.json';

const TAG_IDS = {
  DEFAULT: 0, NOUN: 1, VERB: 2, ADJ: 3, ADV: 4,
  VBD: 5, VBN: 6, VBP: 7, DT: 8,
};

const FORMAT_VERSION = 1;
const HEADER_SIZE = 64;
const INDEX_ENTRY_SIZE = 16;

function fmtInt(n) { return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ','); }

function repoRoot() {
  let p = import.meta.url.startsWith('file://') ? decodeURIComponent(import.meta.url.slice(7)) : import.meta.url;
  if (Bronze.platform === 'windows' && /^\/[A-Za-z]:/.test(p)) p = p.slice(1);
  return Bronze.path.dirname(Bronze.path.dirname(p));
}

function fetchJson(url) {
  console.error(`  fetching ${url}`);
  const r = Bronze.exec(['curl', '-fsSL', '-A', 'brosoundml-build-lexicon', url]);
  if (r.status !== 0) throw new Error(`curl failed for ${url}: ${r.stderr}`);
  return JSON.parse(r.stdout);
}

function sanitise(entries) {
  const cleaned = {};
  const unknownPos = new Set();
  const missingDefault = [];

  for (const [key, value] of Object.entries(entries)) {
    if (typeof value === 'string') { cleaned[key] = value; continue; }
    if (!value || typeof value !== 'object' || Array.isArray(value)) {
      throw new Error(`unexpected value type for key ${JSON.stringify(key)}: ${typeof value}`);
    }
    const filtered = {};
    for (const [pos, ipa] of Object.entries(value)) {
      if (pos === 'None' || ipa === null || ipa === undefined) continue;
      if (!(pos in TAG_IDS)) { unknownPos.add(pos); continue; }
      if (typeof ipa !== 'string') {
        throw new Error(`variant ${JSON.stringify(pos)} on ${JSON.stringify(key)} is not a string`);
      }
      filtered[pos] = ipa;
    }
    if (!('DEFAULT' in filtered)) { missingDefault.push(key); continue; }
    const keys = Object.keys(filtered);
    cleaned[key] = keys.length === 1 ? filtered.DEFAULT : filtered;
  }

  if (missingDefault.length > 0) {
    throw new Error(
      `refusing to write bin: ${missingDefault.length} variant entries lack DEFAULT after sanitising ` +
      `(first few: ${JSON.stringify(missingDefault.slice(0, 5))})`
    );
  }
  return { cleaned, unknownPos };
}

function encodeVariantBlock(variants) {
  const items = Object.entries(variants).sort((a, b) => TAG_IDS[a[0]] - TAG_IDS[b[0]]);
  const parts = [];
  let total = 0;
  for (const [tag, ipa] of items) {
    const ipaBytes = teUtf8.encode(ipa);
    if (ipaBytes.byteLength > 0xffff) {
      throw new Error(`variant ipa too long (${ipaBytes.byteLength} bytes) for tag ${tag}`);
    }
    const rec = new Uint8Array(3 + ipaBytes.byteLength);
    rec[0] = TAG_IDS[tag];
    rec[1] = ipaBytes.byteLength & 0xff;
    rec[2] = (ipaBytes.byteLength >> 8) & 0xff;
    rec.set(ipaBytes, 3);
    parts.push(rec);
    total += rec.byteLength;
  }
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) { out.set(p, off); off += p.byteLength; }
  return out;
}

function compareBytes(a, b) {
  const n = Math.min(a.byteLength, b.byteLength);
  for (let i = 0; i < n; i++) if (a[i] !== b[i]) return a[i] - b[i];
  return a.byteLength - b.byteLength;
}

function pack(cleaned) {
  const items = Object.entries(cleaned).map(([k, v]) => ({ k, kb: teUtf8.encode(k), v }));
  items.sort((a, b) => compareBytes(a.kb, b.kb));

  let keyTotal = 0, valTotal = 0, variantCountTotal = 0;
  const prepared = [];
  for (const { k, kb, v } of items) {
    if (kb.byteLength > 0xffff) throw new Error(`key too long (${kb.byteLength} bytes): ${k}`);
    const keyOff = keyTotal;
    keyTotal += kb.byteLength;
    const valOff = valTotal;
    let vb, flags, vCount;
    if (typeof v === 'string') {
      vb = teUtf8.encode(v);
      flags = 0;
      vCount = 0;
    } else {
      vb = encodeVariantBlock(v);
      flags = 1;
      vCount = Object.keys(v).length;
      if (vCount > 0xff) throw new Error(`too many variants (${vCount}) for key ${k}`);
      variantCountTotal++;
    }
    valTotal += vb.byteLength;
    if (keyOff > 0xffffffff || valOff > 0xffffffff || vb.byteLength > 0xffffffff) {
      throw new Error('offset/length overflow — exceeds u32 range');
    }
    prepared.push({ kb, vb, keyOff, valOff, flags, vCount });
  }

  const entryCount = prepared.length;
  const indexBytes = entryCount * INDEX_ENTRY_SIZE;
  const keyBlobOff = HEADER_SIZE + indexBytes;
  const valBlobOff = keyBlobOff + keyTotal;
  const out = new Uint8Array(valBlobOff + valTotal);
  const dv = new DataView(out.buffer);

  out.set(teUtf8.encode('BSLX'), 0);
  dv.setUint32(4, FORMAT_VERSION, true);
  dv.setUint32(8, entryCount, true);
  dv.setUint32(12, 0, true);
  dv.setBigUint64(16, BigInt(keyBlobOff), true);
  dv.setBigUint64(24, BigInt(keyTotal), true);
  dv.setBigUint64(32, BigInt(valBlobOff), true);
  dv.setBigUint64(40, BigInt(valTotal), true);

  let idxPos = HEADER_SIZE;
  for (const p of prepared) {
    dv.setUint32(idxPos, p.keyOff, true);
    dv.setUint16(idxPos + 4, p.kb.byteLength, true);
    dv.setUint8(idxPos + 6, p.flags);
    dv.setUint8(idxPos + 7, p.vCount);
    dv.setUint32(idxPos + 8, p.valOff, true);
    dv.setUint32(idxPos + 12, p.vb.byteLength, true);
    idxPos += INDEX_ENTRY_SIZE;
    out.set(p.kb, keyBlobOff + p.keyOff);
    out.set(p.vb, valBlobOff + p.valOff);
  }
  return { buf: out, entryCount, variantCountTotal };
}

function parseArgs(argv, defaultOut) {
  const out = { out: defaultOut, commit: DEFAULT_COMMIT, help: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '-h' || a === '--help') out.help = true;
    else if (a === '--out' && i + 1 < argv.length) out.out = argv[++i];
    else if (a === '--commit' && i + 1 < argv.length) out.commit = argv[++i];
    else { console.error(`error: unknown argument: ${a}`); Bronze.exit(2); }
  }
  return out;
}

function main() {
  const defaultOut = Bronze.path.join(Bronze.path.dirname(repoRoot()), 'brosoundml-data', 'g2p', 'lexicon_en_us.bin');
  const args = parseArgs(Bronze.args, defaultOut);
  if (args.help) {
    console.log('Builder for brosoundml\'s packed English lexicon (BSLX v1).\n');
    console.log('Usage: bronze run tools/build_lexicon.js -- [--out PATH] [--commit SHA]');
    console.log(`  --out PATH      output path (default: ${defaultOut})`);
    console.log(`  --commit SHA    misaki commit to pull (default: ${DEFAULT_COMMIT})`);
    return 0;
  }

  const base = `https://raw.githubusercontent.com/hexgrad/misaki/${args.commit}`;
  console.error(`misaki commit: ${args.commit}`);
  const gold = fetchJson(`${base}/${GOLD_PATH}`);
  const silver = fetchJson(`${base}/${SILVER_PATH}`);
  console.error(`  fetched ${Object.keys(silver).length} silver entries, ${Object.keys(gold).length} gold entries`);

  const merged = Object.assign({}, silver, gold);
  const { cleaned, unknownPos } = sanitise(merged);
  if (unknownPos.size > 0) {
    console.error(`warning: dropped unknown POS keys: ${JSON.stringify([...unknownPos].sort())}`);
  }

  const { buf, entryCount, variantCountTotal } = pack(cleaned);
  Bronze.fs.mkdir(Bronze.path.dirname(args.out));
  const tmpPath = `${args.out}.tmp`;
  Bronze.fs.writeBytes(tmpPath, buf);
  Bronze.fs.rename(tmpPath, args.out);

  const mb = (buf.byteLength / (1024 * 1024)).toFixed(2);
  console.error(`wrote ${args.out} (${fmtInt(buf.byteLength)} bytes, ${mb} MB)`);
  console.error(`  entries: ${fmtInt(entryCount)}  variant-typed: ${fmtInt(variantCountTotal)}`);
  console.error(`  misaki commit: ${args.commit}`);
  return 0;
}

Bronze.exit(main());
