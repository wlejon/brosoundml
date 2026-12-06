// Bronze JS shared library: Safetensors I/O, PyTorch ZIP+Pickle state_dict loader,
// and 16-bit mono PCM WAV utilities. Strictly data-only (no eval / code exec).

const tdUtf8 = new TextDecoder('utf-8');
const teUtf8 = new TextEncoder();

export const DTYPE_BYTES = {
  F64: 8, F32: 4, F16: 2, BF16: 2,
  I64: 8, I32: 4, I16: 2, I8: 1, U8: 1, BOOL: 1,
};

const STORAGE_TO_DTYPE = {
  'torch.FloatStorage': 'F32', 'torch.HalfStorage': 'F16',
  'torch.BFloat16Storage': 'BF16', 'torch.DoubleStorage': 'F64',
  'torch.LongStorage': 'I64', 'torch.IntStorage': 'I32',
  'torch.ShortStorage': 'I16', 'torch.CharStorage': 'I8',
  'torch.ByteStorage': 'U8', 'torch.BoolStorage': 'BOOL',
  'torch.UntypedStorage': 'U8',
};

const _cBuf = new ArrayBuffer(4);
const _cU32 = new Uint32Array(_cBuf);
const _cF32 = new Float32Array(_cBuf);

export function f16ToF32(h) {
  const s = (h & 0x8000) << 16;
  let e = (h >> 10) & 0x1f, m = h & 0x03ff;
  if (e === 0) {
    if (m === 0) { _cU32[0] = s; return _cF32[0]; }
    e = 1;
    while ((m & 0x0400) === 0) { m <<= 1; e--; }
    _cU32[0] = s | ((e + 112) << 23) | ((m & 0x03ff) << 13);
    return _cF32[0];
  }
  _cU32[0] = (e === 31) ? (s | 0x7f800000 | (m << 13)) : (s | ((e + 112) << 23) | (m << 13));
  return _cF32[0];
}

export function bf16ToF32(b) { _cU32[0] = (b & 0xffff) << 16; return _cF32[0]; }
export function fmtInt(n) { return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ','); }
export function fmtShape(shape) {
  if (!shape || shape.length === 0) return '()';
  return shape.length === 1 ? `(${shape[0]},)` : `(${shape.join(', ')})`;
}
export function scriptRepoRoot(metaUrl) {
  let p = metaUrl.startsWith('file://') ? decodeURIComponent(metaUrl.slice(7)) : metaUrl;
  if (Bronze.platform === 'windows' && /^\/[A-Za-z]:/.test(p)) p = p.slice(1);
  return Bronze.path.dirname(Bronze.path.dirname(p));
}
export function isTensor(v) { return Boolean(v && typeof v === 'object' && v.__tensor__ === true); }
export function tensorNumel(shape) { let n = 1; for (let i = 0; i < shape.length; i++) n *= shape[i]; return n; }

function asUint8(data) {
  return data instanceof Uint8Array ? data : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
}

function readElemAsF32(dv, dtype, idx) {
  switch (dtype) {
    case 'F32': return dv.getFloat32(idx * 4, true);
    case 'F64': return dv.getFloat64(idx * 8, true);
    case 'F16': return f16ToF32(dv.getUint16(idx * 2, true));
    case 'BF16': return bf16ToF32(dv.getUint16(idx * 2, true));
    case 'I64': return Number(dv.getBigInt64(idx * 8, true));
    case 'I32': return dv.getInt32(idx * 4, true);
    case 'I16': return dv.getInt16(idx * 2, true);
    case 'I8': return dv.getInt8(idx);
    case 'U8': case 'BOOL': return dv.getUint8(idx);
    default: throw new Error(`Unsupported dtype: ${dtype}`);
  }
}

export function toFloat32Array(tensor) {
  const { dtype, shape, data } = tensor;
  const numel = tensorNumel(shape);
  if (data instanceof Float32Array && dtype === 'F32') {
    return data.length === numel ? data : data.subarray(0, numel);
  }
  const u8 = asUint8(data);
  if (dtype === 'F32' && (u8.byteOffset & 3) === 0) {
    return new Float32Array(u8.buffer, u8.byteOffset, numel);
  }
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const out = new Float32Array(numel);
  for (let i = 0; i < numel; i++) out[i] = readElemAsF32(dv, dtype, i);
  return out;
}

function makeTempPath(prefix) {
  return Bronze.path.join(Bronze.fs.tempDir(), `${prefix}_${Date.now()}_${Math.floor(Math.random() * 1e9)}`);
}

function readFilePrefix(path, maxBytes) {
  const st = Bronze.fs.stat(path);
  if (!st || !st.isFile) throw new Error(`File not found: ${path}`);
  if (st.size <= maxBytes || st.size <= 16 * 1024 * 1024) return Bronze.fs.readBytes(path);
  const tmp = makeTempPath('st_hdr');
  try {
    const bs = 65536, count = Math.ceil(maxBytes / bs);
    const r = Bronze.exec(['dd', `if=${path}`, `of=${tmp}`, `bs=${bs}`, `count=${count}`, 'status=none']);
    if (r.status === 0 && Bronze.fs.exists(tmp)) return Bronze.fs.readBytes(tmp);
  } finally { Bronze.fs.rm(tmp); }
  return Bronze.fs.readBytes(path);
}

function parseSafetensorsHeader(buf) {
  if (buf.byteLength < 8) throw new Error('Safetensors file too small');
  const headerLen = Number(new DataView(buf.buffer, buf.byteOffset, 8).getBigUint64(0, true));
  if (buf.byteLength < 8 + headerLen) return { headerLen, header: null };
  return { headerLen, header: JSON.parse(tdUtf8.decode(buf.subarray(8, 8 + headerLen))) };
}

export function readSafetensorsMeta(path) {
  let buf = readFilePrefix(path, 65536);
  let { headerLen, header } = parseSafetensorsHeader(buf);
  if (!header) { buf = readFilePrefix(path, 8 + headerLen); ({ header } = parseSafetensorsHeader(buf)); }
  const metadata = header.__metadata__ || {}, tensors = {};
  for (const [k, v] of Object.entries(header)) {
    if (k !== '__metadata__') {
      tensors[k] = { __tensor__: true, dtype: v.dtype, shape: v.shape, data_offsets: v.data_offsets, data: null };
    }
  }
  return { tensors, metadata, headerLen, dataOffset: 8 + headerLen };
}

export function readSafetensors(path) {
  const buf = Bronze.fs.readBytes(path);
  const { headerLen, header } = parseSafetensorsHeader(buf);
  if (!header) throw new Error(`Truncated safetensors header in ${path}`);
  const dataOffset = 8 + headerLen, metadata = header.__metadata__ || {}, tensors = {};
  for (const [k, v] of Object.entries(header)) {
    if (k === '__metadata__') continue;
    const [off0, off1] = v.data_offsets;
    tensors[k] = { __tensor__: true, dtype: v.dtype, shape: v.shape, data: buf.subarray(dataOffset + off0, dataOffset + off1) };
  }
  return { tensors, metadata };
}

export function writeSafetensors(path, entries, metadata = null) {
  const names = Object.keys(entries).sort();
  const headerObj = metadata && Object.keys(metadata).length ? { __metadata__: metadata } : {};
  const slices = [];
  let cursor = 0;
  for (const name of names) {
    const t = entries[name];
    const dtype = t.dtype || (t.data instanceof Float32Array ? 'F32' : 'U8');
    const u8 = asUint8(t.data);
    headerObj[name] = { dtype, shape: t.shape, data_offsets: [cursor, cursor + u8.byteLength] };
    slices.push({ u8, off: cursor });
    cursor += u8.byteLength;
  }
  const hdrBytes = teUtf8.encode(JSON.stringify(headerObj));
  const pad = (8 - (hdrBytes.byteLength % 8)) % 8;
  const hdrLen = hdrBytes.byteLength + pad;
  const out = new Uint8Array(8 + hdrLen + cursor);
  new DataView(out.buffer).setBigUint64(0, BigInt(hdrLen), true);
  out.set(hdrBytes, 8);
  for (let i = 0; i < pad; i++) out[8 + hdrBytes.byteLength + i] = 0x20;
  const base = 8 + hdrLen;
  for (const s of slices) out.set(s.u8, base + s.off);
  Bronze.fs.writeBytes(path, out);
  return out.byteLength;
}

// ── Safe data-only Pickle VM (protocols 2–5) ────────────────────────────────

const MARK = Symbol('MARK');

function decodeSignedLong(u8, pos, len) {
  if (len === 0) return 0;
  let v = 0n;
  for (let i = len - 1; i >= 0; i--) v = (v << 8n) | BigInt(u8[pos + i]);
  if (u8[pos + len - 1] & 0x80) v -= 1n << BigInt(len * 8);
  return Number(v);
}

function decodeLatin1(u8, start, end) {
  let s = '';
  for (let i = start; i < end; i++) s += String.fromCharCode(u8[i]);
  return s;
}

function unpickle(bytes, onPersid) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const stack = [], memo = new Map();
  let pos = 0;
  const readLine = () => {
    const start = pos;
    while (pos < bytes.length && bytes[pos] !== 0x0a) pos++;
    const line = decodeLatin1(bytes, start, pos);
    if (pos < bytes.length) pos++;
    return line;
  };
  const popMark = () => {
    let idx = stack.length - 1;
    while (idx >= 0 && stack[idx] !== MARK) idx--;
    if (idx < 0) throw new Error('Pickle: MARK not found');
    const items = stack.slice(idx + 1);
    stack.length = idx;
    return items;
  };
  const applyReduce = (fn, args, kwargs) => {
    const g = fn && fn.__global__;
    if (g === 'torch._utils._rebuild_tensor_v2' || g === 'torch._utils._rebuild_tensor') {
      const [storage, offset, size, stride] = args;
      return {
        __tensor__: true, storage, offset: offset || 0, dtype: storage.dtype,
        shape: Array.from(size || []), stride: Array.from(stride || []), data: null,
      };
    }
    if (g === 'torch._utils._rebuild_parameter' || g === 'torch._utils._rebuild_parameter_with_state') return args[0];
    if (g === 'collections.OrderedDict') {
      const d = {};
      if (args && args.length === 1 && Array.isArray(args[0])) for (const [k, v] of args[0]) d[k] = v;
      return d;
    }
    if (g === 'torch.Size') return Array.from(args[0] || []);
    if (g === 'builtins.set' || g === '__builtin__.set') return new Set(args[0] || []);
    if (g === '_codecs.encode' || g === 'codecs.encode') {
      const str = String(args[0] || ''), b = new Uint8Array(str.length);
      for (let i = 0; i < str.length; i++) b[i] = str.charCodeAt(i) & 0xff;
      return b;
    }
    return { __obj__: g || String(fn), __args__: args, __kwargs__: kwargs || null };
  };

  while (pos < bytes.length) {
    const op = bytes[pos++];
    switch (op) {
      case 0x80: pos += 1; break; // PROTO
      case 0x95: pos += 8; break; // FRAME
      case 0x2e: return stack.pop(); // STOP
      case 0x28: stack.push(MARK); break; // MARK
      case 0x30: stack.pop(); break; // POP
      case 0x31: popMark(); break; // POP_MARK
      case 0x32: stack.push(stack[stack.length - 1]); break; // DUP
      case 0x7d: stack.push({}); break; // EMPTY_DICT
      case 0x64: { const it = popMark(), d = {}; for (let i = 0; i < it.length; i += 2) d[it[i]] = it[i + 1]; stack.push(d); break; }
      case 0x73: { const v = stack.pop(), k = stack.pop(); stack[stack.length - 1][k] = v; break; }
      case 0x75: { const it = popMark(), d = stack[stack.length - 1]; for (let i = 0; i < it.length; i += 2) d[it[i]] = it[i + 1]; break; }
      case 0x5d: stack.push([]); break; // EMPTY_LIST
      case 0x6c: stack.push(popMark()); break; // LIST
      case 0x61: { const v = stack.pop(); stack[stack.length - 1].push(v); break; }
      case 0x65: { const it = popMark(); stack[stack.length - 1].push(...it); break; }
      case 0x29: stack.push([]); break; // EMPTY_TUPLE
      case 0x74: stack.push(popMark()); break; // TUPLE
      case 0x85: stack.push([stack.pop()]); break; // TUPLE1
      case 0x86: { const b = stack.pop(), a = stack.pop(); stack.push([a, b]); break; }
      case 0x87: { const c = stack.pop(), b = stack.pop(), a = stack.pop(); stack.push([a, b, c]); break; }
      case 0x4e: stack.push(null); break; // NONE
      case 0x88: stack.push(true); break; // NEWTRUE
      case 0x89: stack.push(false); break; // NEWFALSE
      case 0x4a: stack.push(dv.getInt32(pos, true)); pos += 4; break; // BININT
      case 0x4b: stack.push(bytes[pos++]); break; // BININT1
      case 0x4d: stack.push(dv.getUint16(pos, true)); pos += 2; break; // BININT2
      case 0x49: { const s = readLine(); stack.push(s === '01' ? true : s === '00' ? false : parseInt(s, 10)); break; }
      case 0x8a: { const n = bytes[pos++]; stack.push(decodeSignedLong(bytes, pos, n)); pos += n; break; }
      case 0x8b: { const n = dv.getInt32(pos, true); pos += 4; stack.push(decodeSignedLong(bytes, pos, n)); pos += n; break; }
      case 0x47: stack.push(dv.getFloat64(pos, false)); pos += 8; break; // BINFLOAT (BE)
      case 0x8c: { const n = bytes[pos++]; stack.push(tdUtf8.decode(bytes.subarray(pos, pos + n))); pos += n; break; }
      case 0x58: { const n = dv.getUint32(pos, true); pos += 4; stack.push(tdUtf8.decode(bytes.subarray(pos, pos + n))); pos += n; break; }
      case 0x8d: { const n = Number(dv.getBigUint64(pos, true)); pos += 8; stack.push(tdUtf8.decode(bytes.subarray(pos, pos + n))); pos += n; break; }
      case 0x43: { const n = bytes[pos++]; stack.push(bytes.slice(pos, pos + n)); pos += n; break; }
      case 0x42: { const n = dv.getUint32(pos, true); pos += 4; stack.push(bytes.slice(pos, pos + n)); pos += n; break; }
      case 0x8e: { const n = Number(dv.getBigUint64(pos, true)); pos += 8; stack.push(bytes.slice(pos, pos + n)); pos += n; break; }
      case 0x55: { const n = bytes[pos++]; stack.push(decodeLatin1(bytes, pos, pos + n)); pos += n; break; }
      case 0x54: { const n = dv.getInt32(pos, true); pos += 4; stack.push(decodeLatin1(bytes, pos, pos + n)); pos += n; break; }
      case 0x71: memo.set(bytes[pos++], stack[stack.length - 1]); break; // BINPUT
      case 0x72: memo.set(dv.getUint32(pos, true), stack[stack.length - 1]); pos += 4; break;
      case 0x94: memo.set(memo.size, stack[stack.length - 1]); break; // MEMOIZE
      case 0x68: stack.push(memo.get(bytes[pos++])); break; // BINGET
      case 0x6a: stack.push(memo.get(dv.getUint32(pos, true))); pos += 4; break;
      case 0x63: { const mod = readLine(), nm = readLine(); stack.push({ __global__: `${mod}.${nm}` }); break; }
      case 0x93: { const nm = stack.pop(), mod = stack.pop(); stack.push({ __global__: `${mod}.${nm}` }); break; }
      case 0x52: { const args = stack.pop(), fn = stack.pop(); stack.push(applyReduce(fn, args, null)); break; }
      case 0x81: { const args = stack.pop(), cls = stack.pop(); stack.push(applyReduce(cls, args, null)); break; }
      case 0x92: { const kw = stack.pop(), args = stack.pop(), cls = stack.pop(); stack.push(applyReduce(cls, args, kw)); break; }
      case 0x62: {
        const state = stack.pop(), obj = stack[stack.length - 1];
        if (obj && typeof obj === 'object' && state && typeof state === 'object' && !Array.isArray(state)) Object.assign(obj, state);
        break;
      }
      case 0x51: stack.push(onPersid(stack.pop())); break; // BINPERSID
      default: throw new Error(`Unsupported pickle opcode 0x${op.toString(16)} at offset ${pos - 1}`);
    }
  }
  throw new Error('Pickle: unexpected EOF before STOP');
}

function findFileRecursive(dir, filename) {
  for (const name of Bronze.fs.listDir(dir)) {
    const full = Bronze.path.join(dir, name);
    if (name === filename && Bronze.fs.isFile(full)) return full;
    if (Bronze.fs.isDir(full)) { const hit = findFileRecursive(full, filename); if (hit) return hit; }
  }
  return null;
}

function isContiguous(shape, stride) {
  if (!stride || stride.length !== shape.length) return true;
  let expected = 1;
  for (let i = shape.length - 1; i >= 0; i--) {
    if (shape[i] > 1 && stride[i] !== expected) return false;
    expected *= shape[i];
  }
  return true;
}

function materializeStridedF32(raw, dtype, offset, shape, stride) {
  const numel = tensorNumel(shape), out = new Float32Array(numel);
  const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const nd = shape.length, idx = new Int32Array(nd);
  for (let flat = 0; flat < numel; flat++) {
    let elem = offset;
    for (let d = 0; d < nd; d++) elem += idx[d] * stride[d];
    out[flat] = readElemAsF32(dv, dtype, elem);
    for (let d = nd - 1; d >= 0; d--) { if (++idx[d] < shape[d]) break; idx[d] = 0; }
  }
  return out;
}

export function loadTorchStateDict(archivePath, opts = {}) {
  const { metaOnly = false, filter = null } = opts;
  const tmpDir = makeTempPath('brosoundml_pt');
  Bronze.fs.mkdir(tmpDir);
  try {
    let pklPath = null;
    if (metaOnly) {
      Bronze.exec(['unzip', '-q', archivePath, '*/data.pkl', 'data.pkl', '-d', tmpDir]);
      pklPath = findFileRecursive(tmpDir, 'data.pkl');
    }
    if (!pklPath) {
      let r = Bronze.exec(['unzip', '-q', archivePath, '-d', tmpDir]);
      if (r.status !== 0) r = Bronze.exec(['bsdtar', '-xf', archivePath, '-C', tmpDir]);
      if (r.status !== 0) throw new Error(`Failed to extract ${archivePath}: ${r.stderr}`);
      pklPath = findFileRecursive(tmpDir, 'data.pkl');
    }
    if (!pklPath) throw new Error(`No data.pkl found inside ${archivePath}`);

    const dataDir = Bronze.path.join(Bronze.path.dirname(pklPath), 'data');
    const obj = unpickle(Bronze.fs.readBytes(pklPath), (pid) => {
      if (!Array.isArray(pid) || pid[0] !== 'storage') return { __persid__: pid };
      const stGlobal = pid[1] && pid[1].__global__;
      const dtype = STORAGE_TO_DTYPE[stGlobal];
      if (!dtype) throw new Error(`Unsupported PyTorch storage type: ${stGlobal}`);
      return { __storage__: true, dtype, key: String(pid[2]), location: pid[3], numel: pid[4] };
    });
    if (metaOnly) return obj;

    const tensors = [], seen = new Set();
    const collect = (node, keyName) => {
      if (!node || typeof node !== 'object') return;
      if (isTensor(node)) {
        if (filter && keyName !== null && !filter(keyName, node)) return;
        if (!seen.has(node)) { seen.add(node); tensors.push(node); }
        return;
      }
      if (Array.isArray(node)) { for (const x of node) collect(x, null); return; }
      for (const [k, v] of Object.entries(node)) {
        if (isTensor(v) && filter && !filter(k, v)) { delete node[k]; continue; }
        collect(v, k);
      }
    };
    collect(obj, null);

    const refCount = new Map(), cache = new Map();
    for (const t of tensors) refCount.set(t.storage.key, (refCount.get(t.storage.key) || 0) + 1);
    for (const t of tensors) {
      const k = t.storage.key;
      let raw = cache.get(k);
      if (!raw) {
        raw = Bronze.fs.readBytes(Bronze.path.join(dataDir, k));
        if (refCount.get(k) > 1) cache.set(k, raw);
      }
      const rem = refCount.get(k) - 1;
      refCount.set(k, rem);
      if (rem === 0) cache.delete(k);

      const numel = tensorNumel(t.shape), bpe = DTYPE_BYTES[t.dtype];
      if (isContiguous(t.shape, t.stride)) {
        const start = t.offset * bpe, end = start + numel * bpe;
        t.data = (start === 0 && end === raw.byteLength && rem === 0 && !cache.has(k)) ? raw : raw.slice(start, end);
      } else {
        t.data = materializeStridedF32(raw, t.dtype, t.offset, t.shape, t.stride);
        t.dtype = 'F32';
      }
      delete t.storage;
    }
    return obj;
  } finally {
    Bronze.fs.rm(tmpDir);
  }
}

// ── 16-bit PCM WAV utilities ────────────────────────────────────────────────

export function readWavPcm16Mono(path, opts = {}) {
  const { allowDownmix = false } = opts;
  const buf = Bronze.fs.readBytes(path);
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const tag = (off) => decodeLatin1(buf, off, off + 4);
  if (buf.byteLength < 44 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE') throw new Error(`${path}: not a RIFF/WAVE file`);
  let fmt = null, dataOff = -1, dataLen = 0, off = 12;
  while (off + 8 <= buf.byteLength) {
    const id = tag(off), sz = dv.getUint32(off + 4, true), body = off + 8;
    if (id === 'fmt ') {
      fmt = {
        audioFormat: dv.getUint16(body, true), channels: dv.getUint16(body + 2, true),
        sampleRate: dv.getUint32(body + 4, true), bitsPerSample: dv.getUint16(body + 14, true),
      };
    } else if (id === 'data') { dataOff = body; dataLen = Math.min(sz, buf.byteLength - body); }
    off = body + sz + (sz & 1);
  }
  if (!fmt || dataOff < 0) throw new Error(`${path}: missing fmt or data chunk`);
  if (fmt.audioFormat !== 1 || fmt.bitsPerSample !== 16) {
    throw new Error(`${path}: expected 16-bit PCM, got fmt=${fmt.audioFormat} bits=${fmt.bitsPerSample}`);
  }
  if (fmt.channels !== 1 && !allowDownmix) throw new Error(`${path}: expected mono WAV, got ${fmt.channels} channels`);
  const nFrames = Math.floor(dataLen / (2 * fmt.channels)), samples = new Int16Array(nFrames);
  if (fmt.channels === 1) {
    for (let i = 0; i < nFrames; i++) samples[i] = dv.getInt16(dataOff + i * 2, true);
  } else {
    for (let i = 0; i < nFrames; i++) {
      let sum = 0;
      for (let c = 0; c < fmt.channels; c++) sum += dv.getInt16(dataOff + (i * fmt.channels + c) * 2, true);
      samples[i] = Math.round(sum / fmt.channels);
    }
  }
  return { sampleRate: fmt.sampleRate, samples };
}

export function writeWavPcm16Mono(path, sampleRate, int16Samples) {
  const n = int16Samples.length, dataBytes = n * 2;
  const out = new Uint8Array(44 + dataBytes), dv = new DataView(out.buffer);
  out.set(teUtf8.encode('RIFF'), 0);
  dv.setUint32(4, 36 + dataBytes, true);
  out.set(teUtf8.encode('WAVEfmt '), 8);
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true);
  dv.setUint16(22, 1, true);
  dv.setUint32(24, sampleRate, true);
  dv.setUint32(28, sampleRate * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  out.set(teUtf8.encode('data'), 36);
  dv.setUint32(40, dataBytes, true);
  for (let i = 0; i < n; i++) dv.setInt16(44 + i * 2, int16Samples[i], true);
  Bronze.fs.writeBytes(path, out);
}
