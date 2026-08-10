const NUM = '[-+]?\\d*\\.?\\d+(?:[eE][-+]?\\d+)?';
const decoder = new TextDecoder();

function text(bytes) {
  return decoder.decode(bytes).replace(/\r/g, '');
}

function cString(bytes) {
  const zero = bytes.indexOf(0);
  return text(zero < 0 ? bytes : bytes.subarray(0, zero)).trim();
}

function tarNumber(bytes) {
  if (bytes[0] & 0x80) {
    let value = 0;
    for (const byte of bytes) value = value * 256 + byte;
    return value - Math.pow(2, bytes.length * 8 - 1);
  }
  return parseInt(cString(bytes).trim() || '0', 8);
}

function parsePax(value) {
  const fields = {};
  let offset = 0;
  while (offset < value.length) {
    const space = value.indexOf(' ', offset);
    if (space < 0) break;
    const length = Number(value.slice(offset, space));
    if (!length) break;
    const record = value.slice(space + 1, offset + length - 1);
    const equal = record.indexOf('=');
    if (equal >= 0) fields[record.slice(0, equal)] = record.slice(equal + 1);
    offset += length;
  }
  return fields;
}

function isUsefulOdbPath(path) {
  return /\/(?:matrix\/matrix|misc\/job_name|steps\/[^/]+\/(?:profile|eda\/data|layers\/[^/]+\/components))$/i.test('/' + path);
}

export function untar(buffer) {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const files = new Map();
  let offset = 0;
  let longName = '';
  let pax = {};
  while (offset + 512 <= bytes.length) {
    const header = bytes.subarray(offset, offset + 512);
    if (header.every(byte => byte === 0)) break;
    const name = cString(header.subarray(0, 100));
    const prefix = cString(header.subarray(345, 500));
    const size = tarNumber(header.subarray(124, 136));
    const type = String.fromCharCode(header[156] || 48);
    const start = offset + 512;
    const end = start + size;
    if (!Number.isFinite(size) || size < 0 || end > bytes.length) throw new Error('ODB++ archive contains an invalid TAR entry.');
    let path = (pax.path || longName || (prefix ? `${prefix}/${name}` : name)).replace(/\\/g, '/').replace(/^\.\//, '');
    const body = bytes.subarray(start, end);
    if (type === 'L') longName = cString(body);
    else if (type === 'x') pax = parsePax(text(body));
    else {
      if ((type === '0' || type === '\0') && isUsefulOdbPath(path)) files.set(path.toLowerCase(), body.slice());
      longName = '';
      pax = {};
    }
    offset = start + Math.ceil(size / 512) * 512;
  }
  return files;
}

async function inflateArchive(arrayBuffer) {
  const bytes = new Uint8Array(arrayBuffer);
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes;
  if (typeof DecompressionStream === 'undefined') throw new Error('This browser cannot decompress .tgz files. Please use a current Chrome or Edge.');
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

function unitsScale(contents) {
  const match = contents.match(/^UNITS\s*=\s*(INCH|MM)\b/im);
  return match && match[1].toUpperCase() === 'INCH' ? 25.4 : 1;
}

function addPoint(bounds, x, y) {
  if (!Number.isFinite(x) || !Number.isFinite(y)) return;
  bounds.minX = Math.min(bounds.minX, x);
  bounds.minY = Math.min(bounds.minY, y);
  bounds.maxX = Math.max(bounds.maxX, x);
  bounds.maxY = Math.max(bounds.maxY, y);
}

function parseProfile(contents) {
  const scale = unitsScale(contents);
  const bounds = {minX: Infinity, minY: Infinity, maxX: -Infinity, maxY: -Infinity};
  const contours = [];
  let contour = null;
  const finish = () => {
    if (contour?.length >= 3) contours.push(contour);
    contour = null;
  };
  const append = (x, y) => {
    const point = [x * scale, y * scale];
    contour ??= [];
    const last = contour.at(-1);
    if (!last || Math.hypot(last[0] - point[0], last[1] - point[1]) > 1e-6) contour.push(point);
    addPoint(bounds, point[0], point[1]);
  };
  for (const line of contents.split('\n')) {
    const values = line.trim().split(/\s+/);
    if (values[0] === 'OB') {
      finish();
      append(Number(values[1]), Number(values[2]));
    }
    else if (values[0] === 'OS') append(Number(values[1]), Number(values[2]));
    else if (values[0] === 'OC') {
      if (!contour?.length) continue;
      const start = contour.at(-1);
      const end = [Number(values[1]) * scale, Number(values[2]) * scale];
      const center = [Number(values[3]) * scale, Number(values[4]) * scale];
      const radius = Math.hypot(start[0] - center[0], start[1] - center[1]);
      let a0 = Math.atan2(start[1] - center[1], start[0] - center[0]);
      let a1 = Math.atan2(end[1] - center[1], end[0] - center[0]);
      const clockwise = /^Y$/i.test(values[5] || '');
      if (clockwise) while (a1 >= a0) a1 -= Math.PI * 2;
      else while (a1 <= a0) a1 += Math.PI * 2;
      const steps = Math.max(2, Math.min(720, Math.ceil(Math.abs(a1 - a0) / (Math.PI / 18))));
      for (let i = 1; i <= steps; i++) {
        const angle = a0 + (a1 - a0) * i / steps;
        const point = i === steps ? end : [center[0] + Math.cos(angle) * radius, center[1] + Math.sin(angle) * radius];
        contour.push(point);
        addPoint(bounds, point[0], point[1]);
      }
    }
    else if (values[0] === 'OE') finish();
  }
  finish();
  return {...bounds, contours};
}

function parseNetNames(contents) {
  const names = new Map();
  let index = 0;
  for (const line of contents.split('\n')) {
    const match = line.match(/^NET\s+(.+?)(?:\s*;;.*)?$/);
    if (!match) continue;
    let name = match[1].trim();
    if ((name.startsWith("'") && name.endsWith("'")) || (name.startsWith('"') && name.endsWith('"'))) name = name.slice(1, -1);
    names.set(index++, name);
  }
  return names;
}

function inverseRotate(x, y, deg) {
  const angle = -deg * Math.PI / 180;
  const c = Math.cos(angle), s = Math.sin(angle);
  return [c * x - s * y, s * x + c * y];
}

function parseComponents(contents, side, layer, footprints, pads) {
  const scale = unitsScale(contents);
  const cmpRe = new RegExp(`^CMP\\s+(\\d+)\\s+(${NUM})\\s+(${NUM})\\s+(${NUM})\\s+([A-Z])\\s+(\\S+)`);
  const pinRe = new RegExp(`^(?:TOP|BOT)\\s+\\d+\\s+(${NUM})\\s+(${NUM})\\s+(${NUM})\\s+[A-Z]\\s+(\\d+)\\s+\\d+\\s+(\\S+)`);
  let current = null;

  const finish = () => {
    if (!current) return;
    let nearest = Infinity;
    for (let i = 0; i < current.pinData.length; i++) for (let j = i + 1; j < current.pinData.length; j++) {
      const a = current.pinData[i], b = current.pinData[j];
      const distance = Math.hypot(a.lx - b.lx, a.ly - b.ly);
      if (distance > 0.01) nearest = Math.min(nearest, distance);
    }
    const padSize = Number.isFinite(nearest) ? Math.max(0.22, Math.min(1.2, nearest * 0.45)) : 0.6;
    let halfW = 0.5, halfH = 0.5;
    const firstPad = pads.length;
    for (const pin of current.pinData) {
      halfW = Math.max(halfW, Math.abs(pin.lx) + padSize * 0.75);
      halfH = Math.max(halfH, Math.abs(pin.ly) + padSize * 0.75);
      pads.push({parent: footprints.length, lx: pin.lx, ly: pin.ly, w: padSize, h: padSize, rot: pin.rot - current.rot, rawNet: pin.rawNet, net: -1, name: pin.name});
    }
    footprints.push({
      name: current.name, libName: current.partName || 'ODB++', value: current.value || '',
      x: current.x, y: current.y, rot: current.rot, halfW, halfH, fixed: false, side, layer,
      firstPad, padCount: current.pinData.length,
    });
    current = null;
  };

  for (const rawLine of contents.split('\n')) {
    const line = rawLine.trim();
    const cmp = line.match(cmpRe);
    if (cmp) {
      finish();
      current = {x: Number(cmp[2]) * scale, y: Number(cmp[3]) * scale, rot: Number(cmp[4]), name: cmp[6], partName: '', value: '', pinData: []};
      continue;
    }
    if (!current) continue;
    const property = line.match(/^PRP\s+(PART_NAME|VALUE)\s+['"](.*?)['"]/);
    if (property) {
      if (property[1] === 'PART_NAME') current.partName = property[2]; else current.value = property[2];
      continue;
    }
    const pin = line.match(pinRe);
    if (pin) {
      const px = Number(pin[1]) * scale, py = Number(pin[2]) * scale;
      const [lx, ly] = inverseRotate(px - current.x, py - current.y, current.rot);
      current.pinData.push({lx, ly, rot: Number(pin[3]), rawNet: Number(pin[4]), name: pin[5]});
    }
  }
  finish();
}

function findEntry(files, pattern) {
  for (const [path, bytes] of files) if (pattern.test(path)) return [path, bytes];
  return null;
}

export function parseOdbEntries(files, archiveName = 'ODB++ job') {
  const edaEntry = findEntry(files, /\/steps\/[^/]+\/eda\/data$/i);
  if (!edaEntry) throw new Error('No ODB++ step with eda/data was found in this archive.');
  const stepPrefix = edaEntry[0].replace(/\/eda\/data$/i, '');
  const profileEntry = files.get(`${stepPrefix}/profile`);
  const componentEntries = [...files].filter(([path]) => path.startsWith(`${stepPrefix}/layers/`) && path.endsWith('/components'));
  if (!componentEntries.length) throw new Error('The ODB++ step contains no component layers.');

  const footprints = [], pads = [], layers = [];
  for (const [path, bytes] of componentEntries) {
    const layerName = path.split('/').at(-2);
    const side = /(?:bot|bottom)/i.test(layerName) ? -1 : 1;
    const layer = layers.length;
    layers.push({id:layer, name:layerName, side:side<0?'bottom':'top'});
    parseComponents(text(bytes), side, layer, footprints, pads);
  }
  if (!footprints.length) throw new Error('No placed components were found in the ODB++ component layers.');

  const netNames = parseNetNames(text(edaEntry[1]));
  const rawIds = [...new Set(pads.map(p => p.rawNet).filter(id => id > 0))].sort((a, b) => a - b);
  const compact = new Map(rawIds.map((id, index) => [id, index]));
  const nets = rawIds.map((rawId, id) => ({id, rawId, name: netNames.get(rawId) || `net-${rawId}`, pads: []}));
  pads.forEach((pad, index) => {
    if (!compact.has(pad.rawNet)) return;
    pad.net = compact.get(pad.rawNet);
    nets[pad.net].pads.push(index);
  });
  const links = [];
  for (const net of nets) for (let i = 1; i < net.pads.length; i++) links.push([net.pads[0], net.pads[i]]);

  let board = profileEntry ? parseProfile(text(profileEntry)) : {minX: Infinity, minY: Infinity, maxX: -Infinity, maxY: -Infinity, contours: []};
  if (!Number.isFinite(board.minX)) {
    for (const fp of footprints) {
      addPoint(board, fp.x - fp.halfW, fp.y - fp.halfH);
      addPoint(board, fp.x + fp.halfW, fp.y + fp.halfH);
    }
    board.minX -= 5; board.minY -= 5; board.maxX += 5; board.maxY += 5;
    board.contours = [[[board.minX, board.minY], [board.maxX, board.minY], [board.maxX, board.maxY], [board.minX, board.maxY]]];
  }
  const jobEntry = findEntry(files, /\/misc\/job_name$/i);
  const jobName = jobEntry ? text(jobEntry[1]).trim() : archiveName.replace(/\.(?:tgz|tar\.gz|tar)$/i, '');
  return {
    name: jobName || archiveName, board, footprints, pads, nets, links, layers, source: 'odb',
    originalPositions: footprints.map(fp => ({x: fp.x, y: fp.y, rot: fp.rot, fixed: fp.fixed})),
  };
}

export async function parseOdbArchive(arrayBuffer, archiveName = 'ODB++ job') {
  return parseOdbEntries(untar(await inflateArchive(arrayBuffer)), archiveName);
}
