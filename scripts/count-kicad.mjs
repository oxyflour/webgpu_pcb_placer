import fs from 'node:fs';
import path from 'node:path';
import {parseKicadPCB} from '../src/kicad.js';
const file=process.argv[2];
if(!file){console.error('Usage: node scripts/count-kicad.mjs <board.kicad_pcb>');process.exit(2);}
const text=fs.readFileSync(file,'utf8');
const t0=performance.now(); const d=parseKicadPCB(text,path.basename(file)); const ms=performance.now()-t0;
console.log(JSON.stringify({
  file:path.resolve(file), bytes:Buffer.byteLength(text), parse_ms:+ms.toFixed(1),
  footprints:d.footprints.length,pads:d.pads.length,nets:d.nets.length,ratsnest_links:d.links.length,
  board_mm:{width:+(d.board.maxX-d.board.minX).toFixed(2),height:+(d.board.maxY-d.board.minY).toFixed(2)},
  fixed:d.footprints.filter(f=>f.fixed).length,
},null,2));
