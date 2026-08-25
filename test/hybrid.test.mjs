import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import {parseKicadPCB} from '../src/kicad.js';
import {buildHybridProblem,captureLayout,cloneLayout,evaluateLayout,legalizeLayout,runHybridOptimization,runParallelSA} from '../src/hybrid.js';

const cases=[
  ['easy','benchmark/ciaa-Hardware/PCB/Z3R0/ciaa-z3r0.kicad_pcb',34],
  ['medium','benchmark/ciaa-Hardware/PCB/pico/picociaa.kicad_pcb',67],
  ['target','benchmark/ciaa-Hardware/PCB/EDU-INTEL/edk.kicad_pcb',87],
];

function load(file){return parseKicadPCB(fs.readFileSync(file,'utf8'),path.basename(file));}

for(const [name,file,count] of cases)test(`${name} repository board parses as a hybrid case`,()=>{
  const design=load(file),problem=buildHybridProblem(design),metrics=evaluateLayout(problem,captureLayout(design));
  assert.equal(design.footprints.length,count);
  assert.equal(problem.n,count);
  assert.ok(problem.links.length>0);
  assert.ok(Number.isFinite(metrics.wirelength)&&metrics.wirelength>0);
});

test('legalizer separates an injected collision on a repository board',()=>{
  const design=load(cases[0][1]),problem=buildHybridProblem(design),layout=captureLayout(design);
  const movable=problem.movable.slice(0,2);assert.equal(movable.length,2);
  layout.x[movable[1]]=layout.x[movable[0]];layout.y[movable[1]]=layout.y[movable[0]];layout.rot[movable[1]]=layout.rot[movable[0]];
  const before=evaluateLayout(problem,layout),result=legalizeLayout(problem,layout,{maxIterations:240});
  assert.ok(before.overlaps>0);
  assert.ok(result.metrics.overlaps<before.overlaps);
});

test('parallel SA is deterministic and keeps a legal repository layout legal',async()=>{
  const design=load(cases[0][1]),problem=buildHybridProblem(design),layout=captureLayout(design);
  const legal=legalizeLayout(problem,layout,{maxIterations:240});
  assert.ok(legal.metrics.legal,`fixture did not legalize: ${JSON.stringify(legal.metrics)}`);
  const a=await runParallelSA(problem,cloneLayout(legal.layout),{chains:2,sweeps:8,seed:123});
  const b=await runParallelSA(problem,cloneLayout(legal.layout),{chains:2,sweeps:8,seed:123});
  assert.equal(a.metrics.score,b.metrics.score);
  assert.ok(a.metrics.legal);
});

test('hybrid escapes a stalled collision cluster on the medium repository board',async()=>{
  const design=load(cases[1][1]),result=await runHybridOptimization(design,{chains:2,sweeps:8,seed:456});
  assert.ok(result.metrics.legal,JSON.stringify(result.metrics));
  assert.equal(result.metrics.overlaps,0);
});
