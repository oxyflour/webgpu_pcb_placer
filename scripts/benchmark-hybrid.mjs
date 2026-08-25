import fs from 'node:fs';
import path from 'node:path';
import {parseKicadPCB} from '../src/kicad.js';
import {buildHybridProblem,captureLayout,continuousRefine,evaluateLayout,legalizeLayout,runParallelSA,scrambleLayout} from '../src/hybrid.js';

const cases=[
  ['easy','benchmark/ciaa-Hardware/PCB/Z3R0/ciaa-z3r0.kicad_pcb'],
  ['medium','benchmark/ciaa-Hardware/PCB/pico/picociaa.kicad_pcb'],
  ['target','benchmark/ciaa-Hardware/PCB/EDU-INTEL/edk.kicad_pcb'],
];
const quick=process.argv.includes('--quick');
const rows=[];

for(const [caseName,file] of cases){
  const design=parseKicadPCB(fs.readFileSync(file,'utf8'),path.basename(file)),problem=buildHybridProblem(design),original=captureLayout(design);
  const scrambled=scrambleLayout(problem,original,0x600d+problem.n,problem.n*2),start=legalizeLayout(problem,scrambled,{maxIterations:240});
  if(!start.metrics.legal)throw new Error(`${caseName} scramble could not legalize: ${JSON.stringify(start.metrics)}`);
  const runs=[];
  let t=performance.now();const continuous=continuousRefine(problem,start.layout,{iterations:quick?10:50});runs.push(['continuous',continuous,performance.now()-t]);
  t=performance.now();const sa=await runParallelSA(problem,start.layout,{chains:quick?2:8,sweeps:quick?12:120,seed:42});runs.push(['sa',sa,performance.now()-t]);
  t=performance.now();const first=continuousRefine(problem,start.layout,{iterations:quick?8:30}),hybridSA=await runParallelSA(problem,first.layout,{chains:quick?2:8,sweeps:quick?12:120,seed:42}),hybrid=continuousRefine(problem,hybridSA.layout,{iterations:quick?6:20});runs.push(['hybrid',hybrid,performance.now()-t]);
  const baseline=evaluateLayout(problem,start.layout);
  for(const [algorithm,result,ms] of runs)rows.push({case:caseName,footprints:problem.n,algorithm,legal:result.metrics.legal,wire:+result.metrics.wirelength.toFixed(2),improvement:+((baseline.wirelength-result.metrics.wirelength)/baseline.wirelength*100).toFixed(2),ms:+ms.toFixed(1)});
}
console.table(rows);
if(rows.some(r=>!r.legal))process.exitCode=1;
