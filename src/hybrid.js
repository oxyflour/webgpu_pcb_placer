const TAU = Math.PI * 2;

export function seededRandom(seed = 0x5eed1234) {
  let x = seed >>> 0;
  return () => {
    x ^= x << 13; x ^= x >>> 17; x ^= x << 5;
    return (x >>> 0) / 4294967296;
  };
}

export function captureLayout(design) {
  return {
    x: Float64Array.from(design.footprints, f => f.x),
    y: Float64Array.from(design.footprints, f => f.y),
    rot: Float64Array.from(design.footprints, f => f.rot || 0),
  };
}

export function cloneLayout(layout) {
  return {x: layout.x.slice(), y: layout.y.slice(), rot: layout.rot.slice()};
}

export function layoutToPlacement(layout) {
  return Array.from(layout.x, (x, id) => ({id, x, y: layout.y[id], rotation: layout.rot[id]}));
}

function rotate(x, y, degrees) {
  const a = degrees * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
  return [c * x - s * y, s * x + c * y];
}

function pointInBoard(board, x, y) {
  let inside = false;
  for (const contour of board.contours || []) {
    for (let i = 0, j = contour.length - 1; i < contour.length; j = i++) {
      const a = contour[i], b = contour[j];
      if (((a[1] > y) !== (b[1] > y)) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1] || 1e-20) + a[0]) inside = !inside;
    }
  }
  return inside;
}

function macroCorners(problem, layout, i) {
  const hw = problem.halfW[i], hh = problem.halfH[i], a = layout.rot[i] * Math.PI / 180;
  const c = Math.cos(a), s = Math.sin(a), x = layout.x[i], y = layout.y[i];
  return [[-hw,-hh],[hw,-hh],[hw,hh],[-hw,hh]].map(([u,v]) => [x + c*u - s*v, y + s*u + c*v]);
}

function macroSamples(problem, layout, i) {
  const corners = macroCorners(problem, layout, i), out = [[layout.x[i], layout.y[i]], ...corners];
  for (let k = 0; k < 4; k++) {
    const a = corners[k], b = corners[(k + 1) % 4];
    out.push([(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]);
  }
  return out;
}

function orient(a, b, c) { return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]); }
function segmentsCross(a, b, c, d) {
  const ab1=orient(a,b,c),ab2=orient(a,b,d),cd1=orient(c,d,a),cd2=orient(c,d,b);
  return ab1*ab2 < -1e-12 && cd1*cd2 < -1e-12;
}

function pointInMacro(problem, layout, i, p) {
  const [u,v] = rotate(p[0]-layout.x[i], p[1]-layout.y[i], -layout.rot[i]);
  return Math.abs(u) < problem.halfW[i]-1e-7 && Math.abs(v) < problem.halfH[i]-1e-7;
}

export function macroFitsBoard(problem, layout, i) {
  if (problem.boundaryExempt?.[i]) return true;
  const board = problem.board;
  for (const p of macroSamples(problem, layout, i)) if (!pointInBoard(board, p[0], p[1])) return false;
  const corners = macroCorners(problem, layout, i);
  for (const contour of board.contours || []) {
    for (const p of contour) if (pointInMacro(problem, layout, i, p)) return false;
    for (let k=0;k<4;k++) for(let e=0;e<contour.length;e++) {
      if (segmentsCross(corners[k], corners[(k+1)%4], contour[e], contour[(e+1)%contour.length])) return false;
    }
  }
  return true;
}

function axesFor(rot) {
  const a=rot*Math.PI/180,c=Math.cos(a),s=Math.sin(a);
  return [[c,s],[-s,c]];
}

export function overlapMTV(problem, layout, i, j, clearance = 0) {
  if (problem.layer[i] !== problem.layer[j]) return null;
  const key=i<j?i*problem.n+j:j*problem.n+i;
  if(problem.overlapExempt?.has(key))return null;
  const dx=layout.x[j]-layout.x[i],dy=layout.y[j]-layout.y[i];
  let depth=Infinity,axis=null;
  for (const a of [...axesFor(layout.rot[i]), ...axesFor(layout.rot[j])]) {
    const ri=(problem.halfW[i]+clearance*0.5)*Math.abs(a[0]*Math.cos(layout.rot[i]*Math.PI/180)+a[1]*Math.sin(layout.rot[i]*Math.PI/180))+
      (problem.halfH[i]+clearance*0.5)*Math.abs(a[0]*-Math.sin(layout.rot[i]*Math.PI/180)+a[1]*Math.cos(layout.rot[i]*Math.PI/180));
    const rj=(problem.halfW[j]+clearance*0.5)*Math.abs(a[0]*Math.cos(layout.rot[j]*Math.PI/180)+a[1]*Math.sin(layout.rot[j]*Math.PI/180))+
      (problem.halfH[j]+clearance*0.5)*Math.abs(a[0]*-Math.sin(layout.rot[j]*Math.PI/180)+a[1]*Math.cos(layout.rot[j]*Math.PI/180));
    const overlap=ri+rj-Math.abs(dx*a[0]+dy*a[1]);
    // Sub-micron SAT residue is numerical noise, not a manufacturable overlap.
    if(overlap<=1e-4)return null;
    if(overlap<depth){depth=overlap;const sign=dx*a[0]+dy*a[1]>=0?1:-1;axis=[a[0]*sign,a[1]*sign];}
  }
  return {x:axis[0]*depth,y:axis[1]*depth,depth};
}

export function buildHybridProblem(design) {
  const n=design.footprints.length;
  const problem={design,n,board:design.board,
    halfW:Float64Array.from(design.footprints,f=>f.halfW),
    halfH:Float64Array.from(design.footprints,f=>f.halfH),
    fixed:Uint8Array.from(design.footprints,f=>f.fixed?1:0),
    boundaryExempt:new Uint8Array(n),
    layer:Int32Array.from(design.footprints,f=>Number.isInteger(f.layer)?f.layer:(f.side<0?1:0)),
    links:[], movable:[],overlapExempt:new Set()};
  for(const [pa,pb] of design.links){
    const a=design.pads[pa],b=design.pads[pb];
    if(!a||!b||a.parent===b.parent)continue;
    problem.links.push({a:a.parent,b:b.parent,alx:a.lx,aly:a.ly,blx:b.lx,bly:b.ly});
  }
  // Real PCB files intentionally place edge connectors partly outside Edge.Cuts.
  // They are obstacles, not legalizer errors: preserve them as fixed terminals.
  const imported=captureLayout(design);
  for(let i=0;i<n;i++)if(!macroFitsBoard(problem,imported,i)){problem.boundaryExempt[i]=1;problem.fixed[i]=1;}
  for(let i=0;i<n;i++)for(let j=i+1;j<n;j++)if(problem.fixed[i]&&problem.fixed[j]&&overlapMTV(problem,imported,i,j,0))problem.overlapExempt.add(i*n+j);
  for(let i=0;i<n;i++)if(!problem.fixed[i])problem.movable.push(i);
  return problem;
}

function padPosition(layout, parent, lx, ly) {
  const [dx,dy]=rotate(lx,ly,layout.rot[parent]);return [layout.x[parent]+dx,layout.y[parent]+dy];
}

export function evaluateLayout(problem, layout, clearance = 0.05) {
  let wirelength=0;
  for(const l of problem.links){const a=padPosition(layout,l.a,l.alx,l.aly),b=padPosition(layout,l.b,l.blx,l.bly);wirelength+=Math.abs(a[0]-b[0])+Math.abs(a[1]-b[1]);}
  let overlaps=0,overlapDepth=0;
  for(let i=0;i<problem.n;i++)for(let j=i+1;j<problem.n;j++){const hit=overlapMTV(problem,layout,i,j,clearance);if(hit){overlaps++;overlapDepth+=hit.depth;}}
  let boundaryViolations=0;for(let i=0;i<problem.n;i++)if(!macroFitsBoard(problem,layout,i))boundaryViolations++;
  return {wirelength,overlaps,overlapDepth,boundaryViolations,legal:overlaps===0&&boundaryViolations===0,
    score:wirelength+overlapDepth*1e5+(overlaps+boundaryViolations)*1e7};
}

function nearestLegalPosition(problem, layout, i, originX=layout.x[i], originY=layout.y[i]) {
  const b=problem.board,span=Math.hypot(b.maxX-b.minX,b.maxY-b.minY),step=Math.max(.25,Math.min(problem.halfW[i],problem.halfH[i])*.5);
  const oldX=layout.x[i],oldY=layout.y[i];
  const candidates=[[Math.max(b.minX,Math.min(b.maxX,originX)),Math.max(b.minY,Math.min(b.maxY,originY))]];
  for(let r=step;r<=span;r+=step)for(let k=0;k<24;k++){const a=TAU*k/24;candidates.push([originX+Math.cos(a)*r,originY+Math.sin(a)*r]);}
  for(const [x,y] of candidates){layout.x[i]=x;layout.y[i]=y;if(macroFitsBoard(problem,layout,i))return true;}
  layout.x[i]=oldX;layout.y[i]=oldY;return false;
}

function relocateToNearestFreePosition(problem,layout,i,clearance){
  const b=problem.board,originX=layout.x[i],originY=layout.y[i],span=Math.hypot(b.maxX-b.minX,b.maxY-b.minY);
  const step=Math.max(.35,Math.min(problem.halfW[i],problem.halfH[i])*.65),oldX=layout.x[i],oldY=layout.y[i];
  for(let r=step;r<=span;r+=step)for(let k=0;k<32;k++){
    // Offset alternating rings so repeated relocations do not share radial lanes.
    const a=TAU*(k/32+(Math.floor(r/step)&1)/64);layout.x[i]=originX+Math.cos(a)*r;layout.y[i]=originY+Math.sin(a)*r;
    if(!macroFitsBoard(problem,layout,i))continue;
    let free=true;for(let j=0;j<problem.n&&free;j++)if(j!==i&&overlapMTV(problem,layout,i,j,clearance))free=false;
    if(free)return true;
  }
  layout.x[i]=oldX;layout.y[i]=oldY;return false;
}

function relocateWorstConflict(problem,layout,clearance){
  const pressure=new Float64Array(problem.n);
  for(let i=0;i<problem.n;i++)for(let j=i+1;j<problem.n;j++){
    const hit=overlapMTV(problem,layout,i,j,clearance);if(!hit)continue;
    if(!problem.fixed[i])pressure[i]+=1+hit.depth;
    if(!problem.fixed[j])pressure[j]+=1+hit.depth;
  }
  const candidates=problem.movable.filter(i=>pressure[i]>0).sort((a,b)=>{
    const sa=pressure[a]/Math.sqrt(problem.halfW[a]*problem.halfH[a]),sb=pressure[b]/Math.sqrt(problem.halfW[b]*problem.halfH[b]);return sb-sa;
  });
  for(const i of candidates)if(relocateToNearestFreePosition(problem,layout,i,clearance))return i;
  return -1;
}

export function legalizeLayout(problem, input, options={}) {
  const layout=cloneLayout(input),maxIterations=options.maxIterations??160,clearance=options.clearance??0.05;
  let iterations=0,bestOverlaps=Infinity,stalled=0,relocations=0;
  for(const i of problem.movable)if(!macroFitsBoard(problem,layout,i))nearestLegalPosition(problem,layout,i);
  for(;iterations<maxIterations;iterations++){
    let changed=false;
    for(let i=0;i<problem.n;i++)for(let j=i+1;j<problem.n;j++){
      const hit=overlapMTV(problem,layout,i,j,clearance);if(!hit)continue;
      const mi=!problem.fixed[i],mj=!problem.fixed[j];if(!mi&&!mj)continue;
      const scale=1.02/(Number(mi)+Number(mj));
      if(mi){layout.x[i]-=hit.x*scale;layout.y[i]-=hit.y*scale;}
      if(mj){layout.x[j]+=hit.x*scale;layout.y[j]+=hit.y*scale;}
      changed=true;
    }
    for(const i of problem.movable)if(!macroFitsBoard(problem,layout,i)){nearestLegalPosition(problem,layout,i);changed=true;}
    const m=evaluateLayout(problem,layout,clearance);if(m.legal)return {layout,metrics:m,iterations:iterations+1,relocations};
    if(m.overlaps<bestOverlaps){bestOverlaps=m.overlaps;stalled=0;}else stalled++;
    if(stalled>=8){const moved=relocateWorstConflict(problem,layout,clearance);if(moved>=0){relocations++;stalled=0;bestOverlaps=Infinity;changed=true;}}
    if(!changed)break;
  }
  return {layout,metrics:evaluateLayout(problem,layout,clearance),iterations,relocations};
}

function conflictSummary(problem,layout,clearance=.05,limit=8){
  const pairs=[];for(let i=0;i<problem.n;i++)for(let j=i+1;j<problem.n;j++)if(overlapMTV(problem,layout,i,j,clearance))pairs.push(`${problem.design.footprints[i].name}↔${problem.design.footprints[j].name}`);
  return pairs.slice(0,limit).join(', ')+(pairs.length>limit?` 等 ${pairs.length} 对`:'');
}

function proposalLegal(problem,layout,changed,clearance){
  for(const i of changed){if(!macroFitsBoard(problem,layout,i))return false;for(let j=0;j<problem.n;j++)if(i!==j&&overlapMTV(problem,layout,i,j,clearance))return false;}return true;
}

function propose(problem,layout,rnd,temp,clearance){
  if(!problem.movable.length)return null;
  const out=cloneLayout(layout),i=problem.movable[Math.floor(rnd()*problem.movable.length)],p=rnd();let changed=[i],type;
  if(p<.5){type='translate';const span=Math.max(problem.board.maxX-problem.board.minX,problem.board.maxY-problem.board.minY);const scale=Math.max(.2,span*(.002+.035*temp));out.x[i]+=(rnd()*2-1)*scale;out.y[i]+=(rnd()*2-1)*scale;}
  else if(p<.82&&problem.movable.length>1){type='swap';let j=i;while(j===i)j=problem.movable[Math.floor(rnd()*problem.movable.length)];[out.x[i],out.x[j]]=[out.x[j],out.x[i]];[out.y[i],out.y[j]]=[out.y[j],out.y[i]];changed=[i,j];}
  else{type='rotate';out.rot[i]=(Math.round(out.rot[i]/90)*90+(rnd()<.5?90:270))%360;}
  return proposalLegal(problem,out,changed,clearance)?{layout:out,type}:null;
}

export function continuousRefine(problem,input,options={}){
  const layout=cloneLayout(input),iterations=options.iterations??60,step=options.step??0.12,clearance=options.clearance??0.05;
  const gx=new Float64Array(problem.n),gy=new Float64Array(problem.n);
  for(let it=0;it<iterations;it++){
    gx.fill(0);gy.fill(0);
    for(const l of problem.links){const a=padPosition(layout,l.a,l.alx,l.aly),b=padPosition(layout,l.b,l.blx,l.bly),dx=a[0]-b[0],dy=a[1]-b[1];const sx=dx/Math.sqrt(dx*dx+.04),sy=dy/Math.sqrt(dy*dy+.04);gx[l.a]+=sx;gy[l.a]+=sy;gx[l.b]-=sx;gy[l.b]-=sy;}
    for(let i=0;i<problem.n;i++)for(let j=i+1;j<problem.n;j++){const hit=overlapMTV(problem,layout,i,j,clearance+.2);if(hit){const w=4*(hit.depth+.1);gx[i]+=hit.x*w;gy[i]+=hit.y*w;gx[j]-=hit.x*w;gy[j]-=hit.y*w;}}
    const alpha=step*(1-it/Math.max(1,iterations)*.7);
    for(const i of problem.movable){const norm=Math.max(1,Math.hypot(gx[i],gy[i]));layout.x[i]-=alpha*gx[i]/norm;layout.y[i]-=alpha*gy[i]/norm;if(!macroFitsBoard(problem,layout,i))nearestLegalPosition(problem,layout,i);}
  }
  return legalizeLayout(problem,layout,{clearance,maxIterations:options.legalizeIterations??100});
}

export async function runParallelSA(problem,input,options={}){
  const chains=Math.max(1,options.chains??16),sweeps=Math.max(1,options.sweeps??250),clearance=options.clearance??.05,rnd=seededRandom(options.seed??0x51a51a);
  const initial=legalizeLayout(problem,input,{clearance,maxIterations:200});
  if(!initial.metrics.legal)throw new Error(`SA 初始布局无法合法化：${initial.metrics.overlaps} overlaps / ${initial.metrics.boundaryViolations} boundary violations${initial.metrics.overlaps?`（${conflictSummary(problem,initial.layout,clearance)}）`:''}`);
  const states=[];let global={layout:cloneLayout(initial.layout),metrics:initial.metrics};
  for(let k=0;k<chains;k++){let layout=cloneLayout(initial.layout);for(let q=0;q<k*2;q++){const p=propose(problem,layout,rnd,1,clearance);if(p)layout=p.layout;}const metrics=evaluateLayout(problem,layout,clearance);states.push({layout,metrics,temperature:.01+1.99*k/Math.max(1,chains-1),accepted:0,proposed:0});if(metrics.score<global.metrics.score)global={layout:cloneLayout(layout),metrics};}
  for(let sweep=0;sweep<sweeps;sweep++){
    for(const chain of states){chain.proposed++;const p=propose(problem,chain.layout,rnd,chain.temperature,clearance);if(!p)continue;const metrics=evaluateLayout(problem,p.layout,clearance),delta=metrics.score-chain.metrics.score;if(delta<=0||rnd()<Math.exp(-delta/Math.max(.001,chain.temperature*Math.max(1,chain.metrics.wirelength*.002)))){chain.layout=p.layout;chain.metrics=metrics;chain.accepted++;if(metrics.score<global.metrics.score)global={layout:cloneLayout(p.layout),metrics};}}
    if((sweep+1)%25===0){options.onProgress?.({stage:'sa',sweep:sweep+1,sweeps,best:global.metrics,acceptance:states.reduce((s,c)=>s+c.accepted,0)/states.reduce((s,c)=>s+c.proposed,0)});await new Promise(resolve=>setTimeout(resolve,0));}
  }
  return {...global,chains:states};
}

export async function runHybridOptimization(design,options={}){
  if(design.footprints.length>(options.maxFootprints??250))throw new Error(`Hybrid MVP 当前最多处理 ${options.maxFootprints??250} 个 footprint；当前设计有 ${design.footprints.length} 个。`);
  const problem=buildHybridProblem(design),initial=captureLayout(design),initialMetrics=evaluateLayout(problem,initial,options.clearance),started=performance.now();
  options.onProgress?.({stage:'continuous'});
  const first=continuousRefine(problem,initial,{iterations:options.continuousIterations??50,clearance:options.clearance});
  options.onProgress?.({stage:'legalize',metrics:first.metrics});
  const sa=options.gpuSA
    ? await options.gpuSA.run(problem,first.layout,{chains:options.chains,sweeps:options.sweeps,seed:options.seed,clearance:options.clearance,onProgress:options.onProgress,signal:options.signal})
    : await runParallelSA(problem,first.layout,{chains:options.chains,sweeps:options.sweeps,seed:options.seed,clearance:options.clearance,onProgress:options.onProgress});
  options.onProgress?.({stage:'refine',metrics:sa.metrics});
  const final=continuousRefine(problem,sa.layout,{iterations:options.refineIterations??30,clearance:options.clearance});
  const candidates=[first,sa,final];if(initialMetrics.legal)candidates.push({layout:initial,metrics:initialMetrics});
  const best=candidates.reduce((a,b)=>b.metrics.legal&&b.metrics.score<a.metrics.score?b:a);
  return {layout:best.layout,metrics:best.metrics,initial:initialMetrics,elapsedMs:performance.now()-started,problem,saBackend:sa.gpu?'gpu':'cpu',saChains:sa.chainsUsed??options.chains,saStateBytes:sa.stateBytes??0};
}

export function scrambleLayout(problem,input,seed=0xabad1dea,moves=problem.n*3){
  const rnd=seededRandom(seed);let layout=cloneLayout(input);
  for(let q=0;q<moves;q++){const p=propose(problem,layout,rnd,1,.02);if(p)layout=p.layout;}
  return layout;
}
