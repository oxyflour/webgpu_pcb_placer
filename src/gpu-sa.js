import {evaluateLayout,legalizeLayout} from './hybrid.js';

const SA_WGSL = /* wgsl */`
struct MacroData { half: vec2<f32>, layer: i32, movable: u32 }
struct LinkData { parents: vec2<u32>, aLocal: vec2<f32>, bLocal: vec2<f32>, padding: vec2<f32> }
struct Params { counts: vec4<u32>, tune: vec4<f32>, config: vec4<u32> }

@group(0) @binding(0) var<storage,read_write> states: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> macros: array<MacroData>;
@group(0) @binding(2) var<storage,read> links: array<LinkData>;
@group(0) @binding(3) var<storage,read> boardEdges: array<vec4<f32>>;
@group(0) @binding(4) var<storage,read> movableIds: array<u32>;
@group(0) @binding(5) var<storage,read_write> scores: array<f32>;
@group(0) @binding(6) var<storage,read_write> rngState: array<u32>;
@group(0) @binding(7) var<uniform> params: Params;
@group(0) @binding(8) var<storage,read_write> acceptedCounts: array<u32>;
@group(0) @binding(9) var<storage,read> incidentOffsets: array<u32>;
@group(0) @binding(10) var<storage,read> incidentLinks: array<u32>;

var<workgroup> proposalA: u32;
var<workgroup> proposalB: u32;
var<workgroup> proposalHasB: u32;
var<workgroup> proposalActive: u32;
var<workgroup> oldA: vec4<f32>;
var<workgroup> oldB: vec4<f32>;
var<workgroup> newA: vec4<f32>;
var<workgroup> newB: vec4<f32>;
var<workgroup> invalidProposal: atomic<u32>;

fn random01(chain:u32)->f32 {
  var x=rngState[chain];x=x^(x<<13u);x=x^(x>>17u);x=x^(x<<5u);rngState[chain]=x;
  return f32(x)*2.3283064365386963e-10;
}
fn stateIndex(chain:u32,id:u32)->u32{return chain*params.counts.x+id;}
fn rotate2(p:vec2<f32>,degrees:f32)->vec2<f32>{let a=degrees*0.017453292519943295;let c=cos(a);let s=sin(a);return vec2(c*p.x-s*p.y,s*p.x+c*p.y);}
fn axisFor(rot:f32,k:u32)->vec2<f32>{let a=rot*0.017453292519943295;let c=cos(a);let s=sin(a);return select(vec2(c,s),vec2(-s,c),k==1u);}
fn radiusOnAxis(half:vec2<f32>,rot:f32,axis:vec2<f32>)->f32{let u=axisFor(rot,0u);let v=axisFor(rot,1u);return half.x*abs(dot(axis,u))+half.y*abs(dot(axis,v));}
fn overlapsPose(i:u32,a:vec4<f32>,j:u32,b:vec4<f32>)->bool {
  if(macros[i].layer!=macros[j].layer){return false;}
  let delta=b.xy-a.xy;let ah=macros[i].half+vec2(params.tune.x*.5);let bh=macros[j].half+vec2(params.tune.x*.5);
  for(var k=0u;k<4u;k++){
    let axis=select(axisFor(a.z,k),axisFor(b.z,k-2u),k>=2u);
    if(radiusOnAxis(ah,a.z,axis)+radiusOnAxis(bh,b.z,axis)-abs(dot(delta,axis))<=1e-4){return false;}
  }
  return true;
}
fn pointInBoard(p:vec2<f32>)->bool {
  var inside=false;
  for(var e=0u;e<params.counts.z;e++){
    let edge=boardEdges[e];let a=edge.xy;let b=edge.zw;
    if((a.y>p.y)!=(b.y>p.y)){
      let cross=(b.x-a.x)*(p.y-a.y)/(b.y-a.y)+a.x;
      if(p.x<cross){inside=!inside;}
    }
  }
  return inside;
}
fn fitsBoardPose(id:u32,s:vec4<f32>)->bool {
  let h=macros[id].half;if(!pointInBoard(s.xy)){return false;}
  let c0=s.xy+rotate2(vec2(-h.x,-h.y),s.z);let c1=s.xy+rotate2(vec2(h.x,-h.y),s.z);
  let c2=s.xy+rotate2(vec2(h.x,h.y),s.z);let c3=s.xy+rotate2(vec2(-h.x,h.y),s.z);
  if(!pointInBoard(c0)||!pointInBoard(c1)||!pointInBoard(c2)||!pointInBoard(c3)){return false;}
  return pointInBoard((c0+c1)*.5)&&pointInBoard((c1+c2)*.5)&&pointInBoard((c2+c3)*.5)&&pointInBoard((c3+c0)*.5);
}
fn proposedState(chain:u32,id:u32)->vec4<f32> {
  if(id==proposalA){return newA;}
  if(proposalHasB!=0u&&id==proposalB){return newB;}
  return states[stateIndex(chain,id)];
}
fn padAt(s:vec4<f32>,local:vec2<f32>)->vec2<f32>{return s.xy+rotate2(local,s.z);}
fn manhattan(a:vec2<f32>,b:vec2<f32>)->f32{let d=abs(a-b);return d.x+d.y;}

@compute @workgroup_size(64)
fn saStep(@builtin(workgroup_id) wid:vec3<u32>,@builtin(local_invocation_id) lid3:vec3<u32>){
  let chain=wid.x;let lane=lid3.x;if(chain>=params.config.x||params.counts.w==0u){return;}
  let denom=max(1u,params.config.x-1u);let temperature=mix(params.tune.z,params.tune.w,f32(chain)/f32(denom));var accepted=0u;
  for(var step=0u;step<params.config.y;step++){
    if(lane==0u){
      proposalActive=1u;proposalHasB=0u;proposalA=movableIds[min(params.counts.w-1u,u32(random01(chain)*f32(params.counts.w)))];proposalB=proposalA;
      oldA=states[stateIndex(chain,proposalA)];oldB=oldA;newA=oldA;newB=oldA;let moveType=random01(chain);
      if(moveType<.5){
        let scale=params.tune.y*(.002+.035*temperature);newA=vec4(oldA.x+(random01(chain)*2.0-1.0)*scale,oldA.y+(random01(chain)*2.0-1.0)*scale,oldA.z,oldA.w);
      }else if(moveType<.82&&params.counts.w>1u){
        for(var tries=0u;tries<8u&&proposalB==proposalA;tries++){proposalB=movableIds[min(params.counts.w-1u,u32(random01(chain)*f32(params.counts.w)))];}
        if(proposalB==proposalA){proposalActive=0u;}else{proposalHasB=1u;oldB=states[stateIndex(chain,proposalB)];newA=vec4(oldB.x,oldB.y,oldA.z,oldA.w);newB=vec4(oldA.x,oldA.y,oldB.z,oldB.w);}
      }else{
        let nextRot=(round(oldA.z/90.0)*90.0+select(270.0,90.0,random01(chain)<.5))%360.0;newA=vec4(oldA.xy,nextRot,oldA.w);
      }
      atomicStore(&invalidProposal,0u);
    }
    workgroupBarrier();
    var invalid=false;
    if(proposalActive!=0u){
      if(lane==0u){
        invalid=!fitsBoardPose(proposalA,newA)||(proposalHasB!=0u&&!fitsBoardPose(proposalB,newB))||(proposalHasB!=0u&&overlapsPose(proposalA,newA,proposalB,newB));
      }
      for(var j=lane;j<params.counts.x;j+=64u){
        if(j!=proposalA&&j!=proposalB&&overlapsPose(proposalA,newA,j,states[stateIndex(chain,j)])){invalid=true;}
        if(proposalHasB!=0u&&j!=proposalA&&j!=proposalB&&overlapsPose(proposalB,newB,j,states[stateIndex(chain,j)])){invalid=true;}
      }
    }
    if(invalid){atomicStore(&invalidProposal,1u);}workgroupBarrier();
    if(lane==0u&&proposalActive!=0u&&atomicLoad(&invalidProposal)==0u){
      var delta=0.0;
      for(var k=incidentOffsets[proposalA];k<incidentOffsets[proposalA+1u];k++){
        let l=links[incidentLinks[k]];let oa=states[stateIndex(chain,l.parents.x)];let ob=states[stateIndex(chain,l.parents.y)];let na=proposedState(chain,l.parents.x);let nb=proposedState(chain,l.parents.y);
        delta+=manhattan(padAt(na,l.aLocal),padAt(nb,l.bLocal))-manhattan(padAt(oa,l.aLocal),padAt(ob,l.bLocal));
      }
      if(proposalHasB!=0u){
        for(var k=incidentOffsets[proposalB];k<incidentOffsets[proposalB+1u];k++){
          let l=links[incidentLinks[k]];if(l.parents.x!=proposalA&&l.parents.y!=proposalA){let oa=states[stateIndex(chain,l.parents.x)];let ob=states[stateIndex(chain,l.parents.y)];let na=proposedState(chain,l.parents.x);let nb=proposedState(chain,l.parents.y);delta+=manhattan(padAt(na,l.aLocal),padAt(nb,l.bLocal))-manhattan(padAt(oa,l.aLocal),padAt(ob,l.bLocal));}
        }
      }
      let candidate=scores[chain]+delta;let change=candidate-scores[chain];let thermal=max(.001,temperature*max(1.0,scores[chain]*.002));
      if(change<=0.0||random01(chain)<exp(-change/thermal)){
        states[stateIndex(chain,proposalA)]=newA;if(proposalHasB!=0u){states[stateIndex(chain,proposalB)]=newB;}scores[chain]=candidate;accepted++;
      }
    }
    storageBarrier();workgroupBarrier();
  }
  if(lane==0u){acceptedCounts[chain]=accepted;}
}
`;

function makeBuffer(device,label,dataOrSize,usage){
  const data=typeof dataOrSize==='number'?null:dataOrSize,size=Math.max(4,Math.ceil((data?data.byteLength:dataOrSize)/4)*4);
  const buffer=device.createBuffer({label,size,usage,mappedAtCreation:!!data});
  if(data){new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer,data.byteOffset,data.byteLength));buffer.unmap();}
  return buffer;
}

function packMacros(problem){
  const data=new ArrayBuffer(problem.n*16),dv=new DataView(data);
  for(let i=0;i<problem.n;i++){const o=i*16;dv.setFloat32(o,problem.halfW[i],true);dv.setFloat32(o+4,problem.halfH[i],true);dv.setInt32(o+8,problem.layer[i],true);dv.setUint32(o+12,problem.fixed[i]?0:1,true);}return new Uint8Array(data);
}
function packLinks(problem){
  const data=new ArrayBuffer(problem.links.length*32),dv=new DataView(data);
  problem.links.forEach((l,i)=>{const o=i*32;dv.setUint32(o,l.a,true);dv.setUint32(o+4,l.b,true);dv.setFloat32(o+8,l.alx,true);dv.setFloat32(o+12,l.aly,true);dv.setFloat32(o+16,l.blx,true);dv.setFloat32(o+20,l.bly,true);});return new Uint8Array(data);
}
function packIncidentLinks(problem){
  const perMacro=Array.from({length:problem.n},()=>[]);problem.links.forEach((link,id)=>{perMacro[link.a].push(id);if(link.b!==link.a)perMacro[link.b].push(id);});
  const offsets=new Uint32Array(problem.n+1),ids=[];for(let i=0;i<problem.n;i++){offsets[i]=ids.length;ids.push(...perMacro[i]);}offsets[problem.n]=ids.length;return{offsets,ids:new Uint32Array(ids.length?ids:[0])};
}
function packEdges(problem){
  const values=[];for(const contour of problem.board.contours||[])for(let i=0;i<contour.length;i++){const a=contour[i],b=contour[(i+1)%contour.length];if(Math.hypot(a[0]-b[0],a[1]-b[1])>1e-7)values.push(a[0],a[1],b[0],b[1]);}
  if(!values.length){const b=problem.board;values.push(b.minX,b.minY,b.maxX,b.minY,b.maxX,b.minY,b.maxX,b.maxY,b.maxX,b.maxY,b.minX,b.maxY,b.minX,b.maxY,b.minX,b.minY);}return new Float32Array(values);
}
function packStates(problem,layout,chains){
  const out=new Float32Array(chains*problem.n*4);for(let c=0;c<chains;c++)for(let i=0;i<problem.n;i++){const o=(c*problem.n+i)*4;out[o]=layout.x[i];out[o+1]=layout.y[i];out[o+2]=layout.rot[i];}return out;
}
function unpackChain(problem,data,chain){
  const x=new Float64Array(problem.n),y=new Float64Array(problem.n),rot=new Float64Array(problem.n);for(let i=0;i<problem.n;i++){const o=(chain*problem.n+i)*4;x[i]=data[o];y[i]=data[o+1];rot[i]=data[o+2];}return{x,y,rot};
}

export class GPUParallelSA {
  constructor(device){
    this.device=device;this.module=device.createShaderModule({label:'parallel SA',code:SA_WGSL});this.pipeline=device.createComputePipeline({label:'parallel SA',layout:'auto',compute:{module:this.module,entryPoint:'saStep'}});
    this.ready=this._checkShader();
  }
  async _checkShader(){if(!this.module.getCompilationInfo)return;const info=await this.module.getCompilationInfo(),errors=info.messages.filter(m=>m.type==='error');if(errors.length)throw new Error('GPU SA WGSL 编译失败:\n'+errors.map(e=>`${e.lineNum}:${e.linePos} ${e.message}`).join('\n'));}
  async run(problem,input,options={}){
    await this.ready;const d=this.device,sweeps=Math.max(1,options.sweeps??250),clearance=options.clearance??.05,bytesPerChain=problem.n*16;
    const storageLimit=Number(d.limits.maxStorageBufferBindingSize)||134217728,bufferLimit=Number(d.limits.maxBufferSize)||storageLimit,bindingLimit=Math.min(storageLimit,bufferLimit),maxChainsByBuffer=Math.max(1,Math.floor(bindingLimit/Math.max(16,bytesPerChain))),maxChainsByDispatch=Number(d.limits.maxComputeWorkgroupsPerDimension)||65535;
    const chains=Math.max(1,Math.min(Math.floor(options.chains??2048),maxChainsByBuffer,maxChainsByDispatch)),topCandidates=Math.min(chains,Math.max(1,options.topCandidates??16));
    if(options.signal?.aborted)throw new DOMException('Hybrid stopped','AbortError');
    const initial=legalizeLayout(problem,input,{clearance,maxIterations:240});if(!initial.metrics.legal)throw new Error(`GPU SA 初始布局无法合法化：${initial.metrics.overlaps} overlaps / ${initial.metrics.boundaryViolations} boundary violations`);
    const edges=packEdges(problem),incident=packIncidentLinks(problem),states=packStates(problem,initial.layout,chains),initialScore=evaluateLayout(problem,initial.layout,clearance).wirelength;
    const macroBuffer=makeBuffer(d,'SA macros',packMacros(problem),GPUBufferUsage.STORAGE),linkBuffer=makeBuffer(d,'SA links',packLinks(problem),GPUBufferUsage.STORAGE),edgeBuffer=makeBuffer(d,'SA board edges',edges,GPUBufferUsage.STORAGE);
    const movableBuffer=makeBuffer(d,'SA movable ids',new Uint32Array(problem.movable.length?problem.movable:[0]),GPUBufferUsage.STORAGE),stateBuffer=makeBuffer(d,'SA chain states',states,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
    const scoreBuffer=makeBuffer(d,'SA scores',new Float32Array(chains).fill(initialScore),GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC),rngBuffer=makeBuffer(d,'SA rng',Uint32Array.from({length:chains},(_,i)=>((options.seed??0x51a51a)^(0x9e3779b9*(i+1)))>>>0||1),GPUBufferUsage.STORAGE);
    const paramBuffer=makeBuffer(d,'SA params',48,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST),acceptedBuffer=makeBuffer(d,'SA accepted counts',chains*4,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC),incidentOffsetBuffer=makeBuffer(d,'SA incident offsets',incident.offsets,GPUBufferUsage.STORAGE),incidentLinkBuffer=makeBuffer(d,'SA incident links',incident.ids,GPUBufferUsage.STORAGE);
    const scoreRead=makeBuffer(d,'SA score readback',chains*4,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ),acceptedRead=makeBuffer(d,'SA accepted readback',chains*4,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ),candidateRead=makeBuffer(d,'SA top state readback',topCandidates*bytesPerChain,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);
    const buffers=[macroBuffer,linkBuffer,edgeBuffer,movableBuffer,stateBuffer,scoreBuffer,rngBuffer,paramBuffer,acceptedBuffer,incidentOffsetBuffer,incidentLinkBuffer,scoreRead,acceptedRead,candidateRead];
    try{
      const bindGroup=d.createBindGroup({layout:this.pipeline.getBindGroupLayout(0),entries:[
        {binding:0,resource:{buffer:stateBuffer}},{binding:1,resource:{buffer:macroBuffer}},{binding:2,resource:{buffer:linkBuffer}},{binding:3,resource:{buffer:edgeBuffer}},{binding:4,resource:{buffer:movableBuffer}},{binding:5,resource:{buffer:scoreBuffer}},{binding:6,resource:{buffer:rngBuffer}},{binding:7,resource:{buffer:paramBuffer}},{binding:8,resource:{buffer:acceptedBuffer}},{binding:9,resource:{buffer:incidentOffsetBuffer}},{binding:10,resource:{buffer:incidentLinkBuffer}},
      ]});
      const params=new ArrayBuffer(48),dv=new DataView(params),span=Math.max(problem.board.maxX-problem.board.minX,problem.board.maxY-problem.board.minY);
      dv.setUint32(0,problem.n,true);dv.setUint32(4,problem.links.length,true);dv.setUint32(8,edges.length/4,true);dv.setUint32(12,problem.movable.length,true);dv.setFloat32(16,clearance,true);dv.setFloat32(20,span,true);dv.setFloat32(24,.01,true);dv.setFloat32(28,2,true);dv.setUint32(32,chains,true);dv.setUint32(36,sweeps,true);d.queue.writeBuffer(paramBuffer,0,params);
      options.onProgress?.({stage:'sa',backend:'gpu',sweep:0,sweeps,chains,best:{wirelength:initialScore},acceptance:0});
      const encoder=d.createCommandEncoder({label:'GPU workgroup-parallel SA'}),pass=encoder.beginComputePass();pass.setPipeline(this.pipeline);pass.setBindGroup(0,bindGroup);pass.dispatchWorkgroups(chains);pass.end();encoder.copyBufferToBuffer(scoreBuffer,0,scoreRead,0,chains*4);encoder.copyBufferToBuffer(acceptedBuffer,0,acceptedRead,0,chains*4);d.queue.submit([encoder.finish()]);
      await Promise.all([scoreRead.mapAsync(GPUMapMode.READ),acceptedRead.mapAsync(GPUMapMode.READ)]);const latestScores=new Float32Array(scoreRead.getMappedRange()).slice(),acceptedValues=new Uint32Array(acceptedRead.getMappedRange());let totalAccepted=0,bestScore=Infinity;for(let i=0;i<chains;i++){totalAccepted+=acceptedValues[i];bestScore=Math.min(bestScore,latestScores[i]);}scoreRead.unmap();acceptedRead.unmap();
      options.onProgress?.({stage:'sa',backend:'gpu',sweep:sweeps,sweeps,chains,best:{wirelength:bestScore},acceptance:totalAccepted/Math.max(1,chains*sweeps)});
      if(options.signal?.aborted)throw new DOMException('Hybrid stopped','AbortError');
      const topIds=Array.from({length:chains},(_,i)=>i).sort((a,b)=>latestScores[a]-latestScores[b]).slice(0,topCandidates),gather=d.createCommandEncoder({label:'gather top SA chains'});topIds.forEach((chain,i)=>gather.copyBufferToBuffer(stateBuffer,chain*bytesPerChain,candidateRead,i*bytesPerChain,bytesPerChain));d.queue.submit([gather.finish()]);
      await candidateRead.mapAsync(GPUMapMode.READ);const topStates=new Float32Array(candidateRead.getMappedRange()).slice();candidateRead.unmap();
      let best=null;for(let candidate=0;candidate<topCandidates;candidate++){const repaired=legalizeLayout(problem,unpackChain(problem,topStates,candidate),{clearance,maxIterations:180});if(repaired.metrics.legal&&(!best||repaired.metrics.score<best.metrics.score))best=repaired;}
      if(!best)throw new Error('GPU SA 未产生可合法化的 chain。');return{...best,gpu:true,accepted:totalAccepted,proposed:chains*sweeps,chainsUsed:chains,stateBytes:states.byteLength,workgroups:chains};
    }finally{for(const buffer of [scoreRead,acceptedRead,candidateRead])if(buffer.mapState==='mapped')buffer.unmap();for(const buffer of buffers)buffer.destroy();}
  }
}
