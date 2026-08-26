const FP_STRIDE = 48;
const PAD_STRIDE = 32;
const LINK_STRIDE = 8;
const PARAM_SIZE = 128;
const BUCKET_CAP = 128;
const FIXED_SCALE = 1000;
const INVALID_NET = 0xffffffff;

const COMPUTE_WGSL = /* wgsl */ `
struct Footprint {
  pos: vec2<f32>,
  half: vec2<f32>,
  vel: vec2<f32>,
  rot: f32,
  flags: u32,
  firstPad: u32,
  padCount: u32,
  layer: i32,
  _pad0: u32,
};
struct Pad {
  local: vec2<f32>,
  size: vec2<f32>,
  rot: f32,
  net: u32,
  parent: u32,
  _pad0: u32,
};
struct Params {
  boardMin: vec2<f32>,
  boardMax: vec2<f32>,
  dragPos: vec2<f32>,
  viewport: vec2<f32>,
  weights: vec4<f32>,      // wire, overlap, boundary, damping
  tune: vec4<f32>,         // dt, maxStep, gridCell, zoom
  counts: vec4<u32>,       // footprints, pads, nets, gridCells
  grid: vec4<u32>,         // cols, rows, draggedId+1, bucketCap
  view: vec4<f32>,         // panX, panY, globalMaxHalf, clearance
  misc: vec4<f32>,
};
struct Metrics {
  overlapPairs: atomic<u32>,
  gridOverflow: atomic<u32>,
};

@group(0) @binding(0) var<storage, read_write> fps: array<Footprint>;
@group(0) @binding(1) var<storage, read> pads: array<Pad>;
@group(0) @binding(2) var<storage, read_write> netBBox: array<atomic<i32>>;
@group(0) @binding(3) var<storage, read_write> gridCounts: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> gridItems: array<u32>;
@group(0) @binding(5) var<storage, read_write> forces: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> metrics: Metrics;
@group(0) @binding(7) var<uniform> params: Params;
@group(0) @binding(8) var<storage, read> boardEdges: array<vec4<f32>>;

const INVALID_NET: u32 = 0xffffffffu;
const BIG: i32 = 2000000000;
const SCALE: f32 = ${FIXED_SCALE}.0;

fn rot2(p: vec2<f32>, deg: f32) -> vec2<f32> {
  let a = radians(deg);
  let c = cos(a); let s = sin(a);
  return vec2<f32>(c*p.x - s*p.y, s*p.x + c*p.y);
}
fn padWorld(p: Pad) -> vec2<f32> {
  let f = fps[p.parent];
  return f.pos + rot2(p.local, f.rot);
}
fn rotatedHalf(f: Footprint) -> vec2<f32> {
  let a = radians(f.rot);
  let c = abs(cos(a)); let s = abs(sin(a));
  return vec2<f32>(c*f.half.x + s*f.half.y, s*f.half.x + c*f.half.y);
}
fn gridXY(p: vec2<f32>) -> vec2<i32> {
  let gx = i32(floor((p.x - params.boardMin.x) / params.tune.z));
  let gy = i32(floor((p.y - params.boardMin.y) / params.tune.z));
  return vec2<i32>(
    clamp(gx, 0, max(0, i32(params.grid.x)-1)),
    clamp(gy, 0, max(0, i32(params.grid.y)-1))
  );
}
fn gridIndex(g: vec2<i32>, layer: i32) -> u32 {
  let plane = params.grid.x * params.grid.y;
  return u32(max(layer, 0)) * plane + u32(g.y) * params.grid.x + u32(g.x);
}

// Stable, opposite directions for coincident pairs. Without this, every
// footprint in a collapsed cluster chooses the same +X/+Y escape direction.
fn pairDirection(i: u32, j: u32) -> vec2<f32> {
  let lo = min(i, j);
  let hi = max(i, j);
  var h = ((lo + 1u) * 747796405u) ^ ((hi + 1u) * 2891336453u);
  h = (h ^ (h >> 16u)) * 2246822519u;
  h = h ^ (h >> 13u);
  let angle = f32(h & 65535u) * (6.28318530718 / 65536.0);
  let base = vec2<f32>(cos(angle), sin(angle));
  return select(-base, base, i == lo);
}

@compute @workgroup_size(128)
fn reset(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < params.counts.z) {
    let b = i*4u;
    atomicStore(&netBBox[b+0u], BIG);
    atomicStore(&netBBox[b+1u], -BIG);
    atomicStore(&netBBox[b+2u], BIG);
    atomicStore(&netBBox[b+3u], -BIG);
  }
  if (i < params.counts.w) {
    atomicStore(&gridCounts[i], 0u);
  }
  if (i == 0u) {
    atomicStore(&metrics.overlapPairs, 0u);
    atomicStore(&metrics.gridOverflow, 0u);
  }
}

@compute @workgroup_size(128)
fn buildNetBBox(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.counts.y) { return; }
  let p = pads[i];
  if (p.net == INVALID_NET || p.net >= params.counts.z) { return; }
  let w = padWorld(p);
  let x = i32(round(w.x*SCALE)); let y = i32(round(w.y*SCALE));
  let b = p.net*4u;
  atomicMin(&netBBox[b+0u], x); atomicMax(&netBBox[b+1u], x);
  atomicMin(&netBBox[b+2u], y); atomicMax(&netBBox[b+3u], y);
}

@compute @workgroup_size(128)
fn binFootprints(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.counts.x) { return; }
  let f = fps[i];
  let g = gridXY(f.pos);
  let cell = gridIndex(g, f.layer);
  let slot = atomicAdd(&gridCounts[cell], 1u);
  if (slot < params.grid.w) {
    gridItems[cell*params.grid.w + slot] = i;
  } else {
    atomicAdd(&metrics.gridOverflow, 1u);
  }
}

@compute @workgroup_size(128)
fn calcForces(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.counts.x) { return; }
  let f = fps[i];
  if ((f.flags & 1u) != 0u || params.grid.z == i+1u) {
    forces[i] = vec2<f32>(0.0);
    return;
  }

  var force = vec2<f32>(0.0);
  // Exact HPWL bbox, approximate subgradient at each pin that lies on an extreme.
  if (f.padCount > 0u && params.weights.x > 0.0) {
    for (var k=0u; k<f.padCount; k=k+1u) {
      let p = pads[f.firstPad+k];
      if (p.net == INVALID_NET || p.net >= params.counts.z) { continue; }
      let w = padWorld(p);
      let ix = i32(round(w.x*SCALE)); let iy = i32(round(w.y*SCALE));
      let b = p.net*4u;
      let minx = atomicLoad(&netBBox[b+0u]); let maxx = atomicLoad(&netBBox[b+1u]);
      let miny = atomicLoad(&netBBox[b+2u]); let maxy = atomicLoad(&netBBox[b+3u]);
      if (maxx > minx) {
        if (abs(ix-minx) <= 2) { force.x += params.weights.x; }
        if (abs(ix-maxx) <= 2) { force.x -= params.weights.x; }
      }
      if (maxy > miny) {
        if (abs(iy-miny) <= 2) { force.y += params.weights.x; }
        if (abs(iy-maxy) <= 2) { force.y -= params.weights.x; }
      }
    }
    force = force / max(1.0, sqrt(f32(f.padCount)));
  }

  // GPU uniform-grid broad phase + exact AABB overlap narrow phase.
  if (params.weights.y > 0.0) {
    let hi = rotatedHalf(f);
    let g0 = gridXY(f.pos);
    let searchMM = max(hi.x, hi.y) + params.view.z + params.view.w;
    let radius = max(1, i32(ceil(searchMM / params.tune.z)));
    let maxRadius = i32(max(params.grid.x, params.grid.y));
    let r = min(radius, maxRadius);
    for (var gy=-r; gy<=r; gy=gy+1) {
      let cy = g0.y + gy;
      if (cy < 0 || cy >= i32(params.grid.y)) { continue; }
      for (var gx=-r; gx<=r; gx=gx+1) {
        let cx = g0.x + gx;
        if (cx < 0 || cx >= i32(params.grid.x)) { continue; }
        let cell = u32(max(f.layer,0))*params.grid.x*params.grid.y + u32(cy)*params.grid.x + u32(cx);
        let n = min(atomicLoad(&gridCounts[cell]), params.grid.w);
        for (var q=0u; q<n; q=q+1u) {
          let j = gridItems[cell*params.grid.w + q];
          if (j == i || j >= params.counts.x) { continue; }
          let fj = fps[j];
          // Copper/assembly layers share nets, but only bodies on the same
          // physical layer can collide. All layers are dispatched together.
          if (fj.layer != f.layer) { continue; }
          let hj = rotatedHalf(fj);
          let d = f.pos - fj.pos;
          let dist2 = dot(d, d);
          let fallbackDir = pairDirection(i, j);
          let dir = select(fallbackDir, d * inverseSqrt(dist2), dist2 > 1e-8);
          let ox = hi.x + hj.x + params.view.w - abs(d.x);
          let oy = hi.y + hj.y + params.view.w - abs(d.y);
          if (ox > 0.0 && oy > 0.0) {
            if (j > i) { atomicAdd(&metrics.overlapPairs, 1u); }
            if (ox < oy) {
              let tie = select(-1.0, 1.0, fallbackDir.x >= 0.0);
              let sg = select(tie, select(-1.0, 1.0, d.x >= 0.0), abs(d.x) > 1e-4);
              force.x += sg * ox * params.weights.y;
            } else {
              let tie = select(-1.0, 1.0, fallbackDir.y >= 0.0);
              let sg = select(tie, select(-1.0, 1.0, d.y >= 0.0), abs(d.y) > 1e-4);
              force.y += sg * oy * params.weights.y;
            }
          }

          // A soft density halo acts before rectangles intersect. Contact-only
          // repulsion jams in the interior of a dense HPWL-driven cluster.
          let dist = sqrt(max(dist2, 1e-8));
          let desired = 0.5 * (length(hi) + length(hj)) + 0.35 * params.tune.z + params.view.w;
          if (dist < desired) {
            force += dir * (desired - dist) * params.weights.y * 0.12;
          }
        }
      }
    }
  }

  // True polygon boundary. Even/odd crossings support holes and disjoint outlines.
  let edgeCount = u32(params.misc.x);
  if (edgeCount > 0u && params.weights.z > 0.0) {
    var inside = false;
    var bestD2 = 3.402823e+38;
    var nearest = f.pos;
    for (var ei=0u; ei<edgeCount; ei=ei+1u) {
      let edge = boardEdges[ei]; let a=edge.xy; let b=edge.zw; let ab=b-a;
      let denom=max(dot(ab,ab),1e-12);
      let q=a+ab*clamp(dot(f.pos-a,ab)/denom,0.0,1.0);
      let d2=dot(f.pos-q,f.pos-q);
      if(d2<bestD2){bestD2=d2;nearest=q;}
      if((a.y>f.pos.y)!=(b.y>f.pos.y)){
        let crossX=a.x+(f.pos.y-a.y)*(b.x-a.x)/(b.y-a.y);
        if(f.pos.x<crossX){inside=!inside;}
      }
    }
    let delta=f.pos-nearest;let distance=sqrt(max(bestD2,1e-12));
    let fallback=normalize((params.boardMin+params.boardMax)*0.5-f.pos+vec2<f32>(1e-5,0.0));
    let outward=select(-fallback,delta/distance,bestD2>1e-10);
    let a=radians(f.rot);let ux=vec2<f32>(cos(a),sin(a));let uy=vec2<f32>(-sin(a),cos(a));
    let extent=abs(dot(outward,ux))*f.half.x+abs(dot(outward,uy))*f.half.y+params.view.w;
    if(inside){if(distance<extent){force+=outward*(extent-distance)*params.weights.z;}}
    else{force-=outward*(distance+extent)*params.weights.z;}
  }
  forces[i] = force;
}

@compute @workgroup_size(128)
fn integrate(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.counts.x) { return; }
  var f = fps[i];
  if (params.grid.z == i+1u) {
    f.pos = params.dragPos; f.vel = vec2<f32>(0.0); fps[i]=f; return;
  }
  if ((f.flags & 1u) != 0u) { f.vel=vec2<f32>(0.0); fps[i]=f; return; }
  var v = f.vel*params.weights.w + forces[i]*params.tune.x;
  let len = length(v);
  if (len > params.tune.y && len > 0.0) { v = v * (params.tune.y/len); }
  f.pos += v;
  f.vel = v;
  fps[i] = f;
}
`;

const RENDER_WGSL = /* wgsl */ `
struct Footprint {
  pos: vec2<f32>, half: vec2<f32>, vel: vec2<f32>, rot: f32, flags: u32,
  firstPad: u32, padCount: u32, layer: i32, _pad0: u32,
};
struct Pad {
  local: vec2<f32>, size: vec2<f32>, rot: f32, net: u32, parent: u32, _pad0: u32,
};
struct Params {
  boardMin: vec2<f32>, boardMax: vec2<f32>, dragPos: vec2<f32>, viewport: vec2<f32>,
  weights: vec4<f32>, tune: vec4<f32>, counts: vec4<u32>, grid: vec4<u32>, view: vec4<f32>, misc: vec4<f32>,
};
@group(0) @binding(0) var<storage, read> fps: array<Footprint>;
@group(0) @binding(1) var<storage, read> pads: array<Pad>;
@group(0) @binding(2) var<storage, read> links: array<vec2<u32>>;
@group(0) @binding(3) var<uniform> params: Params;
@group(0) @binding(4) var<storage, read> boardEdges: array<vec4<f32>>;

fn rot2(p: vec2<f32>, deg: f32) -> vec2<f32> {
  let a=radians(deg); let c=cos(a); let s=sin(a);
  return vec2<f32>(c*p.x-s*p.y, s*p.x+c*p.y);
}
fn toClip(p: vec2<f32>) -> vec4<f32> {
  let z=params.tune.w;
  let px=(p-params.view.xy)*z;
  return vec4<f32>(px.x/(params.viewport.x*0.5), -px.y/(params.viewport.y*0.5), 0.0, 1.0);
}
fn quad(vi:u32)->vec2<f32>{
  let pts=array<vec2<f32>,6>(
    vec2(-1.0,-1.0),vec2(1.0,-1.0),vec2(-1.0,1.0),
    vec2(-1.0,1.0),vec2(1.0,-1.0),vec2(1.0,1.0)
  ); return pts[vi];
}
fn padWorld(pi:u32)->vec2<f32>{ let p=pads[pi]; let f=fps[p.parent]; return f.pos+rot2(p.local,f.rot); }

struct VOut { @builtin(position) pos:vec4<f32>, @location(0) color:vec4<f32> };

@vertex fn boardVS(@builtin(vertex_index) vi:u32)->VOut{
  let edge=boardEdges[vi/2u];let world=select(edge.xy,edge.zw,(vi&1u)==1u);
  var o:VOut; o.pos=toClip(world); o.color=vec4(0.22,0.72,0.62,1.0); return o;
}
@fragment fn colorFS(i:VOut)->@location(0) vec4<f32>{ return i.color; }

@vertex fn footprintVS(@builtin(vertex_index) vi:u32,@builtin(instance_index) ii:u32)->VOut{
  let f=fps[ii]; let q=quad(vi); let world=f.pos+rot2(q*f.half,f.rot);
  let h=f32((ii*1103515245u+12345u)&255u)/255.0;
  var col=vec3(0.18+0.25*h,0.42+0.22*(1.0-h),0.58+0.22*h);
  let palette=array<vec3<f32>,6>(
    vec3(0.20,0.58,0.78), vec3(0.64,0.34,0.73), vec3(0.27,0.68,0.48),
    vec3(0.86,0.48,0.24), vec3(0.72,0.63,0.22), vec3(0.37,0.49,0.82)
  );
  col=palette[u32(max(f.layer,0))%6u]*(0.82+0.18*h);
  if ((f.flags&1u)!=0u) { col=vec3(0.38,0.41,0.46); }
  if (params.grid.z==ii+1u) { col=vec3(1.0,0.55,0.15); }
  var o:VOut; o.pos=toClip(world); o.color=vec4(col,0.93); return o;
}

@vertex fn padVS(@builtin(vertex_index) vi:u32,@builtin(instance_index) ii:u32)->VOut{
  let p=pads[ii]; let f=fps[p.parent]; let q=quad(vi);
  let local=p.local+rot2(q*p.size*0.5,p.rot);
  let world=f.pos+rot2(local,f.rot);
  var o:VOut; o.pos=toClip(world); o.color=vec4(0.92,0.76,0.27,0.95); return o;
}

@vertex fn linkVS(@builtin(vertex_index) vi:u32,@builtin(instance_index) ii:u32)->VOut{
  let lk=links[ii]; let pi=select(lk.x,lk.y,vi==1u);
  var o:VOut; o.pos=toClip(padWorld(pi)); o.color=vec4(0.26,0.55,0.75,0.18); return o;
}
`;

function makeBuffer(device, label, size, usage, data=null) {
  const aligned = Math.max(4, Math.ceil(size/4)*4);
  const b = device.createBuffer({label, size:aligned, usage, mappedAtCreation:!!data});
  if (data) { new Uint8Array(b.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength)); b.unmap(); }
  return b;
}

function packFootprints(design) {
  const ab = new ArrayBuffer(design.footprints.length*FP_STRIDE); const dv=new DataView(ab);
  design.footprints.forEach((f,i)=>{
    const o=i*FP_STRIDE;
    dv.setFloat32(o+0,f.x,true); dv.setFloat32(o+4,f.y,true);
    dv.setFloat32(o+8,f.halfW,true); dv.setFloat32(o+12,f.halfH,true);
    dv.setFloat32(o+16,0,true); dv.setFloat32(o+20,0,true);
    dv.setFloat32(o+24,f.rot||0,true); dv.setUint32(o+28,f.fixed?1:0,true);
    dv.setUint32(o+32,f.firstPad||0,true); dv.setUint32(o+36,f.padCount||0,true);
    const layer=Number.isInteger(f.layer)?f.layer:(f.side<0?1:0);
    dv.setInt32(o+40,layer,true); dv.setUint32(o+44,0,true);
  }); return new Uint8Array(ab);
}
function packPads(design){
  const ab=new ArrayBuffer(design.pads.length*PAD_STRIDE); const dv=new DataView(ab);
  design.pads.forEach((p,i)=>{ const o=i*PAD_STRIDE;
    dv.setFloat32(o,p.lx,true); dv.setFloat32(o+4,p.ly,true); dv.setFloat32(o+8,p.w,true); dv.setFloat32(o+12,p.h,true);
    dv.setFloat32(o+16,p.rot||0,true); dv.setUint32(o+20,p.net>=0?p.net:INVALID_NET,true); dv.setUint32(o+24,p.parent,true); dv.setUint32(o+28,0,true);
  }); return new Uint8Array(ab);
}
function packLinks(design){ const a=new Uint32Array(design.links.length*2); design.links.forEach((l,i)=>{a[2*i]=l[0];a[2*i+1]=l[1];}); return a; }
function packBoardEdges(design){
  const edges=[];const contours=design.board.contours||[];
  for(const contour of contours){if(contour.length<2)continue;for(let i=0;i<contour.length;i++){const a=contour[i],b=contour[(i+1)%contour.length];if(Math.hypot(a[0]-b[0],a[1]-b[1])>1e-6)edges.push(a[0],a[1],b[0],b[1]);}}
  if(!edges.length){const b=design.board;edges.push(b.minX,b.minY,b.maxX,b.minY,b.maxX,b.minY,b.maxX,b.maxY,b.maxX,b.maxY,b.minX,b.maxY,b.minX,b.maxY,b.minX,b.minY);}
  return new Float32Array(edges);
}

export class GPUPlacer {
  constructor(canvas, callbacks={}) {
    this.canvas=canvas; this.callbacks=callbacks; this.paused=false; this.iterations=8;
    this.weights={wire:0.75,overlap:8,boundary:10,damping:0.72,dt:0.035,maxStep:0.18,gridCell:8,clearance:0.25};
    this.view={panX:0,panY:0,zoom:4}; this.dragged=-1; this.dragPos=[0,0];
    this.lastReadback=0; this.readbackInFlight=false; this.designGeneration=0;this.retiredBuffers=[];this.lastFrame=performance.now(); this.fpsEMA=0;
  }

  async init(){
    if (!navigator.gpu) throw new Error('当前浏览器没有 WebGPU。请使用新版 Chrome/Edge，并确认硬件加速已开启。');
    this.adapter=await navigator.gpu.requestAdapter({powerPreference:'high-performance'});
    if(!this.adapter) throw new Error('无法获取 WebGPU high-performance adapter。');
    this.device=await this.adapter.requestDevice();
    this.device.lost.then(info=>this.callbacks.onError?.(`WebGPU device lost: ${info.message}`));
    this.context=this.canvas.getContext('webgpu');
    this.format=navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({device:this.device,format:this.format,alphaMode:'opaque'});
    this.computeModule=this.device.createShaderModule({label:'placer compute',code:COMPUTE_WGSL});
    this.renderModule=this.device.createShaderModule({label:'placer render',code:RENDER_WGSL});
    await this._checkShader(this.computeModule,'compute'); await this._checkShader(this.renderModule,'render');
    this._createPipelines();
    return {adapter:this.adapter,device:this.device};
  }

  async _checkShader(module,label){
    if(!module.getCompilationInfo) return;
    const info=await module.getCompilationInfo();
    const errs=info.messages.filter(m=>m.type==='error');
    if(errs.length) throw new Error(`${label} WGSL 编译失败:\n`+errs.map(e=>`${e.lineNum}:${e.linePos} ${e.message}`).join('\n'));
  }

  _createPipelines(){
    const d=this.device;
    this.computeBGL=d.createBindGroupLayout({label:'compute bgl',entries:[
      {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
      {binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage'}},
      {binding:2,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
      {binding:3,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
      {binding:4,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
      {binding:5,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
      {binding:6,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
      {binding:7,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform'}},
      {binding:8,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage'}},
    ]});
    const computeLayout=d.createPipelineLayout({bindGroupLayouts:[this.computeBGL]});
    this.computeP={
      reset:d.createComputePipeline({layout:computeLayout,compute:{module:this.computeModule,entryPoint:'reset'}}),
      bbox:d.createComputePipeline({layout:computeLayout,compute:{module:this.computeModule,entryPoint:'buildNetBBox'}}),
      bin:d.createComputePipeline({layout:computeLayout,compute:{module:this.computeModule,entryPoint:'binFootprints'}}),
      force:d.createComputePipeline({layout:computeLayout,compute:{module:this.computeModule,entryPoint:'calcForces'}}),
      integrate:d.createComputePipeline({layout:computeLayout,compute:{module:this.computeModule,entryPoint:'integrate'}}),
    };
    this.renderBGL=d.createBindGroupLayout({label:'render bgl',entries:[
      {binding:0,visibility:GPUShaderStage.VERTEX,buffer:{type:'read-only-storage'}},
      {binding:1,visibility:GPUShaderStage.VERTEX,buffer:{type:'read-only-storage'}},
      {binding:2,visibility:GPUShaderStage.VERTEX,buffer:{type:'read-only-storage'}},
      {binding:3,visibility:GPUShaderStage.VERTEX,buffer:{type:'uniform'}},
      {binding:4,visibility:GPUShaderStage.VERTEX,buffer:{type:'read-only-storage'}},
    ]});
    const renderLayout=d.createPipelineLayout({bindGroupLayouts:[this.renderBGL]});
    const blend={color:{srcFactor:'src-alpha',dstFactor:'one-minus-src-alpha',operation:'add'},alpha:{srcFactor:'one',dstFactor:'one-minus-src-alpha',operation:'add'}};
    const mk=(label,vs,topology='triangle-list',blendOn=true)=>d.createRenderPipeline({label,layout:renderLayout,vertex:{module:this.renderModule,entryPoint:vs},fragment:{module:this.renderModule,entryPoint:'colorFS',targets:[{format:this.format,blend:blendOn?blend:undefined}]},primitive:{topology}});
    this.renderP={board:mk('board','boardVS','line-list',false),links:mk('links','linkVS','line-list',true),fps:mk('footprints','footprintVS'),pads:mk('pads','padVS')};
  }

  _destroyDesignBuffers(){
    const keys=['fpBuffer','padBuffer','linkBuffer','boardBuffer','bboxBuffer','gridCountBuffer','gridItemBuffer','forceBuffer','metricBuffer','paramBuffer','fpReadback','bboxReadback','metricReadback'];
    const buffers=keys.map(k=>this[k]).filter(Boolean);for(const k of keys)this[k]=null;
    if(this.readbackInFlight)this.retiredBuffers.push(...buffers);else for(const buffer of buffers)buffer.destroy();
  }

  _releaseRetiredBuffers(){
    const buffers=this.retiredBuffers.splice(0);for(const buffer of buffers)buffer.destroy();
  }

  loadDesign(design){
    this.designGeneration++;this._destroyDesignBuffers(); this.design=design; const d=this.device;
    this.fpCount=design.footprints.length; this.padCount=design.pads.length; this.netCount=design.nets.length; this.linkCount=design.links.length;
    this.layerCount=Math.max(1,...design.footprints.map(f=>(Number.isInteger(f.layer)?f.layer:(f.side<0?1:0))+1));
    const maxHalf=Math.max(1,...design.footprints.map(f=>Math.max(f.halfW,f.halfH))); this.maxHalf=maxHalf;
    this._rebuildGrid();
    const fp=packFootprints(design), pads=packPads(design), links=packLinks(design), boardEdges=packBoardEdges(design);this.boardEdgeCount=boardEdges.length/4;
    this.fpBuffer=makeBuffer(d,'footprints',fp.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST,fp);
    this.padBuffer=makeBuffer(d,'pads',Math.max(4,pads.byteLength),GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST,pads.byteLength?pads:new Uint8Array(4));
    this.linkBuffer=makeBuffer(d,'links',Math.max(8,links.byteLength),GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST,links.byteLength?links:new Uint32Array(2));
    this.boardBuffer=makeBuffer(d,'board polygon edges',boardEdges.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST,boardEdges);
    this.bboxBuffer=makeBuffer(d,'net bbox',Math.max(16,this.netCount*16),GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
    this.gridCountBuffer=makeBuffer(d,'grid counts',Math.max(4,this.gridCells*4),GPUBufferUsage.STORAGE);
    this.gridItemBuffer=makeBuffer(d,'grid items',Math.max(4,this.gridCells*BUCKET_CAP*4),GPUBufferUsage.STORAGE);
    this.forceBuffer=makeBuffer(d,'forces',Math.max(8,this.fpCount*8),GPUBufferUsage.STORAGE);
    this.metricBuffer=makeBuffer(d,'metrics',8,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
    this.paramBuffer=makeBuffer(d,'params',PARAM_SIZE,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
    this.fpReadback=makeBuffer(d,'fp readback',Math.max(4,this.fpCount*FP_STRIDE),GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);
    this.bboxReadback=makeBuffer(d,'bbox readback',Math.max(16,this.netCount*16),GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);
    this.metricReadback=makeBuffer(d,'metric readback',8,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);
    this._createBindGroups(); this.fitView(); this._writeParams();
    // Populate HPWL/overlap metrics for the imported layout without taking an
    // integration step. A KiCad warm start must remain byte-for-byte at its
    // parsed coordinates until the user explicitly starts optimization.
    const encoder=d.createCommandEncoder({label:'initial layout analysis'});
    this.encodeAnalysis(encoder);
    d.queue.submit([encoder.finish()]);
    this.callbacks.onDesign?.(design);
  }

  _rebuildGrid(){
    if(!this.design) return;
    const b=this.design.board; const cell=Math.max(1,this.weights.gridCell);
    this.gridCols=Math.max(1,Math.ceil((b.maxX-b.minX)/cell)); this.gridRows=Math.max(1,Math.ceil((b.maxY-b.minY)/cell));
    this.gridCells=this.gridCols*this.gridRows*(this.layerCount||1);
  }

  _createBindGroups(){
    const d=this.device;
    const ce=[
      {binding:0,resource:{buffer:this.fpBuffer}},{binding:1,resource:{buffer:this.padBuffer}},{binding:2,resource:{buffer:this.bboxBuffer}},
      {binding:3,resource:{buffer:this.gridCountBuffer}},{binding:4,resource:{buffer:this.gridItemBuffer}},{binding:5,resource:{buffer:this.forceBuffer}},
      {binding:6,resource:{buffer:this.metricBuffer}},{binding:7,resource:{buffer:this.paramBuffer}},{binding:8,resource:{buffer:this.boardBuffer}},
    ];
    const cbg=d.createBindGroup({layout:this.computeBGL,entries:ce});
    this.computeBG={reset:cbg,bbox:cbg,bin:cbg,force:cbg,integrate:cbg};
    const re=[{binding:0,resource:{buffer:this.fpBuffer}},{binding:1,resource:{buffer:this.padBuffer}},{binding:2,resource:{buffer:this.linkBuffer}},{binding:3,resource:{buffer:this.paramBuffer}},{binding:4,resource:{buffer:this.boardBuffer}}];
    const rbg=d.createBindGroup({layout:this.renderBGL,entries:re});
    this.renderBG={board:rbg,links:rbg,fps:rbg,pads:rbg};
  }

  setGridCell(v){
    this.weights.gridCell=v;
    if(!this.design) return;
    // Grid buffers depend on cell count; rebuild only these and bind groups.
    this.gridCountBuffer?.destroy(); this.gridItemBuffer?.destroy(); this._rebuildGrid(); const d=this.device;
    this.gridCountBuffer=makeBuffer(d,'grid counts',Math.max(4,this.gridCells*4),GPUBufferUsage.STORAGE);
    this.gridItemBuffer=makeBuffer(d,'grid items',Math.max(4,this.gridCells*BUCKET_CAP*4),GPUBufferUsage.STORAGE);
    this._createBindGroups(); this._writeParams();
  }

  resize(){
    const dpr=Math.min(devicePixelRatio||1,2); const w=Math.max(1,Math.floor(this.canvas.clientWidth*dpr)); const h=Math.max(1,Math.floor(this.canvas.clientHeight*dpr));
    if(this.canvas.width!==w||this.canvas.height!==h){this.canvas.width=w;this.canvas.height=h;} this._writeParams();
  }
  fitView(){
    if(!this.design) return; const b=this.design.board, w=Math.max(1,this.canvas.clientWidth),h=Math.max(1,this.canvas.clientHeight);
    this.view.panX=(b.minX+b.maxX)/2; this.view.panY=(b.minY+b.maxY)/2;
    this.view.zoom=Math.max(0.1,0.9*Math.min(w/(b.maxX-b.minX),h/(b.maxY-b.minY))); this._writeParams();
  }
  setPanZoom(panX,panY,zoom){this.view={panX,panY,zoom:Math.max(0.05,Math.min(500,zoom))};this._writeParams();}
  setDrag(id,pos){this.dragged=id;this.dragPos=pos;this._writeParams();}
  setFixed(id,fixed){ if(!this.design||id<0)return; this.design.footprints[id].fixed=fixed; this.device.queue.writeBuffer(this.fpBuffer,id*FP_STRIDE+28,new Uint32Array([fixed?1:0])); }
  setIterations(v){this.iterations=Math.max(1,Math.floor(v));}
  setWeight(k,v){this.weights[k]=v;this._writeParams();}

  _writeParams(){
    if(!this.paramBuffer||!this.design)return; const b=this.design.board; const ab=new ArrayBuffer(PARAM_SIZE); const dv=new DataView(ab);
    const f=(o,v)=>dv.setFloat32(o,v,true), u=(o,v)=>dv.setUint32(o,v>>>0,true);
    f(0,b.minX);f(4,b.minY);f(8,b.maxX);f(12,b.maxY); f(16,this.dragPos[0]||0);f(20,this.dragPos[1]||0); f(24,this.canvas.width||1);f(28,this.canvas.height||1);
    f(32,this.weights.wire);f(36,this.weights.overlap);f(40,this.weights.boundary);f(44,this.weights.damping);
    f(48,this.weights.dt);f(52,this.weights.maxStep);f(56,this.weights.gridCell);f(60,this.view.zoom*(this.canvas.width/Math.max(1,this.canvas.clientWidth)));
    u(64,this.fpCount);u(68,this.padCount);u(72,this.netCount);u(76,this.gridCells);
    u(80,this.gridCols);u(84,this.gridRows);u(88,this.dragged>=0?this.dragged+1:0);u(92,BUCKET_CAP);
    f(96,this.view.panX);f(100,this.view.panY);f(104,this.maxHalf);f(108,this.weights.clearance); f(112,this.boardEdgeCount||0);f(116,0);f(120,0);f(124,0);
    this.device.queue.writeBuffer(this.paramBuffer,0,ab);
  }

  resetPositions(){
    if(!this.design)return;
    this.designGeneration++;
    this.design.footprints.forEach((f,i)=>{const p=this.design.originalPositions[i];f.x=p.x;f.y=p.y;f.rot=p.rot;f.fixed=p.fixed;});
    this.device.queue.writeBuffer(this.fpBuffer,0,packFootprints(this.design)); this.dragged=-1; this._writeParams();
    const encoder=this.device.createCommandEncoder({label:'reset layout analysis'});
    this.encodeAnalysis(encoder);
    this.device.queue.submit([encoder.finish()]);
  }

  applyLayout(layout){
    if(!this.design||!layout?.x||layout.x.length!==this.design.footprints.length)throw new Error('布局结果与当前设计不匹配。');
    this.designGeneration++;
    this.design.footprints.forEach((f,i)=>{const x=Number(layout.x[i]),y=Number(layout.y[i]),rot=Number(layout.rot?.[i]??f.rot);if(Number.isFinite(x)&&Number.isFinite(y)){f.x=x;f.y=y;}if(Number.isFinite(rot))f.rot=rot;});
    this.device.queue.writeBuffer(this.fpBuffer,0,packFootprints(this.design));this.dragged=-1;this._writeParams();
    const encoder=this.device.createCommandEncoder({label:'apply hybrid layout'});this.encodeAnalysis(encoder);this.device.queue.submit([encoder.finish()]);
  }

  encodeCompute(encoder){
    if(this.paused||!this.design)return;
    const nReset=Math.max(this.netCount,this.gridCells,1), nPads=Math.max(this.padCount,1), nFp=Math.max(this.fpCount,1);
    for(let it=0;it<this.iterations;it++){
      let p=encoder.beginComputePass({label:`placement ${it}`});
      p.setPipeline(this.computeP.reset);p.setBindGroup(0,this.computeBG.reset);p.dispatchWorkgroups(Math.ceil(nReset/128));
      p.setPipeline(this.computeP.bbox);p.setBindGroup(0,this.computeBG.bbox);p.dispatchWorkgroups(Math.ceil(nPads/128));
      p.setPipeline(this.computeP.bin);p.setBindGroup(0,this.computeBG.bin);p.dispatchWorkgroups(Math.ceil(nFp/128));
      p.setPipeline(this.computeP.force);p.setBindGroup(0,this.computeBG.force);p.dispatchWorkgroups(Math.ceil(nFp/128));
      p.setPipeline(this.computeP.integrate);p.setBindGroup(0,this.computeBG.integrate);p.dispatchWorkgroups(Math.ceil(nFp/128));
      p.end();
    }
  }

  encodeAnalysis(encoder){
    if(!this.design)return;
    const nReset=Math.max(this.netCount,this.gridCells,1), nPads=Math.max(this.padCount,1), nFp=Math.max(this.fpCount,1);
    const p=encoder.beginComputePass({label:'layout analysis'});
    p.setPipeline(this.computeP.reset);p.setBindGroup(0,this.computeBG.reset);p.dispatchWorkgroups(Math.ceil(nReset/128));
    p.setPipeline(this.computeP.bbox);p.setBindGroup(0,this.computeBG.bbox);p.dispatchWorkgroups(Math.ceil(nPads/128));
    p.setPipeline(this.computeP.bin);p.setBindGroup(0,this.computeBG.bin);p.dispatchWorkgroups(Math.ceil(nFp/128));
    p.setPipeline(this.computeP.force);p.setBindGroup(0,this.computeBG.force);p.dispatchWorkgroups(Math.ceil(nFp/128));
    p.end();
  }

  encodeRender(encoder){
    if(!this.design)return;
    const view=this.context.getCurrentTexture().createView();
    const p=encoder.beginRenderPass({colorAttachments:[{view,clearValue:{r:0.035,g:0.048,b:0.067,a:1},loadOp:'clear',storeOp:'store'}]});
    p.setPipeline(this.renderP.board);p.setBindGroup(0,this.renderBG.board);p.draw(this.boardEdgeCount*2);
    if(this.linkCount){p.setPipeline(this.renderP.links);p.setBindGroup(0,this.renderBG.links);p.draw(2,this.linkCount);}
    if(this.fpCount){p.setPipeline(this.renderP.fps);p.setBindGroup(0,this.renderBG.fps);p.draw(6,this.fpCount);}
    if(this.padCount && this.view.zoom>2.0){p.setPipeline(this.renderP.pads);p.setBindGroup(0,this.renderBG.pads);p.draw(6,this.padCount);}
    p.end();
  }

  frame(now=performance.now()){
    if(!this.design)return;
    this.resize(); this._writeParams(); const enc=this.device.createCommandEncoder(); this.encodeCompute(enc); this.encodeRender(enc); this.device.queue.submit([enc.finish()]);
    const dt=Math.max(1,now-this.lastFrame);this.lastFrame=now;const fps=1000/dt;this.fpsEMA=this.fpsEMA?this.fpsEMA*0.9+fps*0.1:fps;
    this.callbacks.onFrame?.({fps:this.fpsEMA,iterRate:this.fpsEMA*(this.paused?0:this.iterations)});
    if(now-this.lastReadback>300&&!this.readbackInFlight){this.lastReadback=now;this.readback();}
  }

  async readback(){
    if(this.readbackInFlight||!this.design)return null; this.readbackInFlight=true;
    const generation=this.designGeneration,design=this.design,fpCount=this.fpCount,netCount=this.netCount;
    const fpBuffer=this.fpBuffer,bboxBuffer=this.bboxBuffer,metricBuffer=this.metricBuffer;
    const fpReadback=this.fpReadback,bboxReadback=this.bboxReadback,metricReadback=this.metricReadback;
    try{
      const e=this.device.createCommandEncoder(); e.copyBufferToBuffer(fpBuffer,0,fpReadback,0,fpCount*FP_STRIDE);
      if(netCount)e.copyBufferToBuffer(bboxBuffer,0,bboxReadback,0,netCount*16);
      e.copyBufferToBuffer(metricBuffer,0,metricReadback,0,8); this.device.queue.submit([e.finish()]);
      const waits=[fpReadback.mapAsync(GPUMapMode.READ),metricReadback.mapAsync(GPUMapMode.READ)]; if(netCount) waits.push(bboxReadback.mapAsync(GPUMapMode.READ)); await Promise.all(waits);
      if(generation!==this.designGeneration)return null;
      const fpdv=new DataView(fpReadback.getMappedRange());
      design.footprints.forEach((f,i)=>{const o=i*FP_STRIDE;f.x=fpdv.getFloat32(o,true);f.y=fpdv.getFloat32(o+4,true);});
      const mdv=new DataView(metricReadback.getMappedRange()); const overlap=mdv.getUint32(0,true),overflow=mdv.getUint32(4,true);
      let hpwl=0;
      if(netCount){const bdv=new DataView(bboxReadback.getMappedRange());for(let i=0;i<netCount;i++){const o=i*16;const minx=bdv.getInt32(o,true),maxx=bdv.getInt32(o+4,true),miny=bdv.getInt32(o+8,true),maxy=bdv.getInt32(o+12,true);if(minx<1900000000&&maxx>=minx&&miny<1900000000&&maxy>=miny)hpwl+=(maxx-minx+maxy-miny)/FIXED_SCALE;}}
      const stats={hpwl,overlap,overflow};this.callbacks.onStats?.(stats);return stats;
    }catch(err){if(generation===this.designGeneration)this.callbacks.onError?.(`readback: ${err.message}`);return null;}finally{
      for(const buffer of [fpReadback,metricReadback,...(netCount?[bboxReadback]:[])])if(buffer?.mapState==='mapped')buffer.unmap();
      this.readbackInFlight=false;this._releaseRetiredBuffers();
    }
  }

  async exportPlacement(){ await this.readback(); return this.design.footprints.map((f,i)=>({id:i,reference:f.name,x:f.x,y:f.y,rotation:f.rot,fixed:f.fixed,layer:f.layer??(f.side<0?1:0)})); }

}

export {FP_STRIDE};
