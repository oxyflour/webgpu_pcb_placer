import {parseKicadPCB, makeStressDesign} from './kicad.js';
import {parseOdbArchive} from './odb.js';
import {GPUPlacer} from './gpu.js?v=10';
import {runHybridOptimization} from './hybrid.js';
import {GPUParallelSA} from './gpu-sa.js';

const $ = s => document.querySelector(s);
const canvas=$('#gpuCanvas'), badge=$('#webgpuBadge'), errorPanel=$('#errorPanel');
let placer=null,gpuSA=null,design=null,selected=-1,raf=0;
let hybridLoopActive=false,hybridAbort=null,hybridCycle=0;
let interaction={mode:null,pointerId:null,startX:0,startY:0,panX:0,panY:0};

function showError(err){
  console.error(err); errorPanel.hidden=false; errorPanel.textContent=String(err?.stack||err);
}
function clearError(){errorPanel.hidden=true;errorPanel.textContent='';}
function fmt(v,d=1){return Number.isFinite(v)?v.toLocaleString(undefined,{maximumFractionDigits:d}):'—';}

function stopHybrid(message=''){
  const control=$('#hybridEnabled'),wasRunning=hybridLoopActive||control.checked;control.checked=false;hybridAbort?.abort();
  if(message&&wasRunning)$('#hybridStatus').textContent=message;
}

function updateDesignUI(d){
  design=d; selected=-1; $('#designName').textContent=d.name; $('#selection').textContent='未选择器件';
  $('#mFootprints').textContent=fmt(d.footprints.length,0); $('#mPads').textContent=fmt(d.pads.length,0); $('#mNets').textContent=fmt(d.nets.length,0); $('#mLinks').textContent=fmt(d.links.length,0);
  const layers=d.layers?.length?d.layers:[{id:0,name:'默认层'}];
  $('#mLayers').textContent=fmt(layers.length,0);
  const colors=['#3394c7','#a357ba','#45ad7a','#db7a3d','#b8a138','#5f7dd1'];
  $('#layerList').replaceChildren(...layers.map((layer,index)=>{
    const chip=document.createElement('span');chip.className='layerChip';chip.style.setProperty('--layer-color',colors[index%colors.length]);
    const count=d.footprints.filter(fp=>(fp.layer??(fp.side<0?1:0))===layer.id).length;
    chip.textContent=`${layer.name} · ${count.toLocaleString()}`;return chip;
  }));
  $('#mHpwl').textContent='…'; $('#mOverlap').textContent='…'; $('#mOverflow').textContent='…';
  $('#hybridEnabled').disabled=d.footprints.length>250;
  $('#hybridStatus').textContent=d.footprints.length>250?'Hybrid MVP 当前限 250 个 footprint；请选择仓库测试板。':'已就绪：连续优化 → Legalizer → WebGPU 并行 SA → 精修。';
}
function updateSelection(){
  if(!design||selected<0){$('#selection').textContent='未选择器件';return;}
  const f=design.footprints[selected]; $('#selection').textContent=`${f.name} · (${fmt(f.x,2)}, ${fmt(f.y,2)}) mm · ${f.fixed?'FIXED':'movable'}`;
}

function resize(){placer?.resize();}
window.addEventListener('resize',resize);

function screenToWorld(clientX,clientY){
  const r=canvas.getBoundingClientRect(), x=clientX-r.left, y=clientY-r.top;
  return [placer.view.panX+(x-r.width/2)/placer.view.zoom, placer.view.panY+(y-r.height/2)/placer.view.zoom];
}
function pickFootprint(wx,wy){
  if(!design)return -1; let best=-1,bestArea=Infinity;
  for(let i=0;i<design.footprints.length;i++){
    const f=design.footprints[i]; const dx=wx-f.x,dy=wy-f.y,a=-(f.rot||0)*Math.PI/180,c=Math.cos(a),s=Math.sin(a);
    const lx=c*dx-s*dy,ly=s*dx+c*dy;
    if(Math.abs(lx)<=f.halfW+0.35&&Math.abs(ly)<=f.halfH+0.35){const area=f.halfW*f.halfH;if(area<bestArea){best=i;bestArea=area;}}
  } return best;
}

canvas.addEventListener('pointerdown',e=>{
  if(!placer||!design)return; clearError(); canvas.setPointerCapture(e.pointerId);
  interaction.pointerId=e.pointerId;interaction.startX=e.clientX;interaction.startY=e.clientY;
  if(e.button===1||e.shiftKey){interaction.mode='pan';interaction.panX=placer.view.panX;interaction.panY=placer.view.panY;e.preventDefault();return;}
  if(e.button!==0)return;
  const [wx,wy]=screenToWorld(e.clientX,e.clientY), hit=pickFootprint(wx,wy); selected=hit;updateSelection();
  if(hit>=0){
    stopHybrid('手动拖动已停止持续 Hybrid。');
    if(design.footprints[hit].fixed){$('#selection').textContent+=' · 按 F 解锁后可拖动';return;}
    interaction.mode='drag'; placer.setDrag(hit,[wx,wy]); design.footprints[hit].x=wx;design.footprints[hit].y=wy;
  }
});
canvas.addEventListener('pointermove',e=>{
  if(!placer||interaction.pointerId!==e.pointerId)return;
  if(interaction.mode==='pan'){
    const dx=(e.clientX-interaction.startX)/placer.view.zoom,dy=(e.clientY-interaction.startY)/placer.view.zoom;
    placer.setPanZoom(interaction.panX-dx,interaction.panY-dy,placer.view.zoom);
  } else if(interaction.mode==='drag'&&selected>=0){
    const w=screenToWorld(e.clientX,e.clientY);placer.setDrag(selected,w);design.footprints[selected].x=w[0];design.footprints[selected].y=w[1];updateSelection();
  }
});
function pointerEnd(e){
  if(!placer||interaction.pointerId!==e.pointerId)return;
  if(interaction.mode==='drag')placer.setDrag(-1,[0,0]); interaction.mode=null;interaction.pointerId=null;
}
canvas.addEventListener('pointerup',pointerEnd);canvas.addEventListener('pointercancel',pointerEnd);
canvas.addEventListener('contextmenu',e=>e.preventDefault());
canvas.addEventListener('wheel',e=>{
  if(!placer)return;e.preventDefault();const before=screenToWorld(e.clientX,e.clientY);const factor=Math.exp(-e.deltaY*0.0012),z=Math.max(0.05,Math.min(500,placer.view.zoom*factor));
  const r=canvas.getBoundingClientRect(), sx=e.clientX-r.left-r.width/2,sy=e.clientY-r.top-r.height/2;
  placer.setPanZoom(before[0]-sx/z,before[1]-sy/z,z);
},{passive:false});

window.addEventListener('keydown',e=>{
  if(!placer)return;
  if(e.code==='Space'){e.preventDefault();stopHybrid('已切换到实时 GPU 优化。');placer.paused=!placer.paused;$('#pauseBtn').textContent=placer.paused?'继续':'暂停';}
  if((e.key==='f'||e.key==='F')&&design&&selected>=0){stopHybrid('约束修改已停止持续 Hybrid。');const f=design.footprints[selected];placer.setFixed(selected,!f.fixed);updateSelection();}
});

function bindSlider(id,valId,key,parse=Number,event='input'){
  const el=$(id),out=$(valId);const upd=()=>{const v=parse(el.value);out.textContent=v; if(placer)placer.setWeight(key,v);};el.addEventListener(event,upd);upd();
}
$('#iterations').addEventListener('input',e=>{const v=Number(e.target.value);$('#iterVal').textContent=v;placer?.setIterations(v);});$('#iterVal').textContent=$('#iterations').value;
bindSlider('#wireWeight','#wireVal','wire');bindSlider('#overlapWeight','#overlapVal','overlap');bindSlider('#boundaryWeight','#boundaryVal','boundary');bindSlider('#maxStep','#stepVal','maxStep');
const grid=$('#gridCell'); const gridDisplay=()=>$('#gridVal').textContent=grid.value;grid.addEventListener('input',gridDisplay);grid.addEventListener('change',()=>placer?.setGridCell(Number(grid.value)));gridDisplay();
for(const [input,output] of [['#hybridChains','#hybridChainVal'],['#hybridSweeps','#hybridSweepVal']])$(input).addEventListener('input',()=>$(output).textContent=Number($(input).value).toLocaleString());

$('#fitBtn').addEventListener('click',()=>placer?.fitView());
$('#pauseBtn').addEventListener('click',()=>{if(!placer)return;stopHybrid('已切换到实时 GPU 优化。');placer.paused=!placer.paused;$('#pauseBtn').textContent=placer.paused?'继续':'暂停';});
$('#resetBtn').addEventListener('click',()=>{
  if(!placer)return;
  stopHybrid('已重置并停止持续 Hybrid。');
  placer.resetPositions();placer.fitView();placer.paused=true;
  $('#pauseBtn').textContent='开始优化';
  $('#loadStatus').textContent=(design?.source==='kicad'||design?.source==='odb')?'已恢复文件中的初始 layout；尚未优化。':'已恢复初始 layout；尚未优化。';
});

async function loadDesign(d,status=''){
  stopHybrid();hybridCycle=0;clearError();updateDesignUI(d);placer.loadDesign(d);placer.setIterations(Number($('#iterations').value));
  const imported=d.source==='kicad'||d.source==='odb';
  placer.paused=imported;
  $('#pauseBtn').textContent=imported?'开始优化':'暂停';
  $('#loadStatus').textContent=imported
    ? `${status||d.name} · 已读取文件中的初始 layout，尚未优化。`
    : (status||`${d.name} 已载入。`);
}
for(const b of document.querySelectorAll('[data-stress]')) b.addEventListener('click',()=>{const n=Number(b.dataset.stress);$('#loadStatus').textContent=`生成 ${n.toLocaleString()} footprint stress case…`;setTimeout(()=>loadDesign(makeStressDesign(n),`Stress case: ${n.toLocaleString()} footprints / ${(n*4).toLocaleString()} pads`),0);});

for(const b of document.querySelectorAll('[data-benchmark]'))b.addEventListener('click',async()=>{
  try{
    $('#loadStatus').textContent=`读取仓库测试板 ${b.textContent.trim()}…`;
    const response=await fetch(b.dataset.benchmark);if(!response.ok)throw new Error(`HTTP ${response.status}`);
    const d=parseKicadPCB(await response.text(),b.dataset.name||b.textContent.trim());
    loadDesign(d,`仓库测试板 · ${d.footprints.length} footprints / ${d.links.length} links`);
  }catch(err){showError(err);$('#loadStatus').textContent='仓库测试板载入失败。请通过本地 HTTP server 打开页面。';}
});

$('#fileInput').addEventListener('change',async e=>{
  const file=e.target.files?.[0];if(!file)return;
  try{
    $('#loadStatus').textContent=`读取 ${file.name} (${(file.size/1048576).toFixed(1)} MB)…`;
    await new Promise(r=>setTimeout(r,20));
    const odb=/\.(?:tgz|tar\.gz|tar)$/i.test(file.name);
    $('#loadStatus').textContent=odb?'解压并解析 ODB++ job…':'解析 KiCad footprint / pad / net…';
    await new Promise(r=>setTimeout(r,20));
    const d=odb?await parseOdbArchive(await file.arrayBuffer(),file.name):parseKicadPCB(await file.text(),file.name);
    loadDesign(d,`${file.name}: ${d.footprints.length.toLocaleString()} footprints / ${d.pads.length.toLocaleString()} pads / ${d.nets.length.toLocaleString()} nets`);
  }catch(err){showError(err);$('#loadStatus').textContent='载入失败。';}
});

$('#exportBtn').addEventListener('click',async()=>{
  if(!placer||!design)return;const placement=await placer.exportPlacement();const payload={design:design.name,board:design.board,generatedAt:new Date().toISOString(),placement};
  const blob=new Blob([JSON.stringify(payload,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=(design.name.replace(/[^a-z0-9_-]+/gi,'_')||'placement')+'.placement.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
});

async function runHybridLoop(controller,cycleDesign){
  const control=$('#hybridEnabled'),status=$('#hybridStatus');hybridLoopActive=true;placer.paused=true;$('#pauseBtn').textContent='开始优化';$('#pauseBtn').disabled=true;
  try{
    while(control.checked&&!controller.signal.aborted&&design===cycleDesign){
      const cycle=++hybridCycle;await placer.readback();if(controller.signal.aborted||design!==cycleDesign)break;
      const result=await runHybridOptimization(cycleDesign,{gpuSA,signal:controller.signal,chains:Number($('#hybridChains').value),sweeps:Number($('#hybridSweeps').value),seed:(0x51a51a^(cycle*0x9e3779b9))>>>0,onProgress:p=>{
        if(controller.signal.aborted||design!==cycleDesign)return;
        if(p.stage==='sa')status.textContent=`第 ${cycle} 轮 · ${fmt(p.chains,0)} WG × 64 lanes · GPU SA ${p.sweep}/${p.sweeps} · best ${fmt(p.best.wirelength,1)} mm · accept ${fmt(p.acceptance*100,1)}%`;
        else status.textContent=`第 ${cycle} 轮 · ${p.stage==='continuous'?'连续优化…':p.stage==='legalize'?'Legalizer…':'最终精修…'}`;
      }});
      if(controller.signal.aborted||design!==cycleDesign)break;placer.applyLayout(result.layout);
      status.textContent=`持续运行 · 第 ${cycle} 轮 · ${fmt(result.saChains,0)} WG × 64 lanes / ${fmt(result.saStateBytes/1048576,1)} MB · ${fmt(result.initial.wirelength,1)} → ${fmt(result.metrics.wirelength,1)} mm · ${fmt(result.elapsedMs,0)} ms · ${result.metrics.overlaps} overlap`;
      await new Promise(resolve=>setTimeout(resolve,0));
    }
  }catch(err){if(err?.name!=='AbortError'){control.checked=false;showError(err);status.textContent=`Hybrid 失败：${err.message}`;}}
  finally{
    hybridLoopActive=false;if(hybridAbort===controller)hybridAbort=null;$('#pauseBtn').disabled=false;
    if(control.checked&&design===cycleDesign)startHybridLoop();else if(!control.checked&&design===cycleDesign&&status.textContent==='正在停止持续 Hybrid…')status.textContent='持续 Hybrid 已停止。';
  }
}

function startHybridLoop(){
  const control=$('#hybridEnabled');if(!control.checked||!placer||!gpuSA||!design)return;
  if(hybridLoopActive){hybridAbort?.abort();return;}
  clearError();hybridAbort=new AbortController();void runHybridLoop(hybridAbort,design);
}

$('#hybridEnabled').addEventListener('change',()=>{
  if($('#hybridEnabled').checked)startHybridLoop();else{hybridAbort?.abort();$('#hybridStatus').textContent='正在停止持续 Hybrid…';}
});

async function boot(){
  try{
    placer=new GPUPlacer(canvas,{
      onError:showError,onDesign:updateDesignUI,
      onFrame:s=>{$('#mFps').textContent=fmt(s.fps,1);$('#mIterRate').textContent=fmt(s.iterRate,0);},
      onStats:s=>{$('#mHpwl').textContent=fmt(s.hpwl,1)+' mm';$('#mOverlap').textContent=fmt(s.overlap,0);$('#mOverflow').textContent=fmt(s.overflow,0);updateSelection();},
    });
    const {adapter,device}=await placer.init();gpuSA=new GPUParallelSA(device);await gpuSA.ready;badge.classList.add('ok');
    const info=adapter.info||{};badge.textContent=`WebGPU ✓ ${info.vendor||''} ${info.architecture||''}`.trim();
    const lim=device.limits;$('#loadStatus').textContent=`WebGPU ready · storage binding ≤ ${(Number(lim.maxStorageBufferBindingSize)/1048576).toFixed(0)} MB`;
    resize();loadDesign(makeStressDesign(2000),'默认 2k stress case 已载入；也可打开真实 .kicad_pcb。');
    const loop=t=>{placer.frame(t);raf=requestAnimationFrame(loop);};raf=requestAnimationFrame(loop);
  }catch(err){badge.classList.add('bad');badge.textContent='WebGPU 不可用';showError(err);}
}
boot();
