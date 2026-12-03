// One ship selection for the renderer and the web loader's per-encounter downloads.
function combatFleetPlan(qs,{reefTrial,duelDefault,campaignEdition,framed,fleetInfo,lookupTraffic}){
  const duelEnabled=!reefTrial&&(qs.has('duel')?qs.get('duel')==='1':duelDefault);
  const campaign=!reefTrial&&campaignEdition&&framed?qs.get('encounter'):null;
  const convoyTake=fleetInfo&&!duelEnabled&&!reefTrial&&qs.get('formation')==='convoy';
  const duo=fleetInfo&&(duelEnabled||reefTrial)&&qs.get('formation')==='duo';
  const pick=(id,fallback)=>fleetInfo&&Object.hasOwn(fleetInfo,id)?id:fallback;
  const foeCandidate=campaign&&duelEnabled&&fleetInfo?lookupTraffic(qs.get('fleet')):null;
  const foeFleet=foeCandidate?.kind==='pirate'?foeCandidate:null;
  const playerType=pick(!campaign||duo?qs.get('player'):null,'zhenhai');
  const enemyType=pick(foeFleet?.ships[0].hull??(!campaign||duo?qs.get('enemy'):null),'galleon');
  const escortType=duo?pick(qs.get('ally'),'sampan'):null;
  const companionPlan=duo?[[escortType,16,duelEnabled?20:24]]:convoyTake?[
    ['sampan',17,14],['caravel',-24,4],['dhow',39,-24],['carrack',-45,-31],
    ['fluyt',55,-65],['atakebune',-60,-72],['galleon',17,-95],
  ]:[];
  const hasPlayerModel=reefTrial||duelEnabled||convoyTake||qs.has('player');
  return {duelEnabled,campaign,convoyTake,duo,foeCandidate,foeFleet,playerType,enemyType,escortType,companionPlan,hasPlayerModel};
}

function requiredCombatModels(plan,reefId){
  const ships=new Set([
    ...(plan.hasPlayerModel?[plan.playerType]:[]),
    ...(plan.duelEnabled?[plan.enemyType]:[]),
    ...plan.companionPlan.map(([type])=>type),
    ...(plan.foeFleet?.ships.map(({hull})=>hull)??[]),
  ]);
  const needsBase=!plan.hasPlayerModel||ships.has('zhenhai');
  return {ships:[...ships].filter(id=>id!=='zhenhai'),zhenhai:ships.has('zhenhai'),needsBase,reefId};
}

// Start the deployable build from same-origin, content-addressed resource packs.
const config = JSON.parse(document.querySelector('#hai-load-manifest').textContent);
const overlay = document.querySelector('#hai-loading');
const status = overlay.querySelector('[data-hai-load-status]');
const progress = overlay.querySelector('progress');
const count = overlay.querySelector('[data-hai-load-count]');
const retry = overlay.querySelector('[data-hai-load-retry]');
retry.addEventListener('click',event=>{event.preventDefault();location.reload();});
const graphics = config.scene !== 'main';
const parentToken = new URL(location.href).searchParams.get('encounter');
let lastPercent = -1;

function notifyParent(phase, percent) {
  if (graphics && parentToken && parent !== window) {
    parent.postMessage({type:'battle-loading',encounter:parentToken,phase,percent}, location.origin);
  }
}

function phase(key,text) {
  status.textContent = text;
  overlay.dataset.phase = key;
  notifyParent(key,null);
}

function setProgress(received,total=config.totalBytes) {
  const percent = Math.min(100,Math.floor(received / total * 100));
  if (lastPercent === percent) return;
  lastPercent = percent;
  progress.value = percent;
  count.textContent = percent + '%';
  notifyParent('resources',percent);
}

function failure(error) {
  console.error(error);
  phase('error', error?.name==='HaiGraphicsError'
    ? '当前浏览器无法启动 3D 画面。请使用支持 WebGPU 的浏览器。'
    : '游戏资源未能加载。请检查网络后重试。');
  overlay.querySelector('[data-hai-load-note]').hidden = true;
  overlay.querySelector('.hai-loading-trackline').hidden = true;
  retry.hidden = false;
  retry.focus({preventScroll:true});
}

async function readPack(pack, addBytes, abort, binary=false) {
  let timer;
  const renew = () => {
    clearTimeout(timer);
    timer = setTimeout(() => abort.abort(),25000);
  };
  try {
    renew();
    const response = await fetch(new URL(pack.url,document.baseURI), {signal:abort.signal});
    if (!response.ok || !response.body) throw new Error('Resource unavailable: '+response.status+' '+pack.url);
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    const chunks = [];
    let bytes = 0;
    for (;;) {
      const {done,value} = await reader.read();
      if (done) break;
      renew();
      bytes += value.byteLength;
      chunks.push(binary?value:decoder.decode(value,{stream:true}));
      addBytes(value.byteLength);
    }
    if (bytes !== pack.bytes) throw new Error('Incomplete resource: '+pack.url);
    if(binary){
      const blob=new Blob(chunks);
      const data=pack.encoding==='gzip'?
        await new Response(blob.stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer():await blob.arrayBuffer();
      if(pack.decodedBytes&&data.byteLength!==pack.decodedBytes)throw new Error('Invalid decompressed resource: '+pack.url);
      return data;
    }
    chunks.push(decoder.decode());
    return JSON.parse(chunks.join(''));
  } finally {
    clearTimeout(timer);
  }
}

function graphicsDownloads(options){
  const qs=new URLSearchParams(location.search), reefTrial=config.scene==='reef';
  const select=combatFleetPlan(qs,{reefTrial,duelDefault:true,campaignEdition:true,framed:parent!==window,
    fleetInfo:options.fleet,lookupTraffic:id=>Object.hasOwn(options.raiders,id)?options.raiders[id]:null});
  const key=qs.get('guardian');
  const reefId=reefTrial?(Object.hasOwn(options.guardians,key)?key:'shark'):null;
  const {ships,zhenhai,needsBase}=requiredCombatModels(select,reefId);
  const out=[];
  const assign=(key,pack,kind)=>out.push({pack,apply:(data,bytes)=>{data[key]=kind?URL.createObjectURL(new Blob([bytes],{type:kind})):bytes;}});
  if(needsBase)assign('SHIP_B64',options.base);
  if(zhenhai){
    assign('ORNAMENT_B64',options.zhenhai.ornaments);
    assign('ZHENHAI_SKIN',options.zhenhai.skin);
    assign('ZHENHAI_HEM',options.zhenhai.hem,'image/png');
    assign('ZHENHAI_ALBEDO',options.zhenhai.albedo,'image/jpeg');
  }
  for(const id of ships){
    out.push({pack:options.fleet[id],apply:(data,mesh)=>{data.BATTLE_FLEET[id].mesh=mesh;}});
  }
  for(const [key,{pack,mime}] of Object.entries(options.finishes)){
    out.push({pack,apply:(data,bytes)=>{data.FLEET_FINISH[key]=URL.createObjectURL(new Blob([bytes],{type:mime}));}});
  }
  if(reefId){
    const guardian=options.guardians[reefId];
    const set=(data,key,value)=>{
      const model=reefId==='shark'?(data.REEF_MONSTER??={}):(data.TREASURE_REEF_MODELS[reefId]??={});
      model[key]=value;
    };
    for(const key of ['mesh','color']){
      out.push({pack:guardian[key],apply:(data,bytes)=>set(data,key,bytes)});
    }
  }
  if(out.some(({pack})=>!pack?.url))throw new Error('Incomplete combat resource manifest');
  return out;
}

function waitForGraphics() {
  let onReady,onError,timer;
  const done = new Promise((resolve,reject)=>{
    onReady = resolve;
    onError = () => reject(new DOMException('Could not initialize WebGPU','HaiGraphicsError'));
    window.addEventListener('hai-route-graphics-ready',onReady,{once:true});
    window.addEventListener('hai-route-graphics-error',onError,{once:true});
    timer = setTimeout(onError,60000);
  });
  // Also handles a failure before the code import settles.
  void done.catch(()=>{});
  return {done,dispose(){
    clearTimeout(timer);
    window.removeEventListener('hai-route-graphics-ready',onReady);
    window.removeEventListener('hai-route-graphics-error',onError);
  }};
}

async function start() {
  if (graphics && !navigator.gpu) throw new DOMException('WebGPU is unavailable','HaiGraphicsError');
  phase('resources',graphics?'正在装载战斗资源':'正在装载航海资源');
  const downloads=config.combat?graphicsDownloads(config.combat):[];
  const total=config.totalBytes+downloads.reduce((bytes,{pack})=>bytes+pack.bytes,0);
  setProgress(0,total);
  let received = 0;
  const abort = new AbortController();
  const add=bytes=>setProgress(received+=bytes,total);
  let packs,binaries;
  try {
    [packs,binaries]=await Promise.all([
      Promise.all(config.packs.map(pack=>readPack(pack,add,abort))),
      Promise.all(downloads.map(({pack})=>readPack(pack,add,abort,true))),
    ]);
  } catch(error) {
    abort.abort();
    throw error;
  }
  const data = Object.assign({}, ...packs);
  downloads.forEach(({apply},i)=>apply(data,binaries[i]));
  if (data.styles) {
    const style = document.createElement('style');
    style.textContent = data.styles;
    document.head.append(style);
    delete data.styles;
  }
  phase('prepare',graphics?'正在布置战场':'正在展开海图');
  const sceneReady = graphics ? waitForGraphics() : null;
  globalThis.__haiRouteWebAssets = data;
  try {
    await import(new URL(config.entry,document.baseURI));
    if (sceneReady) await sceneReady.done;
    overlay.hidden = true;
    document.documentElement.removeAttribute('data-hai-loading');
    document.querySelector('main[inert]')?.removeAttribute('inert');
    if (document.activeElement === document.body || overlay.contains(document.activeElement)) {
      document.querySelector('#title-screen:not([hidden]) [data-act=titleNew], #panel-title')
        ?.focus({preventScroll:true});
    }
  } finally {
    sceneReady?.dispose();
    delete globalThis.__haiRouteWebAssets;
  }
}

void start().catch(failure);
