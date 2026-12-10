export function bindGraphControls({renderer,stage,rerender}){
  const q=id=>document.getElementById(id);
  const tr=(vi,en)=>document.documentElement.lang==='vi'?vi:en;
  const toggle=(id,pressed,label)=>{const b=q(id);b.setAttribute('aria-pressed',String(pressed));b.textContent=label;};
  const sync=()=>{
    const r=renderer();if(!r)return;
    toggle('graphAutoRotate',r.autoRotate,r.autoRotate?tr('Tự xoay: bật','Auto-rotate: on'):tr('Tự xoay: tắt','Auto-rotate: off'));
    toggle('graphLayoutToggle',r.layoutMode==='force',r.layoutMode==='force'?tr('Bố cục lực: bật','Force layout: on'):tr('Bố cục lực: tắt','Force layout: off'));
    toggle('graphMotionToggle',r.reducedEffects,r.reducedEffects?tr('Hiệu ứng: giảm','Effects: reduced'):tr('Giảm hiệu ứng','Reduce effects'));
  };
  q('graphReset').onclick=()=>renderer()?.reset();
  q('graphAutoRotate').onclick=()=>{
    const r=renderer();if(!r)return;
    r.setAutoRotate(!r.autoRotate);
    sync();
  };
  q('graphLayoutToggle').onclick=()=>{
    const r=renderer();if(!r)return;
    r.setLayout(r.layoutMode==='force'?'semantic':'force');
    sync();
  };
  q('graphMotionToggle').onclick=()=>{
    const r=renderer();if(!r)return;
    r.setReducedEffects(!r.reducedEffects);
    sync();
    rerender();
  };
  q('graphFullscreen').onclick=async()=>{
    try{
      if(document.fullscreenElement===stage)await document.exitFullscreen();
      else await stage.requestFullscreen();
    }catch(error){renderer()?.setStatus(error.message);}
  };
  document.addEventListener('fullscreenchange',()=>{
    const full=document.fullscreenElement===stage;
    toggle('graphFullscreen',full,full?tr('Thoát toàn màn hình','Exit fullscreen'):tr('Toàn màn hình','Fullscreen'));
    rerender();
  });
  q('graphSearch').onkeydown=event=>{
    if(event.key!=='Enter')return;
    const r=renderer(),query=event.target.value.trim().toLowerCase();
    const match=r?.nodes.find(n=>n.id.toLowerCase()===query)??r?.nodes.find(n=>query&&n.name?.toLowerCase().includes(query));
    if(match){r.callbacks.onSelectNode?.(match.id);r.flyTo(match.id);}
  };
  sync();
  return sync;
}
