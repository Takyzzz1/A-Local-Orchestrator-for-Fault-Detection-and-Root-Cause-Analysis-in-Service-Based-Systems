"use strict";
(() => {
  let catalog, scope, view="overview", request=0, telemetryRequest=0, restore, zoom=1, timer;
  let graphLayout="sphere", sphereRotation={x:-0.18,y:0.32}, hoveredNodeId=null, activeGraph=null;
  let hits=[], edgeHits=[], selectedEdge=null, selectedEdgeTypes=new Set(), drag, lookup=new Map(), frame=[], latest=new Map(), tab="Metrics", offset=0, traceId="", timeStart="", timeEnd="";
  const mode=by("sysMode"), scopeSelect=by("sysScope"), nodeSelect=by("sysNode"), clock=by("sysClock");
  const graphCanvas=by("sysGraph"), scroller=by("sysGraphScroll");
  const layers={network:"Truy cập ngoài & mạng",applications:"Ứng dụng",microservices:"Microservices",
    api:"Điểm cuối API",data:"Dữ liệu & lưu trữ",messaging:"Messaging",workloads:"Workloads",
    infrastructure:"Hạ tầng",telemetry:"Chuỗi metric",unresolved:"Chưa phân giải"};
  const icons={network:"↗",applications:"▧",microservices:"◆",api:"⇄",data:"▤",messaging:"✉",
    workloads:"▣",infrastructure:"⌘",telemetry:"·",unresolved:"?"};
  const appLayers=new Set(["applications","microservices","api"]);
  const infraLayers=new Set(["workloads","infrastructure","network"]);
  const healthNames={"observed":"Observed normal","alert":"Anomalous","unknown":"Unknown",
    "insufficient":"Insufficient evidence","not-evaluated":"Not evaluated"};
  let inspectorSequence=0;
  let rawNodes=[], overlayKey="", overlayData={}, overlaySequence=0;
  let baseGraph, enrichment, referenceRequest=0;
  const modes={infrastructure:"infrastructure",applications:"application",impact:"impact",replay:"temporal"};
  const systemViews=new Set(["overview","topology","infrastructure","applications","telemetry","incidents","impact","replay","sources","settings"]);
  const groupName=id=>catalog.scopes.find(row=>row.id===id)?.label||id;
  const params=extra=>new URLSearchParams({scope:scopeSelect.value,...extra});
  function setLink() {
    const hash=new URLSearchParams(location.hash.slice(1));
    hash.set("view",view);hash.set("scope",scopeSelect.value);hash.set("entity",nodeSelect.value);
    hash.set("observed",clock.value);
    history.replaceState(null,"","#"+hash);
  }
  function detail(title,note) {
    by("sysDetails").hidden=false;
    by("sysDetailTitle").textContent=title;
    by("sysDetailNote").textContent=note;
    by("sysDetailTable").replaceChildren();
    by("sysDetailTools").replaceChildren();
  }
  function renderEdgeFilters(preserve=false) {
    const types=[...new Set(scope.edges.map(edge=>edge.type).filter(Boolean))].sort();
    const previous=selectedEdgeTypes;
    selectedEdgeTypes=preserve?new Set(types.filter(type=>previous.has(type))):new Set(types);
    const fieldset=by("sysEdgeTypes");
    fieldset.replaceChildren(item("legend","Chọn loại cạnh"));
    const allLabel=item("label",""),all=item("input","");
    all.type="checkbox";all.checked=true;all.setAttribute("aria-label","Hiển thị tất cả loại cạnh");
    allLabel.append(all,document.createTextNode("Tất cả"));fieldset.append(allLabel);
    const checks=[];
    for(const type of types){
      const label=item("label",""),check=item("input","");
      check.type="checkbox";check.checked=true;check.value=type;
      check.setAttribute("aria-label","Hiển thị cạnh loại "+type);
      label.append(check,document.createTextNode(type+" · "+number(scope.edges.filter(edge=>edge.type===type).length)));
      fieldset.append(label);checks.push(check);
      check.onchange=()=>{
        if(check.checked)selectedEdgeTypes.add(type);
        else selectedEdgeTypes.delete(type);
        all.checked=selectedEdgeTypes.size===types.length;
        all.indeterminate=selectedEdgeTypes.size>0&&!all.checked;
        updateEdgeFilterSummary(types.length);
        draw();
      };
    }
    all.disabled=types.length===0;
    all.onchange=()=>{
      selectedEdgeTypes=all.checked?new Set(types):new Set();
      checks.forEach(check=>{check.checked=all.checked;});
      updateEdgeFilterSummary(types.length);
      draw();
    };
    updateEdgeFilterSummary(types.length);
  }
  function updateEdgeFilterSummary(typeCount) {
    by("sysEdgeFilterSummary").textContent=typeCount
      ?`${selectedEdgeTypes.size}/${typeCount} loại · ${number(scope.edges.filter(edge=>selectedEdgeTypes.has(edge.type)).length)} cạnh`
      :"0 cạnh";
  }
  function metricRow(label,value) {
    const card=item("div","");
    card.append(item("span",label),item("strong",value));
    return card;
  }
  function updateStats() {
    const matched=frame.filter(row=>row.alert).length;
    const scoredNodes=scope.nodes.filter(node=>node.type!=="MetricSeries");
    const stats=[
      ["Dịch vụ / hạ tầng",number(scope.nodes.filter(n=>n.type==="Service"||n.type==="KubernetesService").length)+" / "+number(scope.nodes.filter(n=>n.layer==="infrastructure").length)],
      ["Quan hệ có bằng chứng",number(scope.edges.length)],
      ["Cảnh báo / thiếu điểm",number(matched)+" / "+number(scoredNodes.filter(n=>!latest.has(n.id)).length)],
      ["Incident trong capture",number(scope.counts?.incidents)]
    ];
    by("sysStats").replaceChildren(...stats.map(([label,value])=>metricRow(label,value)));
    by("sysRange").textContent=scope.start==null?"Bằng chứng tài nguyên khai báo":date(scope.start)+" → "+date(scope.end);
    const info=catalog.scopes.find(row=>row.id===scopeSelect.value);
    const counts=scope.counts;
    by("sysContext").textContent=[info.family,info.source,"V1 phục vụ",scope.frames.length?"Replay V2.2":"Chưa có điểm replay",
      counts&&`Metrics ${number(counts.metrics)} · Trace ${number(counts.traces)} · Span ${number(counts.spans)}`].filter(Boolean).join(" · ");
    by("sysHistory").textContent=mode.value==="temporal"?"Replay quan sát":"Dữ liệu lịch sử";
  }
  function timeFrame() {
    const temporal=mode.value==="temporal";
    const selected=temporal?scope.frames[Number(clock.value)]:scope.frames.at(-1);
    frame=selected?.candidates||[];
    latest=new Map(frame.map(row=>[row.service,row]));
    const at=selected?.window_end??scope.end;
    scope.nodes=rawNodes.map(node=>topologyPresentation(node,latest.get(node.id),catalog.type_layers,at,scope.frames.length>0));
    lookup=new Map(scope.nodes.map(node=>[node.id,node]));
    by("sysReplay").hidden=!temporal||!scope.frames.length;
    by("sysTime").textContent=date(selected?.window_end);
    return selected?.window_end??scope.end;
  }
  function graphFilter(at) {
    let nodes=scope.nodes;
    let edges=scope.edges;
    const kind=mode.value;
    if(kind==="application"||kind==="infrastructure"){
      const accepted=kind==="application"?appLayers:infraLayers;
      nodes=nodes.filter(row=>accepted.has(row.layer));
    }
    if(kind==="flow")edges=edges.filter(row=>["calls","sends","publishes","consumes"].includes(row.type.toLowerCase()));
    if(kind==="dependency")edges=edges.filter(row=>["CALLS","DEPENDS_ON"].includes(row.type));
    if(kind==="temporal"){
      edges=edges.filter(row=>row.start!=null&&row.start<=at&&(row.end==null||row.end>=at));
      const observed=new Set([...frame.map(row=>row.service),...edges.flatMap(row=>[row.source,row.target])]);
      nodes=nodes.filter(row=>observed.has(row.id));
    }
    if(kind==="incident"){
      const incidentIds=new Set([scope.benchmark_target,...frame.filter(row=>row.alert).map(row=>row.service)]);
      nodes=nodes.filter(row=>incidentIds.has(row.id));
    }
    if(kind==="impact"){
      const reached=new Set([nodeSelect.value]);
      const outgoing=new Map();
      for(const edge of edges.filter(row=>row.type.toLowerCase()==="calls")){
        if(!outgoing.has(edge.source))outgoing.set(edge.source,[]);
        outgoing.get(edge.source).push(edge.target);
      }
      for(const id of reached)for(const target of outgoing.get(id)||[])reached.add(target);
      const incoming=new Map();
      for(const [a,targets] of outgoing)for(const b of targets){
        if(!incoming.has(b))incoming.set(b,[]);
        incoming.get(b).push(a);
      }
      const upstream=new Set([nodeSelect.value]);
      for(const id of upstream)for(const source of incoming.get(id)||[])upstream.add(source);
      for(const id of upstream)reached.add(id);
      nodes=nodes.filter(row=>reached.has(row.id));
      edges=edges.filter(row=>row.type.toLowerCase()==="calls");
    }
    if(kind==="flow"||kind==="dependency"){
      const endpoint=new Set(edges.flatMap(row=>[row.source,row.target]));
      nodes=nodes.filter(row=>endpoint.has(row.id));
    }
    const query=by("sysSearch").value.trim().toLowerCase();
    const type=by("sysType").value, collapsed=by("sysLayer").value;
    nodes=nodes.filter(row=>(!type||row.type===type)&&row.layer!==collapsed);
    edges=edges.filter(row=>selectedEdgeTypes.has(row.type));
    if(query){
      const matches=new Set(nodes.filter(row=>(row.name+" "+row.type).toLowerCase().includes(query)).map(row=>row.id));
      nodes=nodes.filter(row=>matches.has(row.id));
    }
    const visible=new Set(nodes.map(row=>row.id));
    const hidden=edges.filter(row=>!visible.has(row.source)||!visible.has(row.target));
    return [nodes,edges.filter(row=>visible.has(row.source)&&visible.has(row.target)),hidden,edges.length];
  }
  function observedSignals(node,at) {
    return Object.entries(node.signals||{}).filter(([,signal])=>at==null||signal.first<=at);
  }
  function callReachability(rootId,at) {
    const serviceIds=new Set(scope.nodes.filter(node=>node.type!=="MetricSeries").map(node=>node.id));
    const outgoing=new Map(), incoming=new Map();
    const active=scope.edges.filter(edge=>edge.type==="CALLS"&&serviceIds.has(edge.source)&&serviceIds.has(edge.target)&&
      (mode.value!=="temporal"||(edge.start!=null&&edge.start<=at&&(edge.end==null||edge.end>=at))));
    for(const edge of active){
      if(!outgoing.has(edge.source))outgoing.set(edge.source,[]);
      if(!incoming.has(edge.target))incoming.set(edge.target,[]);
      outgoing.get(edge.source).push(edge.target);
      incoming.get(edge.target).push(edge.source);
    }
    const walk=adjacency=>{
      const distances=new Map([[rootId,0]]), queue=[rootId];
      for(let index=0;index<queue.length;index++){
        const current=queue[index];
        for(const next of adjacency.get(current)||[]){
          if(distances.has(next))continue;
          distances.set(next,distances.get(current)+1);
          queue.push(next);
        }
      }
      return [...distances].filter(([id])=>id!==rootId).map(([id,distance])=>({
        id,distance,node:lookup.get(id),prediction:latest.get(id)
      })).filter(row=>row.node).sort((a,b)=>a.distance-b.distance);
    };
    return {callers:walk(incoming),dependencies:walk(outgoing)};
  }
  const pickedOverlays=()=>new Set([...by("sysOverlays").querySelectorAll(":checked")].map(input=>input.value));
  function refreshOverlays(enabled,at){
    if(!["cpu","mem","latency","error"].some(key=>enabled.has(key))){
      by("sysOverlayStatus").textContent="";
      return;
    }
    const key=scopeSelect.value+"@"+at;
    if(overlayKey===key)return;
    overlayKey=key;overlayData={};
    const sequence=++overlaySequence;
    if(at==null){
      by("sysOverlayStatus").textContent="Phạm vi chưa có mốc quan sát.";
      return;
    }
    by("sysOverlayStatus").textContent="Đang đọc số đo…";
    read("/api/system/overlay?"+params({until:at})).then(result=>{
      if(sequence!==overlaySequence)return;
      overlayData=result.nodes;
      draw();
      if(sequence===overlaySequence&&["cpu","mem","latency","error"].some(name=>pickedOverlays().has(name)))
        by("sysOverlayStatus").textContent="Mốc đọc "+date(result.until);
    }).catch(error=>{if(sequence===overlaySequence)by("sysOverlayStatus").textContent=error.message;});
  }
  function drawSphere(nodes,edges,width,enabled) {
    const height=Math.max(470,Math.min(760,scroller.clientHeight||470))*zoom;
    const ratio=Math.min(2,devicePixelRatio||1);
    graphCanvas.style.width=width+"px";
    graphCanvas.style.height=height+"px";
    graphCanvas.width=Math.ceil(width*ratio);
    graphCanvas.height=Math.ceil(height*ratio);
    graphCanvas.setAttribute("aria-label",`Đồ thị hình cầu 3D · ${nodes.length} node · ${edges.length} cạnh hiển thị`);
    const g=graphCanvas.getContext("2d");
    g.scale(ratio,ratio);
    const css=getComputedStyle(graphCanvas);
    const color=key=>css.getPropertyValue(key).trim();
    const centerX=width/2,centerY=height/2,radius=Math.min(width*0.37,height*0.37);
    const cosX=Math.cos(sphereRotation.x),sinX=Math.sin(sphereRotation.x);
    const cosY=Math.cos(sphereRotation.y),sinY=Math.sin(sphereRotation.y);
    const points=new Map();
    const stableHash=(text,seed)=>{
      let hash=seed;
      for(let index=0;index<text.length;index++)hash=Math.imul(hash^text.charCodeAt(index),16777619)>>>0;
      return hash/4294967296;
    };
    const sphereNodes=[...nodes].sort((a,b)=>a.id<b.id?-1:a.id>b.id?1:0);
    sphereNodes.forEach(node=>{
      const vertical=1-2*stableHash(node.id,2166136261);
      const ring=Math.sqrt(Math.max(0,1-vertical*vertical));
      const theta=2*Math.PI*stableHash(node.id,2246822519);
      const x=Math.cos(theta)*ring,z=Math.sin(theta)*ring;
      const rotatedX=x*cosY+z*sinY,rotatedZ=-x*sinY+z*cosY;
      const rotatedY=vertical*cosX-rotatedZ*sinX;
      const depth=vertical*sinX+rotatedZ*cosX;
      const scale=1/(1-depth*.3);
      points.set(node.id,{x:centerX+rotatedX*radius*scale,y:centerY+rotatedY*radius*scale,depth,scale});
    });
    g.lineWidth=1;
    g.strokeStyle=color("--border");
    g.globalAlpha=.55;
    g.beginPath();g.arc(centerX,centerY,radius,0,Math.PI*2);g.stroke();
    g.beginPath();g.ellipse(centerX,centerY,radius,radius*.42,0,0,Math.PI*2);g.stroke();
    g.beginPath();g.ellipse(centerX,centerY,radius*.42,radius,0,0,Math.PI*2);g.stroke();
    g.setLineDash([3,5]);
    g.beginPath();g.ellipse(centerX,centerY,radius,radius*.72,0,0,Math.PI*2);g.stroke();
    g.setLineDash([]);
    g.globalAlpha=1;
    const orderedEdges=edges.map(edge=>({edge,a:points.get(edge.source),b:points.get(edge.target)}))
      .filter(row=>row.a&&row.b).sort((a,b)=>(a.a.depth+a.b.depth)-(b.a.depth+b.b.depth));
    for(const {edge,a,b} of orderedEdges){
      const chosen=edge.source===nodeSelect.value||edge.target===nodeSelect.value;
      const selected=edge===selectedEdge;
      const depth=(a.depth+b.depth)/2;
      const angle=Math.atan2(b.y-a.y,b.x-a.x);
      g.globalAlpha=chosen||selected?1:.18+.5*(depth+1)/2;
      g.strokeStyle=g.fillStyle=chosen||selected?color("--accent"):color("--sys-edge");
      g.setLineDash(edge.kind==="declared"?[4,3]:[]);
      g.lineWidth=selected?3:chosen?1.8:1;
      if(edge.source===edge.target){
        g.beginPath();g.arc(a.x,a.y-9*a.scale,7*a.scale,Math.PI,Math.PI*2);g.stroke();
        edgeHits.push({edge,circle:{x:a.x,y:a.y-9*a.scale,radius:7*a.scale}});
        continue;
      }
      g.beginPath();g.moveTo(a.x,a.y);g.lineTo(b.x,b.y);g.stroke();
      edgeHits.push({edge,x1:a.x,y1:a.y,x2:b.x,y2:b.y});
      g.beginPath();g.moveTo(b.x,b.y);
      g.lineTo(b.x-6*Math.cos(angle-.48),b.y-6*Math.sin(angle-.48));
      g.lineTo(b.x-6*Math.cos(angle+.48),b.y-6*Math.sin(angle+.48));g.fill();
    }
    g.setLineDash([]);
    const orderedNodes=sphereNodes.map(node=>({node,point:points.get(node.id)})).sort((a,b)=>a.point.depth-b.point.depth);
    for(const {node,point} of orderedNodes){
      const alert=node.health_status==="alert";
      const selected=node.id===nodeSelect.value;
      const telemetry=node.type==="MetricSeries";
      const nodeRadius=(telemetry?4:6.5)*point.scale;
      const entityColor=color("--entity-"+node.layer)||color("--muted");
      g.globalAlpha=.35+.55*(point.depth+1)/2;
      g.shadowColor=alert?color("--health-alert"):"transparent";
      g.shadowBlur=alert?10:0;
      g.fillStyle=alert?color("--health-alert"):entityColor;
      g.strokeStyle=alert?color("--health-alert"):selected?color("--accent"):color("--surface");
      g.lineWidth=selected?3:alert?2.4:1.5;
      g.beginPath();g.arc(point.x,point.y,nodeRadius+(alert?1.5:0),0,Math.PI*2);g.fill();g.stroke();
      g.shadowBlur=0;
      hits.push({id:node.id,x:point.x,y:point.y,radius:nodeRadius+4});
      const showLabel=alert||selected||node.id===hoveredNodeId;
      if(showLabel){
        const rank=frame.findIndex(row=>row.service===node.id)+1;
        const suffix=rank&&enabled.has("rank")?" · #"+rank:"";
        const limit=telemetry?28:26;
        const label=(node.name.length>limit?node.name.slice(0,limit-1)+"…":node.name)+suffix;
        g.font=`${selected?"700":"600"} ${telemetry?10:11}px system-ui`;
        const labelWidth=g.measureText(label).width+12,labelHeight=22;
        let labelX=point.x<centerX?point.x+nodeRadius+5:point.x-nodeRadius-labelWidth-5;
        labelX=Math.max(3,Math.min(width-labelWidth-3,labelX));
        const labelY=Math.max(3,Math.min(height-labelHeight-3,point.y-labelHeight/2));
        g.globalAlpha=.94;
        g.fillStyle=color("--surface");
        g.strokeStyle=alert?color("--health-alert"):color("--border");
        g.lineWidth=alert?1.8:1;
        g.beginPath();g.roundRect(labelX,labelY,labelWidth,labelHeight,6);g.fill();g.stroke();
        g.fillStyle=color("--ink");g.textBaseline="middle";
        g.fillText(label,labelX+6,labelY+labelHeight/2,labelWidth-12);
        g.textBaseline="alphabetic";
      }
    }
    g.globalAlpha=1;
    g.fillStyle=color("--muted");
    g.font="11px system-ui";
    g.fillText("Kéo để xoay · node đỏ = Anomalous · rê chuột lên node để xem tên",12,18);
  }
  function draw() {
    if(!scope||by("system").hidden||by("sysMap").hidden)return;
    const at=timeFrame();
    const enabled=pickedOverlays();
    refreshOverlays(enabled,at);
    const extra=["cpu","mem","latency","error","anomaly"].filter(key=>enabled.has(key));
    const cardBottom=41+extra.length*12;
    const rowHeight=cardBottom+35;
    updateStats();
    const [nodes,edges,hiddenEdges,eligibleEdgeCount]=graphFilter(at);
    hits=[];edgeHits=[];
    const blank=by("sysEmpty");
    graphCanvas.hidden=!nodes.length;
    blank.hidden=Boolean(nodes.length);
    blank.textContent=mode.value==="infrastructure"?"Phạm vi này chưa có node hạ tầng. Chọn phạm vi tài nguyên Kubernetes.":"Chưa có thực thể hoặc quan hệ phù hợp bộ lọc.";
    by("sysVisible").textContent=number(nodes.length)+" node · "+number(edges.length)+
      " cạnh hiển thị / "+number(eligibleEdgeCount)+" sau lọc";
    const hiddenObserved=hiddenEdges.filter(edge=>edge.type==="OBSERVED_BY").length;
    const impactReachability=mode.value==="impact"?callReachability(nodeSelect.value,at):null;
    const impactMessage=mode.value==="impact"&&!selectedEdgeTypes.has("CALLS")
      ?"Cạnh CALLS đang bị tắt trong bộ lọc. Mở “Chọn cạnh hiển thị” và bật CALLS để xem tác động."
      :impactReachability&&!impactReachability.callers.length&&!impactReachability.dependencies.length
        ?`Không tìm thấy đường CALLS có bằng chứng từ node đang chọn (“${lookup.get(nodeSelect.value)?.name||nodeSelect.value}”) trong phạm vi này. Hãy chọn service khác trong Inspector hoặc đổi phạm vi.`
        :null;
    by("sysGraphInfo").textContent=impactMessage|| (hiddenObserved&&!by("sysMetricSeries").checked
      ?`${number(hiddenObserved)} cạnh OBSERVED_BY đang ẩn vì node chuỗi metric bị thu gọn. Bật “Hiện chuỗi metric” để xem các đầu mút này; đây là quan hệ quan sát, không phải CALLS.`
      :hiddenEdges.length?`${number(hiddenEdges.length)} cạnh chưa vẽ vì có đầu mút ngoài các node đang hiển thị.`:
        graphLayout==="sphere"?"Kéo để xoay hình cầu 3D; chọn node để xem cảnh báo, GNN2 và các node liên quan.":"Bố cục phân tầng 2D.");
    by("sysMapCaption").textContent=mode.value==="impact"?"Phạm vi có thể đi tới theo CALLS đã quan sát. Quan hệ nhân quả chưa được xác minh.":
      mode.value==="temporal"?"Replay cửa sổ quan sát. Cạnh xuất hiện sau mốc bằng chứng đầu tiên.":groupName(scopeSelect.value);
    if(!nodes.length)return;
    const width=Math.max(320,scroller.clientWidth)*zoom;
    if(graphLayout==="sphere"){
      drawSphere(nodes,edges,width,enabled);
      return;
    }
    const columns=Math.max(1,Math.floor(width/165));
    const cell=(width-32)/columns;
    const points=new Map();
    const bands=[];
    let top=26;
    for(const [key,label] of Object.entries(layers)){
      const group=nodes.filter(row=>row.layer===key);
      if(!group.length)continue;
      const height=40+Math.ceil(group.length/columns)*rowHeight;
      bands.push({label,top,height});
      group.forEach((row,i)=>points.set(row.id,{x:16+cell*(.5+i%columns),y:top+58+rowHeight*Math.floor(i/columns)}));
      top+=height+12;
    }
    const height=Math.max(470,top+10);
    const ratio=Math.min(2,devicePixelRatio||1);
    graphCanvas.style.width=width+"px";
    graphCanvas.style.height=height+"px";
    graphCanvas.width=Math.ceil(width*ratio);
    graphCanvas.height=Math.ceil(height*ratio);
    const g=graphCanvas.getContext("2d");
    g.scale(ratio,ratio);
    const css=getComputedStyle(graphCanvas);
    const color=key=>css.getPropertyValue(key).trim();
    g.font="600 11px system-ui";
    for(const band of bands){
      g.fillStyle=color("--sys-band");g.fillRect(6,band.top,width-12,band.height);
      g.fillStyle=color("--muted");g.fillText(band.label.toUpperCase(),18,band.top+19);
    }
    for(const edge of edges){
      const a=points.get(edge.source),b=points.get(edge.target);
      const chosen=edge.source===nodeSelect.value||edge.target===nodeSelect.value;
      const selected=edge===selectedEdge;
      g.strokeStyle=g.fillStyle=chosen||selected?color("--accent"):color("--sys-edge");
      g.setLineDash(edge.kind==="declared"?[4,3]:[]);
      g.lineWidth=selected?3:chosen?1.7:1;
      if(a===b){
        g.beginPath();g.arc(a.x,a.y-22,10,Math.PI,2*Math.PI);g.stroke();
        edgeHits.push({edge,circle:{x:a.x,y:a.y-22,radius:10}});
        continue;
      }
      const angle=Math.atan2(b.y-a.y,b.x-a.x), dx=Math.cos(angle),dy=Math.sin(angle);
      const inset=(vertical)=>Math.min((cell/2-8)/Math.max(Math.abs(dx),.001),vertical/Math.max(Math.abs(dy),.001));
      const start=inset(dy>=0?cardBottom:17),end=inset(dy>=0?17:cardBottom)+2;
      const x1=a.x+start*dx,y1=a.y+start*dy,x2=b.x-end*dx,y2=b.y-end*dy;
      g.beginPath();g.moveTo(x1,y1);g.lineTo(x2,y2);g.stroke();
      edgeHits.push({edge,x1,y1,x2,y2});
      const x=x2,y=y2;
      g.beginPath();g.moveTo(x,y);g.lineTo(x-6*Math.cos(angle-.5),y-6*Math.sin(angle-.5));
      g.lineTo(x-6*Math.cos(angle+.5),y-6*Math.sin(angle+.5));g.fill();
    }
    g.setLineDash([]);
    for(const node of nodes){
      const {x,y}=points.get(node.id);
      g.fillStyle=color("--surface");
      const edge=cell/2-8, left=x-edge, status=node.health_status;
      const alert=status==="alert";
      g.strokeStyle=node.id===nodeSelect.value?color("--accent"):alert?color("--health-alert"):color("--border");
      g.lineWidth=node.id===nodeSelect.value?2.5:alert?2:1;
      g.shadowColor=alert?color("--health-alert"):"transparent";g.shadowBlur=alert?8:0;
      g.beginPath();g.roundRect(left,y-17,edge*2,cardBottom+17,6);g.fill();g.stroke();
      g.shadowBlur=0;
      g.fillStyle=color("--entity-"+node.layer)||color("--muted");
      g.font="700 15px system-ui";g.fillText(icons[node.layer],left+7,y+1);
      g.font="600 11px system-ui";g.fillStyle=color("--ink");
      g.fillText(node.name.length>24?node.name.slice(0,22)+"…":node.name,left+25,y+1,edge*2-32);
      g.fillStyle=color("--muted");g.font="10px system-ui";
      g.fillText(node.display_type,left+8,y+15,edge*2-16);
      g.fillStyle=color("--health-"+status)||color("--muted");
      g.beginPath();g.arc(left+11,y+29,status==="alert"?5:3,0,Math.PI*2);g.fill();
      const flags=enabled.has("availability")?Object.entries(node.telemetry_availability)
        .filter(([key,value])=>value&&key!=="metadata").map(([key])=>({metrics:"M",logs:"L",traces:"T"}[key])).join(" "):"";
      const rank=frame.findIndex(row=>row.service===node.id)+1;
      g.fillStyle=color("--muted");
      g.fillText([healthNames[status],flags,rank&&enabled.has("rank")?"#"+rank:""].filter(Boolean).join(" · "),left+19,y+32,edge*2-24);
      const metric=overlayData[node.id]||{};
      const show=value=>value==null?"N/A":number(value);
      const content={cpu:()=> "CPU "+show(metric.cpu?.value),mem:()=> "RAM "+show(metric.mem?.value),
        latency:()=> "p50 "+show(metric["latency-50"]?.value)+" · p90 "+show(metric["latency-90"]?.value),
        error:()=> "Error "+show(metric.error?.value),anomaly:()=> "Anomaly "+show(latest.get(node.id)?.anomaly)};
      extra.forEach((key,i)=>g.fillText(content[key](),left+8,y+44+i*12,edge*2-16));
      hits.push({id:node.id,x,y,bottom:cardBottom});
    }
  }
  function inspect() {
    const node=lookup.get(nodeSelect.value), target=by("sysNodeInfo");
    target.replaceChildren();
    by("sysTelemetry").disabled=!node;
    by("sysTrace").disabled=!node||!node.signals?.traces||!scope.telemetry.includes("Traces");
    by("sysRca").disabled=!scope.benchmark_target;
    if(!node)return;
    const predicted=latest.get(node.id);
    const at=(mode.value==="temporal"?scope.frames[Number(clock.value)]:scope.frames.at(-1))?.window_end??scope.end;
    const connected=scope.edges.filter(edge=>(edge.source===node.id||edge.target===node.id)&&
       (mode.value!=="temporal"||(edge.start!=null&&edge.start<=at&&(edge.end==null||edge.end>=at))));
    const dependencies=connected.filter(e=>["CALLS","DEPENDS_ON"].includes(e.type));
    const signals=observedSignals(node,at);
    const g0=scope.model_provenance?.gnn0;
    const rank=frame.findIndex(row=>row.service===node.id)+1;
    const health=item("div","");
    health.className="node-health-banner"+(node.health_status==="alert"?" alert":"");
    health.setAttribute("role",node.health_status==="alert"?"alert":"status");
    health.append(item("strong",healthNames[node.health_status]),
      item("span",predicted?"Anomaly score "+number(predicted.anomaly):"Chưa có anomaly score ở mốc này"));
    target.append(item("h3",node.name),health,item("p","Loại gốc · "+(node.original_entity_type||"Unavailable")),
      item("p","Nhóm hiển thị · "+layers[node.display_category]+" · "+node.display_category_source),
      item("p","Entity ID · "+node.id),item("p","Loại có bằng chứng · "+(node.authoritative_type||"Chưa xác định")),
      item("p",node.classification),
      item("p","Phụ thuộc vào "+number(dependencies.filter(e=>e.target===node.id).length)+" · phụ thuộc ra "+number(dependencies.filter(e=>e.source===node.id).length)),
      item("p",dependencies.length?"":"Dependency unknown · chưa có cạnh phụ thuộc ở phạm vi này."),
      item("p",predicted?"Anomaly score "+number(predicted.anomaly)+" · "+(predicted.alert?"Cảnh báo mô hình":"Dưới ngưỡng ở mốc quan sát"):"Thiếu bằng chứng chấm bất thường ở mốc này."),
      item("p",predicted?"Dự đoán GNN0: "+predicted.entity_prediction+" · confidence "+number(predicted.confidence):"Chưa có dự đoán GNN0."),
      item("p",rank?"GNN2 · hạng "+rank+" · điểm "+number(predicted.rank_score):"Chưa có hạng GNN2."),
      item("p",node.evidence||"—"),item("code",node.sha||"—"));
    const related=callReachability(node.id,at);
    const impact=item("section","");
    impact.className="node-impact";
    impact.append(item("h4","Node liên quan theo root ranking"),
      item("p","GNN2 score dùng để xếp thứ tự, không phải xác suất hay kết luận nguyên nhân. Các đường CALLS chỉ biểu thị khả năng ảnh hưởng."));
    const addRelated=(label,rows)=>{
      const group=item("div","");
      group.className="node-impact-group";
      group.append(item("strong",label));
      const list=item("div","");
      list.className="node-impact-list";
      if(!rows.length)list.append(item("p","Không có đường CALLS có bằng chứng trong phạm vi/mốc này."));
      for(const row of rows){
        const rank=frame.findIndex(candidate=>candidate.service===row.id)+1;
        const parts=[row.node.name,`${number(row.distance)} hop`,healthNames[row.node.health_status]];
        if(rank)parts.push("GNN2 #"+rank);
        if(row.prediction?.rank_score!=null)parts.push("điểm "+number(row.prediction.rank_score));
        const button=item("button",parts.join(" · "));
        button.onclick=()=>selectNode(row.id);
        list.append(button);
      }
      group.append(list);
      impact.append(group);
    };
    addRelated("Dịch vụ gọi node này · có thể bị ảnh hưởng",related.callers);
    addRelated("Node mà dịch vụ này gọi · phụ thuộc downstream",related.dependencies);
    target.append(impact);
    if(predicted&&g0){
      const origin=item("details","");origin.append(item("summary","Provenance mô hình replay"),
        item("p",g0.checkpoint+" · "+g0.policy),item("code",g0.sha256),
        item("p","GNN1"),item("code",scope.model_provenance.alert),
        item("p","GNN2"),item("code",scope.model_provenance.rank));
      target.append(origin);
    }
    if(node.reference){
      const hint=item("p",node.reference.description+" Chỉ dùng tham chiếu kiến trúc.");
      const link=item("a","Manifest Online Boutique");link.href=node.reference.source;link.target="_blank";link.rel="noopener";
      hint.append(document.createTextNode(" "),link);target.append(hint);
    }
    const overlay=item("div","");overlay.className="node-telemetry-overlay";
    overlay.append(item("p",["metrics","logs","traces","metadata"].map(key=>key+": "+
      (node.telemetry_availability[key]?"có dữ liệu":"chưa có")).join(" · ")));
    const last=signals.map(([,signal])=>signal.last).filter(stamp=>at==null||stamp<=at);
    if(last.length)overlay.append(item("p","Mốc quan sát gần nhất có bằng chứng · "+date(Math.max(...last))));
    target.append(overlay);
    const sequence=++inspectorSequence;
    if(signals.some(([key])=>key==="metrics")){
      read("/api/system/telemetry?"+params({node:node.id,signal:"metric",limit:1,end:at??9999999999})).then(report=>{
        if(sequence!==inspectorSequence)return;
        const sample=report.rows.at(-1);
        if(!sample)return;
        const fields=[["cpu","CPU"],["mem","RAM"],["error","Error (nguồn)"],["latency-50","Latency p50"],["latency-90","Latency p90"]];
        const values=fields.filter(([key])=>sample.values[key]!=null).map(([key,label])=>label+" "+number(sample.values[key]));
        overlay.append(item("p","Mẫu metric · "+date(sample.time)+(values.length?" · "+values.join(" · "):"")));
      }).catch(()=>{if(sequence===inspectorSequence)overlay.append(item("p","Chưa đọc được mẫu metric."));});
    }
    if(connected.length){
      const evidence=item("details","");evidence.append(item("summary","Bằng chứng quan hệ"));
      for(const edge of connected){
        const otherId=edge.source===node.id?edge.target:edge.source;
        const other=lookup.get(otherId)||enrichment?.runtime?.nodes.find(row=>row.id===otherId);
        evidence.append(item("p",(edge.kind==="declared"?"Khai báo":"Quan sát")+" · "+edge.type+" · "+
          (other?.name||otherId)+" · "+edge.evidence),
          item("p",date(edge.start)+" → "+date(mode.value==="temporal"?null:edge.last??edge.end)),item("code",edge.sha||"—"));
      }
      target.append(evidence);
    }
    const candidates=enrichment?.identity?.find(row=>row.runtime_id===node.id)?.reference_candidates||[];
    if(candidates.length)target.append(item("p","Định danh tham chiếu chưa xác minh: "+candidates.join(" · ")));
    const intel=by("sysIntel");
    const top=frame.slice(0,3);
    intel.replaceChildren(item("p",top.length?"Ứng viên từ ranking replay V2.2 · điểm dùng để ưu tiên, không phải xác suất":"Chưa có xếp hạng trong phạm vi."),
      ...top.map(row=>{
        const b=item("button",row.service+" · "+number(row.rank_score));b.onclick=()=>selectNode(row.service);return b;
      }),item("p","Điểm ranking dùng để sắp thứ tự. Đường CALLS mô tả ảnh hưởng tiềm năng."));
  }
  function selectEdge(edge) {
    selectedEdge=edge;
    draw();
    detail("Chi tiết cạnh","Cạnh được chọn trên bản đồ. Quan hệ không mặc nhiên chứng minh quan hệ nhân quả.");
    const source=lookup.get(edge.source),target=lookup.get(edge.target);
    const evidence=edge.evidence||edge.evidence_ids?.join(", ")||"—";
    const fields=[
      ["Từ",source?.name||edge.source],["Đến",target?.name||edge.target],
      ["Loại quan hệ",edge.type||"—"],["Nguồn → đích",`${edge.source} → ${edge.target}`],
      ["Phân loại",edge.kind==="declared"?"Khai báo":"Quan sát / chưa phân loại"],
      ["Bằng chứng",evidence],["Bắt đầu",date(edge.start)],
      ["Kết thúc",date(edge.end)],["SHA-256",edge.sha||"—"],
    ];
    const container=item("dl","");container.className="edge-detail-grid";
    for(const [label,value] of fields)container.append(item("dt",label),item("dd",String(value)));
    by("sysDetailTable").append(container);
  }
  function edgeDistance(x,y,hit) {
    if(hit.circle)return Math.abs(Math.hypot(x-hit.circle.x,y-hit.circle.y)-hit.circle.radius);
    const dx=hit.x2-hit.x1,dy=hit.y2-hit.y1;
    const lengthSquared=dx*dx+dy*dy;
    const ratio=lengthSquared?Math.max(0,Math.min(1,((x-hit.x1)*dx+(y-hit.y1)*dy)/lengthSquared)):0;
    return Math.hypot(x-(hit.x1+ratio*dx),y-(hit.y1+ratio*dy));
  }
  function edgeAt(x,y) {
    let closest=null,distance=8;
    for(const hit of edgeHits){
      const candidate=edgeDistance(x,y,hit);
      if(candidate<distance){closest=hit.edge;distance=candidate;}
    }
    return closest;
  }
  function selectNode(id) {
    nodeSelect.value=id;
    offset=0;traceId="";
    draw();inspect();setLink();
    if(view==="telemetry")showTelemetry();
  }
  async function showTelemetry() {
    const current=++telemetryRequest, node=lookup.get(nodeSelect.value);
    detail("Telemetry Explorer","Chọn thực thể trong Inspector để xem các quan sát có sẵn.");
    if(!node)return;
    const tools=by("sysDetailTools"), tabs=item("div","");
    tabs.className="row";
    for(const name of ["Metrics","Logs","Traces","Metadata"]){
      const b=item("button",name);b.setAttribute("aria-pressed",String(tab===name));
      b.onclick=()=>{tab=name;offset=0;traceId="";showTelemetry();};
      tabs.append(b);
    }
    tools.append(tabs);
    const search=item("input","");
    search.type="search";search.setAttribute("aria-label","Lọc bằng chứng");
    search.placeholder=tab==="Traces"?"Trace ID":"Lọc bằng chứng";
    tools.append(search);
    const title=by("sysDetailTitle"), note=by("sysDetailNote");
    title.textContent=node.name+" · "+tab;
    if(tab==="Metadata"){
      table("sysDetailTable",["Định danh","Loại","Evidence","SHA-256"],[[node.id,node.type,node.evidence,node.sha]]);
      return;
    }
    if(tab==="Traces"){
      search.value=traceId;
      search.onchange=()=>{traceId=search.value.trim();showTelemetry();};
      try{
        const end=scope.frames[Number(clock.value)]?.window_end??scope.end??0;
        const response=await read("/api/system/traces?"+params({node:node.id,trace:traceId,until:end}));
        if(current!==telemetryRequest||view!=="telemetry")return;
        note.textContent=response.rows.length?"Quan sát tới "+date(end)+" · tối đa 80 dòng · SHA-256 "+response.sha:
          "Chưa có trace phù hợp trong phạm vi quan sát.";
        if(traceId)table("sysDetailTable",["Span","Parent","Service","Operation","Thời lượng (µs)","Mã trạng thái"],
          response.rows.map(r=>[r.spanID,r.parentSpanID||"—",r.serviceName,r.operationName||"—",number(r.duration),r.statusCode??"—"]));
        else table("sysDetailTable",["Trace","Mốc span","Số span của dịch vụ"],response.rows.map(r=>{
          const b=item("button",r.traceID);b.onclick=()=>{traceId=r.traceID;showTelemetry();};
          return [b,date(r.startTime_max/1e6),number(r.spanID_count)];
        }));
      }catch(error){if(current===telemetryRequest)note.textContent=error.message;}
      return;
    }
    for(const [label,value,update] of [["Từ thời điểm",timeStart,v=>{timeStart=v;}],["Đến thời điểm",timeEnd,v=>{timeEnd=v;}]]){
      const field=item("label",label), input=item("input","");
      input.type="datetime-local";input.value=value;
      input.onchange=()=>{update(input.value);offset=0;showTelemetry();};
      field.append(input);tools.append(field);
    }
    try{
      const visibleEnd=scope.frames[Number(clock.value)]?.window_end??scope.end??9999999999;
      const from=timeStart?Math.floor(Date.parse(timeStart)/1000):0;
      const to=timeEnd?Math.min(visibleEnd,Math.floor(Date.parse(timeEnd)/1000)):visibleEnd;
      if(from>to){note.textContent="Khoảng thời gian không chứa quan sát ở mốc đang chọn.";return;}
      const result=await read("/api/system/telemetry?"+params({node:node.id,offset,signal:tab==="Metrics"?"metric":"log",
        start:from,end:to}));
      if(current!==telemetryRequest||view!=="telemetry")return;
      note.textContent=result.rows.length?`${number(offset+1)}–${number(offset+result.rows.length)} / ${number(result.total)} quan sát`:
        "Chưa có tín hiệu này trong phạm vi của thực thể.";
      for(const [caption,delta] of [["Trang trước",-120],["Trang sau",120]]){
        const b=item("button",caption);b.disabled=offset+delta<0||offset+delta>=result.total;
        b.onclick=()=>{offset+=delta;showTelemetry();};
        tabs.append(b);
      }
      const fields=[...new Set(result.rows.flatMap(row=>Object.keys(row.values)))].slice(0,10);
      if(result.rows.length){
        table("sysDetailTable",["Mốc","Tín hiệu",...fields,"Bằng chứng"],
          result.rows.slice(-90).reverse().map(row=>[date(row.time),row.signal,...fields.map(field=>number(row.values[field])),
            row.payload?String(row.payload).slice(0,300):row.locator||"—"]));
        drawTrends(result.rows,fields);
      }
      search.oninput=()=>{
        const query=search.value.toLowerCase();
        for(const row of by("sysDetailTable").querySelectorAll("tbody tr"))row.hidden=!row.textContent.toLowerCase().includes(query);
      };
    }catch(error){
      if(current===telemetryRequest&&view==="telemetry")detail("Telemetry Explorer",error.message);
    }
  }
  function drawTrends(rows,fields){
    const wrap=item("div","");
    wrap.className="sys-trends";
    const css=getComputedStyle(document.body);
    for(const field of fields.slice(0,6)){
      const actual=rows.map(row=>[row.time,row.values[field]]).filter(([time,value])=>Number.isFinite(time)&&Number.isFinite(value));
      if(actual.length<2)continue;
      const min=Math.min(...actual.map(row=>row[1])), max=Math.max(...actual.map(row=>row[1]));
      const first=actual[0][0],last=actual.at(-1)[0];
      const card=item("figure","");
      const plot=item("canvas","");
      plot.width=360;plot.height=82;plot.setAttribute("role","img");
      plot.setAttribute("aria-label","Chuỗi quan sát "+field);
      const ctx=plot.getContext("2d");
      ctx.lineWidth=1.5;
      ctx.strokeStyle=ctx.fillStyle=css.getPropertyValue("--accent").trim();
      let wasObserved=false;
      for(const row of rows){
        const value=row.values[field];
        if(!Number.isFinite(value)||!Number.isFinite(row.time)){wasObserved=false;continue;}
        const x=5+350*(row.time-first)/Math.max(1,last-first),y=76-70*(value-min)/Math.max(1e-9,max-min);
        if(wasObserved){ctx.lineTo(x,y);ctx.stroke();}
        else ctx.fillRect(x-1,y-1,2,2);
        ctx.beginPath();ctx.moveTo(x,y);wasObserved=true;
      }
      card.append(item("figcaption",field+" · gần nhất "+number(actual.at(-1)[1])),plot,
        item("small","Khoảng quan sát "+number(min)+" → "+number(max)));
      wrap.append(card);
    }
    if(wrap.children.length)by("sysDetailTable").prepend(wrap);
  }
  function updateView() {
    timeFrame();
    by("sysMap").hidden=["incidents","sources","settings"].includes(view);
    by("sysStats").hidden=by("sysMap").hidden||view==="topology";
    by("sysDetails").hidden=true;
    if(view==="incidents"){
      detail("Incident Center","Các incident Validation của RE1. Severity vận hành chưa được xác minh.");
      const search=item("input","");
      search.type="search";search.placeholder="Lọc incident hoặc ứng viên";search.setAttribute("aria-label","Tìm incident");
      const filter=item("select","");filter.setAttribute("aria-label","Trạng thái phát hiện");
      options(filter,[["all","Mọi trạng thái"],["found","Có cảnh báo"],["missed","Chưa phát hiện"]]);
      const order=item("select","");order.setAttribute("aria-label","Sắp xếp incident");
      options(order,[["new","Mới nhất theo khởi phát"],["old","Cũ nhất theo khởi phát"]]);
      const comparison=item("p","Chọn tối đa hai ca để đối chiếu.");
      const selected=new Set();
      const render=()=>{
        const rows=catalog.incidents.filter(row=>
          (filter.value==="all"||(filter.value==="found")===(row.alarm!=null))&&
          (row.id+" "+(row.candidate||"")).toLowerCase().includes(search.value.toLowerCase()));
        rows.sort((a,b)=>((b.onset??0)-(a.onset??0))*(order.value==="new"?1:-1));
        table("sysDetailTable",["So sánh","Incident","Ứng dụng","Khởi phát","Cảnh báo đầu","Root candidate","Mở"],rows.map(row=>{
        const check=item("input","");
        check.type="checkbox";check.checked=selected.has(row.id);check.setAttribute("aria-label","So sánh "+short(row.id));
        check.onchange=()=>{
          if(!check.checked)selected.delete(row.id);
          else if(selected.size<2)selected.add(row.id);
          else check.checked=false;
          const pair=catalog.incidents.filter(r=>selected.has(r.id));
          comparison.textContent=pair.length?pair.map(r=>`${short(r.id)} · ${r.alarm==null?"Chưa phát hiện":number(r.alarm-r.onset)+" giây đến cảnh báo"} · ${r.candidate?short(r.candidate):"—"}`).join(" | "):"Chọn tối đa hai ca để đối chiếu.";
        };
        const open=item("button","Mở");
        open.onclick=()=>{
          if(![...by("incident").options].some(o=>o.value===row.id))return;
          by("incident").value=row.id;
          document.querySelector('nav button[data-view="workspace"]').click();
          by("incident").dispatchEvent(new Event("change"));
        };
        return [check,short(row.id),"Sock Shop",date(row.onset),date(row.alarm),row.candidate?short(row.candidate):"—",open];
        }));
      };
      search.oninput=filter.onchange=order.onchange=render;
      by("sysDetailTools").append(search,filter,order,comparison);
      render();
    }else if(view==="sources"){
      detail("Nguồn dữ liệu","Các phạm vi đọc từ artifact nội bộ. Telemetry trực tiếp chưa được kết nối.");
      table("sysDetailTable",["Phạm vi","Loại","Bắt đầu","Kết thúc"],catalog.scopes.map(row=>{
        const open=item("button",row.label);open.onclick=()=>{
          scopeSelect.value=row.id;
          document.querySelector('nav button[data-view="overview"]').click();
          loadScope(row.id);
        };
        return [open,row.kind==="capture"?"Capture lịch sử":"Khai báo",date(row.start),date(row.end)];
      }));
    }else if(view==="settings"){
      detail("Chế độ hoạt động","Giao diện, mật độ và trình chiếu có thể đổi từ thanh công cụ.");
      table("sysDetailTable",["Chế độ","Trạng thái"],[["Historical","Đang sử dụng"],["Replay","Cửa sổ capture có quan sát"],["Live","Chưa kết nối OpenTelemetry"]]);
    }else if(view==="applications"){
      detail("Ứng dụng và dịch vụ","Điểm GNN1/GNN2 thuộc cửa sổ quan sát gần nhất của capture được chọn.");
      table("sysDetailTable",["Dịch vụ","Điểm bất thường","Điểm xếp hạng"],scope.nodes.filter(row=>appLayers.has(row.layer)).map(row=>{
        const b=item("button",row.name);b.onclick=()=>selectNode(row.id);
        const p=latest.get(row.id);
        return [b,number(p?.anomaly),number(p?.rank_score)];
      }));
    }else if(view==="infrastructure"){
      detail("Tài nguyên hạ tầng","Phân loại dựa trên thực thể có evidence trong phạm vi đang chọn.");
      table("sysDetailTable",["Tên","Loại","Bằng chứng"],scope.nodes.filter(row=>infraLayers.has(row.layer)).map(row=>{
        const b=item("button",row.name);b.onclick=()=>selectNode(row.id);
        return [b,row.type,row.evidence];
      }));
    }else if(view==="telemetry")showTelemetry();
    draw();inspect();
  }
  function configureGraph(graph, node, preserveEdgeTypes=false) {
    activeGraph=graph;
    const metricNodes=graph.nodes.filter(row=>row.type==="MetricSeries");
    by("sysMetricSeriesLabel").hidden=!metricNodes.length;
    by("sysMetricSeriesCount").textContent=number(metricNodes.length)+" node";
    rawNodes=graph.nodes.filter(row=>by("sysMetricSeries").checked||row.type!=="MetricSeries");
    scope.edges=graph.edges;
    selectedEdge=null;
    timeFrame();
    options(nodeSelect,scope.nodes.map(row=>[row.id,row.name+" · "+row.type]));
    options(by("sysType"),[["","Tất cả"],...[...new Set(scope.nodes.map(row=>row.type))].sort().map(key=>[key,key])]);
    renderEdgeFilters(preserveEdgeTypes);
    options(by("sysLayer"),[["","Không thu gọn"],...Object.entries(layers).filter(([key])=>scope.nodes.some(row=>row.layer===key))]);
    if(lookup.has(node))nodeSelect.value=node;
  }
  async function showGraphLayer(){
    if(!scope||!baseGraph)return;
    const selected=by("sysGraphLayer").value, node=nodeSelect.value;
    const requestId=++referenceRequest;
    const status=by("sysEnrichmentStatus");
    by("sysReferenceLabel").hidden=selected==="runtime";
    let graph=enrichment?.runtime||baseGraph;
    if(selected!=="runtime"){
      status.textContent="Đang đọc kiến trúc tham chiếu…";
      const family=by("sysReference").value;
      try{
        const result=await read("/api/system/enrichment?"+params({family}));
        if(requestId!==referenceRequest)return;
        const declared=result.reference||result.declared;
        if(!declared){status.textContent="Chưa có manifest tham chiếu.";return;}
        graph=selected==="architecture"?declared:{
          nodes:[...graph.nodes,...declared.nodes],edges:[...graph.edges,...declared.edges]
        };
      }catch(error){if(requestId===referenceRequest)status.textContent=error.message;return;}
    }
    mode.value="global";
    status.textContent=selected==="runtime"?"Série metric xem trong Inspector.":"Kiến trúc tham chiếu · chưa xác minh liên kết với capture.";
    configureGraph(graph,node);
    updateView();
  }
  async function loadScope(id,node) {
    const current=++request;
    clearInterval(timer);timer=null;by("sysPlay").textContent="Phát";
    by("sysStatus").textContent="Đang đọc phạm vi…";
    try{
      const query=new URLSearchParams({scope:id});
      const [result,extra]=await Promise.all([read("/api/system/scope?"+query),read("/api/system/enrichment?"+query)]);
      if(current!==request)return;
      referenceRequest++;
      scope=result;
      baseGraph={nodes:result.nodes,edges:result.edges};
      enrichment=extra;
      by("sysGraphLayer").value="runtime";
      by("sysReferenceLabel").hidden=true;
      options(by("sysReference"),extra.alternatives.map(id=>[id,id]));
      const family=id.startsWith("re2ob_")?"online-boutique":id.startsWith("re2tt_")?"train-ticket":"sock-shop";
      if(extra.alternatives.includes(family))by("sysReference").value=family;
      by("sysEnrichmentStatus").textContent=extra.runtime?"Série metric xem trong Inspector.":"";
      overlayKey="";overlayData={};overlaySequence++;
      offset=0;traceId="";timeStart="";timeEnd="";
      clock.max=Math.max(0,scope.frames.length-1);clock.value=clock.max;
      if(restore?.scope===id&&restore.observed!=null)clock.value=restore.observed;
      configureGraph(extra.runtime||baseGraph,node);
      by("sysStatus").textContent="";
      timeFrame();updateStats();updateView();
      if(systemViews.has(view)&&!by("system").hidden)setLink();
    }catch(error){if(current===request)by("sysStatus").textContent=error.message;}
  }
  window.addEventListener("logrca-view",event=>{
    clearInterval(timer);timer=null;by("sysPlay").textContent="Phát";
    if(!systemViews.has(event.detail))return;
    view=event.detail;
    if(!scope)return;
    if(view==="replay"&&by("sysGraphLayer").value!=="runtime"){
      by("sysGraphLayer").value="runtime";
      by("sysReferenceLabel").hidden=true;
      configureGraph(enrichment?.runtime||baseGraph,nodeSelect.value);
    }
    mode.value=modes[view]||"global";
    updateView();
  });
  window.addEventListener("logrca-restore-scope",event=>{
    restore=event.detail;
    if(!catalog||!catalog.scopes.some(row=>row.id===restore.scope))return;
    if(restore.scope===scopeSelect.value&&lookup.has(restore.node)){
      if(restore.observed!=null)clock.value=restore.observed;
      selectNode(restore.node);
    }
    else {scopeSelect.value=restore.scope;loadScope(restore.scope,restore.node);}
  });
  scopeSelect.onchange=()=>loadScope(scopeSelect.value);
  nodeSelect.onchange=()=>selectNode(nodeSelect.value);
  mode.onchange=()=>{draw();inspect();};
  by("sysSearch").oninput=draw;
  by("sysLayout").onchange=()=>{
    graphLayout=by("sysLayout").value;
    hoveredNodeId=null;
    draw();
  };
  by("sysMetricSeries").onchange=()=>{
    if(!activeGraph)return;
    configureGraph(activeGraph,nodeSelect.value,true);
    updateView();
  };
  clock.oninput=()=>{draw();inspect();setLink();};
  function step(delta){
    clock.value=Math.min(Number(clock.max),Math.max(0,Number(clock.value)+delta));
    clock.oninput();
  }
  by("sysPrev").onclick=()=>step(-1);
  by("sysNext").onclick=()=>step(1);
  by("sysSpeed").onchange=()=>{if(timer){by("sysPlay").click();by("sysPlay").click();}};
  by("sysPlay").onclick=()=>{
    if(timer){clearInterval(timer);timer=null;by("sysPlay").textContent="Phát";return;}
    if(Number(clock.value)>=Number(clock.max))clock.value=0;
    by("sysPlay").textContent="Dừng";
    timer=setInterval(()=>{
      if(Number(clock.value)>=Number(clock.max)){by("sysPlay").click();return;}
      step(1);
    },600/Number(by("sysSpeed").value));
  };
  by("sysTelemetry").onclick=()=>{tab="Metrics";document.querySelector('nav button[data-view="telemetry"]').click();};
  by("sysTrace").onclick=()=>{tab="Traces";traceId="";document.querySelector('nav button[data-view="telemetry"]').click();};
  by("sysRca").onclick=()=>{
    const capture=scopeSelect.value;
    document.querySelector('nav button[data-view="workspace"]').click();
    const replay=by("v22Pilot");
    replay.open=true;
    const selector=replay.querySelector("select");
    const apply=()=>{
      if(![...selector.options].some(option=>option.value===capture))return;
      selector.value=capture;selector.dispatchEvent(new Event("change"));watcher.disconnect();
    };
    const watcher=new MutationObserver(apply);
    watcher.observe(selector,{childList:true});apply();
    setTimeout(()=>watcher.disconnect(),8000);
    replay.scrollIntoView();
  };
  by("sysInspectorToggle").onclick=()=>{
    const inspector=by("sysInspector");
    inspector.hidden=!inspector.hidden;
    by("sysMap").classList.toggle("inspector-closed",inspector.hidden);
    by("sysInspectorToggle").setAttribute("aria-expanded",String(!inspector.hidden));draw();
  };
  by("sysFull").onclick=async()=>{
    try{
      if(document.fullscreenElement)await document.exitFullscreen();
      else await by("sysMap").requestFullscreen();
    }catch(error){by("sysStatus").textContent=error.message;}
  };
  by("sysCommand").onclick=()=>{
    document.querySelector('nav button[data-view="topology"]').click();
    by("present").click();
  };
  by("sysMinus").onclick=()=>{zoom=Math.max(.75,zoom-.2);draw();};
  by("sysPlus").onclick=()=>{zoom=Math.min(2,zoom+.2);draw();};
  by("sysFit").onclick=()=>{zoom=1;sphereRotation={x:-0.18,y:0.32};scroller.scrollTo(0,0);draw();};
  for(const id of ["sysType","sysLayer"])by(id).onchange=draw;
  by("sysOverlays").onchange=draw;
  by("sysGraphLayer").onchange=by("sysReference").onchange=showGraphLayer;
  by("sysFocus").onclick=()=>{
    const node=hits.find(hit=>hit.id===nodeSelect.value);
    if(node)scroller.scrollTo(Math.max(0,node.x-scroller.clientWidth/2),Math.max(0,node.y-scroller.clientHeight/2));
  };
  by("sysReset").onclick=()=>{
    by("sysType").value=by("sysLayer").value=by("sysSearch").value="";
    renderEdgeFilters();
    by("sysFit").click();
  };
  function nodeAt(x,y) {
    for(let index=hits.length-1;index>=0;index--){
      const hit=hits[index];
      if(hit.radius!=null){
        if(Math.hypot(hit.x-x,hit.y-y)<=hit.radius)return hit.id;
      }else if(Math.abs(hit.x-x)<70&&y>=hit.y-17&&y<=hit.y+hit.bottom)return hit.id;
    }
    return null;
  }
  graphCanvas.onpointerdown=e=>{
    drag={x:e.clientX,y:e.clientY,left:scroller.scrollLeft,top:scroller.scrollTop,moved:false,
      rotationX:sphereRotation.x,rotationY:sphereRotation.y,layout:graphLayout};
    graphCanvas.setPointerCapture(e.pointerId);
  };
  graphCanvas.onpointermove=e=>{
    if(!drag){
      if(graphLayout!=="sphere")return;
      const rect=graphCanvas.getBoundingClientRect();
      const hovered=nodeAt(e.clientX-rect.left,e.clientY-rect.top);
      if(hovered!==hoveredNodeId){hoveredNodeId=hovered;draw();}
      return;
    }
    if(Math.abs(e.clientX-drag.x)+Math.abs(e.clientY-drag.y)>5)drag.moved=true;
    if(drag.moved&&drag.layout==="sphere"){
      sphereRotation.x=Math.max(-Math.PI/2,Math.min(Math.PI/2,drag.rotationX+(e.clientY-drag.y)*.008));
      sphereRotation.y=drag.rotationY+(e.clientX-drag.x)*.008;
      draw();
    }else if(drag.moved)scroller.scrollTo(drag.left+drag.x-e.clientX,drag.top+drag.y-e.clientY);
  };
  graphCanvas.onpointerup=e=>{
    if(drag&&!drag.moved){
      const rect=graphCanvas.getBoundingClientRect();
      const x=e.clientX-rect.left,y=e.clientY-rect.top;
      const id=nodeAt(x,y);
      if(id)selectNode(id);
      else{
        const edge=edgeAt(x,y);
        if(edge)selectEdge(edge);
      }
    }
    drag=null;
  };
  graphCanvas.onpointercancel=()=>{drag=null;};
  new ResizeObserver(draw).observe(scroller);
  new MutationObserver(draw).observe(document.documentElement,{attributes:true,attributeFilter:["data-theme"]});
  window.addEventListener("logrca-view",async event=>{
    if(!["models","research","pipeline"].includes(event.detail)||by("sysRobust-"+event.detail))return;
    try{
      const results=await read("/api/v23/robustness");
      if(!results.cases||by("sysRobust-"+event.detail))return;
      const box=item("details","");box.className="panel";box.id="sysRobust-"+event.detail;
      box.append(item("summary","V2.3 · Chuyển miền RE1 → RE2"));
      const target=item("div","");target.id=box.id+"-table";box.append(target);
      by(event.detail).append(box);
      table(target.id,["Capture","Cấu hình","Cảnh báo trước tiêm","Cảnh báo sau tiêm","Trễ","Cạnh CALLS trong tensor"],
        Object.entries(results.cases).flatMap(([capture,record])=>["A","B","C","D","E"].map(key=>{
          const r=record[key];
          return [capture,key,`${r.pre.alert_windows}/${r.pre.windows}`,`${r.post.alert_windows}/${r.post.windows}`,number(r.delay_s),number(record.contract.calls)];
        })));
      box.append(item("p","A frozen V1 · B frozen V2.1 · C thay đổi tương đối · D chuẩn hóa theo dịch vụ · E tham chiếu theo capture. Tám cửa sổ đầu dùng làm tham chiếu có nhãn sức khỏe chưa xác minh."));
    }catch(error){console.warn(error);}
  });
  read("/api/system").then(result=>{
    catalog=result;
    options(scopeSelect,catalog.scopes.map(row=>[row.id,row.label]));
    const hash=new URLSearchParams(location.hash.slice(1));
    restore ||= {scope:hash.get("scope"),node:hash.get("entity"),observed:hash.get("observed")};
    const requested=restore?.scope||hash.get("scope");
    if(catalog.scopes.some(row=>row.id===requested))scopeSelect.value=requested;
    return loadScope(scopeSelect.value,restore?.node||hash.get("entity"));
  }).catch(error=>{by("sysStatus").textContent=error.message;});
})();
