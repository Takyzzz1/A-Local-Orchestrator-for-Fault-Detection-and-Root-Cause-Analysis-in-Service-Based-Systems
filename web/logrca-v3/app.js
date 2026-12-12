import { layeredGraph, upstreamPath } from './dkg-layout.js';
import { bindGraphControls } from './dkg-controls.js';
import { telemetryTimeline } from './workbench-timeline.js?v=event-level-1';
import { installEvidence } from './workbench-evidence.js?v=source-links-1';
import { DKG3D } from './dkg3d.js?v=m5';

const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)],esc=s=>String(s??'n/a').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));



const state={incident:null,dkg:null,analysis:null,view:'3d',selectedNode:null,selectedEdge:null,eventIndex:0,pathOnly:false,dragNode:null,positions:{},edgeFilters:null,trace:[],events:[],rawTrace:[],traceLogsOnly:false,focusNode:null,focusHops:0,rotation:-.62,pitch:-.34,scale:1};

let dkg3dRenderer=null,dkg3dFailed=false;

function setRelationFilter(type,on){if(!state.edgeFilters)state.edgeFilters=new Set((state.dkg?.edges||[]).map(edgeType));on?state.edgeFilters.add(type):state.edgeFilters.delete(type);renderGraph()}
window.__dkg3d={getCamera:()=>dkg3dRenderer?.getCamera()||null,getSelected:()=>state.selectedNode,nodeCount:()=>state.dkg?.nodes?.length||0,edgeCount:()=>state.dkg?.edges?.length||0,graphData:()=>state.dkg?JSON.parse(JSON.stringify(state.dkg)):null,rendererStats:()=>dkg3dRenderer?{positions:[...dkg3dRenderer.positions].map(([id,p])=>[id,p.toArray()]),instances:dkg3dRenderer.nodeMesh.count,visibleEdges:dkg3dRenderer.visibleEdgeIds.size,lineVertices:dkg3dRenderer.requestedEdges.geometry.attributes.position?.count||0,canvas:[dkg3dRenderer.canvas.width,dkg3dRenderer.canvas.height],camera:dkg3dRenderer.getCamera()}:null,flyTo:id=>dkg3dRenderer?.flyTo(id)||false,getNodeScreenPosition:id=>dkg3dRenderer?.getNodeScreenPosition(id)||null,setFilter:(rel,on)=>setRelationFilter(String(rel).toUpperCase(),Boolean(on))};

function ensureDkg3d(){if(dkg3dRenderer||dkg3dFailed)return dkg3dRenderer;try{dkg3dRenderer=new DKG3D($('#graph3d'),{onSelectNode:id=>{state.selectedNode=id;state.selectedEdge=null;state.focusNode=null;state.focusHops=0;setNodeDetail(id);renderGraph()},onSelectEdge:edge=>{state.selectedEdge=edge.id;state.selectedNode=null;$('#nodeDetail').innerHTML=`<b>${esc(edge.protocol||edge.rel)} | ${esc(edge.provenance||'observed')}</b><span>${esc(edge.src)} → ${esc(edge.dst)}</span>${evidenceDetails(edge)}`;renderGraph()},onClear:()=>{state.selectedNode=null;state.selectedEdge=null;state.focusNode=null;state.focusHops=0;$('#nodeDetail').innerHTML='<b>Node / edge details</b><span>Select a graph element or event row.</span>';renderGraph()},onFocusNode:(id,hops)=>{state.selectedNode=id;state.focusNode=id;state.focusHops=hops;setNodeDetail(id);renderGraph()},onLayoutChange:mode=>{const b=$('#graphLayoutToggle');b.setAttribute('aria-pressed',String(mode==='force'));b.textContent=mode==='force'?'Bố cục lực: bật':'Bố cục lực: tắt';renderGraph()},onReset:()=>{state.selectedNode=null;state.selectedEdge=null;state.focusNode=null;state.focusHops=0;renderGraph()},onFallback:()=>{dkg3dFailed=true;setGraphView('2d')}});return dkg3dRenderer}catch(error){dkg3dFailed=true;$('#graph3dStatus').textContent=`WebGL không khả dụng; đang chuyển sang 2D. ${error.message||error}`;$('#graph3dStatus').hidden=false;$('#graph3d').hidden=true;$('#graph2d').hidden=false;$$('[data-graph-view]').forEach(x=>x.classList.toggle('active',x.dataset.graphView==='2d'));state.view='2d';return null}}



const text={vi:{monitor:'GIÁM SÁT',analysis:'PHÂN TÍCH',overview:'Tổng quan',topology:'Sơ đồ topology',infrastructure:'Hạ tầng',applications:'Ứng dụng',telemetry:'Telemetry',incidents:'Sự cố',workspace:'Điều tra nguyên nhân',impact:'Phân tích ảnh hưởng',replay:'Phát lại',reports:'Báo cáo',models:'Mô hình & đánh giá',research:'Nghiên cứu',inputTitle:'Nhập dữ liệu sự cố',sampleFamily:'Incident family',sampleId:'Incident',useSample:'Dùng mẫu',paste:'Dán log, trace hoặc metric',parseButton:'Phân tích dữ liệu',reset:'Reset'},en:{monitor:'MONITORING',analysis:'ANALYSIS',overview:'Overview',topology:'Topology',infrastructure:'Infrastructure',applications:'Applications',telemetry:'Telemetry',incidents:'Incidents',workspace:'Root cause workspace',impact:'Impact analysis',replay:'Replay',reports:'Reports',models:'Models & evaluation',research:'Research',inputTitle:'Incident input',sampleFamily:'Incident family',sampleId:'Incident',useSample:'Load sample',paste:'Paste log, trace, or metric data',parseButton:'Parse input',reset:'Reset'}};



function applyStaticLocale(lang){if(lang!=='vi')return;const t={'.language':'Ng\u00f4n ng\u1eef','#runtimeState':'\u0110ang ki\u1ec3m tra runtime c\u1ee5c b\u1ed9','.hero p':'D\u00e1n logs, traces ho\u1eb7c metrics, ho\u1eb7c n\u1ea1p incident development \u0111\u00e3 x\u00e1c minh. Raw input ch\u1ec9 \u0111\u01b0\u1ee3c gi\u1eef trong b\u1ed9 nh\u1edb.','#confidenceBanner b':'Ph\u1ea1m vi v\u00e0 \u0111\u1ed9 tin c\u1eady','.graph-panel h3':'Incident knowledge graph','.assistant-panel h3':'\u0110i\u1ec1u tra incident','#pathToggle':'\u0110\u01b0\u1eddng lan truy\u1ec1n','#exportPng':'Xu\u1ea5t PNG','#exportDkg':'Xu\u1ea5t DKG JSON','#runControl':'Ch\u1ea1y control','#timelineLabel':'K\u00e9o m\u1ed1c th\u1eddi gian \u0111\u1ec3 xem ti\u1ebfn tr\u00ecnh; node v\u00e0 relation ch\u1ec9 xu\u1ea5t hi\u1ec7n khi c\u00f3 evidence.','#timelinePlay':'Ph\u00e1t','#analyzeButton':'Ph\u00e2n t\u00edch incident','#sendChat':'G\u1eedi','#showTraceLogs':'D\u00f2ng log theo th\u1eddi gian','#exportRawTrace':'Xu\u1ea5t trace ngu\u1ed3n','#exportTrace':'Xu\u1ea5t LLM trace JSON','.playbook-note':'theo playbook, ch\u01b0a x\u00e1c minh b\u1eb1ng k\u1ebft qu\u1ea3, c\u1ea7n ng\u01b0\u1eddi x\u00e1c nh\u1eadn | T4 · playbook'};for(const [q,v] of Object.entries(t)){const e=document.querySelector(q);if(e){if(e.tagName==='LABEL')e.childNodes[0].nodeValue=v;else e.textContent=v}}const heads=$$('.event-table th');['Th\u1eddi gian / th\u1ee9 t\u1ef1','Service','Level','Type','Event'].forEach((x,i)=>heads[i]&&(heads[i].textContent=x));const labels=$$('.trace-filters label');if(labels[0])labels[0].childNodes[0].nodeValue='Service';if(labels[1])labels[1].childNodes[0].nodeValue='Trace ID';document.querySelector('#traceService option').textContent='T\u1ea5t c\u1ea3 services';document.querySelector('#sampleFamily option').textContent='Ch\u1ecdn nh\u00f3m incident'}
function setLang(lang){document.documentElement.lang=lang;$$('[data-i18n]').forEach(el=>{const k=el.dataset.i18n;if(text[lang][k])el.textContent=text[lang][k]});localStorage.setItem('logrca-lang',lang);applyStaticLocale(lang)}



function statusClass(s){return ['ok','abstain','degraded','missing_telemetry'].includes(s)?s:'degraded'}



async function api(path,body){const r=await fetch(path,{method:body?'POST':'GET',headers:body?{'Content-Type':'application/json'}:undefined,body:body?JSON.stringify(body):undefined,cache:'no-store'});if(!r.ok){let e;try{e=await r.json()}catch{}throw Error(e?.detail||`${r.status} ${r.statusText}`)}return r}



function updateInputStatus(status){$('#inputStatus').textContent=status;$('#inputStatus').className=`status ${statusClass(status)}`}



function renderSummary(incident,summary,format){$('#formatStatus').textContent=`Detected format: ${format.join(', ')||'unknown'}`;$('#incidentSummary').innerHTML=`<b>Incident summary :: ${esc(incident.incident_id)}</b><p>${summary.event_count??0} events | ${summary.service_count??0} services | ${esc(summary.time_range?.join(' to ')||'time unavailable')} | ${summary.dropped_count??0} dropped lines</p><p>tier: ${esc(incident.data_tier||incident.tier)} | label source: ${esc(incident.provenance?.label_source||'user')}</p>`;const warns=[...(summary.warnings||[]),...(incident.warnings||[])];$('#warningList').innerHTML=warns.map(w=>`<div class="warning">${esc(w)}</div>`).join('');$('#confidenceText').textContent=incident.cohort?'Sandbox history':'New telemetry ? in memory only'}



function renderEvents(){const rows=state.events;$('#eventRows').innerHTML=rows.length?rows.map((e,i)=>`<tr class="event-row ${i===state.eventIndex?'selected':''}" data-event-index="${i}"><td>${esc(e.ts||`#${i+1}`)}</td><td>${esc(e.service)}</td><td><span class="level ${esc(String(e.level).toLowerCase())}">${esc(e.level)}</span></td><td>${esc(e.type)}</td><td title="${esc(e.text)}">${esc(e.text)}</td></tr>`).join(''):'<tr><td colspan="5" class="muted">No events</td></tr>';$$('.event-row').forEach(row=>row.onclick=()=>{state.eventIndex=Number(row.dataset.eventIndex);const e=rows[state.eventIndex];const service=e.services?.length===1?e.services[0]:e.services?null:e.service;state.selectedNode=service;setNodeDetail(service);renderEvents();renderGraph()});$('#timelineRange').max=Math.max(0,rows.length-1);$('#timelineRange').value=Math.min(state.eventIndex,Math.max(0,rows.length-1));$('#timelineCount').textContent=rows.length?`${Math.min(state.eventIndex+1,rows.length)} / ${rows.length}`:'0 / 0';$('#timelineMoment').textContent=rows.length?`${rows[state.eventIndex]?.ts||`Event ${state.eventIndex+1}`} | ${rows[state.eventIndex]?.service||'unknown service'} | ${rows[state.eventIndex]?.type||'event'}`:(document.documentElement.lang==='vi'?'Snapshot không có bằng chứng có mốc thời gian.':'This snapshot has no timestamped evidence.');$('#timelineRange').disabled=!rows.length;$('#timelinePlay').disabled=rows.length<2;}



function loadIncident(incident,summary,format){stopPlayback();state.structuredTimeline=false;state.incident=incident;state.layered=null;state.graphBox=null;state.positions={};$('#graphSummary').textContent='';state.dkg=null;state.edgeFilters=null;state.focusNode=null;state.focusHops=0;state.events=incident.events||[];state.eventIndex=Math.max(0,state.events.length-1);state.selectedNode=null;state.analysis=null;state.trace=[];state.rawTrace=[];state.rotation=-.62;state.pitch=-.34;state.scale=1;$('#analyzeButton').disabled=false;$('#modeBanner').hidden=true;$('#toolMessages').innerHTML='<div class="empty-chat">Đã đọc sự kiện. Chọn Phân tích để kiểm tra đặc trưng.</div>';$('#chatAnswer').hidden=true;renderSummary(incident,summary||{},format||[]);renderEvents();fetchDkg(incident.incident_id);loadSystemTrace(incident.incident_id);updateInputStatus('ok')}
window.__logrcaLoadFixture=(incident,summary,format)=>loadIncident(incident,summary,format);



async function fetchDkg(id){try{const r=await api(`/api/incidents/${encodeURIComponent(id)}/dkg`),data=await r.json();if(state.incident?.incident_id!==id)return;state.dkg=data;renderGraph()}catch(e){if(state.incident?.incident_id!==id)return;state.dkg=null;$('#emptyGraph').hidden=false;$('#emptyGraph').textContent=e.message;renderGraph()}}



async function ingest(){const textVal=$('#pasteInput').value,files=[...$('#fileInput').files];if(!textVal.trim()&&!files.length){updateInputStatus('missing_telemetry');return}const payload={text:textVal.trim()?textVal:undefined,filename:'pasted.log',files:await Promise.all(files.map(async f=>({filename:f.name,content:await f.text()})))};try{updateInputStatus('degraded');const r=await api('/api/incidents',payload),data=await r.json();loadIncident(data.incident,data.summary,data.detected_format)}catch(e){updateInputStatus('abstain');$('#warningList').innerHTML=`<div class="warning">${esc(e.message)}</div>`}}



let sampleRows=[],defaultIncidentId=null;async function loadSamples(){try{const scope=$('#sampleScope').value,r=await api(`/api/replay/incidents?scope=${encodeURIComponent(scope)}`),data=await r.json();sampleRows=data.incidents;const families=[...new Set(sampleRows.map(x=>x.family))].sort();$('#sampleFamily').innerHTML='<option value="">Ch\u1ecdn nh\u00f3m incident</option>'+families.map(f=>`<option value="${esc(f)}">${esc(f)}</option>`).join('');$('#sampleFamily').onchange=renderSampleOptions;const def=sampleRows.find(x=>x.cohort==='v4'&&x.prediction_scope==='in-sample');defaultIncidentId=def?.incident_id||null;renderSampleOptions()}catch{$('#sampleFamily').innerHTML='<option>Fixtures unavailable</option>'}}



function renderSampleOptions(){const fam=$('#sampleFamily').value,rows=sampleRows.filter(x=>!fam||x.family===fam);$('#sampleId').innerHTML='<option value="">Ch\u1ecdn incident</option>'+rows.map(x=>`<option value="${esc(x.incident_id)}">${x.incident_id===defaultIncidentId?'m\u1eabu m\u1eb7c \u0111\u1ecbnh \u00b7 ':''}${esc(x.incident_id)} | ${esc(x.cohort)} | ${esc(x.data_tier)}</option>`).join('')}



async function useSample(id=$('#sampleId').value,isDefault=false){if(!id)return;try{updateInputStatus('degraded');const r=await api('/api/incidents/fixture',{id}),data=await r.json();loadIncident(data.incident,data.summary,data.detected_format);if(isDefault){$('#inputStatus').textContent='m\u1eabu m\u1eb7c \u0111\u1ecbnh \u00b7 development v4';$('#inputStatus').className='status ok'}}catch(e){updateInputStatus('abstain');$('#warningList').innerHTML=`<div class="warning">${esc(e.message)}</div>`}}



function layout2d(){const nodes=state.dkg?.nodes||[],W=900,H=520,byRole={candidate:nodes.filter(n=>n.role==='candidate'),relay:nodes.filter(n=>n.role==='relay'||!['candidate','downstream'].includes(n.role)),downstream:nodes.filter(n=>n.role==='downstream')},positions={};for(const [role,list] of Object.entries(byRole)){list.forEach((node,i)=>{const pos=state.positions[node.id];if(pos){positions[node.id]=pos;return}const x=role==='candidate'?150:role==='downstream'?730:450;const span=Math.min(370,H-100),y=list.length===1?H/2:75+i*span/Math.max(1,list.length-1);positions[node.id]={x,y}})}return positions}



function pathForGraph(edges=state.dkg?.edges??[]){
  const root=state.analysis?.tools?.find(x=>x.tool==='rank_root')?.result?.root_uid;
  return upstreamPath(edges,root);
}
function pathEdges(){return state.pathOnly?pathForGraph().edges:new Set();}




function graphScores(){const tools=state.analysis?.tools||[];const root=tools.find(x=>x.tool==='rank_root')?.result?.ranking||[],impact=tools.find(x=>x.tool==='predict_impact')?.result?.impact_per_node||[];return {root:new Set(state.dkg?.nodes?.some(n=>typeof n.t2Root==="boolean")?state.dkg.nodes.filter(n=>n.t2Root).map(n=>n.id):root.slice(0,1).map(x=>x.uid)),affected:new Set(impact.map(x=>x.uid)),rootRows:Object.fromEntries(root.map(x=>[x.uid,x.score])),impactRows:Object.fromEntries(impact.map(x=>[x.uid,x.score]))}}



function graphProgress(){const nodes=state.dkg?.nodes||[],events=state.events||[];if(state.frameDkg||!events.length)return {visible:new Set(nodes.map(n=>n.id)),current:new Set(),first:{}};
if(state.structuredTimeline){
  const first={},current=new Set(events[state.eventIndex]?.services??[]);
  for(const [i,event] of events.slice(0,state.eventIndex+1).entries()){
    for(const name of event.services)if(!Object.hasOwn(first,name))Object.defineProperty(first,name,{value:i,enumerable:true});
  }
  return {visible:new Set(nodes.filter(n=>Object.hasOwn(first,n.id)).map(n=>n.id)),current,first};
}const timeline=new Map((state.dkg?.timeline||[]).map(row=>[String(row.event_id),String(row.node)])),upto=Math.min(state.eventIndex,events.length-1),visible=new Set(),current=new Set(),first={};events.slice(0,upto+1).forEach((event,i)=>{const eventId=String(event.id||''),service=String(event.service||''),nodeId=timeline.get(eventId),hit=nodes.find(n=>n.id===nodeId||n.id===service||n.name===service);if(hit){visible.add(hit.id);if(first[hit.id]===undefined)first[hit.id]=i;if(i===upto)current.add(hit.id)}});return {visible,current,first}}



function edgeType(edge){return String(edge.protocol||edge.kind||edge.rel||'related').toUpperCase()}



function availableEdgesAtTime(){
  const {visible}=graphProgress();
  const observed=new Set(state.events.slice(0,state.eventIndex+1).map(e=>String(e.id||'')));
  return (state.dkg?.edges??[]).filter(e=>{
    const refs=(e.evidence??[]).map(x=>String(x.event_id));
    const seen=refs.length?refs.some(id=>observed.has(id)):visible.has(e.src)&&visible.has(e.dst);
    const available=e.firstSeen==null||e.firstSeen<=state.events[state.eventIndex]?.time;
    return seen&&available&&(!state.edgeFilters||state.edgeFilters.has(edgeType(e)));
  });
}

function edgeRowsAtTime(){
  const edges=availableEdgesAtTime(),focus=focusedNodes(edges);
  return focus?edges.filter(e=>focus.has(e.src)&&focus.has(e.dst)):edges;
}



function renderRelationFilters(){const edges=state.dkg?.edges||[],types=[...new Set(edges.map(edgeType))];if(state.edgeFilters===null)state.edgeFilters=new Set(types);for(const type of [...state.edgeFilters])if(!types.includes(type))state.edgeFilters.delete(type);$('#relationRows').innerHTML=types.length?types.map(type=>`<label class="relation-filter"><input type="checkbox" data-edge-type="${esc(type)}" ${state.edgeFilters.has(type)?'checked':''}><span class="relation-chip">${esc(type)}</span><small>${edges.filter(e=>edgeType(e)===type).length}</small></label>`).join(''):'<span>No relationship types in this evidence.</span>';$$('[data-edge-type]').forEach(input=>input.onchange=()=>{input.checked?state.edgeFilters.add(input.dataset.edgeType):state.edgeFilters.delete(input.dataset.edgeType);renderGraph()})}



function evidenceDetails(edge){const ids=new Set((edge.evidence||[]).map(x=>String(x.event_id))),events=state.events.filter(e=>ids.has(String(e.id)));const properties=events.flatMap(e=>Object.entries(e.attributes||{}).filter(([k])=>/http|url|method|status|request|response|\.path|\.route|\.scheme/i.test(k)).map(([k,v])=>[k,v]));const request={...(edge.request||{})},response={...(edge.response||{})};for(const [k,v] of properties){if(/method|url|target|route|request|\.path/i.test(k))request[k]=v;if(/status|response/i.test(k))response[k]=v}const rows=(obj,expected)=>Object.entries(obj).map(([k,v])=>`<div><b>${esc(k)}</b><span>${esc(typeof v==='string'?v:JSON.stringify(v))}</span></div>`).join('')||`<span>Not in telemetry. Missing fields: ${expected.join(', ')}.</span>`;return `<section class="http-detail"><b>Request (observed)</b>${rows(request,['method','URL/path','headers','body'])}<b>Response (observed)</b>${rows(response,['status code','headers','body','size'])}<b>Source evidence</b>${events.map(e=>`<div><span>${esc(e.raw_ref?.file||'source unavailable')}:${esc(e.raw_ref?.line??'?')} ? trace ${esc(e.trace_id||'not in telemetry')} ? span ${esc(e.span_id||'not in telemetry')}</span><button class="button ghost" data-open-system-trace="${esc(e.id)}">Open in trace</button><pre>${esc(e.text||JSON.stringify(e.attributes||{}))}</pre></div>`).join('')||'<span>Not in telemetry.</span>'}</section>`}




function renderGraph(){
  const nodes=state.dkg?.nodes??[],edges=state.dkg?.edges??[],svg=$('#graph2d');
  const stage=$('#graphStage');
  stage.dataset.empty=String(!nodes.length);
  $('#emptyGraph').hidden=nodes.length>0;
  if(!nodes.length){
    svg.replaceChildren();
    $('#relationCount').textContent='0 / 0 visible';
    updateFocusControls(0,0);
    $('#relationRows').replaceChildren();
    draw3d();
    return;
  }
  const {visible,current}=graphProgress();
  const pos=state.layered?.positions??layout2d();
  renderRelationFilters();
  const scores=graphScores(),focus=focusedNodes();
  const active=edgeRowsAtTime(),upstream=state.pathOnly?pathForGraph(active):null;
  const route=upstream?.nodes.size?upstream:null;
  const shown=nodes.filter(n=>visible.has(n.id)&&(!focus||focus.has(n.id)));
  const vi=document.documentElement.lang==='vi';
  const box=state.graphBox??[0,0,state.layered?.width??900,state.layered?.height??520];
  svg.setAttribute('viewBox',box.join(' '));
  svg.style.setProperty('--dkg-label',String(Math.max(12,Math.ceil(12/Math.min(
    (svg.clientWidth||620)/box[2],(svg.clientHeight||520)/box[3]))))+'px');
  $('#relationCount').textContent=`${active.length} / ${edges.length} visible`;
  updateFocusControls(shown.length,active.length);
  $('#pathToggle').setAttribute('aria-pressed',String(Boolean(route)));
  const marker='<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="context-stroke"/></marker></defs>';
  const isolated=state.layered?.isolatedY;
  const lane=isolated==null?'':`<text class="dkg-isolated" x="20" y="${isolated}">${vi?'Không có quan hệ gọi':'No call relationships'}</text>`;
  const radius=n=>11+Math.min(10,Math.sqrt(Math.max(0,n?.maxZ??0)));
  const byId=new Map(nodes.map(n=>[n.id,n]));
  svg.innerHTML=marker+lane+active.map(e=>{
    const p=pos[e.src],q=pos[e.dst];if(!p||!q)return '';
    const direction=q.x>=p.x?1:-1;
    const x=p.x+direction*radius(byId.get(e.src)),end=q.x-direction*(radius(byId.get(e.dst))+5);
    const bend=Math.max(18,Math.abs(end-x)*.38);
    const highlight=route?.edges.has(e.id);
    const style=state.frameDkg&&Number.isFinite(e.age)?`style="opacity:${1-e.age*.22};stroke-width:${1+Math.min(5,Math.log2(1+e.calls))};${e.error_rate>=.1?'stroke:#ef6464':''}"`:'';
    const detail=e.provenance==='documented'?' · Tài liệu, không quan sát':Number.isFinite(e.age)
      ?` · ${e.calls} lượt · p95 ${e.p95_ms.toFixed(1)} ms · lỗi ${(100*e.error_rate).toFixed(1)}%${e.age?' · khung trước':''}`:'';
    return `<path class="graph-edge ${highlight?'path-active':''} ${route&&!highlight?'path-muted':''} ${e.provenance==='inferred'||e.provenance==='documented'?'inferred':''}" ${style} data-edge="${esc(e.id)}" d="M ${x},${p.y} C ${x+bend*direction},${p.y} ${end-bend*direction},${q.y} ${end},${q.y}" marker-end="url(#arrow)"><title>${esc(edgeType(e))} | ${esc(e.src)} ${esc(e.dst)}${esc(detail)}</title></path>`;
  }).join('')+shown.map(n=>{
    const p=pos[n.id],r=radius(n);
    const candidate=n.t2Rank>0&&n.t2Rank<=3&&!n.t2Root;
    const label=n.t2Root?`${vi?'Gốc':'Root'} · ${Number(n.root_score).toLocaleString(vi?'vi-VN':'en-US',{style:'percent',maximumFractionDigits:1})}`:
      candidate&&n.t2Abstain?`${vi?'Ứng viên':'Candidate'} ${n.t2Rank}`:'';
    const onset=(n.early||route?.nodes.has(n.id))&&Number.isFinite(n.onset)?`+${n.onset} s`:'';
    const classes=['graph-node',candidate?'candidate':'',candidate&&n.t2Abstain?'abstained':'',current.size<nodes.length&&current.has(n.id)?'arriving':'',
      scores.root.has(n.id)?'root':'',scores.affected.has(n.id)?'affected':'',state.selectedNode===n.id?'selected':'',
      route&&!route.nodes.has(n.id)?'path-muted':'',state.pathPulse===n.id?'path-pulse':''].join(' ');
    return `<g class="${classes}" data-node="${esc(n.id)}" data-level="${p.level??''}" transform="translate(${p.x} ${p.y})">
      <circle r="${r}" ${state.frameDkg?`style="fill:hsl(${Math.max(0,168-n.maxZ*6)} 65% 46%)"`:''}/>${n.early?`<circle class="early-dot" cx="${r*.8}" cy="${-r*.8}" r="4"/>`:''}
      <text y="${r+17}" text-anchor="middle">${esc(n.name??n.id)}</text>
      <text class="node-tag" y="${-r-8}" text-anchor="middle">${esc([label,onset].filter(Boolean).join(' / '))}</text></g>`;
  }).join('');
  svg.querySelectorAll('[data-node]').forEach(node=>node.onclick=()=>{
    const id=node.dataset.node;
    if(state.focusNode&&state.focusNode!==id)clearFocus();
    state.selectedNode=id;state.selectedEdge=null;setNodeDetail(id);renderGraph();
  });
  svg.querySelectorAll('[data-edge]').forEach(line=>line.onclick=()=>{
    const edge=edges.find(e=>e.id===line.dataset.edge);
    state.selectedEdge=edge.id;
    $('#nodeDetail').textContent=`${edgeType(edge)} | ${edge.src} -> ${edge.dst} | ${edge.provenance??''}`;
  });
  draw3d();
}
function bindGraphPan(){
  const svg=$('#graph2d');
  let drag=null;
  const box=()=>state.graphBox??[0,0,state.layered?.width??900,state.layered?.height??520];
  const point=event=>new DOMPoint(event.clientX,event.clientY).matrixTransform(svg.getScreenCTM().inverse());
  svg.onpointerdown=event=>{
    if(event.button!==0||event.target.closest('[data-edge]'))return;
    const node=event.target.closest('[data-node]');
    drag={id:node?.dataset.node,point:point(event),moved:false};
    if(!node)svg.setPointerCapture(event.pointerId);
  };
  svg.onpointermove=event=>{
    if(!drag)return;
    const next=point(event),dx=next.x-drag.point.x,dy=next.y-drag.point.y;
    if(!drag.moved&&Math.hypot(dx,dy)<4)return;
    drag.moved=true;
    if(drag.id){
      const previous=(state.layered?.positions??layout2d())[drag.id];
      state.positions[drag.id]={...previous,x:previous.x+dx,y:previous.y+dy};
      drag.point=next;
    }else{
      const [x,y,w,h]=box();state.graphBox=[x-dx,y-dy,w,h];
    }
    renderGraph();
  };
  svg.onpointerup=svg.onpointercancel=svg.onpointerleave=()=>{drag=null;};
  svg.addEventListener('wheel',event=>{
    event.preventDefault();
    const focus=point(event),[x,y,w,h]=box();
    const factor=Math.min(2,Math.max(.5,Math.exp(event.deltaY*.001)));
    state.graphBox=[focus.x+(x-focus.x)*factor,focus.y+(y-focus.y)*factor,w*factor,h*factor];
    renderGraph();
  },{passive:false});
  $('#fitGraph').onclick=()=>{state.graphBox=null;renderGraph();};
}




function draw3d(){
 if(state.view!=='3d')return;
 const renderer=ensureDkg3d();if(!renderer)return;
 const nodes=state.dkg?.nodes||[],edges=state.dkg?.edges||[];
 $('#graphStage').dataset.empty=String(nodes.length===0);
 $('#emptyGraph').hidden=nodes.length>0;
 if(!nodes.length){$('#emptyGraph').textContent='Ch\u01b0a c\u00f3 d\u1eef li\u1ec7u. N\u1ea1p ho\u1eb7c d\u00e1n s\u1ef1 c\u1ed1 \u0111\u1ec3 d\u1ef1ng DKG.';renderer.clear();renderer.setActive(false);return}
 const progress=graphProgress(),visible=edgeRowsAtTime(),scores=graphScores(),focus=focusedNodes();
 const route=state.pathOnly?pathForGraph(visible):null;
 const active=route?.nodes.size?visible.filter(e=>route.edges.has(e.id)):visible;
 renderer.update({nodes,edges,visibleNodeIds:progress.visible,visibleEdgeIds:new Set(active.map(e=>e.id)),currentNodeIds:progress.current,focusedNodeIds:focus,selectedNode:state.selectedNode,selectedEdge:state.selectedEdge,rootScores:scores.rootRows,impactScores:scores.impactRows,layered:state.layered,eventOrder:progress.first,playhead:state.eventIndex});
 $('#graphStage').dataset.empty='false';
 $('#emptyGraph').hidden=true;
 renderer.setActive(state.view==='3d');
}


function setNodeDetail(id){
  evidencePanel.select(id);
  const n=state.dkg?.nodes?.find(x=>x.id===id);
  const detail=$('#nodeDetail');
  const vi=document.documentElement.lang==='vi';
  detail.replaceChildren();
  function line(tag,text){
    const row=document.createElement(tag);
    row.textContent=text;detail.append(row);
    return row;
  }
  if(!n){
    line('b',vi?'Chi tiết nút hoặc cạnh':'Node or edge details');
    line('span',vi?'Chọn nút, cạnh hoặc dòng sự kiện.':'Select a node, edge or event.');
    return;
  }
  line('b',`${n.name||n.id} | ${n.type||n.kind||'—'}`);
  if(state.frameDkg&&n.frameHistory){
    for(const [channel,label] of n.frameChannels.entries()){
      const values=n.frameHistory.map(frame=>frame?.[channel]);
      line('span',`${label} · ${values.map(z=>Number.isFinite(z)?'▁▂▃▄▅▆▇█'[Math.min(7,Math.floor(z/4))]:'·').join('')}`)
        .title='Robust z theo các khung 15 giây, dấu chấm là thiếu số đo';
    }
  }
  const t2=state.analysis?.t2;
  const pct=x=>Number.isFinite(x)?(100*x).toFixed(1)+'%':'—';
  if(n.t2Rank&&t2){
    line('span',`T2 · ${t2.method??''} · ${vi?'Hạng':'Rank'} ${n.t2Rank} · ${vi?'Tin cậy':'Confidence'} ${pct(n.root_score)}`);
    if(n.t2Root){
      line('span',vi
        ?`Ứng viên đứng đầu và vượt ngưỡng T2 ${pct(t2.threshold)}.`
        :`Top-ranked candidate above the T2 threshold of ${pct(t2.threshold)}.`);
    }
  }
  if(n.metrics?.length){
    line('b',vi?'Metric bất thường để đối chiếu':'Anomalous metrics to review');
    for(const m of n.metrics){
      const z=m.z>=30?'≥ 30':Number(m.z).toFixed(1);
      const frame=Number.isFinite(m.onset)?` · [+${m.onset}, +${m.onset+15}) s`:'';
      const values=Number.isFinite(m.baseline_median)&&Number.isFinite(m.window_median)
        ?` · ${vi?'nền → khung':'baseline → window'} ${Number(m.baseline_median.toPrecision(4))} → ${Number(m.window_median.toPrecision(4))}`:'';
      line('span',`${m.metric}: robust z ${z}${frame}${values}`);
    }
  }
  const edges=state.dkg.edges??[];
  const incoming=edges.filter(e=>e.dst===id).map(e=>e.src);
  const outgoing=edges.filter(e=>e.src===id).map(e=>e.dst);
  if(n.tpAffected)line('span',vi?'TP: dự báo có thể bị ảnh hưởng.':'TP: predicted to be affected.');
  line('span',(vi?'Được gọi bởi: ':'Called by: ')+(incoming.join(', ')||'—'));
  line('span',(vi?'Gọi đi: ':'Calls: ')+(outgoing.join(', ')||'—'));

  const refs=(n.evidence??[]).map(x=>x.event_id).filter(Boolean);
  for(const ref of refs){
    const button=line('button',String(ref));
    button.className='citation';
    button.onclick=()=>selectEvidence(String(ref));
  }
  const counts=evidencePanel.countsFor(id);
  line('b',vi?'Log và span nguồn để đối chiếu':'Source logs and spans for verification');
  if(!counts.logs&&!counts.spans){
    line('span',vi?'Chưa có log hoặc span nguồn của dịch vụ trong cửa sổ đang hiển thị.'
                 :'No source logs or spans for this service in the displayed window.');
    return;
  }
  for(const [tab,key] of [['Logs','logs'],['Spans','spans']]){
    if(!counts[key])continue;
    const button=line('button',`${vi?'Xem':'View'} ${counts[key]} ${key==='logs'?'log':'span'}`);
    button.type='button';
    button.className='button ghost';
    button.onclick=()=>evidencePanel.open(id,tab);
  }
}



function selectEvidence(id){const i=state.events.findIndex(e=>e.id===id||e.raw_ref?.event_id===id);if(i>=0){state.eventIndex=i;state.selectedNode=state.events[i].service;renderEvents();setNodeDetail(state.selectedNode);renderGraph();document.querySelector(`[data-event-index="${i}"]`)?.scrollIntoView({block:'nearest'});return}const nm=id.match(/:node:(.+)$/);if(nm){state.selectedNode=nm[1];setNodeDetail(state.selectedNode);renderGraph();return}const em=id.match(/:edge:(\d+)$/);if(em){const edge=state.dkg?.edges?.[Number(em[1])];if(edge){state.selectedEdge=edge.id;$('#nodeDetail').innerHTML=`<b>${esc(edge.protocol||edge.rel)} | ${esc(edge.provenance||'observed')}</b><span>${esc(edge.src)} -> ${esc(edge.dst)} | ${esc(id)}</span>${evidenceDetails(edge)}`;renderGraph()}}}



function addMessage(item){const box=$('#toolMessages');if(box.querySelector('.empty-chat'))box.innerHTML='';const div=document.createElement('article');div.className='message';div.innerHTML=`<div class="message-head"><b>${esc(item.tool||item.kind||'assistant')}</b><span class="status ${statusClass(item.status)}">${esc(item.status)}</span></div><p>${esc(item.text||'')}</p>${item.evidence?.length?`<small>Evidence: ${item.evidence.slice(0,4).map(id=>`<button class="citation" data-evidence="${esc(id)}">${esc(id)}</button>`).join(' · ')}</small>`:''}`;box.append(div);div.querySelectorAll('[data-evidence]').forEach(b=>b.onclick=()=>selectEvidence(b.dataset.evidence));box.scrollTop=box.scrollHeight}



function renderTools(tools){$('#toolMessages').innerHTML='';for(const tool of tools){const r=tool.result||{};let textOut;if(tool.tool==='run_fault')textOut=typeof r.fault_score==='number'?`Fault score ${r.fault_score.toFixed(3)}${typeof r.threshold==='number'?`, threshold ${r.threshold.toFixed(3)}`:''}${r.detected===true?' | detected':r.detected===false?' | not detected':''}.`:`Not enough telemetry: ${(r.missing_features||[]).join(', ')||tool.confidence_note||'input contract unavailable'}.`;else if(tool.tool==='rank_root')textOut=r.root_uid?`Suspected root: ${r.root_uid}. Ranking: ${(r.ranking||[]).slice(0,3).map(x=>`${x.uid} (${Number(x.score).toFixed(3)})`).join(', ')}.`:`No unique root selected. ${(r.ranking||[]).slice(0,3).map(x=>`${x.uid} (${Number(x.score).toFixed(3)})`).join(', ')}`;else if(tool.tool==='predict_impact')textOut=(r.impact_per_node||[]).length?`Impact estimates: ${r.impact_per_node.map(x=>`${x.uid} ${Number(x.score).toFixed(3)}`).join(' | ')}.`:`Impact unavailable: ${tool.confidence_note||'missing compatible root/telemetry'}.`;else textOut=r.actions?.length?`${r.actions[0].action} ${tool.confidence_note||'' } | ${r.actions[0].source} | human confirmation required.`:`${r.label||'playbook'} | ${tool.confidence_note||'T4 · playbook'}`;addMessage({...tool,text:textOut,evidence:tool.evidence})}}



function renderTrace(result){state.trace=result.trace||[];const calls=result.llm?.tool_calls;if(calls?.length)state.trace=calls.map((row,i)=>({step:i+1,actor:row.gate_forced?'policy':result.llm.mode==='llm_exploratory'?'llm':'orchestrator',action:`call:${row.tool}`,args:row.arguments,status:row.result?.status||'ok',elapsed_ms:row.result?.raw?.elapsed_ms??null,gate:row.result?.gate,reasoning:row.reasoning||'',gate_forced:row.gate_forced||false}));const count=state.trace.filter(x=>x.actor==='tool'||String(x.action).includes('call:')).length;$('#traceCount').textContent=`${count} / 8 tool calls | total ${result.elapsed_ms==null?'n/a':`${result.elapsed_ms} ms`} | tokens in/out n/a`;$('#traceRows').innerHTML=state.trace.length?state.trace.map((row,i)=>`<tr data-trace-index="${i}"><td>${i+1}</td><td>${esc(row.actor||'tool')}</td><td>${esc(row.action)} ${row.gate_forced?'<b class="gate-forced">policy-selected</b>':''}<small>${esc(row.reasoning||'')} ${esc(JSON.stringify(row.args||{}))}</small></td><td><span class="status ${statusClass(row.status)}">${esc(row.status)}</span></td><td>${row.elapsed_ms==null?'n/a':`${esc(row.elapsed_ms)} ms`}</td><td><button class="json-open" data-trace="${i}">View JSON</button></td></tr>`).join(''):'<tr><td colspan="6" class="muted">No trace recorded</td></tr>';$$('[data-trace]').forEach(b=>b.onclick=()=>{const row=state.trace[Number(b.dataset.trace)],out=$('#traceJson');out.hidden=false;const {gate:decision,gate_forced:policySelected,...view}=row;out.innerHTML=`<button class="button secondary" id="copyTraceStep">Copy JSON</button><pre>${esc(JSON.stringify({...view,decision,policySelected},null,2))}</pre>`;$('#copyTraceStep').onclick=()=>navigator.clipboard?.writeText(JSON.stringify(row,null,2))});$$('[data-tool-node]').forEach(el=>el.classList.toggle('ran',state.trace.some(r=>String(r.action).includes(el.dataset.toolNode))))}
const evidencePanel=installEvidence();
async function loadSystemTrace(id){
  evidencePanel.load({});
  try{
    const data=await (await api(`/api/incidents/${encodeURIComponent(id)}/trace`)).json();
    if(state.incident?.incident_id!==id)return;
    state.rawTrace=[...(data.spans??[]).filter(row=>row.type!=='log'),...(data.logs??[])];
    evidencePanel.load(data);
  }catch(error){
    if(state.incident?.incident_id===id)evidencePanel.load({},error.message);
  }
}
function focusLocale(vi,en){return document.documentElement.lang==='vi'?vi:en;}

function updateFocusControls(nodes,edges){
  const focus=Boolean(state.focusNode&&state.focusHops);
  for(const hops of [1,2]){
    const button=$(`#focusHop${hops}`);
    button.textContent=focusLocale(`Lân cận ${hops} bước`,`${hops}-hop neighborhood`);
    button.setAttribute('aria-pressed',String(focus&&state.focusHops===hops));
  }
  $('#showAllRelations').textContent=focusLocale('Hiện tất cả','Show all');
  $('#focusStatus').textContent=focus
    ?focusLocale(`${state.focusNode} · ${nodes} nút · ${edges} cạnh tại mốc đang xem`,
                 `${state.focusNode} · ${nodes} nodes · ${edges} edges at the current time`)
    :focusLocale('Chọn dịch vụ trên đồ thị hoặc dùng gốc dự đoán đủ tin cậy.',
                 'Select a service on the graph or use the accepted T2 root.');
}

function clearFocus(){state.focusNode=null;state.focusHops=0;}

function focusRelations(hops){
  const {visible}=graphProgress();
  const root=state.analysis?.tools?.find(t=>t.tool==='rank_root')?.result?.root_uid;
  const node=[state.selectedNode,root].find(id=>id!=null&&visible.has(id));
  if(!node){
    $('#focusStatus').textContent=focusLocale('Chọn một dịch vụ đang hiển thị để lọc lân cận.',
                                            'Select a visible service to filter its neighborhood.');
    return;
  }
  ++pathRun;
  state.pathOnly=false;
  state.pathPulse=null;
  state.selectedEdge=null;
  state.selectedNode=state.focusNode=node;
  state.focusHops=hops;
  setNodeDetail(node);
  renderGraph();
}

function showAllRelations(){
  ++pathRun;
  clearFocus();
  state.pathOnly=false;
  state.pathPulse=null;
  state.edgeFilters=null;
  renderGraph();
}

function focusedNodes(edges=availableEdgesAtTime()){
  if(!state.focusNode||!state.focusHops)return null;
  const all=new Set([state.focusNode]);
  let frontier=new Set(all);
  for(let i=0;i<state.focusHops&&frontier.size;i++){
    const next=new Set();
    for(const {src,dst} of edges){
      if(frontier.has(src)&&!all.has(dst))next.add(dst);
      if(frontier.has(dst)&&!all.has(src))next.add(src);
    }
    for(const n of next)all.add(n);
    frontier=next;
  }
  return all;
}
function parseSse(raw){const list=[];for(const block of raw.split(/\r?\n\r?\n/)){let event='message',data='';for(const line of block.split(/\r?\n/)){if(line.startsWith('event:'))event=line.slice(6).trim();if(line.startsWith('data:'))data+=line.slice(5).trim()}if(data){try{list.push({event,data:JSON.parse(data)})}catch{}}}return list}



async function analyze(){if(!state.incident)return;$('#analyzeButton').disabled=true;$('#toolMessages').innerHTML='';$('#analysisStatus').textContent='running';$('#analysisStatus').className='status degraded';state.pathOnly=false;try{const response=await api('/api/analyze',{incident_id:state.incident.incident_id,model:$('#modelSelect').value,llm:$('#llmSelect').value,control:$('#controlSelect').value});const events=parseSse(await response.text());let done=null,tools=[];for(const row of events){if(row.event==='tool_result')tools.push(row.data);if(row.event==='dkg_update'){state.dkg=row.data;renderGraph()}if(row.event==='done')done=row.data}if(!done)throw Error('Analysis stream ended without done event');state.analysis=done;renderTools(done.tools||tools);renderTrace(done);const statuses=(done.tools||tools).map(x=>x.status);const s=statuses.includes('missing_telemetry')?'missing_telemetry':statuses.includes('abstain')?'abstain':statuses.includes('degraded')?'degraded':'ok';$('#analysisStatus').textContent=s;$('#analysisStatus').className=`status ${statusClass(s)}`;$('#modeBanner').hidden=done.mode!=='replay';if(done.mode==='replay')$('#modeBanner').textContent='RECORDED REPLAY (recorded inference)';$('#confidenceText').textContent=done.reliability_note||$('#confidenceText').textContent;$('#healthTier').textContent=`Tier: ${done.data_tier||done.tier||'user'} | ${done.prediction_scope||'user'}`;if(done.llm?.explanation){const claims=Object.values(done.llm.explanation.sections||{}).flat();for(const claim of claims)addMessage({kind:'LLM explainer',status:done.llm.explanation.hallucinated_claim_count?'abstain':'ok',text:claim.text,evidence:claim.evidence_ids})}$('#tracePanel').open=true;state.eventIndex=Math.max(0,state.events.length-1);$('#timelineRange').value=state.eventIndex;renderEvents();renderGraph()}catch(e){$('#analysisStatus').textContent='degraded';$('#analysisStatus').className='status degraded';addMessage({kind:'analysis',status:'degraded',text:e.message})}finally{$('#analyzeButton').disabled=false}}



async function sendChat(){const message=$('#chatInput').value.trim();if(!message||!state.incident)return;$('#chatInput').value='';try{const r=await api('/api/chat',{incident_id:state.incident.incident_id,message}),data=await r.json();$('#chatAnswer').hidden=false;$('#chatAnswer').innerHTML=`<span class="status ${statusClass(data.status)}">${esc(data.status)}</span> ${esc(data.answer)} <small>${esc(data.source)}</small> ${(data.evidence||[]).map(id=>`<button class="citation trace-citation" data-trace-ref="${esc(id)}">[${esc(id)}]</button>`).join(' ')}`;$$('[data-trace-ref]').forEach(b=>b.onclick=()=>{$('#tracePanel').open=true;const step=Number(b.dataset.traceRef.replace('tool#',''))-1,row=$$('[data-trace-index]')[step];row?.scrollIntoView({block:'nearest'});row?.classList.add('selected')})}catch(e){$('#chatAnswer').hidden=false;$('#chatAnswer').textContent=e.message}}



async function runControl(){if(!state.incident)return;try{const r=await api('/api/control',{incident_id:state.incident.incident_id,edges:$('#edgeControl').value}),data=await r.json();$('#controlResult').textContent=`${data.status}: ${data.message||data.reason}`}catch(e){$('#controlResult').textContent=e.message}}



async function reset(){stopPlayback();state.structuredTimeline=false;state.rotation=-.62;state.pitch=-.34;state.scale=1;if(state.incident){try{await fetch(`/api/incidents/${encodeURIComponent(state.incident.incident_id)}`,{method:'DELETE'})}catch{}}state.incident=null;state.layered=null;state.graphBox=null;state.dkg=null;state.analysis=null;state.events=[];state.trace=[];state.rawTrace=[];evidencePanel.load({});$('#graphSummary').textContent='';state.positions={};state.edgeFilters=null;state.selectedNode=null;$('#pasteInput').value='';$('#fileInput').value='';$('#eventRows').innerHTML='<tr><td colspan="5" class="muted">No events</td></tr>';$('#incidentSummary').innerHTML='<b>Incident summary</b><p>No incident loaded.</p>';$('#warningList').innerHTML='';$('#formatStatus').textContent='Detected format: —';$('#toolMessages').innerHTML='<div class="empty-chat">Load an incident, then run analysis.</div>';$('#analyzeButton').disabled=true;$('#traceRows').innerHTML='<tr><td colspan="6" class="muted">No trace recorded</td></tr>';$('#traceCount').textContent='0 / 8 tool calls';$('#modeBanner').hidden=true;$('#emptyGraph').hidden=false;$('#emptyGraph').textContent='Chưa có dữ liệu. Nạp hoặc dán sự cố để dựng DKG.';renderGraph();setGraphView('3d');updateInputStatus('idle')}



function exportJson(name,obj){const blob=new Blob([JSON.stringify(obj,null,2)],{type:'application/json'}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=name;a.click();URL.revokeObjectURL(a.href)}



function exportPng(){if(state.view==='3d'&&dkg3dRenderer){void dkg3dRenderer.downloadPng();return}const svg=$('#graph2d').cloneNode(true),style=document.createElementNS('http://www.w3.org/2000/svg','style');style.textContent='.graph-edge{stroke:#839ba7;stroke-width:1.6}.graph-edge.inferred{stroke-dasharray:5 4;stroke:#dcaa5f}.graph-node circle{stroke:#d2e0e5;stroke-width:1.2}.graph-node.candidate circle{fill:#8d4544}.graph-node.downstream circle{fill:#28637c}.graph-node.relay circle{fill:#4c5962}.graph-node.root circle{stroke:#ff6d63;stroke-width:4}.graph-node.affected circle{fill:#248c77}.graph-node text{fill:#e8f0f3;font:12px Arial;stroke:#0b131b;stroke-width:2px}';svg.prepend(style);const xml=new XMLSerializer().serializeToString(svg),img=new Image(),url=URL.createObjectURL(new Blob([xml],{type:'image/svg+xml'}));img.onload=()=>{const c=document.createElement('canvas');c.width=1800;c.height=1040;c.getContext('2d').drawImage(img,0,0,c.width,c.height);URL.revokeObjectURL(url);c.toBlob(b=>{const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='logrca-dkg.png';a.click();URL.revokeObjectURL(a.href)})};img.src=url}



async function loadHealth(){try{const d=await (await api('/api/health')).json(),ram=d.llm.resources?.available_ram_gb;$('#healthModel').textContent=`LLM: ${d.llm.available?'ready':'Replay mode'} | ${d.llm.model} ${d.llm.quantization}`;$('#healthRam').textContent=`Available RAM: ${ram??'n/a'} GB | C: ${d.llm.resources?.free_c_gb??'n/a'} GB` ;$('#healthCommit').textContent=`Commit: ${d.commit}`;$('#runtimeState').textContent='Local Workbench';$('#runtimeState').className=`status ${d.a4.verified?'ok':'degraded'}`;$('#runtimeBadge').textContent=d.llm.available?'LLM ready':'Replay available';$('#runtimeBadge').className=`status ${d.llm.available?'ok':'degraded'}`;$('#runtimeDetails').innerHTML=`<div>Qwen: ${esc(d.llm.available?'ready':'unavailable | '+(d.llm.reason||'runtime not installed'))}</div><div>Resource stop: RAM &lt; 2.0 GB or C: &lt; 6 GB</div><div>A4 GATv2: ${d.a4.verified?'verified':'degraded'} | T4 · playbook | T0 ? resolver</div>`;$('#footerState').textContent=`127.0.0.1 | commit ${d.commit} | user input held in memory only`}catch(e){$('#runtimeState').textContent=`degraded | ${e.message||'API unavailable'}`;$('#runtimeState').className='status degraded'}}



let syncGraphControls;
function setGraphView(view){if(view==='3d'&&!ensureDkg3d())view='2d';state.view=view;$$('[data-graph-view]').forEach(x=>x.classList.toggle('active',x.dataset.graphView===view));$('#graph2d').toggleAttribute('hidden',view!=='2d');$('#graph3d').hidden=view!=='3d';$('#fitGraph').hidden=view!=='2d';$('#graphTools3d').hidden=view!=='3d';$('#graphHud').hidden=view!=='3d';if(dkg3dRenderer)dkg3dRenderer.setActive(view==='3d');if(view==='3d'){syncGraphControls?.();draw3d();}else renderGraph()}



const viewTitle={overview:'Điều tra sự cố',topology:'Sơ đồ topology',infrastructure:'Hạ tầng',applications:'Ứng dụng',telemetry:'Telemetry',incidents:'Incident catalog',workspace:'Root cause workspace',impact:'Impact analysis',replay:'Incident replay',reports:'Reports',pipeline:'Pipeline',models:'Models & evaluation',dataset:'Dataset',research:'Research'};$$('.nav-item').forEach(b=>b.onclick=()=>{$$('.nav-item').forEach(x=>x.classList.toggle('active',x===b));$('#pageTitle').textContent=viewTitle[b.dataset.view]||'LogRCA';if(b.dataset.view==='topology'||b.dataset.view==='workspace')$('#graph2d').scrollIntoView({behavior:'smooth'});else if(b.dataset.view==='incidents')$('#eventRows').scrollIntoView({behavior:'smooth'});else if(b.dataset.view==='replay')$('#sampleFamily').scrollIntoView({behavior:'smooth'});else if(b.dataset.view==='impact')$('#toolMessages').scrollIntoView({behavior:'smooth'});else $('#confidenceBanner').scrollIntoView({behavior:'smooth'})});



$('#exportRawTrace').onclick=()=>state.rawTrace.length&&exportJson('logrca-source-trace.json',{incident_id:state.incident?.incident_id,spans:state.rawTrace});$('#focusHop1').onclick=()=>focusRelations(1);$('#focusHop2').onclick=()=>focusRelations(2);$('#showAllRelations').onclick=showAllRelations;$('#sampleScope').onchange=()=>loadSamples(false);$('#languageSelect').value=localStorage.getItem('logrca-lang')||'vi';setLang($('#languageSelect').value);$('#languageSelect').onchange=()=>{setLang($('#languageSelect').value);renderGraph();};$('#ingestButton').onclick=ingest;$('#loadSample').onclick=useSample;$('#resetButton').onclick=reset;$('#analyzeButton').onclick=analyze;$('#sendChat').onclick=sendChat;$('#chatInput').onkeydown=e=>{if(e.key==='Enter')sendChat()};$$('[data-prompt]').forEach(b=>b.onclick=()=>{$('#chatInput').value=b.dataset.prompt;sendChat()});$$('[data-graph-view]').forEach(b=>b.onclick=()=>setGraphView(b.dataset.graphView));let pathRun=0;
$('#pathToggle').onclick=()=>{++pathRun;state.pathPulse=null;state.pathOnly=!state.pathOnly;renderGraph();};
$('#playPath').onclick=async()=>{
  const run=++pathRun;
  const route=pathForGraph(edgeRowsAtTime());
  const nodes=state.dkg?.nodes.filter(n=>route.nodes.has(n.id)&&Number.isFinite(n.onset))??[];
  state.pathOnly=true;
  state.pathPulse=null;
  renderGraph();
  if(!nodes.length){$('#controlResult').textContent='No onset timestamps available';return;}
  for(const node of nodes.sort((a,b)=>a.onset-b.onset)){
    if(run!==pathRun)return;
    state.pathPulse=node.id;renderGraph();
    await new Promise(resolve=>setTimeout(resolve,600));
  }
  if(run===pathRun){state.pathPulse=null;renderGraph();}
};$('#timelineRange').oninput=()=>{stopPlayback();state.eventIndex=Number($('#timelineRange').value);renderEvents();renderGraph()};
let playTimer=null;
function stopPlayback(){
  clearInterval(playTimer);playTimer=null;
  $('#timelinePlay').textContent='▶';
  $('#timelinePlay').setAttribute('aria-pressed','false');
}
$('#timelinePlay').onclick=()=>{
  if(playTimer){stopPlayback();return;}
  if(state.events.length<2)return;
  if(state.eventIndex>=state.events.length-1){state.eventIndex=0;renderEvents();renderGraph();}
  $('#timelinePlay').textContent='❚❚';
  $('#timelinePlay').setAttribute('aria-pressed','true');
  const interval=state.structuredTimeline?Math.max(45,Math.min(850,12000/state.events.length)):850;
  playTimer=setInterval(()=>{
    state.eventIndex++;
    renderEvents();renderGraph();
    if(state.eventIndex>=state.events.length-1)stopPlayback();
  },interval);
};
$('#exportDkg').onclick=()=>state.dkg&&exportJson('logrca-dkg.json',state.dkg);$('#exportTrace').onclick=()=>state.analysis&&exportJson('logrca-trace.json',{incident_id:state.incident?.incident_id,analysis:state.analysis,trace:state.trace});$('#exportPng').onclick=exportPng;$('#runControl').onclick=runControl;$('#dropzone').ondragover=e=>{e.preventDefault();$('#dropzone').classList.add('dragover')};$('#dropzone').ondragleave=()=>$('#dropzone').classList.remove('dragover');$('#dropzone').ondrop=e=>{e.preventDefault();$('#dropzone').classList.remove('dragover');$('#fileInput').files=e.dataTransfer.files};$('#fileInput').onchange=()=>{if($('#fileInput').files.length)$('#formatStatus').textContent=`Selected ${$('#fileInput').files.length} local file(s)`};loadHealth();renderGraph();setGraphView('3d');window.addEventListener('resize',()=>state.view==='3d'?draw3d():renderGraph());






import { installD4 } from './workbench-d4.js?v=visual-overview-20261212';
let frameTimer;
function mountFrameControls(timeline) {
  clearInterval(frameTimer);
  $('#dkgFrameControls')?.remove();
  const original=state.dkg;
  const panel=document.createElement('div');
  panel.id='dkgFrameControls';
  panel.className='format-status';
  panel.innerHTML='<label>Khung nhìn <select aria-label="Khung nhìn DKG"><option value="all">Toàn bộ</option><option value="frames">Theo thời gian</option></select></label> <button class="button ghost" type="button" disabled>▶ Phát</button> <input type="range" aria-label="Khung 15 giây" min="0" value="0" disabled> <label>Tốc độ <select aria-label="Tốc độ phát"><option value="1">1×</option><option value="2">2×</option><option value="4">4×</option></select></label> <output aria-live="polite"></output>';
  $('#graphSummary').after(panel);
  const [mode,speed]=panel.querySelectorAll('select');
  const slider=panel.querySelector('input'), play=panel.querySelector('button'), status=panel.querySelector('output');
  const frames=timeline?.frames??[];
  if(!frames.length){
    mode.options[1].disabled=true;
    status.textContent=timeline?.reason??'Snapshot không có dữ liệu theo khung.';
    return;
  }
  const descriptions=new Map(original.nodes.map(node=>[node.id,node]));
  const layout=state.layered;
  slider.max=String(frames.length-1);
  const halt=()=>{clearInterval(frameTimer);frameTimer=undefined;play.textContent='▶ Phát';};
  const update=()=>{
    if(!panel.isConnected||!state.dkg){halt();return;}
    const frame=frames[Number(slider.value)], dynamic=mode.value==='frames';
    slider.disabled=play.disabled=!dynamic;
    state.frameDkg=dynamic;
    state.dkg=dynamic?{nodes:frame.nodes.map(node=>({
      ...descriptions.get(node.id),id:node.id,name:node.id,
      maxZ:Math.max(0,...node.z.filter(Number.isFinite)),onset:node.onset==null?null:Math.round(node.onset),
      early:node.onset!=null,frameHistory:frames.map(item=>item.nodes.find(n=>n.id===node.id)?.z),
      frameChannels:timeline.channels,
    })),edges:frame.edges}:original;
    state.layered=layout;
    state.edgeFilters=null;
    status.textContent=dynamic
      ?`[${frame.start}, ${frame.end}) s · ${frame.nodes.length} dịch vụ · ${frame.edges.filter(e=>e.age===0).length} cạnh quan sát · 🔴 t_inj = 0 s · 🟣 t_obs = ${timeline.cutoff} s${frame.model_visible?'':' · Sau mốc cắt, mô hình không thấy'}${timeline.has_spans?'':' · Không có span'}`
      :'Khung đồ thị tổng hợp. Phát lại không thay đổi kết quả T2 và TP.';
    setNodeDetail(state.selectedNode);
    renderGraph();
  };
  const start=()=>{
    if(Number(slider.value)===frames.length-1){slider.value='0';update();}
    play.textContent='⏸ Dừng';
    frameTimer=setInterval(()=>{
      if(!panel.isConnected||Number(slider.value)>=frames.length-1){halt();return;}
      slider.value=String(Number(slider.value)+1);
      update();
    },1000/Number(speed.value));
  };
  mode.onchange=()=>{halt();if(mode.value==='frames')setGraphView('2d');update();};
  play.onclick=()=>frameTimer?halt():start();
  speed.onchange=()=>{if(frameTimer){halt();start();}};
  slider.oninput=()=>{halt();update();};
}

installD4({graph(result, input) {
  stopPlayback();++pathRun;state.pathPulse=null;
  state.incident={incident_id:result.case,provenance:{label_source:input?'user':'development'}};
  state.events=[];
  state.eventIndex=0;
  state.edgeFilters=null;
  state.focusNode=null;
  state.focusHops=0;
  state.pathOnly=false;
  state.selectedNode=null;
  state.selectedEdge=null;
  const protocols=new Map();
  for(const edge of input?.dependencies||[]){
    if(Number(edge.time)<input.observation_start){
      const key=JSON.stringify([edge.caller,edge.callee]);
      if(edge.protocol&&edge.protocol!=='unknown')protocols.set(key,edge.protocol);
    }
  }
  state.dkg={nodes:result.names.map(name=>({id:name,name,kind:'Service',evidence:[]})),
    edges:result.edges.map(([i,j])=>{
      const src=result.names[i],dst=result.names[j];
      return {id:`call-${i}-${j}`,src,dst,rel:'CALL',protocol:protocols.get(JSON.stringify([src,dst])),
        provenance:result.edge_source||(input?.metrics?'user-provided':'snapshot'),evidence:[]};
    })};
  const graph=result.sourceGraph;
  if(graph)state.dkg={nodes:graph.nodes,edges:graph.edges};
  const t2=result.stages.root;
  const calibrated=t2.ranking?.length?t2.ranking:t2.candidates??[];
  const rankByNode=new Map(calibrated.map(x=>[x.node,x]));
  const impacted=new Set((result.impact_primary??result.stages.impact).rows?.filter(x=>x.affected&&!x.abstain).map(x=>x.node));
  const roleByNode=new Map((result.stages.role?.rows??[]).map(x=>[x.node,x]));
  for(const node of state.dkg.nodes){
    const i=result.names.indexOf(node.id);
    node.type=roleByNode.get(i)?.label??node.kind;
    node.root_score=rankByNode.get(i)?.confidence;
    node.t2Rank=calibrated.findIndex(x=>x.node===i)+1;
    node.t2Abstain=t2.abstain!==false;
    node.early=graph?.early_anomaly?.includes(node.id);
    node.t2Root=t2.abstain===false&&t2.root===i;
    node.tpAffected=impacted.has(i);
    node.metrics=graph?.metrics?.[i]??[];
    const onsets=node.metrics.map(m=>m.onset).filter(Number.isFinite);
    node.onset=onsets.length?Math.min(...onsets):null;
    node.maxZ=Math.max(0,...node.metrics.map(m=>m.z));
  }
  const source=result.sourceTrace??{spans:[],logs:[]};
  state.rawTrace=[...source.spans,...source.logs];
  evidencePanel.load(source);
  state.events=telemetryTimeline(input,source,state.dkg);
  state.structuredTimeline=state.events.length>0;
  state.eventIndex=Math.max(0,state.events.length-1);
  state.layered=layeredGraph(state.dkg.nodes,state.dkg.edges);
  state.positions=state.layered.positions;
  state.graphBox=null;
  state.analysis={t2:{method:t2.method,threshold:t2.threshold},tools:[
    {tool:'rank_root',result:{root_uid:t2.abstain===false?result.names[t2.root]:null,ranking:calibrated.map(x=>({uid:result.names[x.node],score:x.confidence??x.score}))}},
    {tool:'predict_impact',result:{impact_per_node:(result.impact_primary??result.stages.impact).rows?.filter(x=>x.affected&&!x.abstain).map(x=>({uid:result.names[x.node],score:x.confidence}))??[]}}
  ]};
  $('#incidentSummary').textContent=result.case;
  const vietnamese=$('#languageSelect').value==='vi';
  $('#graphSummary').textContent=`${result.names.length} ${vietnamese?'dịch vụ':'services'} · ${result.edges.length} ${vietnamese?'cạnh':'edges'}`;
  if(!result.edges.length)$('#graphSummary').textContent+=vietnamese
    ?' · Snapshot này không có quan hệ gọi được lưu.'
    :' · No call relationships are available for this snapshot.';
  $('#healthCommit').textContent=result.commit||$('#healthCommit').textContent;
  $('#healthTier').textContent='FREEZE v1 · SHA-256 verified';
  $('#runtimeState').textContent='FREEZE v1 · SHA-256 verified';
  renderTrace({trace:Object.entries(result.stages).map(([name,prediction])=>({
    actor:'Workbench',action:name,status:prediction.abstain?'abstain':prediction.status??'ok',
    args:{method:prediction.method??result.method}
  }))});
  $('#traceCount').textContent='T0 ? T1 ? T2 ? TP';
  renderEvents();
  state.frameDkg=false;
  mountFrameControls(result.sourceTimeline);
  if(input?.metrics)setGraphView('2d');else renderGraph();
}});

bindGraphPan();
syncGraphControls=bindGraphControls({renderer:()=>dkg3dRenderer,stage:$('#graphStage'),rerender:renderGraph});
