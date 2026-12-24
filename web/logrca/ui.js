"use strict";
const by = id => document.getElementById(id);
const number = x => x == null ? "—" : new Intl.NumberFormat("vi-VN",{maximumFractionDigits:4}).format(x);
const date = x => x == null ? "—" : new Date(x*1000).toLocaleString("vi-VN",{timeZone:"Asia/Ho_Chi_Minh"});
const item = (tag,message) => {const node=document.createElement(tag);node.textContent=message;return node;};
const short = id => id.split(":").at(-1).slice(0,12);
let data, graph=[], active, token=0, detail, modelRequest=0;
async function read(url) {
  const response=await fetch(url,{signal:AbortSignal.timeout(20000)}), json=await response.json();
  if(!response.ok) throw Error(json.error || response.status);
  return json;
}
function table(id,header,records) {
  const t=item("table",""), head=t.createTHead().insertRow(), body=t.createTBody();
  header.forEach(h=>head.append(item("th",h)));
  for(const record of records) {
    const row=body.insertRow();
    for(const cell of record){const td=row.insertCell();if(cell instanceof Node)td.append(cell);else td.textContent=cell;}
  }
  by(id).replaceChildren(t);
}
function options(node,values){
  node.replaceChildren(...values.map(([k,v])=>{const o=item("option",v);o.value=k;return o;}));
}
function inspectNormalizedSystem(doc){
  if(doc?.schema_version!=="logrca-normalized-system-v1")return null;
  const errors=[],warnings=[];
  const entities=Array.isArray(doc.entities)?doc.entities:[];
  const observations=Array.isArray(doc.observations)?doc.observations:[];
  const relations=Array.isArray(doc.relations)?doc.relations:[];
  const requests=Array.isArray(doc.analysis_requests)?doc.analysis_requests:[];
  if(!doc.source?.source_id||!doc.source?.system_name||!doc.source?.source_revision)errors.push("Thiếu metadata nguồn bắt buộc.");
  if(!doc.capture?.capture_id||!doc.capture?.group_id||!["train","validation","inference"].includes(doc.capture?.split))errors.push("Thiếu capture/group hoặc split không hợp lệ.");
  if(!Array.isArray(doc.observations)||!Array.isArray(doc.relations))errors.push("Thiếu danh sách observations hoặc relations theo schema v1.");
  const ids=new Set();
  for(const entity of entities){
    if(!entity?.entity_id||!entity?.source_type||!entity?.provenance?.source_record_id||!entity?.provenance?.locator
       ||!["source_exact","mapped_by_rule","unresolved"].includes(entity?.class_mapping_status)
       ||!["authoritative_uid","resolved","capture_scoped","unresolved"].includes(entity?.identity_status))
      errors.push("Thực thể thiếu ID, loại nguồn hoặc provenance.");
    if(ids.has(entity.entity_id))errors.push("ID thực thể bị trùng: "+entity.entity_id);
    ids.add(entity.entity_id);
  }
  if(!entities.length)errors.push("JSON chưa có thực thể nào.");
  let cutoffExcluded=0,usableObservations=0;
  const usableByEntity=new Map();
  const observationsByEntity=new Map();
  const cutoffs=requests.map(r=>r?.as_of_unix_seconds).filter(Number.isFinite);
  for(const obs of observations){
    if(!obs?.observation_id||!obs?.provenance?.source_record_id||!obs?.provenance?.locator)errors.push("Observation thiếu ID hoặc provenance.");
    if(!ids.has(obs?.entity_id)){errors.push("Observation trỏ tới entity không tồn tại: "+(obs?.entity_id||"(trống)"));continue;}
    if(!Number.isFinite(obs.timestamp_unix_seconds)){errors.push("Observation thiếu timestamp hợp lệ: "+(obs.observation_id||"(không ID)"));continue;}
    const values=obs.values&&typeof obs.values==="object"&&!Array.isArray(obs.values)?obs.values:{};
    const mask=obs.observation_mask&&typeof obs.observation_mask==="object"&&!Array.isArray(obs.observation_mask)?obs.observation_mask:{};
    for(const [name,value] of Object.entries(values))if(typeof value!=="number"||!Number.isFinite(value))errors.push("Feature không phải số hữu hạn: "+name);
    for(const [name,present] of Object.entries(mask))if(typeof present!=="boolean"||(present&&!(name in values)))errors.push("Mask không khớp feature: "+name);
    if(obs.available_at_unix_seconds!=null&&!Number.isFinite(obs.available_at_unix_seconds))errors.push("available_at không hợp lệ: "+obs.observation_id);
    const available=Number.isFinite(obs.available_at_unix_seconds);
    const beforeAllCutoffs=!cutoffs.length||(available&&cutoffs.every(c=>obs.timestamp_unix_seconds<c&&obs.available_at_unix_seconds<c));
    if(beforeAllCutoffs){
      usableObservations++;usableByEntity.set(obs.entity_id,(usableByEntity.get(obs.entity_id)||0)+1);
      if(!observationsByEntity.has(obs.entity_id))observationsByEntity.set(obs.entity_id,[]);
      observationsByEntity.get(obs.entity_id).push(obs);
    }
    else cutoffExcluded++;
  }
  for(const edge of relations){
    if(!ids.has(edge?.source_entity_id)||!ids.has(edge?.target_entity_id))errors.push("Quan hệ có endpoint không tồn tại: "+(edge?.relation_id||"(không ID)"));
    if(!Array.isArray(edge?.evidence_ids)||!edge.evidence_ids.length)errors.push("Quan hệ thiếu mã bằng chứng: "+(edge?.relation_id||"(không ID)"));
    if(!["runtime_observed","declarative","candidate_unverified"].includes(edge?.relation_status))errors.push("Quan hệ thiếu trạng thái nguồn: "+(edge?.relation_id||"(không ID)"));
  }
  if(doc.capture?.split==="inference"&&(doc.supervision||[]).length)warnings.push("Tệp suy luận có nhãn supervision; nhãn sẽ không được dùng làm feature.");
  const unresolved=entities.filter(e=>!e.canonical_class||e.class_mapping_status==="unresolved").length;
  if(unresolved)warnings.push(unresolved+" entity chưa map được lớp chuẩn; GNN0 cần dùng feature tương thích hoặc abstain.");
  if(cutoffExcluded)warnings.push(cutoffExcluded+" observation nằm ngoài cutoff và phải bị loại khỏi lần suy luận.");
  const tasks=new Set(requests.flatMap(r=>Array.isArray(r?.requested_tasks)?r.requested_tasks:[]));
  const featureNames=[...new Set([...observationsByEntity.values()].flatMap(rows=>rows.flatMap(row=>Object.keys(row.values||{}))))].sort();
  const x0Rows=entities.map(entity=>{
    const attrs=entity.attributes&&typeof entity.attributes==="object"&&!Array.isArray(entity.attributes)?entity.attributes:{};
    const numericAttributes=Object.fromEntries(Object.entries(attrs).filter(([,v])=>typeof v==="number"&&Number.isFinite(v)));
    const sequence=(observationsByEntity.get(entity.entity_id)||[]).slice().sort((a,b)=>a.timestamp_unix_seconds-b.timestamp_unix_seconds);
    const last=sequence.at(-1);
    return {entity_id:entity.entity_id,numeric_attributes:numericAttributes,last_values:last?.values||{},last_mask:last?.observation_mask||{}};
  });
  const x0FeatureNames=[...new Set(x0Rows.flatMap(row=>[
    ...Object.keys(row.numeric_attributes).map(name=>"attribute."+name),
    ...Object.keys(row.last_values).map(name=>"observation."+name)
  ]))].sort();
  const x0Values=x0Rows.map(row=>x0FeatureNames.map(name=>{
    const [kind,key]=name.split(".",2),value=kind==="attribute"?row.numeric_attributes[key]:row.last_values[key];
    return typeof value==="number"&&Number.isFinite(value)?value:0;
  }));
  const x0Mask=x0Rows.map(row=>x0FeatureNames.map(name=>{
    const [kind,key]=name.split(".",2);
    return kind==="attribute"?key in row.numeric_attributes:(key in row.last_values&&row.last_mask[key]!==false);
  }));
  const x1=entities.map(entity=>{
    const sequence=(observationsByEntity.get(entity.entity_id)||[]).slice().sort((a,b)=>a.timestamp_unix_seconds-b.timestamp_unix_seconds);
    return {entity_id:entity.entity_id,feature_names:featureNames,
      times:sequence.map(row=>row.timestamp_unix_seconds),
      values:sequence.map(row=>featureNames.map(name=>row.values?.[name]??0)),
      mask:sequence.map(row=>featureNames.map(name=>row.observation_mask?.[name]??(name in (row.values||{}))))};
  });
  const activeRelations=relations.filter(edge=>edge?.relation_status!=="candidate_unverified"&&
    Number.isFinite(edge.valid_from_unix_seconds)&&cutoffs.length&&cutoffs.every(c=>edge.valid_from_unix_seconds<c&&
      (edge.valid_to_unix_seconds==null||edge.valid_to_unix_seconds>=c)));
  const requestViews=requests.map(request=>{
    const candidates=Array.isArray(request?.candidate_entity_ids)?request.candidate_entity_ids:[];
    const degree=new Map();
    for(const edge of activeRelations){degree.set(edge.source_entity_id,(degree.get(edge.source_entity_id)||0)+1);degree.set(edge.target_entity_id,(degree.get(edge.target_entity_id)||0)+1);}
    return {request_id:request?.request_id,as_of_unix_seconds:request?.as_of_unix_seconds,candidate_entity_ids:candidates,
      x2_feature_names:["evidence_observed_degree","gnn1_fault_score"],
      x2_candidate_values:candidates.map(entity_id=>[degree.get(entity_id)||0,0]),
      x2_candidate_mask:candidates.map(()=>[true,false])};
  });
  const readiness=[];
  if(tasks.has("gnn0"))readiness.push("GNN0: cần đối chiếu feature với signature của checkpoint.");
  if(tasks.has("gnn1"))readiness.push([...usableByEntity.values()].some(n=>n>=3)?"GNN1: có entity với ít nhất 3 observation cutoff-safe; cần khớp feature signature/window của checkpoint.":"GNN1: chưa có entity đủ 3 observation cutoff-safe.");
  if(tasks.has("gnn2"))readiness.push(relations.some(e=>e.relation_status!=="candidate_unverified")&&requests.some(r=>Array.isArray(r.candidate_entity_ids)&&r.candidate_entity_ids.length)?"GNN2: có candidate và relation có bằng chứng; vẫn cần điểm GNN1 đúng cutoff.":"GNN2: thiếu candidate hoặc cạnh bằng chứng đủ điều kiện.");
  return {errors,warnings,readiness,entities:entities.length,observations:observations.length,usableObservations,relations:relations.length,
    feature_views:{gnn0_entity_ids:x0Rows.map(row=>row.entity_id),gnn0_x0_feature_names:x0FeatureNames,
      gnn0_x0_values:x0Values,gnn0_x0_mask:x0Mask,gnn1_x1_temporal_view:x1,
      gnn2_x2_request_views:requestViews,evidence_relations:activeRelations}};
}
function metric(id, report) {
  if(!report){by(id).textContent="Chưa có artifact";return;}
  const pairs=[["Precision","precision"],["Recall","recall"],["F1","f1"],["FPR","fpr"],["AUROC","auroc"],["AUPRC","auprc"]];
  if("median_delay_seconds" in report)pairs.push(["Trễ trung vị (giây)","median_delay_seconds"]);
  table(id,["Chỉ số","Validation"],pairs.map(([k,v])=>[k,number(report[v])]));
}
function canvas(id) {
  const c=by(id),w=c.clientWidth,h=c.clientHeight,r=window.devicePixelRatio||1;
  c.width=w*r;c.height=h*r;
  const ctx=c.getContext("2d");ctx.scale(r,r);
  ctx.font="12px system-ui";return [ctx,w,h];
}
function timeline(){
  const [p,w,h]=canvas("timeline");
  const series=active?.series||[];
  if(!series.length){p.fillStyle=getComputedStyle(document.documentElement).getPropertyValue("--muted");p.fillText("Chưa có điểm cho incident.",15,32);return;}
  const first=Math.min(...series.map(x=>x.end)),last=Math.max(...series.map(x=>x.end));
  const threshold=data.anomaly?.threshold||0;
  const scale=Math.log1p(Math.max(threshold, ...series.map(x=>x.score),.01));
  const x=t=>38+(w-66)*(t-first)/Math.max(last-first,1);
  const y=s=>h-28-(h-52)*Math.log1p(Math.max(0,s))/scale;
  p.strokeStyle=getComputedStyle(document.documentElement).getPropertyValue("--border");p.beginPath();p.moveTo(38,12);p.lineTo(38,h-28);p.lineTo(w-28,h-28);p.stroke();
  p.strokeStyle="#ffd18a";p.setLineDash([4,4]);p.beginPath();p.moveTo(38,y(threshold));p.lineTo(w-28,y(threshold));p.stroke();p.setLineDash([]);
  if(active.onset>=first && active.onset<=last){p.strokeStyle="#a1b2c5";p.beginPath();p.moveTo(x(active.onset),12);p.lineTo(x(active.onset),h-28);p.stroke();}
  for(const z of series){p.fillStyle=z.alarm?"#59e3ca":"#5e7799";p.globalAlpha=z.alarm?.88:.36;p.beginPath();p.arc(x(z.end),y(z.score),z.alarm?3.5:2,0,Math.PI*2);p.fill();}
  p.globalAlpha=1;p.fillStyle=getComputedStyle(document.documentElement).getPropertyValue("--muted");p.fillText("Điểm (log)",40,14);
  p.fillText("Cửa sổ quan sát",Math.max(w-135,40),h-7);
}
async function classification(entity){
  const current=token;by("classification").textContent="Đang chạy GNN0…";
  try{
    const rows=await read("/api/classify?"+new URLSearchParams({id:entity,model:by("classifier").value}));
    if(current!==token)return;
    const chart=rows.top.map(r=>Array.isArray(r)?[r[0],number(r[1])]:[r.label,number(r.probability)]);
    table("classification",["Lớp","Xác suất"],chart);
    by("classification").prepend(item("p","Raw: "+rows.raw_prediction+" · Confidence "+number(rows.confidence)+
      (rows.calibrated?" · trạng thái "+(rows.unknown?"Unknown":"có support"):" · xác suất gốc")));
  }catch(e){if(current===token)by("classification").textContent=e.message;}
}
async function workspace(){
  if(!by("incident").value)return;
  const current=++token;
  by("classification").textContent="Chọn một ứng viên để phân loại.";
  const response=await read("/api/incident?"+new URLSearchParams({id:by("incident").value,model:by("ranker").value}));
  if(current!==token)return;
  active=response;
  by("uploadExample").href="/api/upload-example?id="+encodeURIComponent(by("incident").value);
  by("onset").textContent="Mốc tiêm lỗi · "+date(active.onset);
  by("scoreInfo").textContent=active.series.length+" điểm · xanh ngọc: cảnh báo · vàng: ngưỡng Train · "+(active.alarm==null?"bỏ sót sự kiện khi đánh giá":"cảnh báo trong khoảng đánh giá lúc "+date(active.alarm));
  table("ranks",["Hạng","Thực thể","Điểm"],active.ranking.map((r,i)=>{
    const b=item("button",short(r.entity_id));b.title=r.entity_id;b.onclick=()=>classification(r.entity_id);
    return [i+1,b,number(r.score)];
  }));
  by("evidence").replaceChildren(...active.evidence.map(r=>{
    const a=item("details","");a.append(item("summary",r.locator),item("p",r.source_id),item("code",r.artifact_sha256));return a;
  }));
  options(by("graphEntity"),[...new Set(active.graph.map(e=>e.entity_id))].map(k=>[k,short(k)]));
  by("graphEntity").onchange=incidentGraph;
  timeline();incidentGraph();
}
async function upload(){
  const file=by("upload").files[0];
  if(!file)return;
  by("uploadStatus").textContent="Đang kiểm tra cấu trúc, ID, thời gian và feature…";
  try{
    if(file.size>2000000) throw Error("Tệp vượt giới hạn 2 MB");
    const sourceText=await file.text(), jsonDoc=JSON.parse(sourceText);
    const preflight=inspectNormalizedSystem(jsonDoc);
    if(preflight){
      if(preflight.errors.length){
        by("uploadStatus").textContent="JSON normalized-system-v1 chưa đạt tiền kiểm. Không tạo feature view và không gửi vào model. Cần sửa: "+[...new Set(preflight.errors)].join(" ");
        return;
      }
      const lines=[`JSON chuẩn hóa v1 · ${preflight.entities} entity · ${preflight.observations} observation · ${preflight.relations} relation`,
        `${preflight.usableObservations} observation còn dùng được trước cutoff`];
      if(preflight.errors.length)lines.push("Cần sửa: "+[...new Set(preflight.errors)].join(" "));
      if(preflight.warnings.length)lines.push(...preflight.warnings);
      if(preflight.readiness.length)lines.push(...preflight.readiness);
      lines.push("Đã tạo các source view X0/X1/X2. Chúng chưa tương thích checkpoint cho tới khi có mapping/signature đã đóng băng. API suy luận hiện chỉ nhận JSON incident cũ, nên chưa gửi file này vào model.");
      const status=by("uploadStatus");status.replaceChildren(document.createTextNode(lines.join("\n")));
      const reportBlob=new Blob([JSON.stringify({schema_version:jsonDoc.schema_version,preflight:{...preflight,feature_views:undefined},feature_views:preflight.feature_views},null,2)],{type:"application/json"});
      const link=item("a","Tải báo cáo source views X0/X1/X2");link.href=URL.createObjectURL(reportBlob);link.download=file.name.replace(/\.json$/i,"")+"-preflight.json";
      status.append(document.createElement("br"),link);
      return;
    }
    const response=await fetch("/api/analyze",{method:"POST",headers:{"Content-Type":"application/json"},body:sourceText});
    const result=await response.json();
    if(!response.ok)throw Error(result.error);
    active={series:result.series,ranking:result.ranking,onset:null,alarm:null,cutoff:result.cutoff,graph:
      Object.entries(result.dkg_nodes).flatMap(([entity_id,node])=>node.temporal_edges.map(([from_start,to_start])=>({entity_id,from_start,to_start})))};
    by("onset").textContent="Tái phân tích tệp đã tải · cutoff "+date(result.cutoff);
    by("scoreInfo").textContent=result.series.length+" điểm suy luận · SHA-256 "+result.source_sha256.slice(0,12);
    table("ranks",["Hạng","Thực thể","Điểm"],result.ranking.map((r,i)=>{
      const b=item("button",short(r.entity_id));b.onclick=()=>classification(r.entity_id);
      return [i+1,b,number(r.score)];
    }));
    options(by("graphEntity"),Object.keys(result.dkg_nodes).map(k=>[k,short(k)]));
    by("graphEntity").onchange=incidentGraph;
    by("evidence").replaceChildren(...result.evidence.map(r=>{
      const a=item("details","");a.append(item("summary",r.locator),item("code",r.artifact_sha256));return a;
    }));
    by("classification").textContent="Chọn một ứng viên để phân loại.";
    timeline();incidentGraph();
    by("uploadStatus").textContent="Đã tái phân tích · "+Object.keys(result.dkg_nodes).length+" node được giữ.";
  }catch(e){by("uploadStatus").textContent=e.message;}
}
function network(){
  const records=graph.filter(r=>r.case===by("scope").value).slice(0,22);
  const nodes=[...new Set(records.flatMap(r=>[r.from_service,r.to_service]))];
  const [p,w,h]=canvas("network");
  const positions=new Map(nodes.map((n,i)=>{const angle=2*Math.PI*i/nodes.length;
    return [n,[w/2+Math.max(w/2-95,50)*Math.cos(angle),h/2+(h/2-32)*Math.sin(angle)]];}));
  for(const r of records){
    const a=positions.get(r.from_service),b=positions.get(r.to_service);
    const angle=Math.atan2(b[1]-a[1],b[0]-a[0]),ex=b[0]-11*Math.cos(angle),ey=b[1]-11*Math.sin(angle);
    p.strokeStyle="#37666d";p.fillStyle="#59a69e";p.lineWidth=Math.min(5,1+Math.log1p(r.count)/2);
    p.beginPath();p.moveTo(a[0],a[1]);p.lineTo(ex,ey);p.stroke();p.beginPath();p.moveTo(ex,ey);
    p.lineTo(ex-8*Math.cos(angle-.47),ey-8*Math.sin(angle-.47));p.lineTo(ex-8*Math.cos(angle+.47),ey-8*Math.sin(angle+.47));p.fill();
  }
  for(const [n,[x,y]] of positions){p.fillStyle="#59e3ca";p.beginPath();p.arc(x,y,5,0,Math.PI*2);p.fill();
    p.textAlign=x>w/2?"right":"left";p.fillStyle=getComputedStyle(document.documentElement).getPropertyValue("--ink");p.fillText(n,x+(x>w/2?-8:8),y-9);}
  table("edges",["Từ","Đến","Bằng chứng","Trace mẫu"],records.map(r=>[r.from_service,r.to_service,r.count,r.trace_id.slice(0,12)]));
}
function models(){
  const b=data.baseline;
  by("stats").replaceChildren(...[["Accuracy baseline",b.accuracy],["Macro F1 · 50 lớp",b.macro_f1],["Macro F1 · 71 lớp",b.macro_f1_fixed71]].map(([label,value])=>{
    const card=item("div",label);card.className="card";card.append(item("b",number(value)));return card;
  }));
  table("modelsTable",["Cấu hình","Bước","F1 · 50","F1 · 71","Macro Recall"],
    Object.entries(data.models).map(([k,v])=>[k,v.steps,number(v.best_f1),number(v.metrics.macro_f1_fixed71),number(v.metrics.macro_recall)]));
  table("rankingTable",["Cấu hình","Seed","MRR trung bình","SD","Hit@1","Hit@3","Hit@5"],Object.entries(data.ranking)
    .map(([k,v])=>[k,v.seeds,number(v.mrr),number(v.mrr_std),number(v.hit_at_1),number(v.hit_at_3),number(v.hit_at_5)]));
}
function incidentGraph(){
  if(window.logrcaGraphView)return window.logrcaGraphView();
  const items=(active?.graph||[]).filter(e=>e.entity_id===by("graphEntity").value);
  const [p,w,h]=canvas("incidentGraph");
  const times=[...new Set(items.flatMap(e=>[e.from_start,e.to_start]))];
  const xs=new Map(times.map((t,i)=>[t,36+(w-72)*i/Math.max(1,times.length-1)]));
  const y=h/2;
  p.strokeStyle="#477a82";p.fillStyle="#59e3ca";
  for(const e of items){
    const a=xs.get(e.from_start),b=xs.get(e.to_start);
    p.beginPath();p.moveTo(a,y);p.lineTo(b-7,y);p.stroke();
    p.beginPath();p.moveTo(b-7,y);p.lineTo(b-12,y-4);p.lineTo(b-12,y+4);p.fill();
  }
  for(const x of xs.values()){p.beginPath();p.arc(x,y,4,0,2*Math.PI);p.fill();}
  by("incidentGraphInfo").textContent=items.length+" cạnh thời gian có quan sát · "+(times.length?date(times[0])+" → "+date(times.at(-1)):"—");
}
async function modelDetail(){
  const request=++modelRequest;
  const selected=await read("/api/model?model="+encodeURIComponent(by("historyModel").value));
  if(request!==modelRequest)return;
  detail=selected;
  options(by("matrixClass"),Object.keys(detail.validation.per_class||{}).map(k=>[k,k]));
  by("matrixClass").onchange=matrix;
  drawHistory();matrix();
}
function matrix(){
  const m=detail?.validation;
  if(!m?.confusion_matrix)return;
  const names=Object.keys(m.per_class),i=names.indexOf(by("matrixClass").value);
  if(i<0)return;
  const out=m.confusion_matrix[i].map((v,j)=>[names[j],v]).sort((a,b)=>b[1]-a[1]);
  table("matrix",["Dự đoán","Số mẫu"],out.filter(r=>r[1]>0));
  by("matrix").prepend(item("p","Recall lớp đã chọn: "+number(m.per_class[names[i]].recall)));
}
function drawHistory(){
  const values=detail?.history||[];
  const [p,w,h]=canvas("historyChart");
  if(values.length<2)return;
  const keys=[["train_loss","#59e3ca"],["validation_loss","#ffd18a"]];
  const max=Math.max(.01,...values.flatMap(v=>keys.map(k=>v[k[0]]||0)));
  for(const [key,color] of keys){
    p.strokeStyle=color;p.beginPath();
    values.forEach((v,i)=>{const x=35+i*(w-70)/(values.length-1),y=h-30-(h-65)*(v[key]||0)/max;if(i)p.lineTo(x,y);else p.moveTo(x,y);});
    p.stroke();
  }
  p.fillStyle=getComputedStyle(document.documentElement).getPropertyValue("--muted");p.fillText("Train loss · xanh / Validation loss · vàng · "+values.length+" epochs",35,20);
}
function researchSummary(){
  const c=data.calibration;
  table("calibrationPanel",["Chỉ số","Giá trị"],[["Temperature",number(c.temperature)],["Coverage",number(c.coverage)],["Ngưỡng confidence chẩn đoán",number(c.threshold)],["Có giám sát dương",c.supported?.length],["Thiếu giám sát dương",c.unsupported?.join(", ")]]);
  const r=data.final_ranking;
  table("finalRanking",["Giao thức","MRR","Hit@1","Hit@3","Hit@5"],[["Oracle",r.oracle],["End-to-end",r.end_to_end]].map(([k,v])=>[k,number(v?.mrr),number(v?.hit_at_1),number(v?.hit_at_3),number(v?.hit_at_5)]));
  by("finalRanking").append(item("p",r.missed_detection+" incident bị bỏ sót · "+r.incidents+" incident Validation · nhãn đích tiêm lỗi yếu"));
  table("coverageTable",["Lớp","Train dùng được","Validation dùng được"],data.support.map(v=>[v.entity_type,v.train.nodes,v.validation.nodes]));
}
function show(name){
  const button=document.querySelector(`nav button[data-view="${CSS.escape(name)}"]`);
  if(!button)return;
  const panel=button.dataset.panel||name;
  for(const v of document.querySelectorAll(".view"))v.hidden=v.id!==panel;
  for(const b of document.querySelectorAll("nav button")){b.classList.toggle("active",b.dataset.view===name);if(b.dataset.view===name)by("title").textContent=b.textContent;}
  if(panel==="workspace"){timeline();incidentGraph();}if(panel==="research"&&graph.length)network();if(panel==="models")drawHistory();
  window.dispatchEvent(new CustomEvent("logrca-view",{detail:panel==="system"?name:panel}));
  if(button.dataset.anchor)requestAnimationFrame(()=>by(button.dataset.anchor)?.scrollIntoView({block:"start"}));
}
async function init(){
  [data,graph]=await Promise.all([read("/api/summary"),read("/api/dependencies")]);
  options(by("incident"),data.incidents.map((r,i)=>[r,`Incident ${i+1} · ${short(r)}`]));
  options(by("ranker"),data.ranking_options.map(k=>[k,k==="ensemble"?"Ensemble · ba seed":k]));
  by("ranker").value=data.best_ranker;
  options(by("classifier"),data.classification_models.map(k=>[k,k]));
  by("classifier").value="encoder_evidence_seed1305";
  options(by("scope"),[...new Set(graph.map(r=>r.case))].map(k=>[k,k]));
  by("incident").onchange=by("ranker").onchange=()=>workspace().catch(showError);by("scope").onchange=network;
  options(by("historyModel"),data.classification_models.map(k=>[k,k]));
  by("historyModel").value="encoder_evidence_seed1305";
  by("historyModel").onchange=()=>modelDetail().catch(showError);
  await modelDetail();
  researchSummary();models();metric("anomalyMetric",data.anomaly);metric("phaseMetric",data.phase);
  table("oof",["Fold","Train","OOF","Giao nhau"],Object.entries(data.oof||{}).map(([k,v])=>[k,v.train_incidents,v.oof_incidents,v.intersection]));
  by("graphLimit").textContent="Cạnh dịch vụ từ RE2. Các incident xếp hạng RE1-SS không có khóa cùng capture hoặc deployment.";
  await workspace();
}
const showError = e=>{by("error").textContent=e.message;by("error").hidden=false;};
for(const b of document.querySelectorAll("nav button"))b.onclick=()=>show(b.dataset.view);
window.addEventListener("resize",()=>{if(!by("workspace").hidden){timeline();incidentGraph();}if(!by("models").hidden)drawHistory();if(!by("research").hidden)network();});
by("upload").onchange=upload;
init().catch(showError);
