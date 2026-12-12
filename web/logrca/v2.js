"use strict";
(() => {
 let catalog, range, stamp=0, cached;
 const selected=()=>[by("v2Case").value,by("v2TraceId").value];
 const message=e=>{by("v2Clock").textContent=e.message;};
 function spans(result){
   by("v2Clock").textContent=(result.at_us?new Date(result.at_us/1000).toISOString():"—")+
      " · "+result.spans.length+" span đã hoàn tất · "+result.edges.length+" cạnh quan sát";
   if(!result.spans.length){by("v2Waterfall").textContent="Chưa có span hoàn tất ở mốc này.";return;}
   const width=Math.max(1,result.last_us-result.first_us);
   table("v2Waterfall",["Dịch vụ / operation","Parent","Waterfall","Thời lượng","Trạng thái","Bằng chứng"],
     result.spans.map(s=>{
       const rail=item("div","");rail.className="v2-span";
       const bar=item("span","");bar.style.left=(100*(s.start_us-result.first_us)/width)+"%";bar.style.width=Math.max(.1,100*s.duration_us/width)+"%";
       rail.append(bar);rail.title=new Date(s.start_us/1000).toISOString()+" → "+new Date(s.end_us/1000).toISOString();
       const evidence=item("details","");evidence.append(item("summary",s.span_id),item("code",s.provenance.raw_sha256));
       return [(s.service||"—")+" · "+(s.operation||"—"),s.parent_span_id||"—",rail,number(s.duration_us/1000)+" ms",s.status_code??"—",evidence];
     }));
 }
 async function refresh(reset=false,doImpact=false){
   const sequence=++stamp,[scope,id]=selected();
   if(!scope||!id)return;
   by("v2Clock").textContent="Đang đọc evidence RE2…";
   const q=new URLSearchParams({case:scope,trace:id});
   if(!reset&&range)q.set("at_us",String(Math.round(range.first+(range.last-range.first)*Number(by("v2Time").value)/100)));
   if(doImpact&&by("v2Service").value)q.set("service",by("v2Service").value);
   const result=await read("/api/v2/snapshot?"+q);
   if(sequence!==stamp)return;
   range={first:result.first_us,last:result.last_us};if(reset)by("v2Time").value=100;
   const previous=by("v2Service").value;
   options(by("v2Service"),[["","Chọn dịch vụ"],...result.nodes.map(n=>[n.service,n.service])]);
   if([...by("v2Service").options].some(o=>o.value===previous))by("v2Service").value=previous;
   spans(result);
   if(result.impact){
     const a=result.impact;
     table("v2Impact",["Loại đường","Phạm vi quan sát"],[
        ["Caller phía upstream (đọc ngược cạnh)",Object.values(a.potential_upstream_callers).map(v=>v.join(" ← ")).join(" · ")||"—"],
        ["Dependency phía downstream",Object.values(a.observed_downstream_dependencies).map(v=>v.join(" → ")).join(" · ")||"—"]]);
   } else by("v2Impact").textContent="Chọn dịch vụ để xem đường có thể truy tới trong snapshot.";
 }
 by("v2Trace").addEventListener("toggle",async()=>{
   if(!by("v2Trace").open||catalog)return;
   try{
     catalog=(await read("/api/v2/trace-catalog")).scopes;
     options(by("v2Case"),Object.keys(catalog).map(k=>[k,k]));
     chooseCase();
   }catch(e){message(e);}
 });
 function chooseCase(){
   options(by("v2TraceId"),(catalog[by("v2Case").value]||[]).map(r=>[r.trace_id,r.trace_id]));
   refresh(true).catch(message);
 }
 by("v2Case").onchange=chooseCase;
 by("v2TraceId").onchange=()=>refresh(true).catch(message);
 by("v2Time").onchange=()=>refresh().catch(message);
 by("v2Service").onchange=()=>refresh(false,true).catch(message);
 by("v2Report").addEventListener("toggle",async()=>{
   if(!by("v2Report").open)return;
   try{
     cached||=await read("/api/v2/research");
     const r=cached.sample;
     if(!r){by("v2Incident").textContent="Chưa có replay V2 đã lưu.";return;}
     table("v2Incident",["Incident","Cảnh báo","Top 3 điểm ranking","GNN3"],[[r.incident_id,r.alarms.length,
       r.ranking.slice(0,3).map(x=>short(x.entity_id)+" · "+number(x.score)).join(" / "),r.actions]]);
     by("v2Download").hidden=false;
   }catch(e){by("v2Incident").textContent=e.message;}
 });
 by("v2Download").onclick=()=>{
   const blob=new Blob([JSON.stringify(cached.sample,null,2)],{type:"application/json"});
   const u=URL.createObjectURL(blob),a=item("a","");
   a.href=u;a.download="logrca-v2-incident.json";a.click();setTimeout(()=>URL.revokeObjectURL(u),2000);
 };
 by("v2TensorPanel").addEventListener("toggle",async()=>{
   if(!by("v2TensorPanel").open)return;
   try{
     cached||=await read("/api/v2/research");
     const t=cached.research?.tensor_contract;
     if(!t){by("v2Tensor").textContent="Chưa có hợp đồng tensor V2.";return;}
     table("v2Tensor",["Đường dữ liệu","Tensor / bằng chứng"],[
       ["GNN0 → GNN1",t.entity_context.join(" × ")+" · hidden, phân phối, confidence và entropy"],
       ["Cửa sổ dự báo",t.forecast_history.join(" × ")],
       ["GNN1 ngoài fold → GNN2",t.out_of_fold_channels+" kênh: hidden và log sai số"],
       ["Projection",t.projection_channels+" kênh"],
       ["Cách kết hợp",t.rank_representation],
       ["SHA-256 GNN0",t.upstream_checkpoint_sha256]]);
   }catch(e){by("v2Tensor").textContent=e.message;}
 });
 const panel=by("v2LabPanel");
 by("models").append(panel);
 const pilot= item("details","");
 pilot.id="v22Pilot";
 pilot.className="panel";
 pilot.append(item("summary","V2.2 · Replay pilot RE2"));
 const caseSelect=item("select","");
 caseSelect.setAttribute("aria-label","Capture RE2 V2.2");
 const timeline=item("input","");
 timeline.type="range"; timeline.min=0; timeline.max=4; timeline.value=4;
 timeline.setAttribute("aria-label","Mốc snapshot");
 const output=item("div","");
 const reportButton=item("button","Tải báo cáo incident");
 pilot.append(caseSelect,timeline,reportButton,output);
 by("v2Report").after(pilot);
 let pilotData;
 const drawPilot=()=>{
   if(!pilotData)return;
   const r=pilotData.replay,f=r.frames[Number(timeline.value)];
   const when=new Date(f.at_us/1000).toISOString();
   const matches=pilotData.inference?.frames.filter(w=>w.window_end*1000000<=f.at_us)||[];
   const predictions=matches.at(-1)?.candidates||[];
   output.replaceChildren(item("p",when+" · "+f.spans.length+" span hoàn tất · "+f.calls.length+" lượt gọi quan sát"),
     item("p","Phạm vi "+r.evidence.scope+" · Đích tiêm lỗi "+r.evidence.injected_target+" · GNN3 unavailable"));
   if(pilotData.evaluation){
     const ev=pilotData.evaluation;
     output.append(item("p","Đánh giá offline · Có cảnh báo trong "+ev.pre_windows_any_alert+"/"+ev.pre_windows+
       " cửa sổ trước tiêm lỗi · Oracle MRR theo cửa sổ "+number(ev.oracle_mrr)));
   }
   const add=(id,title,heads,rows)=>{
     const section=item("details",""); section.append(item("summary",title));
     const target=item("div","");target.id=id;section.append(target);output.append(section);
     table(id,heads,rows);
     return section;
   };
   add("v22Ranking","Root candidates · cửa sổ metrics đã đóng",["Dịch vụ","Anomaly","Cảnh báo","Điểm ranking"],
      predictions.map(p=>[p.service,number(p.anomaly),p.alert?"Có":"—",number(p.rank_score)])).open=true;
   const calls=[...new Set(f.calls.map(edge=>edge.serviceName_parent+" → "+edge.serviceName_child))];
   add("v22Dependencies","DKG · phụ thuộc quan sát",["Quan hệ CALLS trong snapshot"],calls.map(edge=>[edge]));
   add("v22Waterfall","Trace waterfall · tối đa 60 span hiển thị",["Dịch vụ / operation","Waterfall","Span","Parent"],
      f.spans.slice(0,60).map(s=>{
        const first=Math.min(...f.spans.map(a=>a.startTime)), extent=Math.max(1,f.at_us-first);
        const rail=item("div","");rail.className="v2-span";
        const bar=item("span","");bar.style.left=(100*(s.startTime-first)/extent)+"%";
        bar.style.width=Math.max(.1,100*s.duration/extent)+"%";rail.append(bar);
        return [s.serviceName+" · "+(s.operationName||"—"),rail,s.spanID,s.parentSpanID||"—"];
      }));
   add("v22Measurements","Metrics · mẫu gần nhất",["Tên","Giá trị"],Object.entries(f.metrics[0]||{}).filter(([k])=>k!=="time"));
   add("v22Evidence","Evidence Explorer",["Tệp nguồn","SHA-256"],Object.entries(r.evidence.source_sha256));
 };
 const loadPilot=async()=>{
   pilotData=await read("/api/v22/pilot?"+new URLSearchParams({case:caseSelect.value}));
   drawPilot();
 };
 pilot.addEventListener("toggle",async()=>{
   if(!pilot.open||caseSelect.options.length)return;
   try{
     const {cases}=await read("/api/v22/pilot");
     if(!cases.length){output.textContent="Chưa có artifact pilot.";return;}
     options(caseSelect,cases.map(key=>[key,key]));
     await loadPilot();
   }catch(e){output.textContent=e.message;}
 });
 caseSelect.onchange=()=>loadPilot().catch(e=>{output.textContent=e.message;});
 timeline.oninput=drawPilot;
 reportButton.onclick=()=>{
   if(!pilotData)return;
   const href=URL.createObjectURL(new Blob([JSON.stringify(pilotData,null,2)],{type:"application/json"}));
   const a=item("a","");a.href=href;a.download=caseSelect.value+".json";a.click();
   setTimeout(()=>URL.revokeObjectURL(href),2000);
 };
 const renderV22=async(view)=>{
   const report=await read("/api/v22/research");
   if(!report.comparison||by("v22-"+view))return;
   const area=item("article","");
   area.id="v22-"+view;area.className="panel";
   const target=item("div","");target.id="v22-data-"+view;
   area.append(item("h2","LogRCA V2.2 · Shared detector"),item("p",report.scope),target);
   by(view).append(area);
   table(target.id,["Cấu hình","Seed","Incident F1","Oracle MRR","E2E MRR"],
     report.comparison.map(r=>[r.mode,r.seeds,number(r.incident_f1),number(r.oracle_mrr),number(r.e2e_mrr)]));
 };
 let v21;
 const loadV21=async()=>v21||=(await read("/api/v21/research"));
 by("v2TensorPanel").addEventListener("toggle",async()=>{
   if(!by("v2TensorPanel").open)return;
   try{
     const t=(await loadV21()).tensor_contract;
     if(!t||by("v21Tensor"))return;
     const section=item("div","");
     section.id="v21Tensor";
     section.append(item("h4","Hợp đồng tensor V2.1"),item("p",t.context_policy),
       item("p","GNN0 "+t.checkpoint+" · SHA-256 "+t.upstream_sha256),
       item("p","Context "+t.context_shape.join(" × ")+" · lịch sử "+t.history_shape.join(" × ")+" · OOF "+t.oof),
       item("p",t.gate+" · α trung vị theo seed "+Object.values(t.gate_weights).map(w=>number(w["0.5"])).join(" / ")),
       item("p",t.joint));
     by("v2Tensor").after(section);
   }catch(e){console.warn(e);}
 });
 window.addEventListener("logrca-view",async e=>{
   if(e.detail!=="models"&&e.detail!=="research")return;
   renderV22(e.detail).catch(console.warn);
   try{
     cached||=await read("/api/v2/research");
     const r=cached.research;
     if(!r?.development)return;
     panel.hidden=false;
     const experimental=await loadV21().catch(()=>null);
     if(experimental?.comparison){
       panel.querySelector("h2").textContent="LogRCA V1, V2 và V2.1 · Development";
       table("v2Lab",["Cấu hình","Phạm vi","Chỉ số","Giá trị","Seed"],experimental.comparison.map(a=>[
         a.variant,a.scope,a.metric,number(a.mean??a.value)+(a.sd==null?"":" ± "+number(a.sd)),a.seeds??"—"]));
     }else{
       table("v2Lab",["Cấu hình","Phạm vi","Chỉ số","Giá trị"],r.development.map(a=>[a.variant,a.scope,a.metric,number(a.value)]));
     }
     by("v2Protocol").textContent=r.protocol;
   }catch(e){by("v2Protocol").textContent=e.message;}
 });
 by("v2TensorPanel").addEventListener("toggle",async()=>{
   if(!by("v2TensorPanel").open||by("v22Flow"))return;
   try{
     const r=await read("/api/v22/research");
     if(!r.flow)return;
     const note=item("p",r.flow);note.id="v22Flow";
     by("v2TensorPanel").append(note);
   }catch(e){console.warn(e);}
 });
})();
