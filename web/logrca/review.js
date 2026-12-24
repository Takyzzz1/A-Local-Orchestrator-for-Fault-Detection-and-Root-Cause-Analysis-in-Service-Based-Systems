"use strict";
(() => {
  let context, cursor, timer, zoom=1, pan=0, drag=null, lastFocus, pointHits=[];
  const pref=(key,value)=>localStorage.getItem(key)||value;
  const theme=value=>{document.documentElement.dataset.theme=value;localStorage.setItem("logrca-theme",value);redraw();};
  function redraw(){
    if(active && !by("workspace").hidden){timeline();graphView();}
    if(detail && !by("models").hidden){drawHistory();heatmap();}
    if(graph.length && !by("research").hidden){network();reliability();}
  }
  function status(text){by("backendState").textContent=text;}
  window.addEventListener("offline",()=>status("Mất kết nối"));
  by("theme").onclick=()=>theme(document.documentElement.dataset.theme==="light"?"dark":"light");
  by("density").onclick=()=>{const c=document.body.classList.toggle("compact");localStorage.setItem("logrca-density",c?"compact":"normal");};
  by("sidebarToggle").onclick=()=>{
    const c=document.body.classList.toggle("collapsed");
    by("sidebarToggle").setAttribute("aria-expanded",String(!c));localStorage.setItem("logrca-sidebar",c?"closed":"open");
  };
  by("present").onclick=async()=>{
    const on=document.body.classList.toggle("presentation");
    by("present").setAttribute("aria-pressed",String(on));
    if(on&&!document.fullscreenElement)await document.documentElement.requestFullscreen?.().catch(()=>{});
    if(!on&&document.fullscreenElement)await document.exitFullscreen?.().catch(()=>{});
    redraw();
  };
  function route(replace=false){
    const current=document.querySelector("nav .active").dataset.view;
    const hash=new URLSearchParams({view:current,incident:by("incident").value,node:by("graphEntity").value,
      scope:by("sysScope").value,entity:by("sysNode").value,observed:by("sysClock").value});
    history[replace?"replaceState":"pushState"](null,"","#"+hash);
    by("breadcrumb").textContent=by("title").textContent+(current==="workspace"&&by("incident").value?" › "+short(by("incident").value):"");
  }
  const initial=new URLSearchParams(location.hash.slice(1));
  for(const b of document.querySelectorAll("nav button")){
    b.title=b.textContent;
    const jump=item("button",b.textContent);jump.onclick=()=>b.click();by("presentNav").append(jump);
    b.addEventListener("click",()=>route());
  }
  by("incident").addEventListener("change",()=>route());
  by("graphEntity").addEventListener("change",()=>route(true));
  async function restore(params){
    const view=params.get("view");
    if(view)show(view);
    window.dispatchEvent(new CustomEvent("logrca-restore-scope",{detail:{scope:params.get("scope"),node:params.get("entity"),observed:params.get("observed")}}));
    if([...by("incident").options].some(x=>x.value===params.get("incident"))&&by("incident").value!==params.get("incident")){
      by("incident").value=params.get("incident");await workspace();
    }
    if([...by("graphEntity").options].some(x=>x.value===params.get("node"))){
      by("graphEntity").value=params.get("node");graphView();
    }
    route(true);
  }
  window.addEventListener("popstate",()=>restore(new URLSearchParams(location.hash.slice(1))).catch(showError));
  const dialog=by("searchDialog");
  by("searchOpen").onclick=()=>{lastFocus=document.activeElement;dialog.showModal();by("searchQuery").focus();search();};
  dialog.addEventListener("close",()=>lastFocus?.focus());
  function search(){
    const query=by("searchQuery").value.toLowerCase();
    const entries=[
      ...[...document.querySelectorAll("nav button")].map(b=>[b.textContent,()=>b.click()]),
      ...[...by("incident").options].map(o=>[o.value,()=>{show("workspace");by("incident").value=o.value;by("incident").onchange();route();}]),
      ...[...by("graphEntity").options].map(o=>[o.value,()=>{show("workspace");selectNode(o.value);}]),
      ...[...by("historyModel").options].map(o=>[o.value,()=>{show("models");by("historyModel").value=o.value;modelDetail().catch(showError);route();}])
    ];
    by("searchResults").replaceChildren(...entries.filter(x=>x[0].toLowerCase().includes(query)).slice(0,14).map(([label,go])=>{
      const b=item("button",label);b.onclick=()=>{dialog.close();go();};return b;
    }));
  }
  by("searchQuery").oninput=search;
  document.addEventListener("keydown",e=>{
    if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==="k"){e.preventDefault();by("searchOpen").click();}
    if(e.ctrlKey||e.metaKey||e.altKey||dialog.open||/SELECT|INPUT|BUTTON|TEXTAREA/.test(e.target.tagName))return;
    if(document.body.classList.contains("presentation")&&["1","2","3","4"].includes(e.key)){
      document.querySelectorAll("nav button")[Number(e.key)-1].click();
    }
    if(!by("workspace").hidden&&e.key===" "){e.preventDefault();play();}
  });

  function selectNode(entity){
    if(![...by("graphEntity").options].some(x=>x.value===entity))return;
    by("graphEntity").value=entity;
    by("selectedEntity").textContent=entity;highlight(entity);
    classification(entity);graphView();route(true);
  }
  function highlight(id){
    for(const r of by("ranks").querySelectorAll("tbody tr")){
      const b=r.querySelector("button");
      r.dataset.selected=String(!!b&&(b.title===id||b.textContent===short(id)));
    }
  }
  by("graphEntity").addEventListener("change",()=>selectNode(by("graphEntity").value));
  by("nodeQuery").onchange=()=>{
    const q=by("nodeQuery").value.trim().toLowerCase();
    const choice=[...by("graphEntity").options].find(o=>o.value.toLowerCase().includes(q));
    if(q&&choice)selectNode(choice.value);
  };
  by("ranks").addEventListener("click",e=>{
    const b=e.target.closest("button");
    if(!b)return;
    const id=b.title || active?.ranking.find(r=>short(r.entity_id)===b.textContent)?.entity_id;
    if(!id)return;
    by("graphEntity").value=id;by("selectedEntity").textContent=id;highlight(id);graphView();route(true);
  });
  by("topRank").onchange=filterRanks;
  function filterRanks(){[...by("ranks").querySelectorAll("tbody tr")].forEach((r,i)=>r.hidden=by("topRank").value!=="all"&&i>=+by("topRank").value);}
  by("evidenceQuery").oninput=()=>{
    const q=by("evidenceQuery").value.trim().toLowerCase();
    by("evidence").querySelectorAll("details").forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(q));
  };
  function times(){return [...new Set((active?.series||[]).map(x=>x.end))].sort((a,b)=>a-b);}
  function updateCursor(){
    const timelineTimes=times();by("scrub").max=Math.max(0,timelineTimes.length-1);
    by("scrub").value=Math.min(Number(by("scrub").value),Number(by("scrub").max));
    cursor=timelineTimes[Number(by("scrub").value)];
    by("playTime").textContent=cursor?date(cursor):"Chưa có mốc";
    if(by("workspace").hidden)return;
    graphView();timeline();
    if(cursor&&timelineTimes.length>1){
      const cv=by("timeline"),p=cv.getContext("2d");
      const x=38+(cv.clientWidth-66)*(cursor-timelineTimes[0])/(timelineTimes.at(-1)-timelineTimes[0]);
      p.strokeStyle=getComputedStyle(document.documentElement).getPropertyValue("--accent");
      p.beginPath();p.moveTo(x,12);p.lineTo(x,cv.clientHeight-28);p.stroke();
    }
  }
  function step(byStep){
    by("scrub").value=Math.min(+by("scrub").max,Math.max(0,+by("scrub").value+byStep));updateCursor();
  }
  function play(){
    if(timer){clearInterval(timer);timer=null;by("play").textContent="Phát";return;}
    if(+by("scrub").value===+by("scrub").max)by("scrub").value=0;
    by("play").textContent="Tạm dừng";
    timer=setInterval(()=>{if(+by("scrub").value>=+by("scrub").max||by("workspace").hidden)play();else step(1);},1000/+by("speed").value);
  }
  by("play").onclick=play;by("prev").onclick=()=>step(-1);by("next").onclick=()=>step(1);by("scrub").oninput=updateCursor;
  by("speed").onchange=()=>{if(timer){play();play();}};
  new MutationObserver(()=>{
    if(timer)play();
    by("scrub").max=Math.max(0,times().length-1);by("scrub").value=by("scrub").max;
    const first=active?.ranking[0]?.entity_id;
    if(first&&[...by("graphEntity").options].some(o=>o.value===first)){
      by("graphEntity").value=first;by("selectedEntity").textContent=first;highlight(first);
    }
    filterRanks();updateCursor();
  }).observe(by("ranks"),{childList:true});
  const target=by("incidentGraph");
  function graphView(){
    if(by("graphLayout").value==="constellation")return constellation();
    pointHits=[];
    const items=(active?.graph||[]).filter(e=>e.entity_id===by("graphEntity").value);
    const [p,w,h]=canvas("incidentGraph");
    if(!items.length)return;
    const all=[...new Set(items.flatMap(e=>[e.from_start,e.to_start]))].sort((a,b)=>a-b);
    const x=t=>w/2+(36+(w-72)*all.indexOf(t)/Math.max(1,all.length-1)-w/2)*zoom+pan;
    const y=h*.56, css=getComputedStyle(document.documentElement);
    const accent=css.getPropertyValue("--accent"), muted=css.getPropertyValue("--muted");
    p.fillStyle=muted;p.strokeStyle=muted;
    for(const e of items){
      p.globalAlpha=cursor&&e.to_start>cursor?.24:.75;
      p.beginPath();p.moveTo(x(e.from_start),y);p.lineTo(x(e.to_start)-5,y);p.stroke();
      p.beginPath();p.moveTo(x(e.to_start)-5,y);p.lineTo(x(e.to_start)-10,y-3);p.lineTo(x(e.to_start)-10,y+3);p.fill();
    }
    for(const t of all){
      p.globalAlpha=cursor&&t>cursor?.25:1;p.fillStyle=accent;
      p.beginPath();p.arc(x(t),y,4,0,Math.PI*2);p.fill();
    }
    p.globalAlpha=1;p.fillStyle=muted;p.fillText("Cửa sổ quan sát →",15,20);
    by("incidentGraphInfo").textContent=items.length+" cạnh thời gian · điểm tương lai mờ theo con trỏ. Ranking giữ tại cutoff đã công bố.";
  }
  const fx=by("effects");
  document.body.dataset.effects=pref("logrca-effects","off");
  function effectButton(){
    const on=document.body.dataset.effects==="on";
    fx.setAttribute("aria-pressed",String(on));fx.textContent="Hiệu ứng · "+(on?"bật":"tắt");
  }
  fx.onclick=()=>{
    const value=document.body.dataset.effects==="on"?"off":"on";
    document.body.dataset.effects=value;localStorage.setItem("logrca-effects",value);effectButton();graphView();
  };
  effectButton();
  function constellation(){
    const [p,w,h]=canvas("incidentGraph");
    let all=[...by("graphEntity").options].map(o=>o.value);
    const selected=by("graphEntity").value, scores=new Map();
    for(const r of active?.series||[]){
      if((!cursor||r.end<=cursor)&&(!scores.has(r.entity_id)||r.end>=scores.get(r.entity_id).end))scores.set(r.entity_id,r);
    }
    const max=Math.max(.001,...[...scores.values()].map(r=>r.score));
    const ranks=new Map((active?.ranking||[]).map((r,i)=>[r.entity_id,i+1]));
    const css=getComputedStyle(document.documentElement);
    const filter=by("nodeFilter").value;
    if(filter==="alarm")all=all.filter(id=>scores.get(id)?.alarm);
    if(filter==="top")all=all.filter(id=>ranks.get(id)<=5);
    pointHits=all.map((id,i)=>{
      const theta=2*Math.PI*i/Math.max(all.length,1);
      const x=w/2+Math.cos(theta)*w*.34*zoom+pan,y=h/2+Math.sin(theta)*h*.32;
      const obs=scores.get(id),size=obs?4+7*Math.sqrt(obs.score/max):4;
      p.fillStyle=css.getPropertyValue(id===selected?"--accent":"--muted");
      p.strokeStyle=obs?.alarm?"#d58a18":css.getPropertyValue("--accent");
      if(obs?.alarm&&document.body.dataset.effects==="on"&&!matchMedia("(prefers-reduced-motion: reduce)").matches){p.shadowColor="#d58a18";p.shadowBlur=12;}
      p.beginPath();p.arc(x,y,size,0,Math.PI*2);p.fill();p.stroke();p.shadowBlur=0;
      if(id===selected||ranks.get(id)<=3){p.fillStyle=css.getPropertyValue("--ink");p.fillText((ranks.get(id)||"")+" "+short(id),x+9,y-7);}
      return [id,x,y];
    });
    by("incidentGraphInfo").textContent=all.length+" thực thể · kích thước theo điểm gần nhất · vòng vàng là cảnh báo. Chưa có cạnh liên dịch vụ đã xác minh.";
  }
  by("graphLayout").onchange=()=>{zoom=1;pan=0;graphView();};
  by("nodeFilter").onchange=()=>{by("graphLayout").value="constellation";graphView();};
  by("incidentGraph").addEventListener("keydown",e=>{
    if(e.key==="+"||e.key==="=")magnify(1.25);
    if(e.key==="-")magnify(.8);
    if(e.key.toLowerCase()==="f")by("fitGraph").click();
  });
  window.logrcaGraphView=graphView;
  function magnify(delta){zoom=Math.max(.5,Math.min(5,zoom*delta));graphView();}
  by("zoomIn").onclick=()=>magnify(1.25);by("zoomOut").onclick=()=>magnify(.8);
  by("fitGraph").onclick=()=>{zoom=1;pan=0;graphView();};
  by("fullGraph").onclick=()=>{if(document.fullscreenElement)document.exitFullscreen?.();else target.closest("article").requestFullscreen?.().catch(()=>{});};
  target.addEventListener("click",e=>{
    const node=pointHits.find(([,x,y])=>Math.hypot(e.offsetX-x,e.offsetY-y)<12);
    if(node)selectNode(node[0]);
  });
  target.addEventListener("mousemove",e=>{
    target.title=pointHits.find(([,x,y])=>Math.hypot(e.offsetX-x,e.offsetY-y)<12)?.[0]||"";
  });
  target.addEventListener("wheel",e=>{if(!e.ctrlKey)return;e.preventDefault();magnify(e.deltaY<0?1.15:.87);},{passive:false});
  target.addEventListener("pointerdown",e=>{drag=e.clientX;target.setPointerCapture(e.pointerId);});
  target.addEventListener("pointermove",e=>{if(drag!==null){pan+=e.clientX-drag;drag=e.clientX;graphView();}});
  target.addEventListener("pointerup",()=>drag=null);target.addEventListener("pointercancel",()=>drag=null);

  function heatmap(){}
  function reliability(){}
  function testPanel(){
    by("testState").textContent="Đang khóa trong Remediation V1 · không nạp dữ liệu đánh giá cuối kỳ";
    by("testModel").replaceChildren(item("p","Đánh giá cuối kỳ đang khóa. UI không yêu cầu endpoint, không hiển thị metric hoặc support."));
    by("testClassTable").replaceChildren();by("testResearch").replaceChildren();
    by("labCalibration").textContent="Chưa nạp dữ liệu đánh giá cuối kỳ.";
    by("labCheckpoint").replaceChildren(item("p","Thông tin đánh giá cuối kỳ đang khóa."));
    by("supportLimitsList").replaceChildren();by("heatLabel").textContent="Đang khóa.";
    by("heatGroup").disabled=true;by("heatZoom").disabled=true;
    by("testHeat").setAttribute("aria-label","Đang khóa; không có dữ liệu đánh giá cuối kỳ được nạp");
    by("reliability").setAttribute("aria-label","Đang khóa; không có dữ liệu đánh giá cuối kỳ được nạp");
  }
  function research(){
    const facts=context?.dataset||{};
    table("datasetFacts",["Đơn vị","Số lượng"],Object.entries(facts.totals||{}).map(([k,v])=>[k,number(v)])
      .concat([["Định danh runtime theo nguồn",number(facts.independent_runtime_identities)]]));
    const methods=context?.methods?.methods||[];
    options(by("methodSelect"),methods.map(m=>[m.method,m.method]));
    function display(){
      const selected=methods.find(m=>m.method===by("methodSelect").value);
      if(!selected)return;
      const formula={independent:"s = root(x)",sequential:"s = root([x, softmax(ℓ)₁])",weighted:"s = σ(α)·sᵣ + (1−σ(α))·ℓ₁",dense:"s = Dense([hᵣ, hₚ])",hybrid:"s = Dense([hᵣ, hₚ]) + σ(α)·sᵣ",projection:"s = Dense([hᵣ, Projection(hₚ)])",projection_weighted:"s = σ(α)·Dense([hᵣ, Projection(hₚ)]) + (1−σ(α))·sᵣ"};
      const joint=selected.training==="joint";
      by("methodLogic").replaceChildren(item("code",formula[selected.architecture]||"—"),
         item("code",joint?"L = CE(s_masked, y_root) + 0,3·CE(ℓ, y_phase)":"L = CE(s_masked, y_root)"),
         item("p",joint?"Gradient ranking đi vào nhánh pha.":selected.training==="independent"?"Nhánh pha nằm ngoài forward.":"Nhánh pha cố định, đặc trưng Train lấy theo OOF nhóm."));
      table("methodDetail",["Seed","Kiến trúc","Loss","MRR Oracle","MRR End-to-End","Gradient ranking → GNN1"],
        selected.seeds.map(s=>[s.seed,selected.architecture,s.timing_replay.loss,number(s.oracle.mrr),number(s.end_to_end.mrr),number(s.gradient)]));
    }
    by("methodSelect").onchange=display;display();
    const provenance=context?.provenance||{};
    const common=[
      ["Quan sát nguồn","Bản ghi có timestamp và entity ID; provenance của cửa sổ được ghi trong artifact.",provenance.window_features],
      ["Trích xuất","Log có dấu, observation mask và tuổi phép đo. Một cửa sổ có 13 đặc trưng."],
      ["GNN0","71 logits → temperature scaling → phân phối xác suất.",provenance.gnn0],
      ["DKG","Phân phối GNN0 là metadata. Cạnh thời gian có quan sát; node Unknown được giữ.",provenance.gnn0_graph],
      ["GNN1","GATv2 + GRU độc lập. Hai cửa sổ đầu vào [B, 2, 13]; điểm bất thường từ sai số dự báo có mask.",provenance.gnn1],
      ["Fusion / Projection","Nhánh phase đi cùng ranker. Projection chỉ dùng ở phương pháp có projection."],
      ["GNN2","Root ranker dùng [ứng viên, 3, 13] trước cutoff. Ensemble dùng hạng nghịch đảo từ ba seed.",...(provenance.gnn2||[])],
      ["GNN3","Nhánh development Frozen Fusion chuyển embedding và logits thực tế từ GNN2. GNN3 cần action candidates có bằng chứng để xếp hạng."]
    ];
    const paths={architecture:common,
      inference:[...common.slice(0,4),["Nhánh song song","Cửa sổ → GNN1 riêng và cửa sổ → phase/ranker GNN2. Cảnh báo GNN1 quyết định ca nào được tính vào end-to-end."],...common.slice(4)],
      gradient:[["Ranking loss","Masked listwise CE; cộng phase CE trọng số 0,3 ở Joint."],
                ["Fusion","Weighted, dense, hybrid và projection có forward khác nhau."],
                ["Nhánh phase","Gradient ranking đi qua phase ở Joint. Frozen dùng đầu vào OOF và giữ nhánh phase cố định."]]};
    function pipeline(){
      const mode=by("pipelineMode").value, steps=paths[mode], board=by("pipelineBoard");
      board.dataset.mode=mode;board.replaceChildren();
      const choose=i=>{
        const [name,desc,...refs]=steps[i];
        board.querySelectorAll("button").forEach((btn,j)=>btn.setAttribute("aria-pressed",String(i===j)));
        by("pipelineDetail").replaceChildren(item("h3",name),item("p",desc),...refs.filter(Boolean).map(ref=>{
          const group=item("p","");group.append(item("code",ref.path),item("small",ref.sha256?" · SHA-256 "+ref.sha256:""));return group;
        }));
      };
      function lane(indices,label){
        const group=item("div","");group.className="pipeline-lane";
        if(label){const badge=item("span",label);badge.className="pipeline-label";group.append(badge);}
        indices.forEach((i,position)=>{
          if(position){const arrow=item("span",mode==="gradient"?"⇢":"→");arrow.className="pipeline-arrow";arrow.setAttribute("aria-hidden","true");group.append(arrow);}
          const b=item("button",steps[i][0]);b.onclick=()=>choose(i);group.append(b);
        });board.append(group);
      }
      if(mode==="inference"){lane([0,1,2,3],"Metadata");lane([4,5],"Phát hiện");lane([6,7,8],"Xếp hạng");}
      else lane(steps.map((_,i)=>i),"");
      choose(0);
    }
    by("pipelineMode").onchange=pipeline;pipeline();
  }
  async function boot(){
    theme(pref("logrca-theme",matchMedia("(prefers-color-scheme: light)").matches?"light":"dark"));
    document.body.classList.toggle("compact",pref("logrca-density","normal")==="compact");
    document.body.classList.toggle("collapsed",pref("logrca-sidebar","open")==="closed");
    const researchResult=await Promise.allSettled([read("/api/research-context")]);
    if(researchResult[0].status==="fulfilled"){context=researchResult[0].value;research();}
    status(researchResult[0].status==="fulfilled"?"API nghiên cứu · đã kết nối":"Bảng nghiên cứu tĩnh · API chưa khả dụng");
    testPanel();
    if(!active){
      await new Promise(resolve=>{
        const watcher=new MutationObserver(()=>{if(active){watcher.disconnect();resolve();}});
        watcher.observe(by("ranks"),{childList:true});setTimeout(()=>{watcher.disconnect();resolve();},5000);
      });
    }
    await restore(initial);
    updateCursor();
  }
  window.addEventListener("logrca-view",e=>{
    window.scrollTo(0,0);
    if(e.detail==="models")heatmap();
    if(e.detail==="research")reliability();
    if(e.detail==="workspace")updateCursor();
  });
  window.addEventListener("resize",redraw);
  let actionTransferRequest=0;
  async function transferStudy(view){
    if(by("transfer-study-"+view))return;
    const [data,references,weak]=await Promise.all([read("/api/gnn3-transfer"),read("/api/gnn3-reference"),read("/api/gnn3-weak")]);
    if(!data.dimensions||by("transfer-study-"+view))return;
    const box=item("details","");box.id="transfer-study-"+view;box.className="panel";
    box.append(item("summary","GNN2 → GNN3 · Chuyển đặc trưng thực tế"));
    if(view==="pipeline"){
      const dims=data.dimensions;
      box.append(item("p","Frozen Fusion development · "+data.incidents+" incident Validation"),
        item("p","Mỗi ứng viên: GNN2 hidden "+dims.gnn2_hidden.join(" × ")+" · logits, probabilities và rank theo "+dims.ranking_logits+" seed."),
        item("p","GNN0 context "+dims.gnn0_prefix_context+" · GNN1 temporal "+dims.gnn1_temporal+" · anomaly "+dims.gnn1_anomaly+
          " · DKG "+dims.dkg_features+" · evidence "+dims.evidence_features+"."),item("p","Action encoder và learned GNN3: unavailable."));
    }else{
      const m=references.manifest;
      box.append(item("p","Nhãn tham khảo Tier C: "+(m.tiers?.C??0)+
        " · nhãn xác minh: "+data.action_labels+" · bước optimizer: "+(references.training.optimizer_steps??0)),
        item("p","Teacher–student development · "+(weak.training.optimizer_steps??0)+" optimizer steps · "+
          (weak.evaluation.fit_incidents??0)+" ca fit · "+(weak.evaluation.development_holdout_incidents??0)+" ca giữ riêng."),
        item("p","Chỉ số đo agreement với Teacher trên cặp có nhãn. Chưa có đánh giá thành công phục hồi."));
      const ablation=item("div","");ablation.id="weak-ablation-"+view;box.append(ablation);
      by(view).append(box);
      table(ablation.id,["Cấu hình · seed","Hit@1 fit","Hit@1 giữ riêng","NDCG giữ riêng"],
        Object.entries(weak.ablation.runs||{}).filter(([,r])=>r.optimizer_steps).map(([name,r])=>
          [name,number(r.train_known_only?.hit1),number(r.held_known_only?.hit1),number(r.held_known_only?.ndcg)]));
      return;
    }
    by(view).append(box);
  }
  async function transferWorkspace(){
    const panel=document.querySelector(".action-panel");
    const initial=by("incident").value;
    if(!panel||!initial)return;
    const attempt=++actionTransferRequest;
    try{
      const query=new URLSearchParams({incident:initial});
      const [row,reference,weak]=await Promise.all([read("/api/gnn3-transfer?"+query),read("/api/gnn3-reference?"+query),
        read("/api/gnn3-weak?"+query)]);
      if(attempt!==actionTransferRequest)return;
      const section=by("transfer-workspace")||item("details","");
      section.id="transfer-workspace";
      section.replaceChildren(item("summary","Ứng viên chuyển từ GNN2 · development"),
        item("p","Cutoff "+date(row.cutoff)),item("code",row.graph_snapshot_sha256),
        ...row.candidates.map(candidate=>{
          const info=item("details","");
          info.append(item("summary",candidate.rank+". "+short(candidate.entity_id)+" · softmax theo seed "+
            candidate.masked_probabilities.map(number).join(" / ")),
            item("p","Cửa sổ quan sát "+date(candidate.evidence.first_window_start)+" → "+date(candidate.evidence.last_window_end)),
            item("p",candidate.evidence.source),item("code",candidate.evidence.sha256));
          return info;
        }),
        item("p","Serving V1 · các đề xuất bên dưới là tham khảo offline."),
        ...weak.conditional_teacher_references.map(label=>{
          const note=item("details","");
          note.append(item("summary","Teacher Tier C · "+label.action_type+" · grade "+label.relevance_grade),
            item("p",label.annotation_rationale),item("p","Đích "+short(label.action_target)),
            item("p",label.preconditions.join(" · ")),item("p",label.supporting_evidence_ids.join(" · ")),
            item("p","Chưa xác minh thực thi hoặc phục hồi."));
          return note;
        }),
        ...reference.labels.map(label=>{
          const annotation=item("details","");
          annotation.append(item("summary","Nhãn tham khảo Tier "+label.evidence_tier+" · "+label.action_type),
            item("p",label.action_description),item("p","Đích "+label.action_target),
            item("p",label.annotation_rationale),item("p",label.preconditions.join(" · ")),
            item("p","Bằng chứng "+label.supporting_evidence_ids.join(" · ")),
            item("p","Thực thi và phục hồi: chưa xác minh."));
          return annotation;
        }));
      const reveal=item("button","Xem điểm Student thử nghiệm");
      const student=item("div","");
      reveal.onclick=async()=>{
        reveal.disabled=true;
        try{
          const scores=await read("/api/gnn3-student?"+query);
          student.replaceChildren(item("p","Điểm chưa hiệu chỉnh · checkpoint "+scores.checkpoint_sha256.slice(0,12)),
            ...scores.pairs.slice(0,5).map(pair=>item("p",short(pair.entity_id)+" · "+pair.candidate+" · "+number(pair.score))));
        }catch(error){student.textContent=error.message;reveal.disabled=false;}
      };
      section.append(reveal,student);
      panel.append(section);
    }catch(error){if(attempt===actionTransferRequest)by("transfer-workspace")?.remove();}
  }
  window.addEventListener("logrca-view",event=>{
    if(["pipeline","models","research"].includes(event.detail))transferStudy(event.detail).catch(console.warn);
    if(event.detail==="workspace")transferWorkspace();
  });
  by("incident").addEventListener("change",transferWorkspace);
  boot().catch(showError);
})();
