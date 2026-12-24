const qs = (selector) => document.querySelector(selector);
const el = (tag, value, parent) => {
  const node = document.createElement(tag);
  node.textContent = value ?? '';
  parent?.append(node);
  return node;
};
const language = () => qs('#languageSelect').value;
const tr = (vi,en) => language()==='vi'?vi:en;
const pct = n => n==null?'—':`${(100*n).toFixed(1)}%`;
const number = n => n==null?'—':Number(n).toFixed(2);
const views={
 overview:['Tổng quan','Overview'],topology:['Sơ đồ topology','Topology'],
 infrastructure:['Hạ tầng','Infrastructure'],applications:['Ứng dụng','Applications'],
 telemetry:['Telemetry','Telemetry'],incidents:['Sự cố','Incident windows'],
 workspace:['Điều tra nguyên nhân','Root-cause investigation'],impact:['Phân tích ảnh hưởng','Impact'],
 replay:['Phát lại','Evidence replay'],reports:['Báo cáo','Report'],pipeline:['Pipeline','Pipeline'],
 models:['Mô hình và đánh giá','Models and evaluation'],dataset:['Dữ liệu','Dataset'],research:['Nghiên cứu','Research']
};
const metrics=[
 ['T1','P1','79,78% / 99,83%','85,88% / 100%'],
 ['T2','P1','86,30% / 99,83%','88,31% / 99,55%'],
 ['TP','max_z','77,90% / 100%','79,93% / 86,73%'],
 ['TP','E1-GATv2','86,60% / 51,82%','87,27% / 47,10%'],
 ['T0','resolver','—','100% / 58,43%'],
 ['T4a','LR (forced classification)','74,37% / 100%','82,82% / 100%']
];

function card(target,label,title){
  const node=el('article',null,target);
  node.className='d4-card';
  el('span',label,node).className='eyebrow';
  el('h3',title,node);
  return node;
}
function table(target,heads,rows){
  const t=el('table',null,target), h=t.createTHead().insertRow(),body=t.createTBody();
  heads.forEach(v=>el('th',v,h));
  for(const row of rows){const r=body.insertRow();for(const value of row)el('td',value,r);}
  return t;
}
function workflowFigure(parent){
  const figure=el('figure',null,parent);figure.className='workflow-figure';
  const image=el('img',null,figure);
  image.src=`/v3/workbench-overview-${language()}.svg?v=20261212`;
  image.alt=tr('Sơ đồ luồng: dữ liệu đầu vào, kiểm tra thời gian, đồ thị dịch vụ, các nhiệm vụ chẩn đoán và kết quả có thể từ chối.','Workflow diagram: input data, time checks, service graph, diagnostic tasks, and a result that may abstain.');
  const caption=el('figcaption',tr('Luồng sản phẩm hiện tại · kết quả RCAEval thuộc development – kiểm định chéo.','Current product flow · RCAEval results are development cross-validation.'),figure);
  caption.className='muted';
  return figure;
}
function callEvidence(input){
  const cutoff=input.observation_start;
  const beforeCutoff=row=>row&&Number.isFinite(row.time)&&row.time<cutoff;
  const pairKey=(caller,callee)=>JSON.stringify([caller,callee]);
  const observations=new Map(),calls=new Map(),spans=new Map();
  for(const edge of Array.isArray(input.dependencies)?input.dependencies:[]){
    if(!beforeCutoff(edge))continue;
    const key=pairKey(edge.caller,edge.callee);
    observations.set(key,(observations.get(key)??0)+1);
  }
  for(const span of Array.isArray(input.spans)?input.spans:[]){
    if(beforeCutoff(span)&&span.trace_id&&span.span_id&&span.service)
      spans.set(JSON.stringify([span.trace_id,span.span_id]),span);
  }
  let linked=0;
  for(const span of spans.values()){
    const parent=spans.get(JSON.stringify([span.trace_id,span.parent_span_id]));
    if(!parent||parent.service===span.service)continue;
    const key=pairKey(parent.service,span.service);
    calls.set(key,(calls.get(key)??0)+1);
    linked++;
  }
  return {observations,calls,pairKey,linked};
}

function timelineChart(parent, series){
  if(!series?.length)return false;
  for(const row of series){
    if(!row.points.length)continue;
    const legend=el('p',`${row.service} · ${row.metric}`,parent);
    const svg=(tag,attrs,target)=>{
      const node=document.createElementNS('http://www.w3.org/2000/svg',tag);
      for(const [key,value] of Object.entries(attrs))node.setAttribute(key,value);
      target.append(node);return node;
    };
    const root=svg('svg',{viewBox:'0 0 660 136',class:'d4-metric',role:'img','aria-label':legend.textContent},parent);
    const y=row.points.map(p=>p[1]),lo=Math.min(...y),hi=Math.max(...y),scale=hi-lo||1;
    const x=t=>36+(t+180)*2.5;
    svg('line',{x1:x(0),x2:x(0),y1:10,y2:108,stroke:'#f6b363','stroke-dasharray':'5 5'},root);
    svg('polyline',{points:row.points.map(([t,v])=>`${x(t)},${95-78*(v-lo)/scale}`).join(' '),fill:'none',stroke:'#6ee3ce','stroke-width':2},root);
    svg('text',{x:x(0)+5,y:126,fill:'#f6b363'},root).textContent=tr('Mốc quan sát','Observation start');
    svg('text',{x:36,y:126,fill:'#abd1db'},root).textContent='−180 s';
    svg('text',{x:594,y:126,fill:'#abd1db'},root).textContent='+60 s';
  }
  return true;
}
function download(filename,text,type){
  const url=URL.createObjectURL(new Blob([text],{type}));
  const a=el('a');a.href=url;a.download=filename;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
const unavailable=(parent,vi,en)=>el('p',tr(vi,en),parent);
async function request(path,options){
  const response=await fetch(path,options),value=await response.json();
  if(!response.ok)throw Error(value.detail??response.status);
  return value;
}

export function installD4(bridge){
  let view='overview',result=null,payload=null;
  const scopeSelect=qs('#sampleScope');
  const modelSelect=qs('#modelSelect');
  const edgeSelect=qs('#edgeControl');
  const modelStatus=qs('#modelStatus');
  const liveMethods={P1:'p1',P3:'dense'};
  const replayOnly=new Set(['P0','G2']);

  function updateModelOptions(){
    const live=scopeSelect.value==='new';
    for(const option of modelSelect.options){
      if(replayOnly.has(option.value))option.disabled=live;
    }
    if(modelSelect.selectedOptions[0]?.disabled)modelSelect.value='P1';
    const edgeComparison=!live&&!replayOnly.has(modelSelect.value);
    edgeSelect.disabled=!edgeComparison;
    qs('#runControl').disabled=!edgeComparison;
    if(!edgeComparison)edgeSelect.value='normal';
    modelStatus.textContent=live
      ?tr('P0 và G2 chỉ có kết quả phát lại.','P0 and G2 support replay only.')
      :tr('Mô hình phát lại áp dụng cho T2.','Replay model choice applies to T2.');
  }
  const evidence=()=>result?.stages;
  const marks=new Map();
  const target=qs('#d4Details');
  const mark=(button,id,value)=>{
    if(marks.get(id)===value)marks.delete(id);else marks.set(id,value);
    for(const b of button.parentElement.querySelectorAll('button'))b.setAttribute('aria-pressed',String(marks.get(id)===b.dataset.value));
  };
  const outcome=(title,s)=>`${title} · ${s?.abstain?'—':pct(s?.confidence)}`;
  function recommendations(parent,interactive){
    const r=result?.recommendation;
    const box=card(parent,'T4',tr('Đề xuất xử lý','Investigation recommendations'));
    if(!r){unavailable(box,'Chọn mẫu hoặc phân tích snapshot để xem đề xuất.','Load a sample or analyze a snapshot.');return;}
    const root=result.stages.root;
    const abstain=root.abstain!==false;
    el('p',abstain?tr('Chưa đủ chắc chắn để chốt nguyên nhân gốc.','Insufficient confidence to identify the root.'):r.conclusion,box);
    if(Number.isFinite(root.threshold))el('small',`T2 ${pct(root.confidence)} · γ* ${pct(root.threshold)}`,box);
    if(abstain&&(root.candidates??root.ranking??[]).length){
      table(box,[tr('Ứng viên','Candidate'),tr('Độ tin cậy','Confidence')],
        (root.candidates??root.ranking).slice(0,3).map(x=>[result.names[x.node],pct(x.confidence)]));
    }
    for(const e of r.evidence.filter(e=>e.text!==r.conclusion))el('p',`${e.text} [${e.source}]`,box).title=e.tooltip??'';
    if(r.fault_family&&!abstain){
      const f=r.fault_family;
      el('h4',f.above_threshold?tr('Chắc chắn cao','High confidence'):tr('Khả năng cao nhất','Most likely'),box);
      el('p',`${f.family} · ${pct(f.confidence)} · ${f.provenance}`,box);
      el('small',tr(f.label,'Forced accuracy: ~74% (fault-type) / ~83% (system), development cross-validation.'),box);
    }
    const items=abstain?r.checks.filter(item=>!item.risk||item.risk==='low'):
      [...r.checks,...r.actions,...(r.fault_family?.checks??[]),...(r.fault_family?.actions??[])];
    for(const [i,item] of items.entries()){
      const row=el('p',item.text+' ',box);
      if(item.risk){
        const low=item.risk==='low',high=item.risk==='high';
        const chip=el('span',low?tr('Rủi ro thấp','Low risk'):high?tr('Rủi ro cao','High risk'):tr('Rủi ro trung bình','Medium risk'),row);
        chip.className=`status ${low?'ok':'degraded'}`;
        chip.title=low?tr('Kiểm tra ít ảnh hưởng.','Low-impact check.'):tr('Có thể ảnh hưởng hệ thống. Cần người vận hành xác nhận.','May affect the system. Operator confirmation is required.');
      }
      if(interactive)for(const [v,t] of [['checked',tr('Đã kiểm tra','Checked')],['skipped',tr('Bỏ qua','Skip')]]){
        const b=el('button',t,row);b.className='button ghost';b.dataset.value=v;b.setAttribute('aria-pressed',String(marks.get(i)===v));
        b.onclick=()=>mark(b,i,v);
      }
    }
    if(r.watch.length){
      const steps=new Map();
      if(root.root!=null){
        const neighbors=new Map();
        for(const [source,dest] of result.edges){
          if(!neighbors.has(source))neighbors.set(source,[]);
          if(!neighbors.has(dest))neighbors.set(dest,[]);
          neighbors.get(source).push(dest);
          neighbors.get(dest).push(source);
        }
        steps.set(root.root,0);
        const queue=[root.root];
        for(const node of queue)for(const neighbor of neighbors.get(node)??[]){
          if(!steps.has(neighbor)){
            steps.set(neighbor,steps.get(node)+1);
            queue.push(neighbor);
          }
        }
      }
      const unavailableHops=root.root==null
        ?tr('Chưa xác định gốc','No accepted root')
        :tr('Không có đường nối','No connecting path');
      table(box,[tr('Dịch vụ','Service'),tr('Số bước liên kết từ gốc','Graph hops from root'),
        tr('Xác suất bị ảnh hưởng','Impact probability')],
        [...r.watch].sort((a,b)=>b.confidence-a.confidence).map(row=>[
          row.service,steps.get(result.names.indexOf(row.service))??unavailableHops,pct(row.confidence)]));
      el('small',tr('Số bước là khoảng cách ngắn nhất trên đồ thị khi bỏ qua chiều gọi. TP dự báo từ metric sớm. Đường lỗi thực sự lan qua cần bằng chứng riêng.',
        'Hops count the shortest graph distance ignoring call direction. TP uses early metrics. Actual propagation requires separate evidence.'),box);
    }
    const provenance=result.provenance?.scope==='new'
      ?tr('suy luận trên tệp đã nạp','inference on uploaded data')
      :tr('phát lại kết quả kiểm định chéo','cross-validation replay');
    el('small',tr('Mô hình: ','Model: ')+`${root.method??result.method} (FREEZE v1) · ${provenance}`,box);
    el('p',tr(r.note,'Recommendations support investigation. An operator must confirm each action.'),box);
    if(interactive){
      const md=el('button',tr('Tải Markdown','Download Markdown'),box);md.className='button secondary';
      md.onclick=()=>download('logrca-incident.md',[
        '# LogRCA',r.conclusion,...r.evidence.map(x=>'- '+x.text),
        ...items.map((x,i)=>`- ${x.text}${x.risk?' ['+x.risk+']':''}${marks.has(i)?' — '+marks.get(i):''}`),r.note
      ].join('\n'),'text/markdown;charset=utf-8');
      const pdf=el('button',tr('In / lưu PDF','Print / save PDF'),box);pdf.className='button ghost';pdf.onclick=()=>window.print();
    }
  }
  function render(){
    target.replaceChildren();
    const title=tr(...views[view]),scope=result?.provenance;
    qs('#pageTitle').textContent=title;
    const overview=qs('#workflowOverview');
    overview.hidden=view!=='overview';
    if(view==='overview'){
      qs('#workflowOverviewTitle').textContent=tr('Toàn cảnh ứng dụng','Application at a glance');
      const image=qs('#workflowOverviewImage');
      image.src=`/v3/workbench-overview-${language()}.svg?v=20261212`;
      image.alt=tr('Sơ đồ luồng LogRCA từ telemetry đến kết quả có bằng chứng hoặc từ chối khi chưa đủ chắc chắn.','LogRCA workflow from telemetry to an evidence-backed result or abstention when uncertain.');
      qs('#workflowOverviewCaption').textContent=tr('Luồng sản phẩm hiện tại · RCAEval được dùng cho development – kiểm định chéo.','Current product flow · RCAEval is used for development cross-validation.');
    }
    const head=el('header',null,target);
    const scopeLabel=scope?.scope==='new'
      ?(scope.synthetic?tr('DỮ LIỆU DEMO MÔ PHỎNG','SIMULATED DEMO DATA'):tr('DỮ LIỆU MỚI','NEW DATA'))
      :scope?.scope==='development'
        ?tr('DEVELOPMENT – KIỂM ĐỊNH CHÉO','DEVELOPMENT – CROSS-VALIDATION')
        :tr('CHƯA CÓ KẾT QUẢ','NO RESULTS');
    el('span',scopeLabel,head).className='eyebrow';
    el('h2',title,head);
    const s=evidence(),names=result?.names??[],edges=result?.edges??[];
    if(view==='overview'){
      const a=card(target,'T0–T4',tr('Trạng thái sự cố','Incident status'));
      el('p',scope?`${scope.axis??''} ${scope.fold??''} · ${scope.seed??''} · ${scope.mode}`:tr('Đang chờ dữ liệu','Waiting for data'),a);
      if(s){
        const top=s.root.root==null?'—':names[s.root.root];
        el('p',`${outcome('T1',s.fault)} · T2 ${top} · ${pct(s.root.confidence)} · TP ${new Set(s.impact.rows.filter(x=>x.affected).map(x=>x.node)).size} · T4 ${result.recommendation?.fault_family?.family??'—'}`,a);
      }
      const b=card(target,'RCAEval',tr('Độ tin cậy sản phẩm','Product reliability'));
      table(b,['Task','Method',tr('Loại lỗi: đúng / phủ','Fault type: accuracy / coverage'),tr('Hệ thống: đúng / phủ','System: accuracy / coverage')],metrics);
    }else if(view==='topology'){
      const a=card(target,'DKG',tr('Đồ thị đang mở ở panel B','Current graph in panel B'));
      el('p',`${names.length} ${tr('nút','nodes')} · ${edges.length} ${tr('cạnh','edges')}`,a);
      el('button',tr('Mở đồ thị','Open graph'),a).onclick=()=>qs('#graphStage').scrollIntoView({behavior:'smooth'});
    }else if(view==='infrastructure'){
      const a=card(target,'T0',tr('Vai trò và kết nối','Roles and degree'));
      table(a,[tr('Dịch vụ','Service'),tr('Vai trò','Role'),'In','Out'],names.map((n,i)=>{
        const row=s?.role.rows.find(x=>x.node===i);
        return [n,row?.label??(row?.suggestion?`${tr('Gợi ý','Suggestion')}: ${row.suggestion}`:'—'),
          edges.filter(e=>e[1]===i).length,edges.filter(e=>e[0]===i).length];
      }));
    }else if(view==='applications'){
      const a=card(target,'DKG',tr('Quan hệ gọi','Call relationships'));
      if(!edges.length)unavailable(a,'Snapshot chưa có quan hệ gọi.','No call relationships in this snapshot.');
      else if(scope?.scope==='new'&&payload?.metrics){
        const {observations,calls,pairKey,linked}=callEvidence(payload);
        table(a,[tr('Từ','From'),tr('Đến','To'),tr('Lượt gọi có span','Calls matched in spans'),
          tr('Bản ghi quan hệ','Relationship records')],edges.map(([i,j])=>{
          const key=pairKey(names[i],names[j]);
          return [names[i],names[j],linked?(calls.get(key)??0):tr('Chưa đo được','Unavailable'),
            observations.get(key)??tr('Không có bản ghi','No records')];
        }));
        el('small',tr('Chỉ đếm cặp span cha–con khác dịch vụ trong tệp và trước thời điểm cắt. Bản ghi quan hệ đếm riêng theo trường dependencies.',
                      'Call counts use cross-service parent–child spans in the upload before cutoff. Relationship records are counted separately from dependencies.'),a);
      }else{
        table(a,[tr('Từ','From'),tr('Đến','To')],edges.map(([i,j])=>[names[i],names[j]]));
        unavailable(a,'Snapshot có đồ thị gọi nhưng không lưu lượt gọi theo cạnh.',
                      'The snapshot stores graph edges without per-edge call counts.');
      }
    }else if(view==='telemetry'){
      const a=card(target,'T2',tr('Bằng chứng tại gốc','Evidence at root'));
      for(const e of result?.recommendation.evidence??[])el('p',e.text,a).title=e.tooltip??'';
      if(payload?.metrics&&names.length){
        const selector=el('select',null,a);
        const chart=el('div',null,a);
        for(const name of names)el('option',name,selector).value=name;
        selector.setAttribute('aria-label',tr('Dịch vụ','Service'));
        selector.value=names[s?.root.root]??names[0];
        const draw=()=>{
          const groups=new Map();
          for(const row of payload.metrics){
            const t=row.time-payload.observation_start;
            if(row.service!==selector.value||t < -180||t >= 60)continue;
            if(!groups.has(row.metric))groups.set(row.metric,[]);
            groups.get(row.metric).push([t,row.value]);
          }
          chart.replaceChildren();
          timelineChart(chart,[...groups].slice(0,3).map(([metric,points])=>({service:selector.value,metric,points:points.sort((a,b)=>a[0]-b[0])})));
        };
        selector.onchange=draw;draw();
      }else if(!timelineChart(a,result?.telemetry))unavailable(a,'Snapshot chỉ có đặc trưng đã dựng.','This snapshot only contains prepared features.');
    }else if(view==='incidents'){
      const a=card(target,'T1',tr('Phát hiện bất thường cấp hệ thống','System-level anomaly detection'));
      el('p',tr('T1 ước lượng dấu hiệu bất thường của cả hệ thống trong từng cửa sổ quan sát.',
                'T1 estimates anomalies for the system as a whole in each observation window.'),a);
      const fault=s?.fault,probabilities=fault?.probabilities??[];
      if(!probabilities.length){
        unavailable(a,'Chưa có xác suất T1 cho dữ liệu này.','No T1 probabilities are available for these inputs.');
        if(fault?.reason)el('small',fault.reason,a);
      }else{
        const knownWindows=scope?.scope==='new'&&Array.isArray(payload?.metrics);
        const windows=[tr('Đối chiếu [−60, 0) s','Reference window [−60, 0) s'),
          tr('Quan sát [0, +60) s','Observation window [0, +60) s')];
        const decision=(i)=>fault.abstain||fault.windows?.[i]==null
          ?tr('Chưa đủ chắc chắn','Insufficient confidence')
          :fault.windows[i]?tr('Có dấu hiệu bất thường','Anomaly detected')
            :tr('Chưa phát hiện bất thường','No anomaly detected');
        table(a,[tr('Cửa sổ','Window'),tr('Xác suất bất thường','Anomaly probability'),tr('Kết quả T1','T1 decision')],
          probabilities.map((x,i)=>[knownWindows?(windows[i]??i+1):i+1,pct(x),decision(i)]));
        if(Number.isFinite(fault.confidence))el('small',tr('Độ tin cậy của T1: ','T1 confidence: ')+pct(fault.confidence)
          +(Number.isFinite(fault.threshold)?tr(' · ngưỡng trả lời ',' · decision threshold ')+pct(fault.threshold):''),a);
      }
      const b=card(target,'T2',tr('Dịch vụ nghi gây sự cố','Suspected root services'));
      const root=s?.root;
      const candidates=root?.ranking?.length?root.ranking:root?.candidates??[];
      if(candidates.length){
        el('p',root.abstain
          ?tr('T2 chưa đủ chắc chắn để chốt gốc. Dưới đây là các ứng viên để kiểm tra.',
              'T2 abstained from naming a root. These are candidates to investigate.')
          :tr('Độ tin cậy T2 gắn với vị trí của từng ứng viên trong bảng xếp hạng nguyên nhân gốc.',
              'T2 confidence refers to each candidate in the root-cause ranking.'),b);
        table(b,[tr('Hạng','Rank'),tr('Dịch vụ','Service'),tr('Độ tin cậy T2','T2 confidence')],
          candidates.slice(0,3).map((row,i)=>[i+1,names[row.node],
            row.confidence==null?tr('Chưa hiệu chỉnh','Uncalibrated'):pct(row.confidence)]));
      }else unavailable(b,'Chưa có kết quả xếp hạng T2.','No T2 ranking is available.');
    }else if(view==='workspace'){
      const a=card(target,'T2',tr('Xếp hạng nguyên nhân','Root ranking'));
      table(a,[tr('Dịch vụ','Service'),tr('Điểm','Score'),tr('Độ tin cậy','Confidence')],
        (s?.root.ranking??[]).map(x=>[names[x.node],number(x.score),pct(x.confidence)]));
      for(const row of s?.root.ranking??[]){
        if(!row.contributions)continue;
        const line=el('p',names[row.node]+' ',a);
        for(const [name,value] of Object.entries(row.contributions)){
          const span=el('span',`${name} ${Number(value).toFixed(2)}`,line);
          span.className='d4-source';span.dataset.sign=value>=0?'positive':'negative';
          span.style.borderBottomWidth=`${Math.min(8,Math.abs(value)+1)}px`;
        }
      }
      if(s?.root.abstain)unavailable(a,'T2 từ chối hoặc phương pháp so sánh chỉ có điểm xếp hạng.','T2 abstained or this comparison only has ranking scores.');
    }else if(view==='impact'){
      const a=card(target,'TP','max_z');
      const impact=result?.impact_primary??s?.impact;
      if(result?.sourceGraph?.early_anomaly?.length){
        el('p',tr('Đã bất thường ở cửa sổ sớm: ','Already anomalous in the early window: ')+result.sourceGraph.early_anomaly.join(', '),a);
        el('p',tr('Bảng dưới là dự báo bất thường mới trên các dịch vụ chưa vượt ngưỡng sớm.','The table forecasts new anomalies among services below the early threshold.'),a);
      }
      const heat=table(a,[tr('Dịch vụ','Service'),'H1','H2','H3'],names.map((n,i)=>[n,...[1,2,3].map(h=>{
        const x=impact?.rows.find(r=>r.node===i&&r.horizon===h);
        return x&&!x.abstain?`${x.affected?'●':'○'} ${pct(x.confidence)}`:'—';
      })]));
      heat.className='d4-heat';
      for(const td of heat.querySelectorAll('td')){if(td.textContent.startsWith('●'))td.classList.add('d4-affected');}
      table(a,['TP',tr('Loại lỗi: đúng / phủ','Fault type: accuracy / coverage'),tr('Hệ thống: đúng / phủ','System: accuracy / coverage')],
        metrics.filter(r=>r[0]==='TP').map(r=>r.slice(1)));
    }else if(view==='replay'){
      const a=card(target,'DKG',tr('Dòng thời gian bằng chứng','Evidence timeline'));
      if(payload?.metrics&&result){
        el('p',tr('Kéo thanh thời gian hoặc bấm Phát để xem các mốc metric và quan hệ gọi ghi trong tệp. Khung đồ thị chỉ thêm các cạnh có trước thời điểm cắt.',
          'Scrub or play the recorded metric and call timestamps. The graph only adds relationships observed before cutoff.'),a);
      }else{
        unavailable(a,'Panel B phát lại khi đầu vào có mốc thời gian. Ca mẫu development lưu đồ thị tĩnh tại thời điểm cắt.','Panel B replays timestamped input. The development sample stores a static graph at cutoff.');
      }
      el('button',tr('Đến dòng thời gian','Open timeline'),a).onclick=()=>qs('#timelineRange').scrollIntoView({behavior:'smooth'});
    }else if(view==='reports')recommendations(target,true);
    else if(view==='pipeline'){
      const a=card(target,'P1',tr('Luồng suy luận','Inference pipeline'));
      workflowFigure(a);
      table(a,[tr('Nhiệm vụ','Task'),tr('Phương pháp sản phẩm','Product method'),tr('Kết quả','Output')],[
        ['T0',tr('Resolver luật; mô hình chỉ gợi ý','Rule resolver; model is advisory'),tr('Vai trò dịch vụ','Service role')],
        ['T1','P1',tr('Phát hiện bất thường','Anomaly detection')],
        ['T2','P1',tr('Xếp hạng dịch vụ gốc; có thể từ chối','Root service ranking; may abstain')],
        ['TP','max_z',tr('Dự báo ảnh hưởng theo cặp dịch vụ–horizon','Service–horizon impact prediction')],
        ['T4',tr('Playbook theo bằng chứng','Evidence-guided playbook'),tr('Đề xuất chỉ đọc; cần xác nhận','Read-only recommendation; confirmation required')],
        ['T3',tr('Mẫu diễn đạt; Qwen thăm dò','Template narration; exploratory Qwen'),tr('Không quyết định chẩn đoán','Does not make diagnostic decisions')]
      ]);
    }else if(view==='models'){
      const a=card(target,'RCAEval',tr('Kết quả tốt nhất hiện đạt','Best observed results'));
      table(a,['Task','Method','Fault type','System'],metrics);
      const release=card(target,'FREEZE v1',tr('Cấu hình đã khóa','Frozen model configuration'));
      request('/api/v3/workbench/models').then(config=>{
        if(!release.isConnected)return;
        table(release,['Task','Method','T','γ'],Object.entries(config).map(([key,r])=>[
          {role:'T0',fault:'T1',root:'T2',impact:'TP'}[key],r.method??'—',number(r.temperature),number(r.threshold)
        ]));
      }).catch(error=>el('p',error.message,release));
      el('a','FINAL_RESULTS · Prompt C',a).setAttribute('href','/api/v3/workbench/sources');
      const b=el('button',tr('Tự kiểm định','Self-check'),a);b.className='button secondary';
      b.onclick=async()=>{
        b.disabled=true;
        const msg=el('p',tr('Đang xác minh kết quả kiểm định chéo…','Verifying cross-validation results…'),a);
        try{
          const d=await request('/api/v3/workbench/selfcheck');
          msg.textContent=`${d.unique.root} ${tr('ID duy nhất T1/T2 khớp logit theo fold.','unique T1/T2 IDs matched to outer-fold logits.')}`;
          table(a,['Task','Axis','Accuracy','Coverage'],
            Object.entries(d.totals).flatMap(([task,axes])=>Object.entries(axes).map(([axis,x])=>[task,axis,pct(x[0]),pct(x[1])])));
          const csv=el('button','CSV',a);csv.onclick=()=>download('logrca-selfcheck.csv',
            ['task,axis,fold,seed,n,accepted,correct',...d.rows.map(r=>Object.values(r).join(','))].join('\n'),'text/csv');
        }catch(error){msg.textContent=error.message;}finally{b.disabled=false;}
      };
    }else if(view==='dataset'){
      const a=card(target,'DEVELOPMENT',tr('Dữ liệu dùng trong sản phẩm','Data used by the product'));
      table(a,[tr('Tập','Dataset'),tr('Vai trò','Purpose'),tr('Giới hạn','Scope')],
        [['RCAEval','735 · RE1–RE3 · OB / SS / TT',tr('Development – kiểm định chéo theo hệ thống và loại lỗi','Development – cross-validation by system and fault type')]]);
      const b=card(target,'TEST',tr('Dữ liệu kiểm tra độc lập','Independent test data'));
      unavailable(b,'Hiện chưa có tập kiểm tra độc lập hợp lệ. Danh mục RCAEval trùng toàn bộ với development; kết quả hiển thị ở đây là kiểm định chéo, không phải kiểm tra độc lập.','No valid independent test set is currently available. The RCAEval catalog overlaps development completely; results shown here are cross-validation, not independent testing.');
      const c=card(target,'ARCHIVE',tr('Thí nghiệm lịch sử','Historical experiments'));
      el('p',tr('Corpus và sandbox cũ chỉ dùng để tra cứu lịch sử; không thuộc dữ liệu sản phẩm đang đánh giá.','Older corpora and sandbox runs are retained for historical reference; they are not part of the product evaluation dataset.'),c);
    }else{
      const a=card(target,'G1–G3',tr('Đối chứng và sandbox lịch sử','Controls and historical sandbox'));
      unavailable(a,'Bỏ RW, JK, nút ảo và cạnh. Prompt E so sánh T0/TP. Prompt G2 so sánh luật, LR và RF.','RW, JK, virtual-node and edge ablations. Prompt E compares T0/TP; Prompt G2 compares rules, LR and RF.');
      el('a',tr('Kết quả nghiên cứu đã lưu','Archived research results'),a).setAttribute('href','/api/v3/workbench/sources');
      el('p',tr('A4 thuộc sandbox lịch sử. Kết quả được lưu riêng với hồ sơ chạy.','A4 is a historical sandbox. Its outcomes remain in the archival run records.'),a);
      el('a',tr('Danh mục phát lại sandbox','Sandbox replay catalog'),a).setAttribute('href','/api/replay/summary');
      for(const [key,vi,en] of [['ablation','Đối chứng thành phần','Ablations'],
        ['fusion','Kết hợp G1–G3','G1–G3 fusion'],['e','Tinh chỉnh T0 và TP','T0 and TP refinement'],
        ['g2','So sánh T4a','T4a comparison']]){
        el('a',tr(vi,en),el('p',null,a)).href=`/api/v3/workbench/research/${key}`;
      }
      const histogram=el('img',null,a);
      histogram.src='/api/v3/workbench/research/g2-plot';histogram.alt=tr('Phân bố trọng số G2','G2 weight distribution');
      histogram.className='d4-research-plot';
      const chart=card(target,'T4a · THĂM DÒ',tr('Độ chính xác theo độ phủ','T4a accuracy–coverage chart'));
      el('p',tr('Kết quả nghiên cứu trên development – kiểm định chéo; không phải phương pháp phát hành.','Exploratory result on development cross-validation; not a released product method.'),chart);
      const coverage=el('img',null,chart);
      coverage.src='/api/v3/workbench/research/coverage';coverage.alt=tr('Biểu đồ độ chính xác theo độ phủ của bộ phân loại họ lỗi T4a','T4a fault-family classifier accuracy–coverage chart');
      coverage.className='d4-research-plot';

    }
  }
  let analysisVersion=0;
  async function analyze(isControl=false){
    const version=++analysisVersion;
    const button=qs('#analyzeButton'),status=qs('#analysisStatus');
    button.disabled=true;
    status.textContent=tr('Đang phân tích…','Analyzing…');
    try{
      const mode=qs('#sampleScope').value;
      if(mode==='development'){
        const model=qs('#modelSelect').value,edge=isControl?qs('#edgeControl').value:'normal';
        const next=await request(`/api/v3/workbench/sample?model=${encodeURIComponent(model)}&edge=${encodeURIComponent(edge)}`);
        if(version!==analysisVersion)return null;
        result=next;
        qs('#confidenceText').textContent=`development · ${result.provenance.axis}/${result.provenance.fold} · seed ${result.provenance.seed} · ${tr('phát lại kiểm định chéo','cross-validation replay')}`;
      }else{
        if(!payload)throw Error(tr('Dữ liệu thô đã parse được nhưng thiếu snapshot đặc trưng dùng cho mô hình.','Telemetry parsed. The frozen model requires a compatible feature snapshot.'));
        const method=liveMethods[modelSelect.value];
        if(!method)throw Error(tr('Mô hình này chỉ có kết quả phát lại.','This model supports replay only.'));
        const next=await request('/api/v3/frozen-analysis',{method:'POST',headers:{'Content-Type':'application/json'},
          body:JSON.stringify({scope:'new',method,...(payload.metrics?{telemetry:payload}:{snapshot:payload}),narration:qs('#llmSelect').value})});
        if(version!==analysisVersion)return null;
        result=next;
        const synthetic=payload.manifest?.synthetic===true;
        result.provenance={scope:'new',synthetic,mode:synthetic
          ?tr('Demo mô phỏng · suy luận trực tiếp','Simulated demo · live inference')
          :tr('Dữ liệu mới · suy luận trực tiếp','New data · live inference')};
        if(payload.metrics){
          const rootName=result.names[result.stages.root.root];
          const groups=new Map();
          for(const r of payload.metrics){
            const t=r.time-payload.observation_start;
            if(t < -180 || t >= 60 || (rootName&&r.service!==rootName))continue;
            const key=JSON.stringify([r.service,r.metric]);
            if(!groups.has(key))groups.set(key,[]);
            if(groups.get(key).length<300)groups.get(key).push([t,r.value]);
          }
          result.telemetry=[...groups.entries()].slice(0,3).map(([key,points])=>{
            const [service,metric]=JSON.parse(key);
            return {service,metric,points:points.sort((a,b)=>a[0]-b[0])};
          });
        }
        qs('#confidenceText').textContent=result.provenance.mode+(result.edges.length?'':tr(' · đồ thị rỗng, dựa chủ yếu vào telemetry',' · empty graph, mainly telemetry'));
      }
      if(result.evidence_id){
        const endpoint=`/api/v3/workbench/evidence/${result.evidence_id}`;
        const [graph,trace,timeline]=await Promise.all([
          request(endpoint+'/dkg'),request(endpoint+'/trace'),
          request(endpoint+'/timeline').catch(()=>({frames:[],reason:'Không tải được dữ liệu theo khung.'})),
        ]);
        if(version!==analysisVersion)return null;
        result.sourceGraph=graph;
        result.sourceTrace=trace;
        result.sourceTimeline=timeline;
      }
      marks.clear();
      bridge.graph(result,qs('#sampleScope').value==='new'?payload:null);
      qs('#toolMessages').replaceChildren();
      recommendations(qs('#toolMessages'),false);
      render();
      const root=result.stages.root;
      const methodName=root.method??modelSelect.selectedOptions[0].textContent;
      status.textContent=tr('Đã chạy: ','Analyzed: ')+methodName;
      const top=root.ranking?.[0];
      if(top){
        const name=result.names[top.node];
        modelStatus.textContent=tr('T2 đứng đầu: ','T2 top-ranked: ')+name
          +(top.score==null?'':tr(' · điểm ',' · score ')+number(top.score));
      }
      return result;
    }catch(error){if(version===analysisVersion)status.textContent=error.message;return null;}
    finally{if(version===analysisVersion)button.disabled=false;}
  }
  for(const button of document.querySelectorAll('button[data-view]'))button.onclick=()=>{
    view=button.dataset.view;
    for(const b of document.querySelectorAll('button[data-view]'))b.classList.toggle('active',b===button);
    render();
    if(view==='topology')qs('#graphStage').scrollIntoView({behavior:'smooth'});
    else if(view==='replay')qs('#timelineRange').scrollIntoView({behavior:'smooth'});
    else target.scrollIntoView({behavior:'smooth'});
  };
  qs('#sampleFamily').parentElement.hidden=true;
  const option=el('option','RCAEval · Sock Shop',qs('#sampleId'));option.value='rcaeval';
  qs('#sampleId').value='rcaeval';
  qs('#loadSample').onclick=()=>{scopeSelect.value='development';updateModelOptions();void analyze();};
  qs('#analyzeButton').onclick=()=>analyze();
  modelSelect.onchange=()=>{
    updateModelOptions();
    if(scopeSelect.value==='development'||payload)void analyze();
  };
  scopeSelect.onchange=()=>{
    ++analysisVersion;
    updateModelOptions();
    result=null;
    qs('#toolMessages').replaceChildren();
    qs('#analyzeButton').disabled=scopeSelect.value==='new'&&!payload;
    if(scopeSelect.value==='development'||payload)void analyze();
    else{
      qs('#analysisStatus').textContent=tr('Chờ nạp dữ liệu.','Waiting for input.');
      render();
    }
  };
  const chat=()=>{
    const text=qs('#chatInput').value.trim().toLowerCase();
    if(!text)return;
    const output=qs('#chatAnswer');
    output.hidden=false;
    const recommendation=result?.recommendation;
    if(!recommendation)output.textContent=tr('Chạy phân tích trước khi đặt câu hỏi.','Run analysis before asking a question.');
    else if(/lan|impact|affected/.test(text))output.textContent=recommendation.watch.map(x=>x.service).join(', ')||tr('Chưa có dịch vụ TP trả lời.','There are no reported TP services.');
    else if(/kiểm|check|action|làm/.test(text))output.textContent=recommendation.checks.map(x=>x.text).join(' ');
    else output.textContent=recommendation.conclusion;
    qs('#chatInput').value='';
  };
  qs('#sendChat').onclick=chat;
  qs('#chatInput').onkeydown=(event)=>{if(event.key==='Enter')chat();};
  for(const b of document.querySelectorAll('[data-prompt]')) b.onclick=()=>{qs('#chatInput').value=b.dataset.prompt;chat();};

  qs('#runControl').onclick=()=>analyze(true);
  const ingestButton=qs('#ingestButton');
  const parser=ingestButton.onclick;
  const ingestStatus=qs('#formatStatus');
  ingestStatus.setAttribute('role','status');
  ingestButton.onclick=async()=>{
    ++analysisVersion;
    ingestButton.disabled=true;
    ingestStatus.textContent=tr('Đang đọc dữ liệu…','Reading input…');
    try{
      payload=null;result=null;
      scopeSelect.value='new';
      updateModelOptions();
      const files=qs('#fileInput').files;
      const input=files.length===1?await files[0].text():qs('#pasteInput').value.trim();
      try{
        const data=JSON.parse(input);
        if(data&&((Array.isArray(data.root)&&Array.isArray(data.names)&&Array.isArray(data.edges)) ||
           (Array.isArray(data.metrics)&&Number.isFinite(data.observation_start))))payload=data;
      }catch{}
      if(!payload){
        await parser();
        render();
        return;
      }
      ingestStatus.textContent=tr('Đang phân tích bằng mô hình…','Running model analysis…');
      const completed=await analyze();
      if(!completed)throw Error(qs('#analysisStatus').textContent);
      const root=completed.stages.root;
      const diagnosis=root.abstain||!completed.names[root.root]
        ?tr('T2 chưa đủ tin cậy để chốt gốc.','T2 abstained from naming a root.')
        :tr('Gốc dự đoán: ','Predicted root: ')+completed.names[root.root]+'.';
      ingestStatus.textContent=tr('Đã phân tích xong. ','Analysis complete. ')+diagnosis;
      qs('#graphStage').scrollIntoView({behavior:'smooth',block:'center'});
    }catch(error){
      ingestStatus.textContent=tr('Phân tích thất bại: ','Analysis failed: ')+error.message;
    }finally{
      ingestButton.disabled=false;
    }
  };
  const beforeLanguage=qs('#languageSelect').onchange;
  qs('#languageSelect').onchange=()=>{beforeLanguage?.();updateModelOptions();render();};
  updateModelOptions();
  render();
  void analyze();
}
