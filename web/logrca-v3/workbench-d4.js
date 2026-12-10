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
        steps.set(root.root,0);
        const queue=[root.root];
        for(const a of queue)for(const [source,dest] of result.edges){
          if(source===a&&!steps.has(dest)){steps.set(dest,steps.get(a)+1);queue.push(dest);}
        }
      }
      table(box,[tr('Dịch vụ','Service'),tr('Số bước từ gốc','Hops from root'),tr('Xác suất bị ảnh hưởng','Impact probability')],
        [...r.watch].sort((a,b)=>b.confidence-a.confidence).map(row=>[row.service,steps.get(result.names.indexOf(row.service))??'—',pct(row.confidence)]));
      el('small',tr('TP dự báo bất thường mới từ max_z sớm. TP không dùng đường gọi để giới hạn ứng viên. Dấu — nghĩa là không có đường đi theo chiều gọi từ gốc.',
        'TP forecasts new anomalies from early max_z. It does not restrict candidates by call paths. A dash means no directed path from the root.'),box);
    }
    el('small',tr(`Mô hình: ${root.method??result.method} (FREEZE v1) · số liệu development – kiểm định chéo`,
      `Model: ${root.method??result.method} (FREEZE v1) · development cross-validation figures`),box);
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
    const head=el('header',null,target);
    el('span',tr('DEVELOPMENT – KIỂM ĐỊNH CHÉO','DEVELOPMENT – CROSS-VALIDATION'),head).className='eyebrow';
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
      table(a,[tr('Từ','From'),tr('Đến','To'),tr('Lượt gọi','Call count')],edges.map(([i,j])=>[names[i],names[j],'—']));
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
      const a=card(target,'T1',tr('Cửa sổ phát hiện','Detection windows'));
      table(a,[tr('Cửa sổ','Window'),tr('Xác suất bất thường','Anomaly probability')],
        (s?.fault.probabilities??[]).map((x,i)=>[i+1,pct(x)]));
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
      el('p','DKG → RW / RWPE / PPR / z → MLP / GATv2 FULL / RF / max_z → P1 → T → γ → T4',a);
      unavailable(a,'P2 cần dữ liệu khớp giữa các nhiệm vụ.','P2 requires aligned data across tasks.');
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
      const figure=el('img',null,release);
      figure.src='/api/v3/workbench/research/coverage';figure.alt=tr('Độ chính xác theo độ phủ T4a','T4a accuracy and coverage');
      figure.className='d4-research-plot';

      el('a','FINAL_RESULTS · Prompt C',a).setAttribute('href','/api/v3/workbench/sources');
      const b=el('button',tr('Tự kiểm định','Self-check'),a);b.className='button secondary';
      b.onclick=async()=>{
        b.disabled=true;
        const msg=el('p',tr('Đang xác minh các lượt theo fold…','Verifying held-out folds…'),a);
        try{
          const d=await request('/api/v3/workbench/selfcheck');
          msg.textContent=`${d.unique.root} ${tr('ID duy nhất T1/T2 khớp logit theo fold.','unique T1/T2 IDs, matched against held-out logits.')}`;
          table(a,['Task','Axis','Accuracy','Coverage'],
            Object.entries(d.totals).flatMap(([task,axes])=>Object.entries(axes).map(([axis,x])=>[task,axis,pct(x[0]),pct(x[1])])));
          const csv=el('button','CSV',a);csv.onclick=()=>download('logrca-selfcheck.csv',
            ['task,axis,fold,seed,n,accepted,correct',...d.rows.map(r=>Object.values(r).join(','))].join('\n'),'text/csv');
        }catch(error){msg.textContent=error.message;}finally{b.disabled=false;}
      };
    }else if(view==='dataset'){
      const a=card(target,'RCAEval',tr('Nguồn dữ liệu','Data sources'));
      table(a,[tr('Tập','Dataset'),tr('Vai trò','Purpose'),tr('Giới hạn','Scope')],
        [['RCAEval','735 · RE1–RE3 · OB / SS / TT',tr('Development – kiểm định chéo','Development – cross-validation')],
         ['COHORT-26',tr('Lịch sử thực thể','Entity histories'),tr('Sandbox','Sandbox')],
         ['Corpus B',tr('Độ ổn định theo họ kịch bản','Scenario-family stability'),tr('Sandbox lịch sử','Historical sandbox')]]);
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
        qs('#confidenceText').textContent=`development · ${result.provenance.axis}/${result.provenance.fold} · seed ${result.provenance.seed} · ${tr('phát lại fold','held-out replay')}`;
      }else{
        if(!payload)throw Error(tr('Dữ liệu thô đã parse được nhưng thiếu snapshot đặc trưng dùng cho mô hình.','Telemetry parsed. The frozen model requires a compatible feature snapshot.'));
        const next=await request('/api/v3/frozen-analysis',{method:'POST',headers:{'Content-Type':'application/json'},
          body:JSON.stringify({scope:'new',method:qs('#modelSelect').value==='P3'?'dense':'p1',...(payload.metrics?{telemetry:payload}:{snapshot:payload}),narration:qs('#llmSelect').value})});
        if(version!==analysisVersion)return null;
        result=next;
        result.provenance={mode:tr('Dữ liệu mới · mô hình đầy đủ','New data · full fit')};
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
        const [graph,trace]=await Promise.all([request(endpoint+'/dkg'),request(endpoint+'/trace')]);
        if(version!==analysisVersion)return null;
        result.sourceGraph=graph;
        result.sourceTrace=trace;
      }
      marks.clear();
      bridge.graph(result,qs('#sampleScope').value==='new'?payload:null);
      qs('#toolMessages').replaceChildren();
      recommendations(qs('#toolMessages'),false);
      render();
      status.textContent='OK';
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
  qs('#loadSample').onclick=()=>{qs('#sampleScope').value='development';void analyze();};
  qs('#analyzeButton').onclick=()=>analyze();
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
      qs('#sampleScope').value='new';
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
  qs('#languageSelect').onchange=()=>{beforeLanguage?.();render();};
  render();
  void analyze();
}
