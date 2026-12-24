export function installEvidence() {
  const q=id=>document.getElementById(id);
  const tr=(vi,en)=>document.documentElement.lang==='vi'?vi:en;
  const make=(tag,text,parent)=>{
    const node=document.createElement(tag);
    if(text!=null)node.textContent=text;
    parent.append(node);
    return node;
  };
  const panel=q('systemTracePanel');
  const filters=panel.querySelector('.trace-filters');
  const service=q('traceService'), search=q('traceIdFilter'), logToggle=q('showTraceLogs');
  const errors=q('traceErrorsOnly'), body=q('systemTraceRows');
  const levelLabel=make('label',null,filters);
  const levelTitle=make('span',null,levelLabel);
  const level=make('select',null,levelLabel);
  level.id='logLevelFilter';
  const logLevel=row=>{
    const value=String(row.level??row.severity_text??row.raw?.level??row.raw?.severity_text??'').trim().toUpperCase();
    return value==='WARNING'?'WARN':value;
  };
  const tabs=make('div',null,panel);tabs.className='button-row';
  filters.before(tabs);
  const nav={};
  for(const key of ['Trace','Spans','Logs']){
    const button=make('button',key,tabs);button.className='button ghost';
    button.onclick=()=>{mode=key;page=0;render();};
    nav[key]=button;
  }
  const pager=make('div',null,panel);pager.className='button-row';
  q('rawSourcePanel').before(pager);
  const back=make('button','‹',pager), status=make('span',null,pager), next=make('button','›',pager);
  back.className=next.className='button ghost';
  back.onclick=()=>{page--;render();};next.onclick=()=>{page++;render();};
  logToggle.hidden=true;
  let source={spans:[],logs:[]}, mode='Trace', page=0, failure='';
  const time=x=>x.ts??x.start_time??(x.time==null?'—':`${x.time}s`);
  const stamp=x=>typeof x.time==='number'?x.time*1000:Date.parse(time(x));
  const duration=x=>Number(x.duration_ms??(x.duration_ns==null?NaN:Number(x.duration_ns)/1e6));
  const resetPage=()=>{page=0;render();};
  function render(){
    for(const [key,button] of Object.entries(nav))button.setAttribute('aria-pressed',String(key===mode));
    const isLogs=mode==='Logs';
    levelLabel.style.display=isLogs?'':'none';
    levelTitle.textContent=tr('Mức log','Level');
    level.options[0].textContent=tr('Tất cả mức','All levels');
    level.disabled=!source.logs.length;
    const query=search.value.trim().toLowerCase();
    const header=panel.querySelector('thead tr');
    header.replaceChildren();
    const names=mode==='Logs'?['Time','Service','Level','Message']:['Trace ID','Service','Operation','Start','Duration','Status'];
    for(const name of names)make('th',name,header);
    const rows=(mode==='Logs'?source.logs:source.spans).filter(row=>
      (!service.value||row.service===service.value)&&
      (!query||[row.service,row.trace_id,row.operation,row.name].some(x=>String(x??'').toLowerCase().includes(query)))&&
      (mode!=='Logs'||!level.value||logLevel(row)===level.value)&&
      (!errors.checked||/error|fatal/i.test(String((isLogs?logLevel(row):row.status)??''))||Number(row.status_code)>=400)
    ).sort((a,b)=>mode==='Logs'?stamp(b)-stamp(a):stamp(a)-stamp(b)).slice(0,500);
    const pages=Math.max(1,Math.ceil(rows.length/25));
    page=Math.min(page,pages-1);
    pager.hidden=pages<2;
    back.disabled=page===0;next.disabled=page>=pages-1;
    status.textContent=`${page+1} / ${pages} · ${rows.length}`;
    body.replaceChildren();
    q('systemTraceState').textContent=rows.length?`${rows.length} ${mode.toLowerCase()}`:tr('Không có dữ liệu','No data');
    if(!rows.length){
      const cell=make('td',failure||(
        (mode==='Logs'?source.logs:source.spans).length
          ?tr('Không có bản ghi phù hợp với bộ lọc.','No records match the current filters.')
          :tr(`Tệp hoặc snapshot không có ${mode==='Logs'?'log':'trace/span'} nguồn trước thời điểm cắt. Có thể xem metric và quan hệ gọi nếu đã nạp.`,`No source ${mode==='Logs'?'logs':'trace spans'} before the snapshot cutoff. Metrics and call relationships are shown when available.`)
      ),make('tr',null,body));
      cell.colSpan=names.length;cell.className='muted';
    }
    const times=rows.map(stamp).filter(Number.isFinite);
    const earliest=Math.min(...times), latest=Math.max(...rows.map(x=>stamp(x)+(duration(x)||0)).filter(Number.isFinite));
    const width=Math.max(1,latest-earliest);
    for(const item of rows.slice(page*25,(page+1)*25)){
      const row=make('tr',null,body);
      const text=item.message??item.raw?.message??item.raw?.body??'';
      const cells=mode==='Logs'?[time(item),item.service,logLevel(item)||tr('Chưa ghi mức','Level unavailable'),String(text).slice(0,280)]:
        [item.trace_id,item.service,item.operation??item.name??item.raw?.name??item.span_id,time(item),Number.isFinite(duration(item))?`${duration(item).toFixed(2)} ms`:'—',item.status??item.status_code];
      cells.forEach(value=>make('td',value??'—',row));
      if(mode==='Spans'&&Number.isFinite(stamp(item))){
        const bar=make('i',null,make('div',null,row.children[4]));
        bar.parentElement.className='waterfall';
        bar.style.left=`${Math.min(98,100*(stamp(item)-earliest)/width)}%`;
        bar.style.width=`${Math.max(2,100*(duration(item)||0)/width)}%`;
      }
      row.onclick=()=>{q('rawSourceJson').textContent=JSON.stringify(item.raw??item,null,2);};
    }
  }
  service.onchange=search.oninput=errors.onchange=level.onchange=resetPage;
  search.placeholder=tr('Tìm dịch vụ hoặc Trace ID','Find a service or trace ID');
  function select(name){if(name&&![...service.options].some(x=>x.value===name))make('option',name,service).value=name;service.value=name||'';resetPage();}
  function load(data, error=''){
    source={spans:(data.spans??[]).filter(row=>row.type!=='log'),logs:data.logs??[]};
    failure=error;
    service.replaceChildren();
    make('option',tr('Tất cả dịch vụ','All services'),service).value='';
    for(const name of [...new Set([...source.spans,...source.logs].map(row=>row.service).filter(Boolean))].sort())make('option',name,service).value=name;
    level.replaceChildren();
    make('option',tr('Tất cả mức','All levels'),level).value='';
    const counts=new Map();
    for(const row of source.logs){
      const use=logLevel(row);
      if(use)counts.set(use,(counts.get(use)??0)+1);
    }
    for(const [name,count] of [...counts].sort(([a],[b])=>a.localeCompare(b)))
      make('option',`${name} (${count})`,level).value=name;
    search.value='';errors.checked=false;
    q('rawSourceJson').textContent=tr('Chưa chọn bản ghi.','Select a record to inspect it.');
    resetPage();
  }
  load({});
  function countsFor(name){
    return {logs:source.logs.filter(row=>row.service===name).length,
            spans:source.spans.filter(row=>row.service===name).length};
  }
  function open(name,tab){
    mode=tab;
    search.value='';
    level.value='';
    errors.checked=false;
    select(name);
    panel.scrollIntoView({behavior:'smooth',block:'start'});
  }
  return {load,select,countsFor,open};
}
