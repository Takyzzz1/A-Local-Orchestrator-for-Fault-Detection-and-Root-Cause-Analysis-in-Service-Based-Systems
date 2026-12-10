const {chromium}=require('playwright-core');
const path=require('node:path');
async function main(){
 const origin=process.env.LOGRCA_CAPTURE_ORIGIN || 'http://127.0.0.1:8816';
 const folder=path.resolve(__dirname,'../screenshots');
 const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
  args:['--enable-unsafe-swiftshader','--use-angle=swiftshader']});
 try{
  const page=await browser.newPage({viewport:{width:1920,height:1080}});
  page.on('pageerror',error=>console.error('browser',error.message));
  await page.route('**/*',r=>r.request().url().startsWith(origin+'/')?r.continue():r.abort());
  await page.goto(origin+'/v3/');
  await page.getByText('phát lại fold',{exact:false}).first().waitFor({timeout:90000});
  const shot=(f)=>page.screenshot({path:path.join(folder,f),animations:'disabled'});
  for (const [view,file] of [
     ['overview','wb_overview.png'],['topology','wb_topology_3d.png'],
     ['telemetry','wb_telemetry.png'],['workspace','wb_root.png'],['impact','wb_impact.png'],
     ['reports','wb_report_t4.png'],['models','wb_models.png']
  ]){
   await page.locator(`[data-view="${view}"]`).click();
   if(view==='topology'){
     await page.locator('[data-graph-view="3d"]').click();
     await page.locator('#graphStage').scrollIntoViewIfNeeded();
   }else await page.locator('#d4Details').scrollIntoViewIfNeeded();
   await shot(file);
  }
  await page.getByRole('button',{name:'Tự kiểm định',exact:true}).click();
  await page.getByText('525 ID duy nhất',{exact:false}).first().waitFor({timeout:90000});
  await shot('wb_selfcheck.png');
  for(const view of ['infrastructure','applications','incidents','replay','pipeline','dataset','research']){
    await page.locator(`[data-view="${view}"]`).click();
    if((await page.locator('#d4Details').textContent()).trim().length<35)throw Error('Empty section '+view);
  }
  await page.locator('#edgeControl').selectOption('removed');
  const control=page.waitForResponse(r=>r.url().includes('edge=removed'));
  await page.locator('#runControl').click();
  const result=await (await control).json();
  if(result.edges.length)throw Error('Edges were not removed');
  await page.getByText('phát lại fold',{exact:false}).first().waitFor();
  await page.locator('#graphStage').scrollIntoViewIfNeeded();
  await shot('wb_edges_removed.png');
  const telemetry={case:'development-independent-demo',observation_start:0,metrics:[]};
  for(const service of ['cart','redis']) for(let t=-180;t<60;t+=15)
   telemetry.metrics.push({service,metric:'cpu',time:t,value:t>=0&&service==='cart'?2:1});
  await page.locator('#pasteInput').fill(JSON.stringify(telemetry));
  const ingest=page.waitForResponse(r=>r.url().endsWith('/api/v3/frozen-analysis'),{timeout:90000});
  await page.locator('#ingestButton').click();
  if(!(await ingest).ok())throw Error('New telemetry inference failed');
  await page.getByText('đồ thị rỗng',{exact:false}).first().waitFor({timeout:60000});
  await page.locator('#pasteInput').scrollIntoViewIfNeeded();
  await shot('wb_ingest_new.png');
  await page.setViewportSize({width:1366,height:768});
  await page.locator('[data-view="overview"]').click();
  if(await page.locator('body').evaluate(x=>x.scrollWidth>window.innerWidth+1))throw Error('Horizontal overflow');
 }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1});
