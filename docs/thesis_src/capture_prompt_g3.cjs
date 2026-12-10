const {chromium}=require('playwright-core');
const path=require('node:path');
async function main(){
 const origin='http://127.0.0.1:8820';
 const folder=path.resolve(__dirname,'../screenshots');
 const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe'});
 try{
  const p=await browser.newPage({viewport:{width:1280,height:1000}});
  await p.route('**/*',r=>r.request().url().startsWith(origin+'/')?r.continue():r.abort());
  await p.goto(origin+'/v3/');
  await p.locator('#recommendation .recommend-card').first().waitFor({timeout:60000});
  const opt=p.locator('#explore');
  if(await opt.isChecked())throw Error('exploration defaults on');
  async function run(id){
   await p.locator('#fixture').selectOption(id);
   await p.locator('#method').selectOption('p1');
   const pending=p.waitForResponse(r=>r.url().endsWith('/api/v3/frozen-analysis'),{timeout:60000});
   await p.locator('#analyze').click();
   const r=await (await pending).json();
   await p.waitForFunction(()=>!document.querySelector('#analyze').disabled);
   return r;
  }
  const baseline=await run('g2-answer');
  if(baseline.recommendation.exploration)throw Error('unexpected family when off');
  await p.getByText('mức nền gần như không đổi',{exact:false}).first().waitFor();
  await p.locator('#recommendation').screenshot({path:path.join(folder,'wb_recommend.png')});
  const closed=await run('g3-explore');
  const pending=p.waitForResponse(r=>r.url().endsWith('/api/v3/frozen-analysis'),{timeout:60000});
  await opt.check();
  const opened=await (await pending).json();
  await p.getByText('Trên ngưỡng tin cậy',{exact:true}).waitFor();
  if(!opened.recommendation.exploration.label.startsWith('Thăm dò'))throw Error('missing notice');
  if(JSON.stringify(closed.recommendation.actions)!==JSON.stringify(opened.recommendation.actions))
    throw Error('exploration changed primary actions');
  await p.locator('#recommendation').screenshot({path:path.join(folder,'wb_recommend_explore.png')});
 }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});

