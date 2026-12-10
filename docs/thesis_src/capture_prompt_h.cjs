const {chromium}=require('playwright-core');
const path=require('node:path');
async function main(){
 const origin='http://127.0.0.1:8821';
 const folder=path.resolve(__dirname,'../screenshots');
 const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe'});
 try{
  const p=await browser.newPage({viewport:{width:1280,height:1000}});
  await p.route('**/*',r=>r.request().url().startsWith(origin+'/')?r.continue():r.abort());
  await p.goto(origin+'/v3/');
  await p.locator('#recommendation .recommend-card').first().waitFor({timeout:60000});
  const cases=[
   ['g2-answer','wb_recommend.png','Khả năng cao nhất',false],
   ['g2-abstain','wb_recommend_abstain.png',null,false],
   ['g3-explore','wb_recommend_confident.png','Chắc chắn cao',true]
  ];
  for(const [id,file,label,high] of cases){
   await p.locator('#fixture').selectOption(id);
   await p.locator('#method').selectOption('p1');
   const endpoint=id==='g2-abstain'?'/v3/prompt-d-fixtures/g2-abstain.replay.json':'/api/v3/frozen-analysis';
   const pending=p.waitForResponse(r=>r.url().endsWith(endpoint),{timeout:60000});
   await p.locator('#analyze').click();
   const result=await (await pending).json();
   await p.waitForFunction(()=>!document.querySelector('#analyze').disabled);
   const x=result.recommendation.fault_family;
   if(label){
    await p.getByRole('heading',{name:label,exact:true}).waitFor();
    if(!x?.label.includes('~74%')||!x.label.includes('~83%'))throw Error('Missing LR accuracy');
    if(Boolean(x.actions.length)!==high)throw Error('Unexpected family actions');
   } else if(x||!result.stages.root.abstain)throw Error('Expected real T2 abstention');
   const visible=(await p.locator('body').innerText()).toLowerCase();
   for(const s of ['qua cổng','quy tắc phát hành','chưa đạt','gate'])
    if(visible.includes(s))throw Error('Forbidden wording '+s);
   if(id==='g2-answer'){
    await p.getByText('mức nền gần như không đổi',{exact:false}).first().waitFor();
    if(!await p.locator('#recommendation [title]').count())throw Error('Missing z-score tooltip');
   }
   await p.locator('#recommendation').screenshot({path:path.join(folder,file)});
  }
 }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
