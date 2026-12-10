const {chromium}=require('playwright-core');
const fs=require('node:fs');
const path=require('node:path');

async function main() {
  const origin='http://127.0.0.1:8818';
  const dir=path.resolve(__dirname,'../screenshots');
  const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe'});
  try {
    const page=await browser.newPage({viewport:{width:1280,height:980}});
    await page.route('**/*', r=>r.request().url().startsWith(origin+'/')?r.continue():r.abort());
    await page.goto(origin+'/v3/');
    await page.locator('#recommendation .recommend-card').first().waitFor({timeout:60000});
    for (const [id,file] of [['g2-answer','wb_recommend.png'],['g2-abstain','wb_recommend_abstain.png']].filter(([id])=>!process.argv[2] || id===process.argv[2])) {
      await page.locator('#fixture').selectOption(id);
      await page.locator('#method').selectOption('p1');
      const endpoint=id==='g2-abstain'?'/v3/prompt-d-fixtures/g2-abstain.replay.json':'/api/v3/frozen-analysis';
      const response=page.waitForResponse(r=>r.url().endsWith(endpoint),{timeout:60000});
      await page.locator('#analyze').click();
      const result=await (await response).json();
      if (!result.recommendation || result.stages.root.status==='degraded' ||
          result.stages.root.abstain!==(id==='g2-abstain')) throw Error('Unexpected T2 result');
      await page.waitForFunction(()=>!document.querySelector('#analyze').disabled);
      await page.locator('#recommendation').screenshot({path:path.join(dir,file)});
      fs.writeFileSync(path.join(dir,file.replace('.png','.json')),JSON.stringify(result.recommendation,null,2),'utf8');
    }
  } finally {await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1});
