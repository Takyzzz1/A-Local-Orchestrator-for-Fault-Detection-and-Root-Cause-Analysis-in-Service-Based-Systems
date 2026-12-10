const { chromium } = require('playwright-core');
const fs = require('node:fs');
const path = require('node:path');

async function main() {
  const dir = path.resolve(__dirname, '../screenshots');
  fs.mkdirSync(dir, {recursive:true});
  const origin = 'http://127.0.0.1:8817';
  const browser = await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe'});
  try {
    const page = await browser.newPage({viewport:{width:1200,height:950}});
    await page.route('**/*', r => r.request().url().startsWith(origin + '/') ? r.continue() : r.abort());
    await page.goto(origin + '/v3/');
    await page.locator('#recommendation h3').first().waitFor({timeout:60000});
    for (const [id, method, file] of [
      ['00d5d68b9a48807ee4e8c4bf','p1','wb_recommend.png'],
      ['00b947602d1aac9fa82b4715','dense','wb_recommend_abstain.png']
    ]) {
      if (method === 'dense') {
        await page.route(`**/prompt-d-fixtures/${id}.json`, async route => {
          const upstream = await route.fetch();
          const snapshot = await upstream.json();
          delete snapshot.old_root;
          await route.fulfill({response:upstream,json:snapshot});
        });
      }
      await page.locator('#fixture').selectOption(id);
      await page.locator('#method').selectOption(method);
      const pending = page.waitForResponse(r => r.url().endsWith('/api/v3/frozen-analysis'), {timeout:60000});
      await page.locator('#analyze').click();
      const result = await (await pending).json();
      if (!result.recommendation || Boolean(result.stages.root.abstain) !== (method === 'dense')) {
        throw Error('Fixture did not expose the required T2 disposition');
      }
      await page.waitForFunction(() => !document.querySelector('#analyze').disabled);
      await page.locator('#recommendation').screenshot({path:path.join(dir,file)});
      fs.writeFileSync(path.join(dir,file.replace('.png','.json')), JSON.stringify(result.recommendation,null,2),'utf8');
    }
    await page.getByRole('button',{name:'Đã kiểm tra',exact:true}).first().click();
    const saving = page.waitForEvent('download');
    await page.locator('#exportReport').click();
    const report = await saving;
    const reportText = fs.readFileSync(await report.path(),'utf8');
    if (!reportText.includes('Đã kiểm tra')) throw Error('Missing review mark');
    await page.evaluate(() => { window.print = () => {}; });
    await page.locator('#printReport').click();
    const pdf = await page.pdf({format:'A4'});
    if (!pdf.subarray(0,4).equals(Buffer.from('%PDF'))) throw Error('PDF export failed');
    await page.locator('#printableReport').evaluate(el => el.hidden = false);
    await page.locator('#printableReport').screenshot({path:path.join(dir,'wb_report_export.png')});
  } finally { await browser.close(); }
}
main().catch(error => { console.error(error); process.exitCode=1; });
