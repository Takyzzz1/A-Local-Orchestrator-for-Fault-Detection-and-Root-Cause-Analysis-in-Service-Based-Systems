const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright-core');

const repo = path.resolve(__dirname, '../..');
const demoPath = path.join(repo, 'demo/checkout-incident/checkout-incident.json');
const demo = JSON.parse(fs.readFileSync(demoPath));
const screens = path.join(repo, 'docs/workbench_screens');
const origin = 'http://127.0.0.1:8816';

async function main() {
  const browser = await chromium.launch({
    executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
  });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
    const errors = [], network = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('console', message => {
      if (message.type() === 'error') errors.push(message.text());
    });
    page.on('response', async response => {
      if (!response.url().includes('/api/')) return;
      const body = await response.body().catch(() => null);
      network.push({url: response.url(), status: response.status(), bytes: body?.length});
    });
    await page.route('**/*', route => route.request().url().startsWith(origin+'/') || route.request().url().startsWith('data:')
      ? route.continue() : route.abort());
    await page.goto(origin+'/v3/');
    await page.waitForFunction(() => window.__dkg3d?.edgeCount() === 12);

    async function upload(file) {
      const response = page.waitForResponse(r => r.url().endsWith('/api/v3/frozen-analysis'));
      await page.locator('#fileInput').setInputFiles(file);
      await page.locator('#ingestButton').click();
      const r = await response;
      assert.equal(r.status(), 200);
      await page.waitForFunction(() => document.querySelector('#analysisStatus').textContent === 'OK');
      return r.json();
    }
    function uploadObject(doc) {
      return upload({name:'k-smoke.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(doc))});
    }
    const checkout = await upload(demoPath);
    assert.equal(checkout.names[checkout.stages.root.root], 'payment-db');
    await page.locator('[data-graph-view="2d"]').click();
    assert.equal(await page.locator('#graph2d .graph-node').count(), 20);
    assert.equal(await page.locator('#graph2d .graph-edge').count(), 21);
    assert.equal(await page.locator('#graph2d .root').getAttribute('data-node'), 'payment-db');
    const timeline = page.locator('#timelineRange');
    assert.equal(await timeline.getAttribute('max'), '180');
    assert.match(await page.locator('#timelineMoment').innerText(), /t = \+58 s/);
    await timeline.fill('0');
    assert.match(await page.locator('#timelineMoment').innerText(), /t = -300 s/);
    assert.equal(await page.locator('#graph2d .graph-edge').count(), 0);
    await timeline.fill('70');
    assert.equal(await page.locator('#graph2d .graph-edge').count(), 21);
    await page.locator('#timelinePlay').click();
    await page.waitForFunction(() => Number(document.querySelector('#timelineRange').value) > 70);
    await page.locator('#timelinePlay').click();
    await timeline.fill('180');
    await page.locator('.timeline').screenshot({path:path.join(screens,'checkout-timeline.png')});
    await page.locator('#graphStage').screenshot({path:path.join(screens,'after-dkg.png')});
    await page.locator('[data-graph-view="3d"]').click();
    await page.waitForFunction(() => window.__dkg3d.rendererStats()?.visibleEdges === 21);
    const buttons = page.locator('button[data-view]');
    assert.equal(await buttons.count(), 14);
    for (const button of await buttons.all()) {
      await button.click();
      assert.ok((await page.locator('#d4Details').innerText()).trim().length > 25);
    }
    await page.locator('button[data-view="reports"]').click();
    const report = await page.locator('#d4Details').innerText();
    assert.equal((report.match(/T2 nghi dịch vụ payment-db/g)??[]).length, 1);
    assert.ok(report.includes('≥ 30'));
    await page.locator('#d4Details').screenshot({path:path.join(screens,'after-t4.png')});
    for(const mode of ['Trace','Spans','Logs']){
      await page.getByRole('button',{name:mode,exact:true}).click();
      assert.match(await page.locator('#systemTraceRows').innerText(), /không có|No source/i);
    }
    const synthetic = {
      ...demo, case:'k-smoke-spans',
      spans:[
        {service:'payment-db', trace_id:'smoke', span_id:'a', operation:'read', time:-5, duration_ms:75},
        {service:'cart-service', trace_id:'smoke', span_id:'b', operation:'list', time:-3, duration_ms:125},
        {service:'payment-db', trace_id:'late', operation:'late', time:0, duration_ms:125},
      ],
      logs:[{service:'payment-db',time:-4,level:'WARN',message:'Synthetic test evidence'}],
    };
    await uploadObject(synthetic);
    for(const mode of ['Trace','Spans','Logs']){
      await page.getByRole('button',{name:mode,exact:true}).click();
      assert.ok(!(await page.locator('#systemTraceRows').innerText()).includes('late'));
      await page.locator('#systemTracePanel').screenshot({path:path.join(screens,`after-${mode.toLowerCase()}.png`)});
    }
    await page.locator('[data-graph-view="2d"]').click();
    await page.locator('#graph2d [data-node="payment-db"]').evaluate(node=>node.dispatchEvent(new MouseEvent('click',{bubbles:true})));
    assert.equal(await page.locator('#traceService').inputValue(), 'payment-db');
    const rows = demo.metrics.filter(row=>row.service==='payment-db');
    const flat = {...demo, case:'k-smoke-edgeless', dependencies:[],
      metrics:[...new Set(demo.metrics.map(row=>row.service))].flatMap(service=>rows.map(row=>({...row,service})))};
    const abstain = await uploadObject(flat);
    assert.equal(abstain.edges.length,0);
    assert.equal(abstain.stages.root.abstain,true);
    assert.ok(abstain.stages.root.confidence < abstain.stages.root.threshold);
    await page.locator('button[data-view="reports"]').click();
    assert.match(await page.locator('#d4Details').innerText(), /Chưa đủ chắc chắn/);
    assert.equal(await page.locator('#d4Details table').first().locator('tbody tr').count(),3);
    await page.locator('#d4Details').screenshot({path:path.join(screens,'after-abstain.png')});
    fs.writeFileSync(path.join(screens,'after-network.json'),JSON.stringify({errors,network},null,2));
    assert.deepEqual(errors,[]);
    console.log('14 views, checkout 2D/3D, trace cutoff, DKG filter, T4 abstention verified');
  } finally {
    await browser.close();
  }
}

main().catch(error=>{console.error(error);process.exitCode=1;});
