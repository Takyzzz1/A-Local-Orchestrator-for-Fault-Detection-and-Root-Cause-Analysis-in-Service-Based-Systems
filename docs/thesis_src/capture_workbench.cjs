// Capture only the local RCAEval development fixtures, with no external page requests.
const { chromium } = require('playwright-core');
const path = require('node:path');

async function main() {
  const browser = await chromium.launch({
    executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    headless: true,
  });
  try {
    const page = await browser.newPage({ viewport: { width: 1200, height: 960 }, deviceScaleFactor: 1.3 });
    const origin = 'http://127.0.0.1:8816';
    await page.route('**/*', r => r.request().url().startsWith(origin + '/') ? r.continue() : r.abort());
    await page.goto(origin + '/v3/', { waitUntil: 'domcontentloaded' });
    for (const [id, mode, file] of [
      ['00d5d68b9a48807ee4e8c4bf', 'p1', 'wb_rcaeval_p1.png'],
      ['00b947602d1aac9fa82b4715', 'dense', 'wb_rcaeval_dense.png'],
    ]) {
      await page.locator('#analyze').filter({ visible: true }).waitFor();
      await page.waitForFunction(() => !document.querySelector('#analyze').disabled && document.querySelector('#fixture').options.length > 1);
      await page.locator('#fixture').selectOption(id);
      await page.locator('#method').selectOption(mode);
      const response = page.waitForResponse(r => r.url().endsWith('/api/v3/frozen-analysis') && r.request().method() === 'POST', { timeout: 60000 });
      await page.locator('#analyze').click();
      const result = await (await response).json();
      if (result.mode !== 'live' || result.stages.root.status === 'degraded') throw Error('Live prediction unavailable');
      await page.getByText('Suy luận trực tiếp từ snapshot development', { exact: false }).waitFor();
      await page.screenshot({ path: path.join(__dirname, 'img', file), animations: 'disabled' });
    }
  } finally { await browser.close(); }
}
main().catch(error => { console.error(error.message); process.exitCode = 1; });
