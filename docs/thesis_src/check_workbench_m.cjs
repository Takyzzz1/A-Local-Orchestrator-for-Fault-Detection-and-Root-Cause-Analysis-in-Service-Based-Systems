const assert=require('node:assert/strict');
const path=require('node:path');
const {chromium}=require('playwright-core');
const repo=path.resolve(__dirname,'../..');
const screens=path.join(repo,'docs/workbench_screens');

function crosses(edges,positions){
  const cross=(a,b,c)=>(b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
  let hits=0;
  for(const [i,[a,b]] of edges.entries())for(const [c,d] of edges.slice(i+1)){
    if(new Set([a,b,c,d]).size!==4)continue;
    const [p,q,r,s]=[a,b,c,d].map(id=>positions[id]);
    if(cross(p,q,r)*cross(p,q,s)<0&&cross(r,s,p)*cross(r,s,q)<0)hits++;
  }
  return hits;
}

async function main(){
  const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']});
  try{
    const page=await browser.newPage({viewport:{width:1600,height:1000}});
    const errors=[];page.on('pageerror',error=>errors.push(error.message));
    await page.goto('http://127.0.0.1:8816/v3/');
    await page.waitForFunction(()=>window.__dkg3d?.edgeCount()===12);
    async function upload(name){
      await page.locator('#fileInput').setInputFiles(path.join(repo,'demo',name));
      await page.locator('#ingestButton').click();
      await page.waitForFunction(()=>document.querySelector('#formatStatus').textContent.includes('payment-db'));
      assert.equal(await page.locator('#graph3d').isVisible(),false);
      assert.equal(await page.locator('#emptyGraph').isVisible(),false);
    }
    await upload('checkout-incident-full/checkout-incident-full.json');
    const svg=page.locator('#graph2d');
    const names=['frontend','api-gateway','checkout-service','payment-service','payment-db'];
    for(const [level,name] of names.entries())
      assert.equal(await svg.locator(`[data-node="${name}"]`).getAttribute('data-level'),String(level));
    assert.equal(await svg.locator('.root').getAttribute('data-node'),'payment-db');
    const points=await svg.locator('[data-node]').evaluateAll(nodes=>Object.fromEntries(nodes.map(n=>{
      const [x,y]=n.getAttribute('transform').match(/-?[\d.]+/g).map(Number);
      return [n.dataset.node,{x,y,r:Number(n.querySelector('circle').getAttribute('r'))}];
    })));
    for(const [i,a] of Object.values(points).entries())for(const b of Object.values(points).slice(i+1))
      assert.ok(Math.hypot(a.x-b.x,a.y-b.y)>=a.r+b.r);
    const graph=await page.evaluate(()=>window.__dkg3d.graphData());
    const edges=graph.edges.map(e=>[e.src,e.dst]);
    const columns=Math.ceil(Math.sqrt(graph.nodes.length*1.5)),rows=Math.ceil(graph.nodes.length/columns);
    const before=Object.fromEntries(graph.nodes.map((n,i)=>[n.id,{x:85+i%columns*730/(columns-1),y:75+Math.floor(i/columns)*350/(rows-1)}]));
    console.log('Crossings by straight segments between node centers:',crosses(edges,before),crosses(edges,points));
    const curves=await svg.locator('.graph-edge').evaluateAll(paths=>paths.map(curve=>{
      const length=curve.getTotalLength();
      return Array.from({length:33},(_,i)=>{const p=curve.getPointAtLength(length*i/32);return {x:p.x,y:p.y};});
    }));
    let curvedCrossings=0;
    const side=(a,b,c)=>(b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
    for(const [i,curve] of curves.entries())for(let j=i+1;j<curves.length;j++){
      if(new Set([...edges[i],...edges[j]]).size!==4)continue;
      const other=curves[j];
      for(let a=1;a<curve.length;a++)for(let b=1;b<other.length;b++){
        const [p,q,r,s]=[curve[a-1],curve[a],other[b-1],other[b]];
        if(side(p,q,r)*side(p,q,s)<0&&side(r,s,p)*side(r,s,q)<0)curvedCrossings++;
      }
    }
    console.log('Rendered Bezier crossings, sampled:',curvedCrossings);
    const shot=name=>page.locator('#graphStage').screenshot({path:path.join(screens,`m-dkg-${name}.png`)});
    await shot('2d');
    await page.locator('#pathToggle').click();
    assert.equal(await svg.locator('.path-active').count(),4);
    await shot('path');
    await page.locator('#playPath').click();
    await page.waitForFunction(()=>document.querySelector('.path-pulse'));
    await page.locator('#pathToggle').click();
    const original=await svg.getAttribute('viewBox');
    await svg.hover();await page.mouse.wheel(0,-130);
    await page.waitForFunction(box=>document.querySelector('#graph2d').getAttribute('viewBox')!==box,original);
    await page.locator('#fitGraph').click();
    assert.equal(await svg.getAttribute('viewBox'),original);
    await page.locator('[data-graph-view="3d"]').click();
    for(const id of ['graphAutoRotate','graphLayoutToggle','graphMotionToggle']){
      const button=page.locator('#'+id),old=await button.getAttribute('aria-pressed')??'false';
      await button.click();
      assert.notEqual(await button.getAttribute('aria-pressed'),old);
    }
    await page.locator('#graphLayoutToggle').click();
    await page.locator('#graphSearch').fill('payment-db');
    await page.locator('#graphSearch').press('Enter');
    await page.waitForFunction(()=>window.__dkg3d.getSelected()==='payment-db');
    await page.locator('#graphReset').click();
    assert.equal(await page.evaluate(()=>window.__dkg3d.getSelected()),null);
    await page.locator('#graphFullscreen').click();
    await page.waitForFunction(()=>document.fullscreenElement?.id==='graphStage');
    await page.locator('#graphFullscreen').click();
    await page.waitForFunction(()=>!document.fullscreenElement);
    await shot('3d');
    await upload('checkout-incident/checkout-incident.json');
    await page.locator('#loadSample').click();
    await page.waitForFunction(()=>window.__dkg3d.edgeCount()===12);
    await page.locator('#edgeControl').selectOption('removed');
    await page.locator('#runControl').click();
    await page.waitForFunction(()=>window.__dkg3d.edgeCount()===0&&window.__dkg3d.nodeCount()>0);
    assert.equal(await svg.locator('.graph-node').count(),21);
    assert.match(await page.locator('#graphSummary').textContent(),/0/);
    await shot('noedge');
    assert.deepEqual(errors,[]);
    console.log('M browser controls, tiers, upstream path, fallback and screenshots verified');
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
