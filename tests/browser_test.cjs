/* Real Edge + real local backend; every record is an isolated synthetic fixture. */
'use strict';
const fs = require('fs');
const path = require('path');
const assert = require('assert/strict');
const cp = require('child_process');
const {chromium} = require('C:/Users/47091/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const app = path.resolve(__dirname, '..');
const python = 'D:/edge_brower_download/anaconda/python.exe';
const output = path.join(__dirname, 'artifacts', 'ui_fixture_' + Date.now());
const port = Number(process.env.TUNNEL_UI_TEST_PORT || 17876);
const base = 'http://127.0.0.1:' + port;
fs.mkdirSync(path.dirname(output), {recursive:true});
function py(args) {const result=cp.spawnSync(python,['-X','utf8',path.join(__dirname,'fixture_ui.py'),'--output',output,...args],{encoding:'utf8',windowsHide:true});if(result.status!==0)throw new Error(result.stderr||result.stdout);return JSON.parse(result.stdout.trim());}
function snapshot(){return py(['--inspect']);}
function label(index){return fs.readFileSync(path.join(output,'labels',`fixture_${String(index).padStart(3,'0')}.txt`),'utf8').trim().split(/\s+/)[0];}
async function api(route,body){const response=await fetch(base+route,{method:body===undefined?'GET':'POST',headers:body===undefined?{}:{'Content-Type':'application/json'},body:body===undefined?undefined:JSON.stringify(body)});const data=await response.json();if(!response.ok)throw new Error(JSON.stringify(data));return data;}
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function until(check,message,timeout=15000){const start=Date.now();while(Date.now()-start<timeout){if(await check())return;await sleep(80);}throw new Error(message);}

(async()=>{
  py([]);
  const log=fs.openSync(path.join(output,'server-test.log'),'a');
  const server=cp.spawn(python,['-X','utf8','-u',path.join(app,'app.py'),'--port',String(port),'--run',output],{cwd:app,windowsHide:true,stdio:['ignore',log,log]});
  let browser;
  const errors=[];
  const failures=[];
  const shots=[];
  try{
    await until(async()=>{try{return (await api('/api/status')).output===output;}catch(_){return false;}},'Fixture server did not become ready');
    browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
    const context=await browser.newContext({viewport:{width:1550,height:1050},deviceScaleFactor:1});
    let page=await context.newPage();
    function observe(p){p.on('pageerror',e=>errors.push(e.message));p.on('console',msg=>{if(msg.type()==='error')errors.push(msg.text());});p.on('requestfailed',request=>failures.push({url:request.url(),error:request.failure()?.errorText}));}
    observe(page);
    await page.goto(base,{waitUntil:'networkidle'});
    await page.locator('#accept').waitFor({state:'visible'});
    await until(()=>page.locator('#accept').isEnabled(),'First review did not become actionable');
    assert.match(await page.locator('#image-meta').innerText(),/fixture_000/);
    assert.equal((await api('/api/review')).pending,40,'Only changes should be queued');
    const initial=path.join(output,'01_initial.png');await page.screenshot({path:initial,fullPage:true});shots.push(initial);

    // Space preserves original, Enter accepts; both immediately advance exactly one target.
    await page.locator('h1').click();await page.keyboard.press('Space');
    await until(async()=>/fixture_001/.test(await page.locator('#image-meta').innerText())&&await page.locator('#accept').isEnabled(),'Space did not advance');
    assert.equal(snapshot().audit[0].action,'keep');
    await page.keyboard.press('Enter');
    await until(async()=>/fixture_002/.test(await page.locator('#image-meta').innerText())&&await page.locator('#accept').isEnabled(),'Enter did not advance');
    assert.equal(snapshot().audit[1].action,'accept');
    assert.equal(label(1),'0','Below-threshold accepted changes must wait for export');
    assert.equal((await api('/api/status')).pending_flush,2);

    // Editing any input must never trigger the global review shortcuts.
    await page.locator('#inputs').focus();await page.keyboard.press('Enter');await page.keyboard.press('Space');await sleep(150);
    assert.equal(snapshot().audit.length,2,'Typing inside a textarea saved a review');
    await page.locator('h1').click();
    await page.evaluate(()=>{document.dispatchEvent(new KeyboardEvent('keydown',{code:'Space',key:' ',repeat:false,bubbles:true,cancelable:true}));for(let n=0;n<8;n++)document.dispatchEvent(new KeyboardEvent('keydown',{code:'Space',key:' ',repeat:true,bubbles:true,cancelable:true}));});
    await until(async()=>/fixture_003/.test(await page.locator('#image-meta').innerText())&&await page.locator('#accept').isEnabled(),'Repeated key did not settle');
    assert.equal(snapshot().audit.length,3,'Held key wrote duplicate or skipped targets');
    // Repeat after the next target is already ready; event.repeat must still be ignored.
    await page.evaluate(()=>document.dispatchEvent(new KeyboardEvent('keydown',{code:'Space',key:' ',repeat:true,bubbles:true,cancelable:true})));
    await sleep(120);assert.equal(snapshot().audit.length,3);

    for(let i=3;i<24;i++){
      await page.locator('#accept').click();
      await until(async()=>new RegExp(`fixture_${String(i+1).padStart(3,'0')}`).test(await page.locator('#image-meta').innerText())&&await page.locator('#accept').isEnabled(),'Review did not advance at '+i);
    }
    assert.equal(snapshot().audit.length,24);
    assert.equal((await api('/api/status')).pending_flush,24);
    assert.equal(label(1),'0');assert.equal(label(23),'0');
    await until(async()=>(await page.locator('#count-pending').innerText())==='16','Live count used stale progress instead of DB counts');
    await page.locator('#accept').click();
    await until(async()=>/fixture_025/.test(await page.locator('#image-meta').innerText())&&await page.locator('#accept').isEnabled(),'25th review did not advance');
    await until(async()=>{const s=await api('/api/status');return s.pending_flush===0&&!s.flushing;},'25-record export did not complete');
    assert.equal(snapshot().audit.length,25);assert.equal(label(0),'0');assert.equal(label(1),'1');assert.equal(label(2),'0');assert.equal(label(24),'1');
    const batched=path.join(output,'02_after_25.png');await page.screenshot({path:batched,fullPage:true});shots.push(batched);

    // Reload flushes one residual choice and resumes at the next object without a model start.
    await page.locator('#accept').click();await until(async()=>(await api('/api/status')).pending_flush===1,'26th review was not durably queued');
    await page.reload({waitUntil:'networkidle'});
    await until(async()=>/fixture_026/.test(await page.locator('#image-meta').innerText())&&await page.locator('#accept').isEnabled(),'Refresh lost the saved cursor');
    await until(async()=>{const s=await api('/api/status');return s.pending_flush===0&&!s.flushing;},'Refresh beacon did not flush residual choice');
    assert.equal(label(25),'1');assert.equal(snapshot().audit.length,26);

    // Closing the page flushes residuals; reopening keeps the queue position.
    await page.locator('#accept').click();await until(async()=>/fixture_027/.test(await page.locator('#image-meta').innerText())&&await page.locator('#accept').isEnabled(),'27th review did not advance');
    assert.equal((await api('/api/status')).pending_flush,1);
    await page.close({runBeforeUnload:true});
    await until(async()=>{const s=await api('/api/status');return s.pending_flush===0&&!s.flushing;},'Closing page did not flush residual choice');
    assert.equal(label(26),'1');
    page=await context.newPage();observe(page);await page.goto(base,{waitUntil:'networkidle'});
    await until(async()=>/fixture_027/.test(await page.locator('#image-meta').innerText())&&await page.locator('#accept').isEnabled(),'Reopening lost the queue position');
    assert.equal((await api('/api/status')).running,false);
    await page.locator('#keep').click();await until(async()=>/fixture_028/.test(await page.locator('#image-meta').innerText())&&await page.locator('#accept').isEnabled(),'Keep button did not advance');
    await page.locator('#flush').click();await until(async()=>{const s=await api('/api/status');return s.pending_flush===0&&!s.flushing;},'Explicit flush failed');
    const final=path.join(output,'03_final.png');await page.screenshot({path:final,fullPage:true});shots.push(final);
    const status=await api('/api/status'),db=snapshot();
    assert.equal(db.audit.length,28);assert.equal(db.counts.pending_review,12);assert.equal(db.counts.uncertain,1);assert.equal(db.counts.accepted,25);
    assert.equal(errors.length,0,'Browser console/page errors: '+JSON.stringify(errors));
    assert(!fs.existsSync(path.join(output,'pipeline.log')),'The UI automatically started a model pipeline');
    const result={ok:true,synthetic:true,output,checks:['Space keeps','Enter accepts','input focus ignores shortcuts','held-repeat ignored','immediate next target','24 choices not yet exported','25-choice automatic export','refresh residual flush','page-close residual flush','reopen cursor preserved','manual flush','live DB counts','only change proposals','no model start','no console/page errors'],status,db,errors,requestFailures:failures,screenshots:shots};
    fs.writeFileSync(path.join(output,'browser_result.json'),JSON.stringify(result,null,2));
    console.log(JSON.stringify({ok:true,output,screenshots:shots,checks:result.checks.length,errors},null,2));
  }finally{
    if(browser)await browser.close();
    server.kill();fs.closeSync(log);
  }
})().catch(error=>{console.error(error.stack);process.exitCode=1;});
