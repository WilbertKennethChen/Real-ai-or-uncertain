const { chromium } = require('playwright-core');
const {pathToFileURL}=require('node:url');
const {resolve} = require('node:path');
const assert = require('node:assert/strict');
(async()=>{
 const b=await chromium.launch({channel:'chrome',headless:true});
 try{
 const p=await b.newPage({viewport:{width:1440,height:900},offline:true});
 const errors=[];
 const {mkdirSync,readFileSync} = require('node:fs');
 mkdirSync('outputs/v3',{recursive:true});
 const [header,...records]=readFileSync('outputs/v2/validation_costs.csv','utf8').trim().split(/\r?\n/);
 const fields=header.split(',');
 const csv=records.map(line=>Object.fromEntries(line.split(',').map((v,i)=>[fields[i],v])));
 assert.equal(csv.length,288);
 p.on('pageerror',err=>errors.push(String(err)));
 p.on('requestfailed',req=>errors.push(req.url()));
 p.on('request',req=>{if(!req.url().startsWith('file:'))errors.push(req.url())});
 const shot=async name=>{await p.evaluate(()=>document.fonts.ready);await p.screenshot({path:'outputs/v3/'+name+'.png',fullPage:true})};
 await p.goto(pathToFileURL(resolve("demo/index.html")).href);

 p.setDefaultTimeout(3000);
 await shot('challenge');
 await p.click('#fullscreen');await p.waitForFunction(()=>!!document.fullscreenElement);
 await p.click('#fullscreen');await p.waitForFunction(()=>!document.fullscreenElement);
 await p.click('#method');assert(await p.isVisible('#about'));await p.keyboard.press('Escape');
 await p.click('.photo:first-child .zoom');assert(await p.isVisible('#lightbox'));
 await p.keyboard.press('b');assert.match(await p.getAttribute('#lightbox img','src'),/edit/);await p.click('#lightbox .close');
 await p.click('#slider');await p.focus('#wipe');await p.keyboard.press('ArrowRight');assert.equal(await p.inputValue('#wipe'),'51');
 await shot('slider');await p.click('#side');await p.mouse.click(410,420);
 assert.equal(await p.getAttribute('.pick','aria-pressed'),'true');
 await p.click('#reveal');assert.match(await p.innerText('#task'),/You chose A/);
 await p.click('#reset');await p.click('#unsure');await p.click('#reveal');
 assert.match(await p.innerText('#task'),/deferred.*A/);await p.click('#reset');
 await p.keyboard.press('b');await p.click('#reveal');assert.match(await p.innerText('#task'),/Correct/);
 await p.click('#highlight');assert(await p.isVisible('.photo:nth-child(2) .mark'));await shot('revealed');
 await p.click('#inspect');await p.waitForSelector('#patches:visible');await shot('patches');
 for(const index of [1,0]){
   await p.locator('#sources button').nth(index).click();
   assert.equal(await p.isVisible('#canoe'),!!index);
   assert.equal(await p.textContent('#viewScores div:last-child b'),'Full image');
   assert.match(await p.innerText('#cropBox b'),/Crop 3/);
   for(let i=0;i<9;i++){
     await p.locator('#crops button').nth(i).click();
     assert.match(await p.innerText('#cropBox b'),new RegExp('Crop '+(i+1)));
     const box=await p.evaluate(()=>{
       const {left,top,width,height}=document.querySelector('#cropBox').style;
       return [left,top,width,height].map(parseFloat);
     });
     [30*(i%3),100*98/420*Math.floor(i/3),40,100*224/420].forEach((n,j)=>assert(Math.abs(box[j]-n)<0.051));
   }
 }
 await p.keyboard.press('Escape');
 await p.click('#outcome a');await p.waitForSelector('#policy:visible');
 await p.click('#budgets button[value="30"]');assert.equal((await p.innerText('.replay span b')).toLowerCase(),'review');await p.click('#budgets button[value="20"]');assert.equal(await p.innerText('#table tbody tr.active td:nth-child(2)'), '46 / 58');
 const study=JSON.parse(require('fs').readFileSync('demo/study.js','utf8').split('const study = ')[1].trim().slice(0,-1));
 for(const point of study.points){
  await p.click('#budgets button[value="'+point.budget+'"]');
  assert.equal(await p.innerText('#table tbody tr.active td:nth-child(5)'),point.reviews+' / 116');
  assert.equal(await p.innerText('#table tbody tr:nth-child(2) td:nth-child(5)'),point.reviews+' / 116');
  assert.equal((await p.innerText('.replay span b')).toLowerCase(),point.demo[0].decision)
 }
 await p.click('#budgets button[value="20"]');await shot('lab');
 for(const [method,data] of Object.entries({patches:study,...study.variants})){
   await p.click('#policy .methods button[value="'+method+'"]');
   for(const point of data.points){
     await p.click('#budgets button[value="'+point.budget+'"]');
     assert.equal(await p.innerText('#table tbody tr.active td:nth-child(2)'),point.confidence.false_ai_accusations+' / 58');
     assert.equal(await p.innerText('#table tbody tr.active td:nth-child(5)'),point.reviews+' / 116');
     assert.equal(await p.isVisible('.replay'),method==='patches');
   }
 }
 await p.click('#policy .methods button[value="patches"]');
 await p.click('#budgets button[value="20"]');
 await p.click('#policy .actions a');await p.waitForSelector('#cost:visible');await shot('cost');
 await p.click('#presets button[value="5,1,0"]');await shot('false-flags');
 await p.click('#presets button[value="1,5,0"]');await shot('misses');
 const calculated=await p.evaluate(records=>{
   const click=(group,val)=>document.querySelector('#'+group+' button[value="'+val+'"]').click();
   const set=(id,value)=>{
     const slider=document.querySelector('#'+id);
     slider.value=value;
     slider.dispatchEvent(new Event('input'));
   };
   return records.map(row=>{
     click('targets',row.target_pct);
     click('policies',row.policy);
     set('fp',row.flag_weight);set('fn',row.miss_weight);set('review',row.review_weight);
     const index=['whole','patches','grid','mixture'].indexOf(row.method);
     return Number(document.querySelectorAll('.row-head b')[index].textContent);
   });
 },csv);
 assert.deepEqual(calculated,csv.map(r=>Number(r.cost)));
 await p.click('#policies button[value="confidence"]');
 await p.click('#targets button[value="20"]');
 await p.click('#presets button[value="1,1,0"]');
 assert.equal(await p.locator('.row-head small').count(),3);
 await p.focus('#fp');await p.keyboard.press('ArrowRight');
 assert.equal(await p.innerText('.row-head:has(small) b'),'55.5');
 await p.keyboard.press('ArrowRight');
 assert.equal(await p.locator('.row-head small').count(),2);
 for(const id of ['fp','fn']){await p.focus('#'+id);await p.keyboard.press('Home')}
 assert.equal(await p.locator('.row-head small').count(),4);
 assert.equal(await p.locator('.bar i[style*="NaN"]').count(),0);
 await p.click('#presets button[value="5,1,0"]');
 await p.click('#cost .actions a');await p.waitForSelector('#pairs:visible');await shot('pairs');
 for(const [key,count] of Object.entries({whole:0,grid:35,mixture:29,patches:36})){
   await p.click('#pairs .methods button[value="'+key+'"]');
   assert.equal(await p.locator('.tile.tie').count(),count);
 }
 for(const [kind,n] of [['photos',21],['documents',37],['all',58]]){
    await p.click('[data-kind="'+kind+'"]');assert.equal(await p.locator('.tile').count(),n);
 }
 await p.click('nav a[href="#challenge"]');await p.click('#reset');
 for(const [width,height] of [[1366,768],[1024,768],[820,1024],[701,900],[390,844],[320,640]]){
   await p.setViewportSize({width,height});
   for(const page of ['challenge','policy','cost','pairs']){
       await p.click('nav a[href="#'+page+'"]');await p.waitForSelector('#'+page+':visible');
       const overflow=await p.evaluate(()=>document.documentElement.scrollWidth-window.innerWidth);
       assert.equal(overflow,0,page+' at '+width);
       if(width===390 || width===1366)await shot(page+width);
       if(page==='challenge'){
         await p.click('#reveal');await p.click('#inspect');
         assert(await p.evaluate(()=>{const el=document.querySelector('#patches');return el.scrollWidth<=el.clientWidth}));
         if(width===390 || width===1366)await shot('patches'+width);
         await p.click('#patches .close');await p.click('#reset');
       }
   }
 }
 await p.click('.brand');await p.click('#slider');await p.click('.pick');await p.click('#reveal');
 await p.click('#highlight');assert(await p.isVisible('.wipe .mark'));
 assert.deepEqual(errors,[]);console.log('Offline checks passed: fullscreen, help, zoom, keyboard, slider, replay, 24 budgets, 288 costs, 18 crops, pair filters, responsive layout. No external requests.')
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
