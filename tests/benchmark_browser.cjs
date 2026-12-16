const {chromium} = require("playwright-core");
const {pathToFileURL} = require("node:url");
const {mkdirSync,readFileSync} = require("node:fs");
const assert = require("node:assert/strict");
(async()=>{
  const browser=await chromium.launch({channel:"chrome",headless:true});
  try{
    mkdirSync("outputs/v3",{recursive:true});
    const page=await browser.newPage({offline:true,viewport:{width:1440,height:900}});
    const errors=[];
    page.on("pageerror",e=>{errors.push(String(e));console.error(e.message)});
    page.on("requestfailed",r=>errors.push(r.url()));
    page.on("request",r=>{if(!r.url().startsWith("file:")) errors.push(r.url())});
    const shot=async name=>{
      await page.evaluate(()=>document.fonts.ready);
      await page.screenshot({path:"outputs/v3/"+name+".png",fullPage:true});
    };
    page.setDefaultTimeout(4000);
    await page.goto(pathToFileURL(process.argv[2]||"demo/index.html").href+"#benchmark");
    const click=s=>page.click(s);
    await shot("benchmark");
    assert.equal(await page.locator("#benchTable tbody tr").count(),4);
    assert.deepEqual(await page.locator(".cells b").allTextContents(),["2","56","2","56"]);
    await page.focus("#cutoff");await page.keyboard.press("End");
    assert.deepEqual(await page.locator(".cells b").allTextContents(),["58","0","58","0"]);
    await page.reload();
    for(const name of ["photos","documents","all"]){
      await click('#domains button[value="'+name+'"]');
      for(const chart of ["pr","calibration","risk","roc"]){
        await page.selectOption("#curve",chart);
        assert.equal(await page.locator("#chart polyline").count(),4);
      }
      const count=await page.locator(".cells b").allTextContents();
      assert.equal(count.map(Number).reduce((a,b)=>a+b),{photos:42,documents:74,all:116}[name]);
    }
    await click('#benchModes button[value="policy"]');
    await shot("optimizer");
    assert.match(await page.innerText("#optimization"),/45.*26/);
    for(const scenario of ["equal","miss","false_flag"]){
      await page.selectOption("#scenario",scenario);
      for(const key of ["whole","grid","mixture","patches"]){
        await click('#benchTable button[value="'+key+'"]');
        assert.equal(await page.locator(".effects div").count(),4);
      }
    }
    const download=page.waitForEvent("download");await click("#saveReport");
    assert.match(readFileSync(await (await download).path(),"utf8"),/154.25/);
    if(process.argv[3]){
      await page.setInputFiles("#loadReport",process.argv[3]);
      await page.waitForSelector("#restore:visible");
      assert.equal(await page.locator("#benchTable tbody tr").count(),1);
      assert(await page.isDisabled("#cutoff"));
      await click("#restore");
    }
    await page.setInputFiles("#loadReport",{name:"bad.json",mimeType:"application/json",buffer:Buffer.from("{}")});
    await page.waitForSelector("#fileNote:has-text('Could not')");
    await page.reload();
    for(const width of [1366,1024,900,768,390,320]){
      await page.setViewportSize({width,height:width>1000?768:844});
      for(const mode of ["rank","policy"]){
        await click('#benchModes button[value="'+mode+'"]');
        assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth-window.innerWidth),0,mode+" "+width);
        if(width===390 || width===1366) await shot(mode+width);
      }
    }
    assert.deepEqual(errors,[]);
    console.log("Benchmark Lab passed offline across 6 viewports, 4 curves, 3 scenarios and CSV export.");
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
