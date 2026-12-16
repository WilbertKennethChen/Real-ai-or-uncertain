const {chromium}=require("playwright-core");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const ort=require("onnxruntime-node");
(async()=>{
 const browser=await chromium.launch({channel:"chrome",headless:true});
 try{
 const p=await browser.newPage({viewport:{width:1366,height:900}});
 const errors=[];
 p.on("pageerror",e=>{console.log(e);errors.push(e.message)});
 p.on("console",e=>{if(e.type()==="error")console.log(e.text().slice(0,180))});
 const base=process.argv[2]||"http://127.0.0.1:8134/";
 p.on("request",r=>{if(!r.url().startsWith(base)&&!r.url().startsWith("blob:"))errors.push(r.url())});
 if(!process.argv[2]) await p.route(base+'**',route=>{
   const file=new URL(route.request().url()).pathname.slice(1)||'index.html';
   return route.fulfill({path:'demo/'+file});
 });
 await p.goto(base);
 const shot=name=>p.screenshot({path:"outputs/detail-reference/"+name+".png",fullPage:true});
 await shot("detector");
 assert.deepEqual(await p.evaluate(()=>[.099,.1,.499,.5,.8,.801].map(n=>verdict(n).review)),[false,true,true,true,true,false]);
 const dir="outputs/detail-reference/";
 const cases=JSON.parse(fs.readFileSync(dir+"cases.json"));
 const session=await ort.InferenceSession.create("demo/engine/detail_mixed.onnx");
 let maximum=0;
 for (const c of cases){
 const bytes=fs.readFileSync(dir+c.file+".bin");
 const views=new ort.Tensor("float32",new Float32Array(bytes.buffer,bytes.byteOffset,bytes.length/4),[1,3,224,224]);
 const expected=(await session.run({views})).logits.data[0];
 const result=await p.evaluate(async({data,name})=>{
 const bytes=Uint8Array.from(atob(data),c=>c.charCodeAt(0));
 const file=new File([bytes],name);
 const d=await predict(file);
 if(!d.error)add(file,d);
 render();
 return [d.score,d.logit,d.error,d.flat];
 },{data:fs.readFileSync(dir+c.file).toString('base64'),name:c.file});
 assert(!result[2],result[2]);
 maximum=Math.max(maximum,Math.abs(result[1]-expected));
 assert(Math.abs(result[1]-expected)<.001,c.file);
 }
 await p.reload();
 await p.setInputFiles("#files",[1,8,10,0].map(i=>dir+"control"+i+".png"));
 await p.waitForSelector("article:nth-child(4)");
 assert.equal(await p.innerText("#count"),"2");
 await p.locator(".spot:visible").first().click();
 assert(await p.locator(".peak").first().isVisible());
 await shot("results");
 await p.click("nav a[href='#review']");
 await shot("queue");
 assert.equal(await p.locator("article").count(),2);
 await p.locator(".done").first().click();
 assert.equal(await p.innerText("#count"),"1");
 await p.click("nav a[href='#scan']");
 await p.getByText("Reopen review").click();
 assert.equal(await p.innerText("#count"),"2");
 await p.setInputFiles("#files",{name:"broken.png",mimeType:"image/png",buffer:Buffer.from("bad")});
 await p.waitForSelector("#status:has-text('valid still')");
 assert.equal(await p.innerText("#count"),"2");
 await p.setViewportSize({width:390,height:844});
 await p.reload();
 assert.equal(await p.innerText("#count"),"0");
 await shot("mobile");
 assert(await p.evaluate(()=>document.body.scrollWidth<=innerWidth));
 assert.deepEqual(errors,[]);
 console.log("Passed upload, errors, review queue, threshold and parity checks. Max logit difference:",maximum);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
