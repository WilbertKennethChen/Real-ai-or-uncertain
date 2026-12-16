"use strict";
const $=s=>document.querySelector(s);
const records=[];
let busy=false, worker;
const reviewPage=()=>location.hash==="#review";
const pending=r=>r.review && !r.done;

function verdict(score){
  if(!Number.isFinite(score)||score<0||score>1) throw Error("Invalid score");
  const review=score>=.10 && score<=.80;
  const prediction=score<.50?"REAL":"AI Generated/Edited";
  return {review,prediction:prediction+(review?" - (Review Needed)":"")};
}

function render(){
  const queue=records.filter(pending);
  const review=reviewPage();
  $("#scan").hidden=review;
  $("#review").hidden=!review;
  $("#count").textContent=queue.length;
  $("#empty").hidden=queue.length>0;
  $("#clear").hidden=queue.length===0;
  $("#drop").hidden=records.length>0;
  $("#more").hidden=!records.length;
  $("#guide").hidden=review;
  document.querySelectorAll("nav a").forEach(a=>{
    if(a.hash===(review?"#review":"#scan")) a.setAttribute("aria-current","page");
    else a.removeAttribute("aria-current");
  });
  $("#results").replaceChildren(...(review?queue:records).map(r=>r.card));
}
window.onhashchange=()=>{render();window.scrollTo(0,0)};
$("#clear").onclick=()=>{
  if(confirm("Mark all pending images reviewed? Results remain on the detector.")){
    records.filter(pending).forEach(r=>r.finish());
    render();
  }
};

function predict(file){
  return new Promise((resolve,reject)=>{
    if(location.protocol==="file:") return reject(Error("Start the local HTTP server to load the model."));
    worker??=new Worker("detail-worker.js");
    const fail=()=>{
      clearTimeout(timeout);
      worker.terminate();worker=null;
      reject(Error("Could not run the local model. Check the browser and runtime files."));
    };
    const timeout=setTimeout(fail,90000);
    worker.onerror=fail;
    worker.onmessage=({data})=>{
      clearTimeout(timeout);
      data.error?reject(Error(data.error)):resolve(data);
    };
    worker.postMessage(file);
  });
}

// A block visualization of the actual input feature, never a segmentation mask.
function overlay(canvas,result){
  const {cols,rows,width,height,map}=result;
  canvas.width=cols;canvas.height=rows;
  const ctx=canvas.getContext("2d");
  const pixels=ctx.createImageData(cols,rows);
  map.forEach((v,i)=>pixels.data.set([255,65,0,v?Math.min(218,70+v):0],4*i));
  ctx.putImageData(pixels,0,0);
  canvas.style.width=100*cols*16/width+"%";
  canvas.style.height=100*rows*16/height+"%";
}

function add(file,result){
  const {score,width,height,peak,median,flat}=result;
  const r=verdict(score);
  const card=r.card=$("#record").content.firstElementChild.cloneNode(true);
  const el=s=>card.querySelector(s);
  r.url=URL.createObjectURL(file);
  el("img").src=r.url;
  el(".name").textContent=file.name+" · "+width+" × "+height+" · "+result.ms+" ms";
  el("h2").textContent=r.prediction;
  card.className=r.review?"amber":score<.1?"green":"red";
  const rounded=(score*100).toFixed(2);
  el(".meter b").textContent=(score<.1 && rounded==="10.00"?"<10":score>.8 && rounded==="80.00"?">80":score<.5 && rounded==="50.00"?"<50":rounded)+"%";
  el(".track i").style.left=score*100+"%";
  el(".why").textContent=r.review?
    "Inside the 10–80% review band. The prediction "+(score<.5?"falls below":"meets or exceeds")+" the 50% cutoff.":
    score<.1?"Below the 10% threshold. This does not verify authenticity.":"Above the 80% threshold. This does not prove AI use.";
  const spot=el(".spot"),canvas=el("canvas");
  const ring=el(".peak");
  const originX=(result.peakIndex%result.cols)*16;
  const originY=Math.floor(result.peakIndex/result.cols)*16;
  ring.style.left=100*(originX+Math.min(16,width-originX)/2)/width+"%";
  ring.style.top=100*(originY+Math.min(16,height-originY)/2)/height+"%";
  const visible=result.map.some(v=>v>0);
  spot.hidden=!visible;
  const text=flat?"Flat color map. JPEG compression can remove all detectable variation. Treat this result as inconclusive.":
    !visible?"No visible excess above the median. The signal may have been lost.":
    "Color inconsistencies peaked at "+(peak*100).toFixed(1)+"% of a block, versus a "+(median*100).toFixed(1)+"% median.";
  const caption=el(".signal");
  caption.textContent=text;
  if(!visible)caption.classList.add("warning");
  spot.onclick=()=>{
    if(canvas.hidden)overlay(canvas,result);
    canvas.hidden=!canvas.hidden;
    ring.hidden=canvas.hidden;
    spot.setAttribute("aria-pressed",String(!canvas.hidden));
    spot.textContent=canvas.hidden?"Spot signal":"Hide signal";
    caption.textContent=canvas.hidden?text:"Orange marks excess color inconsistencies. The ring marks a peak block. Neither proves where an edit occurred.";
  };
  const done=el(".done");
  done.hidden=!r.review;
  r.finish=()=>{r.done=true;done.textContent="Reopen review"};
  done.onclick=()=>{
    if(r.done){r.done=false;done.textContent="Mark reviewed"}else r.finish();
    render();
  };
  el(".remove").onclick=()=>{
    URL.revokeObjectURL(r.url);
    records.splice(records.indexOf(r),1);
    render();
  };
  records.push(r);
}
async function analyze(files){
  if(busy || !files.length)return;
  busy=true;
  $("#pick").disabled=$("#more").disabled=true;
  const errors=[];
  const limit=records.length;
  for(const [i,file] of files.entries()){
    $("#status").textContent="Analyzing "+(i+1)+" of "+files.length+" · "+file.name;
    try{add(file,await predict(file));render()}
    catch(e){errors.push(file.name+" — "+e.message)}
  }
  $("#status").textContent=errors.join("\n");
  if(limit && records[limit] && !reviewPage())records[limit].card.scrollIntoView({block:"nearest"});
  busy=false;
  $("#pick").disabled=$("#more").disabled=false;
}
$("#pick").onclick=$("#more").onclick=()=>$("#files").click();
$("#files").onchange=e=>{analyze([...e.target.files]);e.target.value=""};
window.ondragover=e=>{e.preventDefault();if(!reviewPage())$("#drop").classList.add("hover")};
window.ondragleave=()=>$("#drop").classList.remove("hover");
window.ondrop=e=>{
  e.preventDefault();window.ondragleave();
  if(!reviewPage())analyze([...e.dataTransfer.files]);
};
if(location.protocol==="file:"){
  $("#status").textContent="Live inference needs HTTP. Run python -m http.server 8000 --bind 127.0.0.1 --directory demo from the repository, then open http://127.0.0.1:8000.";
}
render();
