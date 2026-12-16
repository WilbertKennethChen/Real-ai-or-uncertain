"use strict";
const $=s=>document.querySelector(s);
const records=[];
let busy=false;
const reviewPage=()=>location.hash==="#review";
const pending=r=>r.review && !r.done;

const percent=value=>(value*100).toFixed(2)+"%";

let selected;
const scoreText=r=>r.score===null?"Unscored":percent(r.score);
const reasons={
  known_out_of_scope:"Excluded input", uniform_image:"Uniform image",
  low_resolution:"Low resolution", in_review_band:"Borderline score"
};

function renderDesk(queue){
  if($("#sort").value==="score") queue.sort((a,b)=>(b.score??-1)-(a.score??-1));
  const total=records.filter(r=>r.review).length;
  $("#progress").textContent=queue.length+" pending · "+(total-queue.length)+" reviewed";
  $("#desk").hidden=!queue.length;
  if(!queue.includes(selected)) selected=queue[0];
  $("#inbox").replaceChildren();
  if(!selected){
    $("#preview").removeAttribute("src");
    return;
  }
  for(const item of queue){
    const button=document.createElement("button");
    button.innerHTML='<img alt=""><span><strong></strong><small></small></span><b></b>';
    button.querySelector("img").src=item.url;
    button.querySelector("strong").textContent=item.name;
    button.querySelector("small").textContent=reasons[item.reason];
    button.querySelector("b").textContent=scoreText(item);
    button.onclick=()=>{selected=item;showSelection()};
    $("#inbox").append(button);
  }
  function showSelection(){
    const index=queue.indexOf(selected);
    Array.from($("#inbox").children).forEach((btn,i)=>btn.setAttribute("aria-pressed",String(i===index)));
    $("#preview").src=selected.url;
    $("#filename").textContent=selected.name;
    $("#reason").textContent=reasons[selected.reason]+" · "+scoreText(selected)+" — "+selected.card.querySelector(".why").textContent;
  }
  showSelection();
  $("#finish").onclick=()=>{
    const index=queue.indexOf(selected);
    selected.finish();
    selected=queue[index+1]||queue[index-1];
    render();
  };
}
$("#sort").onchange=render;
$("#inspect").onclick=()=>{location.hash="#scan";jumpTo=selected.card};
let jumpTo;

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
  $("details").hidden=review;
  $("#results").hidden=review;
  $("#results").replaceChildren(...records.map(r=>r.card));
  if(review)renderDesk(queue);
}
window.onhashchange=()=>{render();if(jumpTo)jumpTo.scrollIntoView({block:'center'});else window.scrollTo(0,0);jumpTo=null};
$("#clear").onclick=()=>{
  if(confirm("Mark all pending images reviewed? Results remain on the detector.")){
    records.filter(pending).forEach(r=>r.finish());
    render();
  }
};

async function predict(file){
  if(!file.size || file.size>20000000) throw Error("Choose a nonempty file up to 20 MB.");
  const response=await fetch("/predict",{
    method:"POST",body:file,
    headers:{"X-Local-Screen":"1","X-Excluded":$("#excluded").checked?"1":"0"}
  });
  if(!response.ok) throw Error("Local screening failed. Check the demo server.");
  const result=await response.json();
  if(result.status!=="ok") throw Error(result.reason==="invalid_image"
    ?"Choose a single-frame JPEG, PNG or WebP up to 25 MP."
    :"The model could not score this image.");
  return result;
}

function position(node,[x,y,right,bottom],width,height){
  Object.assign(node.style,{left:100*x/width+"%",top:100*y/height+"%",
    width:100*(right-x)/width+"%",height:100*(bottom-y)/height+"%"});
}

// Partition at crop boundaries so overlaps use a mean independent of drawing order.
function drawHeat(layer,{crops,width,height}){
  const edges=i=>[...new Set(crops.flatMap(c=>[c.box[i],c.box[i+2]]))].sort((a,b)=>a-b);
  const xs=edges(0),ys=edges(1);
  for(let i=1;i<xs.length;i++)for(let j=1;j<ys.length;j++){
    const x=xs[i-1],y=ys[j-1],right=xs[i],bottom=ys[j];
    const hits=crops.filter(({box:[a,b,c,d]})=>a<=x && b<=y && c>=right && d>=bottom);
    if(!hits.length)continue;
    const mean=hits.reduce((sum,c)=>sum+c.score,0)/hits.length;
    const cell=document.createElement("span");
    position(cell,[x,y,right,bottom],width,height);
    cell.style.background="hsla("+(215-215*mean)+",92%,50%,.53)";
    cell.title=percent(mean)+" mean raw response · "+hits.length+" covering crop(s)";
    layer.append(cell);
  }
}

function add(file,result){
  const {manipulation_score:score,width,height,decision,reason,best_box:box}=result;
  const r={review:decision==="review",name:file.name,score,reason};
  const card=r.card=$("#record").content.firstElementChild.cloneNode(true);
  const el=s=>card.querySelector(s);
  r.url=URL.createObjectURL(file);
  el("img").src=r.url;
  el(".name").textContent=file.name+" · "+width+" × "+height+" · "+Math.round(result.elapsed_ms)+" ms";
  const prediction=score===null?"":score<.5?"Likely real":"Likely AI-generated or edited";
  el("h2").textContent=[prediction,r.review?"Review needed":decision==="pass"?"Pass":"Flag"].filter(Boolean).join(" · ");
  card.className=r.review?"amber":decision==="pass"?"green":"red";
  el(".meter").hidden=el(".track").hidden=score===null;
  if(score!==null){
    el(".meter b").textContent=percent(score);
    el(".track i").style.left=score*100+"%";
  }
  el(".why").textContent={
    known_out_of_scope:"Excluded from scoring. Check the source and original file.",
    uniform_image:"The image has only one color. No score is available.",
    low_resolution:"The shorter side is under 128 pixels. Check a larger original.",
    in_review_band:"Between the pass and flag cutoffs. The prediction uses a 50% cutoff.",
    below_t_pass:"At or below 15%. This does not verify authenticity.",
    above_t_flag:"At or above 80%. Verify the source before drawing conclusions."
  }[reason];
  const ring=el(".peak"),heat=el(".heat"),caption=el(".signal");
  el(".modes").hidden=!box;
  caption.hidden=score===null;
  caption.textContent="Only the full image was scored.";
  if(box){
    position(ring,box,width,height);
    caption.textContent=(result.local_wins?"A crop drove the score.":"The full image matched or exceeded every crop.")+
      " Raw response before calibration · Full image "+percent(result.global_score_raw)+
      " · Top crop "+percent(result.local_max_score_raw)+" ("+result.crops.length+" sampled)";
    const modes=card.querySelectorAll("[data-mode]");
    function show(mode){
      modes.forEach(btn=>btn.setAttribute("aria-pressed",String(btn.dataset.mode===mode)));
      ring.hidden=mode!=="crop";
      heat.hidden=el(".scale").hidden=mode!=="heat";
      if(!heat.hidden && !heat.childElementCount)drawHeat(heat,result);
      el(".note").textContent=mode==="original"?"":(mode==="crop"
        ?"Orange outlines the highest-scoring crop."
        :"Warmer colors show higher raw responses. Overlapping crops are averaged.")+
        " All crops share image-wide features. This cannot pinpoint an edit.";
    }
    modes.forEach(btn=>btn.onclick=()=>show(btn.dataset.mode));
    show(decision==="flag"||score>=.5?"crop":"original");
  }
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
  $("#excluded").disabled=$("#pick").disabled=$("#more").disabled=true;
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
  $("#excluded").disabled=$("#pick").disabled=$("#more").disabled=false;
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
  $("#status").textContent="Start python -m src.demo and open http://127.0.0.1:8765/.";
}
render();
