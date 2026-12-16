// Browser port of main b966c58: src/detail.py, preprocessing.py and detail_model.py.
importScripts("engine/ort.wasm.min.js");
ort.env.wasm.numThreads = 1;
// Some Windows HTTP servers assign .mjs the text/plain MIME type.
ort.env.wasm.wasmPaths = {
  mjs:new URL("engine/ort-wasm-simd-threaded.js",location.href).href,
  wasm:new URL("engine/ort-wasm-simd-threaded.wasm",location.href).href
};
const digest = "ee5ff0604f15abdb0c44b270c480bb3a7a0e7aa0ecb36806252c355e305e3fbe";
let session;
async function loadModel(){
  const response = await fetch("engine/detail_mixed.onnx");
  const bytes = await response.arrayBuffer();
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  if(Array.from(hash,n=>n.toString(16).padStart(2,"0")).join("") !== digest)
    throw Error("Model integrity check failed.");
  return ort.InferenceSession.create(new Uint8Array(bytes), {executionProviders:["wasm"]});
}

const lattice = new Uint8Array(511*511);
for(let cb=-128;cb<128;cb++) for(let cr=-128;cr<128;cr++){
  const g = (-22554*cb - 46802*cr + 32768)>>16;
  const x = ((91881*cr+32768)>>16)-g;
  const y = ((116130*cb+32768)>>16)-g;
  if(Math.abs(x)<=255 && Math.abs(y)<=255) lattice[(x+255)*511+y+255]=1;
}

function density(rgb,w,h){
  const cols=Math.ceil(w/16), rows=Math.ceil(h/16);
  const counts=new Uint16Array(cols*rows);
  for(let y=0,i=0;y<h;y++){
    const start=(y>>4)*cols;
    for(let x=0;x<w;x++,i+=4){
      const r=rgb[i],g=rgb[i+1],b=rgb[i+2];
      if(r && g && b && r<255 && g<255 && b<255 && !lattice[(r-g+255)*511+b-g+255])
        counts[start+(x>>4)]++;
    }
  }
  const sorted=counts.slice().sort(), n=counts.length;
  const median=(sorted[(n-1)>>1]+sorted[n>>1])/2;
  // Border blocks deliberately use 256 as denominator too.
  const map=Uint8Array.from(counts,c=>Math.min(255,Math.max(0,c-median)*510/256));
  return {cols,rows,map,peakIndex:counts.indexOf(sorted[n-1]),flat:sorted[0]===sorted[n-1],median:median/256,peak:sorted[n-1]/256};
}

function evenRound(x){
  return x%1===.5 ? Math.floor(x/2+.5)*2 : Math.round(x);
}

// Separable bilinear filter with widened support on reduction and 8-bit intermediate.
function kernel(src,dst){
  const scale=src/dst, radius=Math.max(1,scale);
  return Array.from({length:dst},(_,i)=>{
    const center=(i+.5)*scale, coeff=[];
    let sum=0;
    for(let j=Math.max(0,Math.floor(center-radius+.5));j<Math.min(src,Math.floor(center+radius+.5));j++){
      const weight=Math.max(0,1-Math.abs(j+.5-center)/radius);
      coeff.push([j,weight]);sum+=weight;
    }
    return coeff.map(([j,v])=>[j,Math.round(v/sum*4194304)]);
  });
}
function inputView({map,cols,rows}){
  const scale=224/Math.max(cols,rows);
  const w=Math.max(1,evenRound(cols*scale)), h=Math.max(1,evenRound(rows*scale));
  const kx=kernel(cols,w), ky=kernel(rows,h);
  const tmp=new Uint8Array(rows*w), plane=new Uint8Array(224*224).fill(128);
  for(let y=0;y<rows;y++) for(let x=0;x<w;x++){
    let sum=2097152;
    for(const [j,c] of kx[x]) sum+=map[y*cols+j]*c;
    tmp[y*w+x]=sum>>22;
  }
  for(let y=0;y<h;y++) for(let x=0;x<w;x++){
    let sum=2097152;
    for(const [j,c] of ky[y]) sum+=tmp[j*w+x]*c;
    plane[(y+((224-h)>>1))*224+x+((224-w)>>1)]=sum>>22;
  }
  const values=new Float32Array(3*plane.length), f=Math.fround;
  for(let c=0;c<3;c++){
    const mean=f([.485,.456,.406][c]), std=f([.229,.224,.225][c]);
    for(let i=0;i<plane.length;i++) values[c*plane.length+i]=f(f(plane[i]/255)-mean)/std;
  }
  return values;
}

async function decode(file){
  if(!file.size || file.size>20000000) throw Error("Choose a file up to 20 MB.");
  const bytes=new Uint8Array(await file.arrayBuffer());
  const view=new DataView(bytes.buffer);
  const tag=i=>String.fromCharCode(...bytes.subarray(i,i+4));
  const invalid=()=>{throw Error("Choose a valid still JPEG, PNG or WebP image.")};
  let w,h;
  if(tag(1).startsWith("PNG") && bytes.length>=24){
    w=view.getUint32(16); h=view.getUint32(20);
    for(let i=8;i+8<=bytes.length;i+=12+view.getUint32(i)){
      if(tag(i+4)==="acTL") invalid();
      if(tag(i+4)==="IDAT") break;
    }
  }else if(tag(0)==="RIFF" && tag(8)==="WEBP" && bytes.length>=30){
    if(tag(12)==="VP8X"){
      if(bytes[20]&2) invalid();
      w=1+(view.getUint32(24,true)&0xffffff); h=1+(view.getUint32(26,true)>>>8);
    }else if(tag(12)==="VP8L"){
      const bits=view.getUint32(21,true);
      w=1+(bits&16383);h=1+((bits>>>14)&16383);
    }else if(tag(12)==="VP8 "){
      w=view.getUint16(26,true)&16383;h=view.getUint16(28,true)&16383;
    }
  }else if(bytes[0]===255 && bytes[1]===216){
    for(let i=2;i+9<bytes.length;){
      if(bytes[i++]!==255) break;
      while(bytes[i]===255)i++;
      const marker=bytes[i++];
      if(i+7>bytes.length || marker===218) break;
      if([192,193,194].includes(marker)){h=view.getUint16(i+3);w=view.getUint16(i+5);break}
      i+=view.getUint16(i);
    }
  }
  if(!w || !h) invalid();
  if(w*h>25000000) throw Error("This image exceeds 25 megapixels.");
  const img=await createImageBitmap(file,{imageOrientation:"from-image",colorSpaceConversion:"none"}).catch(invalid);
  const {width,height}=img;
  if(width*height!==w*h){img.close();invalid()}
  const ctx=new OffscreenCanvas(width,height).getContext("2d",{willReadFrequently:true});
  ctx.fillStyle="#808080";ctx.fillRect(0,0,width,height);
  ctx.drawImage(img,0,0);img.close();
  const result=density(ctx.getImageData(0,0,width,height).data,width,height);
  return {...result,width,height};
}

onmessage=async ({data:file})=>{
  try{
    const start=performance.now(), trace=await decode(file);
    if(!session) session=await loadModel();
    const tensor=new ort.Tensor("float32",inputView(trace),[1,3,224,224]);
    const {logits}=await session.run({views:tensor});
    const value=logits.data[0];
    if(logits.data.length!==1 || !Number.isFinite(value)) throw Error("Invalid output.");
    postMessage({...trace,logit:value,score:1/(1+Math.exp(-value)),ms:Math.round(performance.now()-start)},[trace.map.buffer]);
  }catch(e){
    postMessage({error:/^(Choose|This image|Model integrity)/.test(e.message)?e.message:"Analysis failed. Check the local model and runtime, then try again."});
  }
};
