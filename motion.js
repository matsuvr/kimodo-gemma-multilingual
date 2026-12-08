// Browser-only GGUF and ONNX inference. Dependencies are pinned by version.
import { Wllama } from "https://cdn.jsdelivr.net/npm/@wllama/wllama@4.0.0/esm/index.js";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";

const MODEL = "https://huggingface.co/matsuxr/kimodo-gemma-multilingual/resolve/40fe2b848023ca502943c651c31dd67baf99d635/";
const WASM = "https://cdn.jsdelivr.net/npm/@wllama/wllama@4.0.0/esm/wasm/wllama.wasm";
const PARENTS = [-1,0,1,2,3,4,5,6,6,6,3,10,11,12,13,13,3,16,17,18,19,19,0,22,23,24,0,26,27,28];
const FPS = 30;
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const opts = {executionProviders:["wasm"], graphOptimizationLevel:"all"};
let head, denoiser, result, startTime, animation;

const $ = id => document.getElementById(id);
function status(message, percent) {
  $("status").textContent = message;
  $("progress").value = percent;
}

async function encode(text) {
  const llama = new Wllama({default:WASM});
  try {
    await llama.loadModelFromUrl(MODEL + "ardy-text-v4-Q8_0.gguf", {
      n_ctx:128,n_batch:128,n_ubatch:128,n_parallel:1,n_threads:1,n_gpu_layers:0,
      embeddings:true,pooling_type:"mean", log_level:"warn",
      progressCallback: ({loaded,total}) => status("GGUFをダウンロードしています", total ? 10*loaded/total : 0)
    });
    const all = await llama.tokenize("task: sentence similarity | query: " + text,
                                     {addSpecial:true,parseSpecial:false});
    const tokens = all.length <= 128 ? all : [...all.slice(0,127),all.at(-1)];
    const response = await llama.createEmbedding({input:[tokens],embd_normalize:2});
    const vector = Float32Array.from(response.data[0].embedding);
    if (vector.length !== 768 || !vector.every(Number.isFinite)) throw Error("Invalid embedding");
    return vector;
  } finally { await llama.exit(); }
}

function noiseArray(length, seed) {
  let state = seed >>> 0 || 0x6d2b79f5;
  function uniform() {
    state ^= state << 13; state ^= state >>> 17; state ^= state << 5;
    return ((state >>> 0) + .5) / 4294967296;
  }
  const a = new Float32Array(length);
  for (let i=0;i<length;i+=2) {
    const r = Math.sqrt(-2*Math.log(uniform())), angle = 2*Math.PI*uniform();
    a[i] = r*Math.cos(angle); a[i+1] = r*Math.sin(angle);
  }
  return a;
}

function schedule(steps) {
  const bar = t => Math.cos((t+.008)/1.008*Math.PI/2)**2;
  let product = 1;
  const cumulative = Array.from({length:1000}, (_,i) => {
    const beta = Math.fround(Math.min(1-bar((i+1)/1000)/bar(i/1000),.999));
    product *= Math.fround(1-beta);
    return Math.fround(product);
  });
  let previous=1; product=1;
  return Array.from({length:steps},(_,i)=>{
    const timestep = Math.round(Math.fround(i*Math.fround(999/(steps-1))));
    const alpha = cumulative[timestep];
    const beta = Math.fround(1-Math.fround(alpha/previous));
    product *= Math.fround(1-beta); previous=alpha;
    return [timestep, Math.max(Math.fround(product),1e-9)];
  });
}

function normalize(v) {
  const n = Math.hypot(...v);
  if (!(n > 1e-8)) throw Error("Invalid rotation");
  return v.map(x=>x/n);
}
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
function decode(pose, reference, frames) {
  const joints=[];
  for(let f=0;f<frames;f++){
    const offset=f*187, points=[Array.from(pose.slice(offset,offset+3))], rotations=[];
    for(let j=0;j<30;j++){
      const r=offset+3+6*j, x=normalize(Array.from(pose.slice(r,r+3)));
      const z=normalize(cross(x,Array.from(pose.slice(r+3,r+6))));
      rotations.push([x,cross(z,x),z]);
    }
    for(let j=1;j<30;j++){
      const p=PARENTS[j], a=rotations[p], delta=[0,1,2].map(k=>reference[j*3+k]-reference[p*3+k]);
      points.push([0,1,2].map(k=>points[p][k]+a[0][k]*delta[0]+a[1][k]*delta[1]+a[2][k]*delta[2]));
    }
    joints.push(points);
  }
  return joints;
}

async function generate(text, seconds, steps, seed) {
  status("テキストを埋め込んでいます",0);
  const embedding = await encode(text);
  status("条件付けヘッドを読み込んでいます",10);
  head ??= await ort.InferenceSession.create(MODEL+"condition-head-v4.onnx",opts);
  const condition = (await head.run({embedding:new ort.Tensor("float32",embedding,[1,768])})).condition.data;
  if (condition.length!==2048 || !condition.every(Number.isFinite)) throw Error("Invalid condition");
  status("Kimodoデノイザーを読み込んでいます（約1.1GB）",15);
  denoiser ??= await ort.InferenceSession.create(MODEL+"kimodo-denoiser.onnx",opts);
  const frames=Math.round(seconds*FPS), times=schedule(steps);
  let motion=noiseArray(frames*366,seed);
  const conditionTensor=new ort.Tensor("float32",condition,[1,1,2048]);
  for(let i=steps-1;i>=0;i--){
    status(`モーション提案 ${steps-i}/${steps}`,20+80*(steps-i)/steps);
    // Yield to the browser so status updates remain visible.
    await new Promise(r=>setTimeout(r,0));
    const inputs={motion:new ort.Tensor("float32",motion,[1,frames,366]),
                  condition:conditionTensor,timestep:new ort.Tensor("int64",BigInt64Array.of(BigInt(times[i][0])),[1])};
    if(i===0){
      const output=await denoiser.run(inputs,["pose","reference"]);
      const pose=output.pose.data, reference=output.reference.data;
      if(pose.length!==frames*187 || reference.length!==90 ||
         !pose.every(Number.isFinite) || !reference.every(Number.isFinite)) throw Error("Invalid pose");
      return {fps:FPS,parents:PARENTS,pose:Array.from(pose),reference:Array.from(reference),
              joints:decode(pose,reference,frames)};
    }
    const clean=(await denoiser.run(inputs,["clean"])).clean.data, a=times[i][1], prev=times[i-1][1];
    const reciprocal=1/Math.sqrt(a), divisor=Math.sqrt((1-a)/a), signal=Math.sqrt(prev), weight=Math.sqrt(1-prev);
    for(let k=0;k<motion.length;k++) motion[k]=signal*clean[k]+weight*(reciprocal*motion[k]-clean[k])/divisor;
  }
}

function draw(frame) {
  const canvas=$("preview"), ctx=canvas.getContext("2d");
  ctx.fillStyle="#101925";ctx.fillRect(0,0,768,480);
  ctx.strokeStyle="#354455";ctx.beginPath();ctx.moveTo(384,0);ctx.lineTo(384,480);ctx.stroke();
  if(!result){ctx.fillStyle="#b9cbd9";ctx.font="16px system-ui";ctx.fillText("SOMA30 motion preview",24,40);return;}
  for(const [panel,angle] of [0.55,-1.02].entries()){
    const project=([x,y,z])=>[x*Math.cos(angle)+z*Math.sin(angle),y];
    const all=result.joints.flat().map(project);
    const xs=all.map(p=>p[0]),ys=all.map(p=>p[1]);
    const minX=Math.min(...xs),maxX=Math.max(...xs),minY=Math.min(...ys),maxY=Math.max(...ys);
    const scale=Math.min(330/Math.max(maxX-minX,.7),390/Math.max(maxY-minY,1));
    const px=x=>192+384*panel+(x-(minX+maxX)/2)*scale, py=y=>240-(y-(minY+maxY)/2)*scale;
    const points=result.joints[frame].map(project).map(([x,y])=>[px(x),py(y)]);
    ctx.fillStyle="#b9cbd9";ctx.font="14px system-ui";ctx.fillText(panel?"VIEW B":"VIEW A",20+panel*384,25);
    ctx.strokeStyle="#3b5065";ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(20+panel*384,py(0));ctx.lineTo(364+panel*384,py(0));ctx.stroke();
    for(let j=1;j<30;j++){
      const color=(j>=10&&j<=15)||(j>=22&&j<=25)?"#60d3da":(j>=16&&j<=21)||j>=26?"#f3a662":"#dbe9f2";
      ctx.strokeStyle=color;ctx.lineWidth=4;ctx.lineCap="round";ctx.beginPath();
      ctx.moveTo(...points[PARENTS[j]]);ctx.lineTo(...points[j]);ctx.stroke();
    }
    ctx.fillStyle="#f5f8fa";for(const p of points){ctx.beginPath();ctx.arc(...p,3,0,2*Math.PI);ctx.fill();}
  }
  ctx.fillStyle="#b9cbd9";ctx.fillText(`${(frame/FPS).toFixed(2)}s / ${(result.joints.length/FPS).toFixed(2)}s · 30 FPS`,20,458);
}
function replay(){
  cancelAnimationFrame(animation);startTime=performance.now();
  const tick=now=>{draw(Math.floor(Math.max(0,now-startTime)*FPS/1000)%result.joints.length);animation=requestAnimationFrame(tick);};
  animation=requestAnimationFrame(tick);
}
$("replay").onclick=replay;
$("download").onclick=()=>{
  const url=URL.createObjectURL(new Blob([JSON.stringify({...result,pose_shape:[result.joints.length,187],reference_shape:[30,3]})],{type:"application/json"}));
  const a=document.createElement("a");a.href=url;a.download="motion.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
document.querySelectorAll(".examples button").forEach(button=>button.onclick=()=>$("prompt").value=button.textContent);
$("generate").onclick=async()=>{
  const text=$("prompt").value.trim(), seed=Number($("seed").value);
  if(!text||!Number.isInteger(seed)||seed<0||seed>2147483647){status("説明と0以上の整数のシードを入力してください。",0);return;}
  $("generate").disabled=true;
  cancelAnimationFrame(animation);
  try{
    result=await generate(text,Number($("seconds").value),Number($("steps").value),seed);
    $("replay").disabled=$("download").disabled=false;
    status(`完了: ${result.joints.length}フレーム / 30 FPS`,100);replay();
  }catch(error){console.error(error);status("推論に失敗しました。空きメモリや通信状況を確認してください: "+error.message,0);}
  finally{$("generate").disabled=false;}
};
draw(0);
