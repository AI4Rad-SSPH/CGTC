"use strict";
const $ = name => document.getElementById(name);
const tasks={advection:"Advection",reaction_diffusion:"Reaction–diffusion",burgers:"Burgers",allen_cahn:"Allen–Cahn"};
const blocks={A1:"16 main methods",F1:"Cold starts",B1:"Component ablations",V1:"Feedback access",H1:"Parameter sensitivity",H2:"Budget × target",P1:"Strength sweep",L1:"Long horizon",X1:"Fourth-order residual"};
const modes={common_budget:"Matched budget",best:"Validation best",last:"Last epoch",cold_stage2_equal100:"Cold epoch 100",stress_epoch250:"Epoch 250",stress_epoch500:"Epoch 500"};
const params={EMA_alpha:"EMA α",PID_gain_group_multiplier:"PID gain multiplier",event_freeze_epochs:"Freeze epochs",event_lambda_backoff:"Backoff",guard_delta:"Budget δ",guard_rho_max:"Norm cap",max_delta_log_lambda:"Max log step",physical_target_multiplier:"Target multiplier",fixed_lambda:"λ",initial_physics_precision_multiplier:"Initial precision multiplier",initial_physics_to_supervision_logit_ratio:"Initial physics ratio",initial_physics_to_supervision_weight_ratio_sum2:"Initial weight ratio",auxiliary_loss_scale:"Auxiliary scale",cagrad_alpha:"α",scalarization_lambda:"λ",relative_training_primary_constraint_relaxation:"Constraint relaxation",physics_bound_multiplier:"Bound multiplier"};
const notes={
 A1:"Each method starts from the same supervised anchor for the selected equation and seed.",
 F1:"The matched checkpoint counts the actual supervised anchor duration plus 100 epochs. Cold starts use their own initial weights.",
 B1:"Each variant changes one or more controller components. The full CGTC comparator is in the main methods tab.",
 V1:"The three variants change which cases supply residual feedback.",
 H1:"Each setting changes one hyperparameter. The main methods tab contains the nominal CGTC run.",
 H2:"Four settings vary the gradient budget and the residual target together.",
 P1:"Four additional settings per method. Each method uses its own parameter scale. The nominal setting is in the main methods tab.",
 L1:"These six methods continue the matched runs to 250 and 500 epochs.",
 X1:"This separate protocol uses fourth-order time differences. Its residual scale can differ from the main comparison."
};
const colors=[["12335F","287DB6","88CDDA","F7F6EC","F9C476","DF6943","852841"],["101F38","36467C","834787","DB5E71","FCAD63","FFF7BE"]];
const lut=colors.map(stops=>{
 const rgb=stops.map(hex=>hex.match(/../g).map(v=>parseInt(v,16)));
 return Array.from({length:1024},(_,k)=>{
   const x=(rgb.length-1)*k/1023,i=Math.min(rgb.length-2,Math.floor(x));
   return [...rgb[i].map((v,j)=>Math.round(v+(rgb[i+1][j]-v)*(x-i))),255];
 });
});
const cache=new Map(),pending=new Map();
let task="advection",token=0,series=[],timer=0;
function deliver(key,data){cache.set(key,data)}
function deliverGroup(batch){for(const [k,v] of Object.entries(batch))deliver(k,v)}
async function source(code){
 if(cache.has(code))return cache.get(code);
 const id=ATLAS.groups[code]||code;
 if(!/^[a-z_0-9]+$/.test(id))throw Error("Unknown field");
 if(!pending.has(id)){
   const action=new Promise((resolve,reject)=>{
     const script=document.createElement("script");
     script.src="./data/"+id+".js";
     script.onload=()=>{script.remove();resolve()};
     script.onerror=()=>{script.remove();reject(Error("Missing atlas file "+id))};
     document.head.append(script);
   }).finally(()=>pending.delete(id));
   pending.set(id,action);
 }
 await pending.get(id);
 if(!cache.has(code))throw Error("No field in "+id);
 return cache.get(code);
}
async function decode(f,position){
 if(typeof DecompressionStream==="undefined")throw Error("Open this file in a current version of Chrome, Edge, Firefox or Safari.");
 const binary=atob(await source(f.file));
 const bytes=new Uint8Array(binary.length);
 for(let i=0;i<bytes.length;i++)bytes[i]=binary.charCodeAt(i);
 const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
 const arr=new DataView(await new Response(stream).arrayBuffer());
 if(arr.byteLength!==ATLAS.positions.length*8192)throw Error("Field size mismatch");
 const u=new Float32Array(4096);
 for(let x=0;x<64;x++){
   let running=0;
   for(let j=0;j<64;j++){
     const p=x*64+j;
     running=(running+arr.getUint16(8192*position+2*p,true))&65535;
     u[j*64+x]=f.lo+(f.hi-f.lo)*(running/65535);
   }
 }
 return u;
}
function map(canvas,u,err=false){
 const ctx=canvas.getContext("2d"),pixels=ctx.createImageData(64,64);
 for(let i=0;i<u.length;i++){
    let f=err?u[i]/.85:(u[i]+.1)/1.2;
    pixels.data.set(lut[Number(err)][Math.max(0,Math.min(1023,Math.round(f*1023)))],4*(i^4032));
 }
 ctx.putImageData(pixels,0,0);
}
function profile(){
 const j=Number($("clock").value);
 $("time").value="t = "+(j/63).toFixed(3);
 for(const {plot,ref,pred} of series){
   const c=plot.getContext("2d"),w=plot.width,h=plot.height;
   c.fillStyle="#0c2438";c.fillRect(0,0,w,h);
   const yy=y=>h-12-(y+.1)/1.2*(h-24);
   c.strokeStyle="#355067";c.lineWidth=1.4;c.setLineDash([]);c.beginPath();
   for(const y of [0,.5,1]){c.moveTo(0,yy(y));c.lineTo(w,yy(y))}
   c.stroke();
   for(const [values,col,lw,pattern] of [[ref,"#ffffff",5,[]],[pred,"#ffb64e",4,[13,7]]]){
     c.lineJoin="round";c.strokeStyle=col;c.lineWidth=lw;c.setLineDash(pattern);c.beginPath();
     for(let x=0;x<64;x++)c.lineTo(9+x*(w-18)/63,yy(values[j*64+x]));
     c.stroke();
   }
 }
}
function stop(){clearInterval(timer);timer=0;$("play").textContent="Play"}
$("play").onclick=()=>{if(timer){stop();return}
 timer=setInterval(()=>{$("clock").value=(Number($("clock").value)+1)%64;profile()},125);
 $("play").textContent="Pause"
};
$("clock").oninput=()=>{stop();profile()};
function options(box,values,preferred){
 box.replaceChildren(...Object.entries(values).map(([key,value])=>new Option(value,key)));
 if(Object.hasOwn(values,preferred))box.value=preferred;
}
function describe(r){
 if(["B1","V1"].includes(r.block))return r.variant.replaceAll("_"," ");
 return Object.entries(r.params).map(([key,v])=>(params[key]||key)+" "+Number(v.toPrecision(5))).join(" · ");
}
function showZoom(title,ref,pred,err,label){
 stop();$("zoomTitle").textContent=title;$("zoomNote").textContent=label;
 $("zoomGrid").replaceChildren();
 for(const [name,arr] of [["Reference",ref],["Prediction",pred],["Absolute error",err]]){
  const pane=document.createElement("div");pane.textContent=name;
  const canvas=document.createElement("canvas");canvas.width=canvas.height=64;pane.append(canvas);
  map(canvas,arr,arr===err);$("zoomGrid").append(pane);
 }
 $("zoom").showModal();
}
const metric=n=>n<.0001?n.toExponential(2):n.toFixed(4);
function table(rows){
 const maxM=Math.max(...rows.map(x=>x.f.mae)),maxP=Math.max(...rows.map(x=>x.f.lp95));
 $("scores").replaceChildren();
 for(const {r,f} of rows){
   const tr=$("scores").insertRow();
   tr.insertCell().textContent=[ATLAS.names[r.method],describe(r)].filter(Boolean).join(" · ");
   tr.insertCell().textContent=f.epoch;
   for(const [value,high] of [[f.mae,maxM],[f.lp95,maxP]]){
    const cell=tr.insertCell(),bar=document.createElement("i"),label=document.createElement("span");
    bar.style.width=(value/high*100)+"%";label.textContent=metric(value);cell.append(bar,label);
   }
 }
}
async function display(){
 const now=++token;
 stop();series=[];$("cards").replaceChildren();
 const seed=Number($("seed").value),sample=Number($("sample").value),pos=ATLAS.positions.indexOf(sample);
 const block=$("block").value,mode=$("mode").value;
 const rows=ATLAS.runs.filter(r=>r.task===task&&r.seed===seed&&r.block===block).map(r=>({r,f:r.fields.find(f=>f.modes.includes(mode))}));
 $("title").textContent=tasks[task]+"  /  "+blocks[block];
 $("note").textContent=notes[block]+" Select a pair to inspect it next to the reference.";
 $("status").textContent="Loading "+rows.length+" predictions…";
 $("ref").getContext("2d").clearRect(0,0,64,64);
 try{
   const ref=await decode(ATLAS.references[task+seed],pos);
   if(now!==token)return;
   map($("ref"),ref);table(rows);
   for(let start=0;start<rows.length;start+=6){
     const slice=rows.slice(start,start+6),preds=await Promise.all(slice.map(({f})=>decode(f,pos)));
     if(now!==token)return;
     slice.forEach(({r,f},i)=>{
       const pred=preds[i],err=pred.map((v,p)=>Math.abs(v-ref[p])),mae=f.cases[sample-400];
       if(Math.abs(err.reduce((a,b)=>a+b,0)/4096-mae)>.000021)throw Error("MAE mismatch");
       const name=ATLAS.names[r.method];
       const card=document.createElement("article");
       card.tabIndex=0;card.setAttribute("role","button");card.setAttribute("aria-label","Inspect "+name+" "+describe(r));
       if(r.method==="cgtc")card.className="ours";
       card.innerHTML='<div class="head"><b></b><span></span></div><div class="params"></div><div class="pair"><div>Prediction<canvas width="64" height="64"></canvas></div><div>Absolute error<canvas width="64" height="64"></canvas></div></div><canvas class="plot" width="560" height="140"></canvas>';
       card.querySelector("b").textContent=name;card.querySelector("span").textContent="MAE "+metric(mae);
       card.querySelector(".params").textContent=[describe(r),"Epoch "+f.epoch].filter(Boolean).join(" · ");
       const [a,b,plot]=card.querySelectorAll("canvas");
       map(a,pred);map(b,err,true);
       series.push({plot,ref,pred});
       card.onclick=()=>showZoom([name,describe(r)].filter(Boolean).join("  /  "),ref,pred,err,[tasks[task],"Seed "+seed,"Case "+sample,"Epoch "+f.epoch,"Case MAE "+metric(mae)].join("   ·   "));
       card.onkeydown=e=>{if(["Enter"," "].includes(e.key)){e.preventDefault();card.click()}};
       $("cards").append(card);
     });
   }
   profile();
   $("status").textContent=rows.length+" predictions   ·   Case "+sample+"   ·   Seed "+seed+"   ·   "+modes[mode];
   if(cache.size>90)cache.clear();
 }catch(e){if(now===token)$("status").textContent="Could not load this selection. "+e.message;}
}
function updateMode(){
 const sample=ATLAS.runs.find(r=>r.task===task&&r.block===$("block").value);
 const keys=new Set(sample.fields.flatMap(f=>f.modes));
 const eligible=Object.fromEntries(Object.entries(modes).filter(([k])=>keys.has(k)));
 options($("mode"),eligible,keys.has("common_budget")?"common_budget":"stress_epoch250");display();
}
function updateTask(key){
 task=key;
 for(const b of $("tabs").children)b.setAttribute("aria-pressed",String(b.dataset.task===key));
 options($("block"),task==="burgers"?blocks:{A1:blocks.A1},"A1");
 updateMode();
}
for(const [key,label] of Object.entries(tasks)){
 const b=document.createElement("button");b.textContent=label;b.dataset.task=key;b.onclick=()=>updateTask(key);$("tabs").append(b);
}
$("cover").textContent="16 methods   ·   3 seeds   ·   "+ATLAS.positions.length+" field examples per run   ·   Test scores over 100 cases";
options($("sample"),Object.fromEntries(ATLAS.positions.map(i=>[i,i])),"400");
for(const [id,d] of [["prev",-1],["next",1]])$(id).onclick=()=>{
 const s=$("sample");s.selectedIndex=(s.selectedIndex+d+s.length)%s.length;display();
};
$("block").onchange=updateMode;
for(const id of ["mode","sample","seed"])$(id).onchange=display;
for(const a of ATLAS.anchors){
 const tr=$("anchors").insertRow();
 for(const n of [tasks[a.task],a.seed,a.actual_epochs,a.selected_epoch,Number(a.best_validation_MAE).toFixed(5)])tr.insertCell().textContent=n;
}
updateTask(task);
