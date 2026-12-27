"use strict";
const $ = id => document.getElementById(id);
const text = (id, value) => { $(id).textContent = value; };
const core = ["programming","arithmetic","general_knowledge"];
const labels = ["Before","After","Lost","Gained"];
const stages = {queued:"Starting",source:"Checking source",layout:"Reading GGUF",
  gguf:"Assembling GGUF",verify:"Verifying file",groups:"Selecting group precision",
  apw:"Writing packets",baseline:"Testing original",trial:"Testing compressed model",
  calibration:"Testing original and measuring activations",quantize:"Quantizing selected matrices",
  assemble:"Writing and verifying output"};
let current, defaults, busy=false, revision=0, activeID, subjects=[], models=[], chosen={}, names={};
let previousMode="", previousTests=32;
const gb = bytes => (bytes / 1e9).toFixed(3)+" GB";
const number = n => n.toLocaleString("en-US");
const model = () => models.find(m=>m.id===$("model").value);
const format = () => document.querySelector("[name=format]:checked").value;
const live = () => model()?.id!=="llama31" || model().source!=="APW" ||
                   !!$("example").value.trim() || Object.keys(chosen).some(k=>!core.includes(k));
let presets=[], sessionVersion=0, appliedJob, delayedSave, pending=false, writing=false;
const paths={
  code:"M9 4 2 12l7 8m6-16 7 8-7 8",web:"M2 4h20v16H2zM2 9h20M5 6.5h.1m3 0h.1",
  data:"M3 21h18M5 17v-5m7 5V3m7 14V8",ml:"M12 3 3 18h18zm-3 9h6m-3 0v6",
  infra:"M3 3h18v7H3zM3 14h18v7H3zM6 6h1m-1 11h1",systems:"M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m14 0h3M2 15h3m14 0h3",
  science:"M9 2h6m-5 0v7L3 21h18L14 9V2M8 14h8",business:"M3 6h18v14H3zM9 6V3h6v3M3 11h18m-11 0v2h4v-2",
  writing:"M3 21l2-6L17 3l4 4L9 19zm11-15 4 4",creative:"M2 6h14v13H2zM16 10l6-3v11l-6-3z",
  languages:"M2 5h12M8 3v2m3 0Q9 14 3 16m2-8q2 5 6 7m1 6 5-12 5 12m-8-4h6",
  design:"M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z"
};
function selectPreset(id) {
  if(busy) return;
  const p=presets.find(x=>x.id===id);
  if(!p) return;
  chosen={...p.subjects};
  $("group").value=$("search").value="";
  filter();toggleLibrary(false);changed(true);
}
function showPreset() {
  const match=presets.find(p=>Object.keys(chosen).length===Object.keys(p.subjects).length &&
    Object.entries(p.subjects).every(([k,v])=>chosen[k]===v));
  for(const b of $("presets").children) b.setAttribute("aria-pressed",String(match?.id===b.dataset.id));
  $("mobilePreset").value=match?.id||"";
}
function setPresets(items) {
  presets=items;
  $("presets").replaceChildren();
  $("mobilePreset").replaceChildren(new Option("Custom selection",""));
  for(const p of presets) {
    const b=element("button","");
    b.type="button";b.dataset.id=p.id;
    const icon=document.createElementNS("http://www.w3.org/2000/svg","svg");
    icon.setAttribute("viewBox","0 0 24 24");
    const path=document.createElementNS(icon.namespaceURI,"path");
    path.setAttribute("d",paths[p.id]);
    icon.append(path);
    b.append(icon,element("span",p.name),element("small",Object.keys(p.subjects).length));
    b.onclick=()=>selectPreset(p.id);
    $("presets").append(b);
    $("mobilePreset").add(new Option(p.name,p.id));
  }
  showPreset();
}
$("mobilePreset").onchange=e=>selectPreset(e.target.value);
$("guide").onclick=$("helpRail").onclick=()=>$("manual").showModal();
async function sendDraft() {
  if(busy || !current || writing) return;
  writing=true;
  const seq=revision;
  try {
    const state=await api("snapshot",{version:sessionVersion,config:config()});
    sessionVersion=state.version;
    if(seq===revision) pending=false;
  } catch(e) {
    pending=false; warning(e.message);
  } finally {
    writing=false;
    if(pending && seq!==revision && current) queueDraft();
  }
}
function queueDraft(){
  pending=true;
  clearTimeout(delayedSave);
  delayedSave=setTimeout(sendDraft,350);
}
async function refreshDraft(){
  if(busy || pending || writing || document.hidden) return;
  const seq=revision;
  try {
    const state=await api("sync");
    if(seq!==revision || busy || pending) return;
    if(state.job && appliedJob!==state.job) return await watch(await api("state"));
    if(state.version>sessionVersion && state.config){
      sessionVersion=state.version;
      $("history").value="";
      load(state.config);await preview();
      text("synced","Settings updated from the local controller or another Studio tab.");
      $("synced").hidden=false;
    }
  } catch(e){warning(e.message);}
}

function element(tag, value) {
  const el = document.createElement(tag);
  el.textContent = value;
  return el;
}
async function api(name, data = {}) {
  const res = await fetch("/"+name, {method:"POST", body:JSON.stringify(data),
    headers:{"Content-Type":"application/json","X-Studio":document.querySelector("meta[name=studio]").content}});
  if(res.status===403) throw Error("Please reload APW Studio.");
  const json = await res.json();
  if(!res.ok) throw Error(json.error);
  return json;
}
function warning(message="") {
  $("error").hidden=!message;
  text("error",message==="Failed to fetch"?"Connection lost. Check the launcher window, then reload.":message);
}
async function library(refresh=false) {
  const previous=$("model").value;
  const data=await api("library",{refresh});
  setPresets(data.presets);
  subjects=data.subjects;
  models=data.models;
  names=Object.fromEntries(subjects.map(s=>[s.id,s.label]));
  names.vram="GPU memory";
  const blocked=models.filter(m=>m.issue&&!m.preview);
  $("model").replaceChildren();
  for(const group of ["APW","GGUF","Ollama"]) {
    const list=element("optgroup","");
    list.label=group==="APW"?"Packaged model":group;
    for(const m of models.filter(m=>m.source===group && !blocked.includes(m))) {
      list.append(new Option(m.name+(m.bytes?" · "+gb(m.bytes):""),m.id));
    }
    if(list.children.length) $("model").append(list);
  }
  if(models.some(m=>m.id===previous && !blocked.includes(m))) $("model").value=previous;
  text("unsupported",blocked.length?"Skipped models · "+blocked.map(m=>m.name+" ("+m.issue+")").join(", "):"");
  $("group").replaceChildren(new Option("All categories",""));
  for(const group of new Set(subjects.map(s=>s.group))) $("group").add(new Option(group,group));
  text("browse","Browse "+subjects.length+" domains");
  filter();
}
function filter() {
  const query=$("search").value.trim().toLowerCase();
  const group=$("group").value;
  let count=0;
  $("options").replaceChildren();
  for(const s of subjects) {
    if(group && group!==s.group) continue;
    if(![s.label,s.group,s.id].join(" ").toLowerCase().includes(query)) continue;
    const label=element("label","");
    const input=document.createElement("input");
    Object.assign(input,{type:"checkbox",value:s.id,checked:!!chosen[s.id]});
    input.onchange=()=>{
      if(input.checked) chosen[s.id]=3;
      else delete chosen[s.id];
      changed(true);
    };
    label.append(input,element("span",s.label));
    $("options").append(label);
    count++;
  }
  $("empty").hidden=!!count;
  text("matches",count+" of "+subjects.length+" domains");
}
function toggleLibrary(open) {
  $("library").hidden=!open;
  $("browse").setAttribute("aria-expanded",String(open));
  if(open) $("search").focus();
}
function rows() {
  $("domains").replaceChildren();
  const keys=Object.keys(chosen);
  text("selected",keys.length+" selected");
  $("clear").disabled=!keys.length;
  const order=live()?keys:core;
  for(const id of order) {
    const tr=$("domains").insertRow();
    tr.dataset.id=id;
    const head=element("th",names[id]);
    head.scope="row";
    tr.append(head);
    const box=element("div","");
    box.className="switch";
    box.setAttribute("role","group");
    box.setAttribute("aria-label","Priority for "+names[id]);
    for(let j=0;j<=3;j++) {
      const wrap=element("label","");
      const input=document.createElement("input");
      Object.assign(input,{type:"radio",name:"weight-"+id,value:j,checked:j===(chosen[id]||0)});
      input.setAttribute("aria-label",names[id]+" priority "+(j||"off"));
      input.onchange=()=>{
        if(j) chosen[id]=j;
        else delete chosen[id];
        filter();
        changed(!j && live() || !j && !core.includes(id));
      };
      wrap.append(input,element("span",j||"Off"));
      box.append(wrap);
    }
    tr.insertCell().append(box);
    for(const name of labels) tr.insertCell().dataset.label=name;
  }
}
function sync(requested) {
  showPreset();
  const m=model();
  const apw=$("controls").querySelector('[value="apw"]');
  apw.disabled=!m?.apw;
  if(apw.disabled) $("controls").querySelector('[value="gguf"]').checked=true;
  $("saving").max=m?.maximum || 22;
  const mode=live()?"live":"fixed";
  if(previousMode!==mode || requested!=null) {
    const max=mode==="live"?4:32;
    if(previousMode==="fixed") previousTests=+$("tests").value;
    $("tests").replaceChildren(...Array.from({length:max},(_,i)=>new Option(i+1,i+1)));
    $("tests").value=requested ?? (mode==="live"?4:previousTests);
    previousMode=mode;
  }
  $("lost").max=$("tests").value;
  text("customFlag",$("example").value.trim()?"· Active":"");
  text("selected",Object.keys(chosen).length+" selected");
  $("clear").disabled=!Object.keys(chosen).length;
  text("goal",format()==="apw"?"Weight reduction":"File reduction");
  text("kind",format().toUpperCase());
  text("pct",$("saving").value+"%");
  text("formatNote",format()==="apw"?"Keep the original GGUF. APW packets require the APW CUDA runtime.":
    "Standalone GGUF. Maximum target "+$("saving").max+"%."+(m?.apw?"":" APW is available only for the packaged Llama model."));
  text("help","Higher priorities carry more weight. Loss limits apply per selected domain. "+
       (live()?"Checks compare the first differing token of two possible answers.":
       "All three domains are tested, including those set to Off."));
}
function load(cfg) {
  $("synced").hidden=true;
  $("model").value=cfg.model||"llama31";
  if(!model()) throw Error("The source model is no longer available. Refresh the model list.");
  chosen=cfg.subjects?{...cfg.subjects}:Object.fromEntries(core.map((id,i)=>[id,cfg.weights[i]]).filter(x=>x[1]));
  $("example").value=cfg.example||"";
  $("custom").open=!!cfg.example;
  $("controls").querySelector('[name=format][value="'+cfg.format+'"]').checked=true;
  $("saving").max=model().maximum;
  $("saving").value=cfg.saving;
  $("lost").value=cfg.max_lost;
  $("limit").value=cfg.vram_mb??"";
  sync(cfg.tests);
  rows();
  filter();
}
function config() {
  return {model:$("model").value,subjects:{...chosen},example:$("example").value,
    format:format(),saving:+$("saving").value,tests:+$("tests").value,
    vram_mb:$("limit").validity.badInput?0:($("limit").value===""?null:+$("limit").value),
    max_lost:$("lost").value===""?null:+$("lost").value};
}
function plot(p, report) {
  const measured = !!report?.domains;
  const first = measured ? report.before_vram : p?.baseline_vram;
  const second = measured ? report.after_vram : p?.estimated_vram;
  const cap = (p?.config.vram_mb ?? 0)*1e6;
  const step = Math.ceil(Math.max(first || 0, second || 0, 6e9)/6e9);
  const scale = step*6e9;
  $("ticks").replaceChildren(...Array.from({length:7},(_,i)=>element("span", i*step)));
  text("forecast",measured ? "Measured GPU memory" : "Estimated GPU memory");
  text("context",measured ? "Peak DXGI sample · 512 tokens" : "Estimated for 512 tokens · decimal GB");
  text("before",first ? gb(first) : "—");
  text("after",second ? gb(second) : "—");
  $("original").style.width = 100*(first || 0)/scale+"%";
  $("candidate").style.width = 100*(second || 0)/scale+"%";
  document.querySelectorAll(".track").forEach(track=>{
    track.classList.toggle("limited",cap>0 && cap<=scale);
    track.style.setProperty("--limit",100*cap/scale+"%");
  });
  const delta = Math.round((first-second)/1e6);
  text("delta", !p ? "" : (delta>=0 ? "Saving " : "Increase of ") + Math.abs(delta)+" MB");
  $("delta").style.color = delta<0 ? "var(--red)" : "";
  const size = report?.artifact?.bytes ?? p?.output_bytes;
  const label = p?.config.format==="apw" ? "APW packets" : "GGUF file";
  text("storage",p ? label + (measured?" · ":" ≈ ") + gb(size) : "");
}
function allocation(p, report) {
  const counts = report?.artifact?.counts || p?.counts;
  $("allocation").hidden = !counts;
  if (!counts) return;
  if (counts.original != null) {
    $("layers").replaceChildren();
    text("counts","Matrices · Original "+counts.original+" / Q3_K "+counts[3]+" / Q2_K "+counts[2]);
    return;
  }
  const unit = p.bits ? "Matrices" : "Groups of 256 weights";
  text("counts",unit + " · " + [4,3,2].map(k=>"Q"+k+"_K  "+number(counts[k])).join("   /   ")+
    (p.bits ? ". 16 additional Q6_K matrices are unchanged." : ""));
  $("layers").replaceChildren();
  if (!p.bits) return;
  for (const type of ["Layer","gate","up","down"]) {
    const row = element("div","");
    row.append(element("span",type));
    for(let i=0;i<32;i++) {
      const key = "blk."+i+".ffn_"+type+".weight";
      const bits = p.bits[key] ?? 6;
      const cell = element("span",type==="Layer" ? i : bits);
      if (type!=="Layer") {
        cell.dataset.b = bits;
        cell.title = key + " · Q" + bits + "_K";
      }
      row.append(cell);
    }
    $("layers").append(row);
  }
}
function result(r) {
  Array.from($("domains").rows).forEach((row,i)=>{
    const d = r?.domains?.find(x=>x.domain===row.dataset.id);
    const values = d ? [d.before+"/"+d.total,d.after+"/"+d.total,d.lost,"+"+d.gained] : ["—","—","—","—"];
    values.forEach((v,j)=>{row.cells[j+2].textContent = v;});
    row.cells[4].className = d?.lost ? "bad" : "";
  });
  $("result").hidden = !r;
  if (!r) return;
  $("verdict").className = r.status==="passed" ? "good" : "bad";
  text("verdict",({passed:"This build passed the selected checks.",rejected:"Build rejected. Limit exceeded for "+
    (r.reasons || []).map(k=>names[k]).join(", ")+".",error:"Build failed. "+r.error,
    cancelled:"Build cancelled. No result has been verified."})[r.status]);
  $("location").parentElement.hidden = !r.directory;
  text("location",r.path || r.directory || "");
  $("answers").hidden = !r.details;
  text("answers", "");
  const summary=element("summary",r.mode==="live"?"Compare two-choice predictions":"Compare generated answers");
  const examples=element("div","");
  examples.id="examples";
  $("answers").append(summary,examples);
  $("answers").open = false;
  $("examples").replaceChildren();
  if (!r.details) return;
  const rank = x => x.was_correct && !x.correct ? 0 : x.correct && !x.was_correct ? 1 : 2;
  for(const d of [...r.details].sort((a,b)=>rank(a)-rank(b))) {
    const heading = element("strong",names[d.domain]+" · "+["Lost","Gained",d.correct?"Both correct":"Both incorrect"][rank(d)]);
    heading.className = ["bad","good",""][rank(d)];
    $("examples").append(heading,element("pre",d.question+(d.other?"\nAlternative  "+d.other:"")+"\n\nExpected  "+d.expected+
      "\nBefore    "+d.original+"\nAfter     "+d.candidate));
  }
}

function changed(redraw=false) {
  $("synced").hidden=true;
  pending=true;clearTimeout(delayedSave);
  $("history").value="";
  const was=previousMode;
  sync();
  if(redraw || previousMode!==was) rows();
  preview(null,true);
}
async function preview(report,saveDraft=false) {
  const version=++revision;
  const cfg=config();
  $("build").disabled=$("download").disabled=true;
  current=null;
  result(null);
  warning();
  try {
    if(!Object.keys(cfg.subjects).length) throw Error("Choose at least one domain to plan a build.");
    const p=await api("plan",cfg);
    if(revision!==version) return;
    current=p;
    if(saveDraft) queueDraft();
    plot(p,report);
    allocation(p,report);
    result(report);
    $("download").disabled=false;
    $("build").disabled=!!p.missing || busy;
    if(p.missing) warning("Preview only. Missing "+p.missing+". Check the local runtime and model files.");
    const n=cfg.tests*(live()?Object.keys(cfg.subjects).length:3);
    if(!busy) text("state",report?"Build report":(live()?"Live calibration":"Packaged calibration")+" · "+n+" checks per model");
  } catch(e) {
    if(revision!==version) return;
    if(saveDraft) pending=false;
    plot(null);
    allocation(null);
    text("state","Check the build settings.");
    warning(e.message);
  }
}
async function historyList(selected="") {
  const list=await api("history");
  $("history").replaceChildren(new Option(list.length?"Build history":"No previous builds",""));
  for(const r of list) {
    const [date,t]=r.id.split("-");
    const m=models.find(m=>m.id===(r.config.model||"llama31"));
    const label=date.slice(6)+"."+date.slice(4,6)+" "+t.slice(0,2)+":"+t.slice(2,4)+" · "+
      (m?.name||"Unavailable")+" · "+r.config.format.toUpperCase()+" "+r.config.saving+"% · "+r.status;
    $("history").add(new Option(label,r.id));
  }
  $("history").value=selected||"";
  $("history").disabled=busy||!list.length;
}
function lock(value) {
  busy=value;
  $("mobilePreset").disabled=value;
  for(const b of $("presets").children) b.disabled=value;
  $("build").disabled=value||!current||!!current.missing;
  $("build").hidden=value;
  $("progress").hidden=$("cancel").hidden=!value;
  $("controls").disabled=$("history").disabled=$("refresh").disabled=$("model").disabled=value;
}
async function watch(state) {
  lock(true);
  appliedJob=activeID=state.id;
  pending=false; clearTimeout(delayedSave);
  toggleLibrary(false);
  load(state.config);
  await preview();
  while(state.busy) {
    $("progress").value=state.percent;
    $("cancel").disabled=state.cancelling;
    text("state",state.cancelling?"Cancelling…":stages[state.stage]+" · "+state.percent+"%");
    await new Promise(resolve=>setTimeout(resolve,1000));
    state=await api("state");
    if(state.id!==activeID) return watch(state);
  }
  lock(false);
  load(state.config);
  await preview(state.report);
  const key=state.report.directory?.split(/[\\/]/).pop();
  await historyList(state.report.domains?key:"");
}
$("browse").onclick=()=>toggleLibrary($("library").hidden);
$("done").onclick=()=>{toggleLibrary(false);$("browse").focus();};
$("clear").onclick=()=>{
  chosen={};
  $("search").value=$("group").value="";
  filter();
  changed(true);
  toggleLibrary(true);
};
$("search").oninput=$("group").onchange=filter;
$("library").onkeydown=e=>{if(e.key==="Escape") $("done").click();};
$("model").onchange=()=>changed(true);
$("refresh").onclick=async()=>{
  $("refresh").disabled=$("build").disabled=true;
  try {await library(true);changed(true);}
  catch(e) {warning(e.message);}
  finally {$("refresh").disabled=false;}
};
for(const id of ["saving","limit","tests","lost","example"]) $(id).oninput=()=>changed();
for(const radio of document.querySelectorAll("[name=format]")) radio.onchange=()=>changed();
$("history").onchange=async()=>{
  try {
    const id=$("history").value;
    const sequence=++revision;
    $("build").disabled=true;
    const r=id?await api("report",{id}):null;
    if(sequence!==revision) return;
    toggleLibrary(false);
    load(r?.config||defaults);
    await preview(r,true);
  } catch(e) {load(defaults); await preview();warning(e.message);}
};
$("build").onclick=async()=>{
  const cfg=config();
  lock(true);
  try {await watch(await api("start",cfg));}
  catch(e) {
    lock(false);
    warning(e.message);
    text("state","Reload to check the current build.");
  }
};
$("cancel").onclick=async()=>{
  $("cancel").disabled=true;
  try {await api("cancel",{id:activeID});} catch(e) {warning(e.message);}
};
$("download").onclick=()=>{
  if(!current) return;
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([JSON.stringify(current,null,2)],{type:"application/json"}));
  a.download="plan-"+current.config.format+".json";
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1500);
};
$("copy").onclick=async()=>{
  try {
    await navigator.clipboard.writeText($("location").textContent);
    text("copy","Copied");
    setTimeout(()=>text("copy","Copy path"),1600);
  } catch {warning("Select the path above and copy it manually.");}
};
async function init() {
  $("refresh").disabled=true;
  defaults=await api("defaults");
  await library();
  const state=await api("state");
  const draft=await api("sync");
  sessionVersion=draft.version;
  if(state.busy || state.report && !draft.config) await watch(state);
  else {
    appliedJob=state.id;
    load(draft.config||defaults);
    await preview(null,!draft.config);
    lock(false);
    await historyList();
  }
  setInterval(refreshDraft,1800);
}
init().catch(e=>warning(e.message));
