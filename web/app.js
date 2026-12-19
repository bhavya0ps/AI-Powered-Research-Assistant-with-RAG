"use strict";
const $=id=>document.getElementById(id);
let meta=null;
async function api(path,opts={}){
  const response=await fetch(path,{...opts,cache:"no-store"});
  const data=await response.json();
  if(!response.ok) throw new Error("HTTP "+response.status+": "+(typeof data.detail==="string"?data.detail:"Request failed"));
  return data;
}
function node(tag,text,cls){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n;}
async function refresh(){
  try{
    meta=await api("/health");
    $("health").textContent=meta.profile.toUpperCase()+" · Ready";
    for(const [id,key] of [["backend","vector_backend"],["embedding","embedding"],["reranker","reranker"],["generator","generator"],["chunks","chunks"]])$(id).textContent=meta[key];
    const d=await api("/v1/documents");$("count").textContent=d.documents.length;
    const list=d.documents.map(doc=>{
      const row=node("div",undefined,"doc"),info=node("div",undefined,"doc-info");
      info.append(node("div",doc.filename,"doc-name"),node("div",doc.chunks+" passages · "+(doc.bytes/1024).toFixed(1)+" KB","doc-meta"));
      const remove=node("button","Remove","delete");
      remove.addEventListener("click",async ()=>{
        if(!confirm("Remove "+doc.filename+" from the local index?"))return;
        remove.disabled=true;
        try{await api("/v1/documents/"+doc.id,{method:"DELETE"});await refresh();}
        catch(e){$("upload-status").textContent=e.message;remove.disabled=false;}
      });
      row.append(info,remove);return row;
    });
    $("documents").replaceChildren(...(list.length?list:[node("p","No indexed documents.","note")]));
  }catch(e){$("health").textContent="Unavailable";$("upload-status").textContent=e.message;}
}
$("upload-form").addEventListener("submit",async e=>{
  e.preventDefault();const file=$("upload").files[0];if(!file)return;
  if(file.size>8*1024*1024){$("upload-status").textContent="File exceeds 8 MB.";return;}
  const form=new FormData();form.append("file",file);$("upload-btn").disabled=true;$("upload-status").textContent="Extracting and indexing…";
  try{const d=await api("/v1/documents",{method:"POST",body:form});$("upload-status").textContent=d.duplicate?"Already indexed.":"Indexed "+d.chunks+" passages.";$("upload").value="";await refresh();}
  catch(e){$("upload-status").textContent=e.message;}
  finally{$("upload-btn").disabled=false;}
});
function showSources(sources){
  $("source-count").textContent=sources.length+" sources";
  $("sources").replaceChildren(...sources.map(s=>{
    const item=node("article",undefined,"source");
    item.append(node("h3","["+s.label+"] "+s.filename),node("small",(s.page?"PDF page "+s.page+" · ":"")+"Passage "+(s.ordinal+1)),node("p",s.text));
    const scores=[["BM25",s.bm25_score],["Dense",s.dense_score],["RRF",s.rrf_score],["Reranker",s.rerank_score]].filter(x=>x[1]!==null).map(x=>x[0]+" "+Number(x[1]).toFixed(3));
    item.append(node("small",scores.join(" · ")));return item;
  }));
  if(!sources.length)$("sources").append(node("p","No matching passages.","note"));
}
function metrics(t,ask){
  const vals=[["Retrieval",t.retrieval_ms],["Reranking",t.rerank_ms],["Generation",t.generation_ms],["Total",t.total_ms]].filter(x=>x[1]!==undefined);
  $("timing").replaceChildren(...vals.map(x=>{const m=node("div",undefined,"metric");m.append(node("span",x[0]),node("b",Number(x[1]).toFixed(2)+" ms"));return m;}));
  $("latency-note").textContent=ask&&meta?.profile==="demo"?"Demo timing uses extractive output, not LLM generation.":ask?"Server processing time; target 2,000 ms. Browser transfer time is not included.":"Retrieval-only timing; not end-to-end generation.";
}
$("question-form").addEventListener("submit",async e=>{
  e.preventDefault();$("ask-btn").disabled=true;$("answer").textContent="Retrieving evidence…";$("status").textContent="Running";
  $("timing").replaceChildren();$("latency-note").textContent="";showSources([]);
  const mode=$("mode").value,question=$("question").value;
  try{
    const data=await api(mode==="ask"?"/v1/ask":"/v1/search",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(mode==="ask"?{question}:{question,method:mode})});
    $("status").textContent=mode==="ask"?data.status.replaceAll("_"," "):"Retrieval only";
    $("answer").textContent=mode==="ask"?data.answer:"Retrieved "+data.sources.length+" relevant passages.";
    showSources(data.sources);metrics(data.timing,mode==="ask");
  }catch(e){$("status").textContent="Error";$("answer").textContent=e.message;}
  finally{$("ask-btn").disabled=false;}
});
document.querySelectorAll(".sample").forEach(button=>button.addEventListener("click",()=>{$("question").value=button.dataset.q;$("question").focus();}));
refresh();
