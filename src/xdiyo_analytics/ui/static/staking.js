import {configure, componentEditor, el} from './forms.js';

const byId=id=>document.getElementById(id);
const token=location.hash.slice(1);
byId('builder').href='/#'+token;
let recipe;
async function api(action,body={}){
  const response=await fetch('/api/'+action,{method:'POST',headers:{'X-Builder-Token':token,'Content-Type':'application/json'},body:JSON.stringify(body)});
  const result=await response.json();
  if(!response.ok)throw Error(result.error);
  return result;
}
function action(fn){return async()=>{try{await fn();}catch(e){byId('status').textContent=e.message;}};}
function show(value){
  if(value.kind!=='staking_replay')throw Error('Choose a versioned staking replay recipe.');
  recipe=structuredClone(value);
  byId('name').value=recipe.name;
  byId('editor').replaceChildren(componentEditor(recipe.replay,v=>recipe.replay=v,null,['evaluation.StakingReplay']));
  byId('result').replaceChildren();
}
byId('name').onchange=e=>recipe.name=e.target.value;
byId('save').onclick=action(async()=>{const saved=await api('save',{recipe});byId('status').textContent='Saved '+saved.path;});
byId('open').onclick=action(async()=>{
  const {recipes}=await api('recipes');
  byId('saved-list').replaceChildren(...recipes.filter(r=>r.kind==='staking_replay').map(r=>el('button',{text:r.name,onclick:action(async()=>{
    show((await api('open',{file:r.file})).recipe);byId('saved').close();
  })})));byId('saved').showModal();
});
byId('import').onclick=()=>byId('file').click();
byId('file').onchange=action(async()=>{const candidate=JSON.parse(await byId('file').files[0].text());await api('export',{recipe:candidate});show(candidate);});
function download(text,name,type){
  const url=URL.createObjectURL(new Blob([text],{type}));
  el('a',{download:name,href:url}).click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
byId('download').onclick=action(async()=>{await api('export',{recipe});download(JSON.stringify(recipe,null,2),recipe.name+'.json','application/json');});
for(const format of ['python','notebook']){
  byId(format).onclick=action(async()=>{const result=await api('export',{recipe,format});download(result.text,result.filename,'text/plain');});
}
byId('run').onclick=action(async()=>{
  const button=byId('run');button.disabled=true;
  try{
    byId('status').textContent='Replaying archived offers…';
    const {id}=await api('run',{recipe});
    let job;
    do{await new Promise(r=>setTimeout(r,350));job=await api('job',{id});}while(['queued','running'].includes(job.status));
    if(job.status!=='complete')throw Error(job.message);
    const report=await api('report',{id});byId('result').replaceChildren(el('iframe',{title:'Staking replay report',sandbox:'allow-scripts allow-downloads',srcdoc:report.html,style:'width:100%;height:80vh;border:0'}));
    byId('status').textContent='Replay complete.';
  }finally{button.disabled=false;}
});
await action(async()=>{
  const [catalog,examples]=await Promise.all([api('catalog'),api('staking-examples')]);
  configure(catalog.components,()=>{},catalog.metrics);
  const select=byId('examples');
  select.replaceChildren(...Object.keys(examples).map(name=>el('option',{value:name,text:name})));
  select.onchange=()=>show(examples[select.value]);
  const opened=sessionStorage.getItem('staking-open');sessionStorage.removeItem('staking-open');
  show(opened?JSON.parse(opened):examples[select.value]);
})();
