import {statSources,bundleStatistics,expandFeatureBundle} from './feature-bundles.js';

let oddsActions={}, oddsMappingNotice='';
export function configureOdds(actions){oddsActions=actions;}
function oddsEditor(value,setter){
  const box=el('div');
  const draw=()=>{
    box.replaceChildren();
    const mode=value?.component==='input.OddsSeries'?'provider':value?.component?'table':'fixed';
    box.append(valueEditor(mode,next=>{
      value=next==='fixed'?1.85:makeNode(next==='provider'?'input.OddsSeries':'input.Table');
      if(next==='provider')Object.assign(value.params,{quote_type:'closing',line:9.5});
      update(setter,value);draw();
    },{title:'Odds source',choices:[{value:'fixed',label:'Fixed decimal price'},{value:'provider',label:'Odds database'},{value:'table',label:'Identity-indexed table'}]}));
    if(mode==='fixed')box.append(valueEditor(value,v=>{value=v;setter(v);},{title:'Decimal odds',kind:'number',min:1.000001}));
    else box.append(componentEditor(value,v=>{value=v;setter(v);},null,[value.component]));
  };draw();return box;
}
function oddsMappingTools(value,setter,redraw){
  const box=el('div',{class:'section'}),message=el('p',{class:'field-help odds-mapping-notice',text:oddsMappingNotice});
  const tolerance=el('input',{type:'number',value:0,min:0,max:7,step:1,'aria-label':'Fixture date tolerance (days)'});
  const aliases=el('input',{type:'text',placeholder:'Optional alias CSV path','aria-label':'Team alias CSV'});
  const run=async(action)=>{try{message.textContent='Working…';await action();}catch(e){message.textContent=e.message;}};
  box.append(el('button',{text:'Refresh odds sources',onclick:()=>run(async()=>{discovered(await oddsActions.refresh());redraw();})}),
    el('p',{class:'field-help',text:'Build a fixture mapping from the selected seasons and leagues. Only unique ordered-team/date matches are accepted. Unknown teams and ambiguous fixtures remain in the review file.'}),
    el('label',{},'Date tolerance (days)',tolerance),aliases,
    el('button',{text:'Build fixture mapping',onclick:()=>run(async()=>{
      const p=value.params;
      const result=await oddsActions.build({...p,date_tolerance_days:Number(tolerance.value),aliases:aliases.value});
      p.crosswalk=result.path;delete p.crosswalk_hash;update(setter,value);
      oddsMappingNotice='Fixture mapping: '+JSON.stringify(result.status_counts)+'. Review: '+result.review_path;
      discovered(await oddsActions.refresh());redraw();
    })}),message);
  return box;
}

function bundleStatEditor(value, setter, bundle) {
  const box = el('div');
  const draw = () => {
    const stats = discovery.stats || [];
    const p = value.params;
    box.replaceChildren();
    const eligible = bundleStatistics(value, stats);
    const options = eligible.map(s => ({value:JSON.stringify([s.group_name,s.key]),
      label:human(s.key)+(eligible.filter(x=>x.key===s.key).length>1?' · '+s.group_name:'')}));
    box.append(el('h4',{text:'Bundle statistics'}),
      el('p',{class:'field-help',text:'Check the statistics that will share this computation, period and all its settings.'}),
      valueEditor(bundle.selected, selected=>{bundle.selected=selected;bundle.refresh();},
        {title:'Bundle statistics',kind:'multiselect',choices:options}),
      el('div',{class:'field'},el('label',{class:'field-label',text:'Match period'}),
        valueEditor(p.period,period=>{p.period=period;setter(value);draw();},
          {title:'Match period',choices:[null,...new Set(stats.map(s=>s.period).filter(s=>s!=null))]
            .map(v=>({value:v,label:{null:'All periods (separate outputs)',ALL:'Full match','1ST':'First half','2ND':'Second half'}[v]||v}))})),
      fieldsEditor([{name:'field',title:'Observation',default:'value',kind:'select',choices:['value','total'],
        help:'Value is the numeric observation. Total is its denominator when supplied.'}],p,()=>setter(value)));
  };
  draw();
  return box;
}

export function featureMapEditor(value, setter) {
  const box=el('div');
  let mode='single';
  const draw=()=>{
    box.replaceChildren();
    box.append(el('label',{class:'inline'},'New feature setup',valueEditor(mode,next=>{mode=next;draw();},
      {title:'New feature setup',choices:[{value:'single',label:'Single feature'},{value:'bundle',label:'Bundle'}]})));
    if(mode==='bundle')box.append(featureBundleEditor(()=>value, additions=>{
      value={...value,...additions};update(setter,value);mode='single';draw();
    }));
    box.append(mapEditor(value,next=>{value=next;setter(value);},{componentCategory:['feature']}));
  };
  draw();return box;
}

function featureBundleEditor(existing, apply) {
  const box=el('div',{class:'section','aria-label':'Feature bundle'});
  let template=makeNode('features.RollingMean');
  template.params.source=makeNode('features.Stat');
  const preview=el('div'), message=el('p',{class:'field-help'});
  const names=new Map();
  let expanded=[];
  const add=el('button',{class:'primary',text:'Add selected features',disabled:true,onclick:()=>{
    const additions={}, used=new Set(Object.keys(existing()));
    for(const item of expanded){
      const name=(names.get(item.name)??item.name).trim();
      if(!name||used.has(name)){message.textContent='Each feature needs a unique, nonempty name. Existing features are kept.';return;}
      used.add(name);additions[name]=item.expression;
    }
    if(expanded.length)apply(additions);
  }});
  const bundle={selected:[],refresh:()=>{
    const options=bundleStatistics(template,discovery.stats||[]);
    const keys=new Set(options.map(s=>JSON.stringify([s.group_name,s.key])));
    bundle.selected=bundle.selected.filter(k=>keys.has(k));
    preview.replaceChildren();expanded=[];
    const valid=statSources(template).length===1;
    if(valid)expanded=expandFeatureBundle(template,options.filter(s=>bundle.selected.includes(JSON.stringify([s.group_name,s.key]))),Object.keys(existing()),catalog);
    message.textContent=valid?'Names are prefilled from the computation, statistic and window. Edit them here or after adding. Adding creates independent features.':'Choose a computation containing exactly one Stat source to apply it to a bundle.';
    for(const item of expanded)preview.append(el('label',{class:'field'},el('span',{text:'Feature name'}),
      el('input',{class:'entry-name',value:names.get(item.name)??item.name,'aria-label':'Name for '+item.name,
        onchange:e=>names.set(item.name,e.target.value)})));
    add.disabled=!expanded.length;add.textContent=expanded.length?'Add '+expanded.length+' features':'Add selected features';
  }};
  const computations=catalog.filter(s=>s.category==='feature'&&(s.id==='features.Stat'||s.fields.some(f=>f.name==='source'&&f.kind==='component'))).map(s=>s.id);
  box.append(el('h3',{text:'Shared feature computation'}),componentEditor(template,next=>{template=next;bundle.refresh();},['feature'],computations,{bundle}),message,preview,add);
  bundle.refresh();return box;
}
export const el=(tag,attrs={},...children)=>{const n=document.createElement(tag);for(const [k,v] of Object.entries(attrs)){if(k.startsWith('on'))n.addEventListener(k.slice(2),v);else if(k==='class')n.className=v;else if(k==='text')n.textContent=v;else if(k in n)n[k]=v;else n.setAttribute(k,v);}for(const c of children.flat(Infinity))if(c!==undefined&&c!==null)n.append(c.nodeType?c:document.createTextNode(String(c)));return n;};
export const clone=v=>structuredClone(v);
let catalog=[],changed=()=>{},discovery={},metrics=[];
export function configure(components,onChange,metricDefinitions=[]){catalog=components;changed=onChange;metrics=metricDefinitions;discovery.metrics=metrics.map(m=>m.name);discovery.ranking_metrics=[...discovery.metrics,'profit','roi','bets_placed','settled_bets','payout','aic','bic'];}
export function discovered(data){Object.assign(discovery,data);}
export const spec=id=>catalog.find(x=>x.id===id);
const update=(setter,value)=>{setter(value);changed();};
const optionValue=c=>c&&typeof c==='object'?c.value:c;
const optionLabel=c=>c&&typeof c==='object'?c.label:c===null?'Default':String(c).replaceAll('_',' ');
const choices=f=>f.choices||discovery[f.discovery]||[];
const human=s=>String(s).replace(/([A-Z])([A-Z][a-z])/g,'$1 $2').replace(/([a-z])([A-Z])/g,'$1 $2').replaceAll('_',' ').replace(/^./,c=>c.toUpperCase());
function initial(f){if(f.initial_component)return makeNode(f.initial_component);if('initial'in f)return clone(f.initial);if(f.default!==undefined&&f.default!==null)return clone(f.default);if(f.choices?.length)return clone(f.choices.find(v=>v!==null));if(f.kind==='component'){const s=catalog.find(x=>(!f.categories||f.categories.includes(x.category))&&(!f.components||f.components.includes(x.id)));return s?makeNode(s.id):null;}if(f.kind==='multiselect'||f.kind==='list'||f.kind==='metrics')return [];if(f.kind==='map')return {};if(f.kind==='number')return 1;if(f.kind==='boolean')return false;return '';}
export function makeNode(id){const s=spec(id),params={};if(!s)return null;for(const f of s.fields.filter(f=>f.required))params[f.name]=initial(f);if(s.category==='post_reporter'){params.type='overall';params.partition=id==='reporting.ExperimentLeaderboardReporter'?'experiment':['reporting.CoefficientReporter','reporting.LearningCurveReporter','reporting.FeatureImportanceReporter'].includes(id)?'model':'score';if(s.fields.some(f=>f.name==='pooling'))params.pooling='last';}if(s.category==='pre_reporter'){params.type='overall';params.partition='train';}if(id==='reporting.ClassWeightReporter'){params.type='per_fold';params.mode='balanced';}if(id==='labels.BetOption'){params.source=discovery.bet_source?clone(discovery.bet_source):makeNode('labels.MatchTotal');params.selection='over';params.line=9.5;}if(id==='features.Stat')Object.assign(params,discovery.stats?.length?statParams(discovery.stats.find(s=>s.key==='cornerKicks'&&s.period==='ALL')||discovery.stats[0]):{period:'ALL',group:'Match overview',key:'cornerKicks'});if(['reporting.BetPerformanceReporter','reporting.BetOutcomeReporter'].includes(id))params.history={ref:'history'};if(['reporting.MatchResultReporter','reporting.BetOutcomeReporter','reporting.HeatmapReporter'].includes(id))Object.assign(params,{catalog:{ref:'team_catalog'},show_badges:true});return {component:id,params};}
function containsComponent(value,ids){if(!value||typeof value!=='object')return false;if(ids.includes(value.component))return true;return Object.values(value).some(v=>containsComponent(v,ids));}
function visible(f,values,fields){if(f.hidden)return false;if(f.visible_when_any_contains&&!Object.entries(f.visible_when_any_contains).some(([key,ids])=>containsComponent(values[key],ids)))return false;if(!Object.entries(f.visible_when_contains||{}).every(([key,ids])=>containsComponent(values[key],ids)))return false;return Object.entries(f.visible_when||{}).every(([key,allowed])=>{const v=values[key]??fields.find(x=>x.name===key)?.default;return Array.isArray(v)?v.some(x=>allowed.includes(x)):allowed.includes(v);});}
export function fieldsEditor(fields,values,onChange,options={}){const box=el('div');for(const f of fields.filter(f=>visible(f,values,fields))){const nullable=f.nullable!==false&&!f.required&&f.default===null;const present=Object.hasOwn(values,f.name)&&values[f.name]!==null;const label=el('label',{class:'field-label',text:f.title});const body=el('div',{class:'field-body'});const draw=()=>{body.replaceChildren();const value=Object.hasOwn(values,f.name)?values[f.name]:f.default;const enabled=!nullable||value!=null;if(enabled)body.append(valueEditor(f.all_when_null&&value==null?null:(f.kind==='optional_number'?value:(value??initial(f))),v=>{values[f.name]=v;onChange(values);},f));if(f.help)body.append(el('p',{class:'field-help',text:f.help}));};if(nullable){label.prepend(el('input',{type:'checkbox',checked:present,'aria-label':'Enable '+f.title,onchange:e=>{if(e.target.checked)values[f.name]=initial(f);else delete values[f.name];update(onChange,values);draw();}}));}draw();box.append(el('div',{class:'field'},label,body));}return box;}
function statParams(s){return {period:s.period,group:s.group_name,key:s.key};}
function statEditor(value,setter){const box=el('div');value.params??={};const p=value.params;const draw=()=>{box.replaceChildren();const all=discovery.stats||[];const current={period:p.period,group_name:p.group,key:p.key};const list=all.some(s=>s.period===p.period&&s.group_name===p.group&&s.key===p.key)?all:[current,...all];const identities=[...new Map(list.map(s=>[JSON.stringify([s.group_name,s.key]),s])).values()];const options=identities.map(s=>({value:JSON.stringify([s.group_name,s.key]),label:human(s.key)+(identities.filter(x=>x.key===s.key).length>1?' · '+s.group_name:'')}));const choice=valueEditor(JSON.stringify([p.group,p.key]),v=>{const [g,k]=JSON.parse(v);p.group=g;p.key=k;if(!list.some(s=>s.group_name===g&&s.key===k&&s.period===p.period))p.period=list.find(s=>s.group_name===g&&s.key===k).period;setter(value);draw();},{title:'Statistic',kind:'select',choices:options});const periods=[null,...new Set(list.filter(s=>s.key===p.key&&s.group_name===p.group).map(s=>s.period).filter(v=>v!==null))];box.append(el('div',{class:'field'},el('label',{class:'field-label',text:'Statistic'}),el('div',{},choice,el('p',{class:'field-help',text:all.length?'Statistics available in your selected leagues and seasons.':'Choose data on the Data page to load available statistics.'}))),el('div',{class:'field'},el('label',{class:'field-label',text:'Match period'}),valueEditor(p.period,v=>{p.period=v;setter(value);},{title:'Match period',choices:periods.map(v=>({value:v,label:{null:'All periods (separate outputs)',ALL:'Full match', '1ST':'First half','2ND':'Second half'}[v]||v}))})));box.append(fieldsEditor([{name:'field',title:'Observation',default:'value',kind:'select',choices:['value','total'],help:'Value is the numeric observation. Total is its denominator when the export supplies one.'}],p,()=>setter(value)));};draw();return box;}
export function statisticsOutputPreview(value){
 const targets=value.component==='graphs.StatisticsForecast'?(value.params?.targets??[]):[value];let total=0,quantiles=0,channels=0;
 for(const target of targets){const p=target.params??{},family=p.family??(target.component==='graphs.NumericStatisticTarget'?'quantile':'point');if(family==='quantile'){const q=p.quantiles??[.25,.5,.75];if(!q.length||q.some(x=>typeof x!=='number'||!Number.isFinite(x)||x<=0||x>=1)||new Set(q).size!==q.length)return 'Invalid quantiles: enter unique finite levels strictly between 0 and 1.';total+=q.length;quantiles+=q.length;channels++;}else total+=family==='inflated_beta'?5:family==='negative_binomial'?2:1;}
 return `${targets.length} target channels · ${total} learned statistic outputs${channels?` · ${quantiles} quantile values across ${channels} channels (ascending levels)`:''}`;
}
export function componentEditor(value,setter,categories=null,ids=null,localChoices={}){const box=el('div',{class:'expression'});const candidates=catalog.filter(x=>(!categories||categories.includes(x.category))&&(!ids||ids.includes(x.id)));if(value?.component&&!candidates.some(x=>x.id===value.component)&&spec(value.component))candidates.push(spec(value.component));const select=el('select',{'aria-label':'Component'});select.append(el('option',{value:'',text:'Choose…'}));for(const s of candidates)select.append(el('option',{value:s.id,text:human(s.title)}));select.value=value?.component||'';const detail=el('div');const draw=()=>{detail.replaceChildren();const s=spec(value?.component);if(!s)return;detail.append(el('p',{class:'component-description',text:s.description}));value.params??={};if(s.id==='features.Stat'){detail.append(localChoices.bundle ? bundleStatEditor(value,setter,localChoices.bundle) : statEditor(value,setter));return;}if(s.id==='features.WarmStart'){const rating=['features.MatchResultGlicko','features.StatGlicko'].includes(value.params.source?.component);const id=rating?'ratings.GlickoTransition':'features.SeededEMA';if(value.params.policy?.component!==id){value.params.policy=makeNode(id);setter(value);}}for(const f of s.fields){if(s.id!=='input.OddsSeries'&&f.clear_when_hidden&&!visible(f,value.params,s.fields)&&Object.hasOwn(value.params,f.name)){delete value.params[f.name];setter(value);}}const fs=s.fields.map(f=>{const rules=f.choices_by;if(!rules)return f;const [key,options]=Object.entries(rules)[0];return {...f,choices:options[value.params[key]]||f.choices};}).map(f=>s.id==='features.WarmStart'&&f.name==='policy'?{...f,components:[value.params.policy.component],initial_component:value.params.policy.component}:f).filter(f=>visible(f,value.params,s.fields)).map(f=>Object.hasOwn(localChoices,f.discovery)?{...f,localChoices,choices:localChoices[f.discovery]}:{...f,localChoices});let lastSnapshot=value.params.snapshot,lastCrosswalk=value.params.crosswalk;const changedField=()=>{if(s.id==='input.OddsSeries'){if(lastSnapshot!==value.params.snapshot){delete value.params.snapshot_hash;lastSnapshot=value.params.snapshot;}if(lastCrosswalk!==value.params.crosswalk){delete value.params.crosswalk_hash;lastCrosswalk=value.params.crosswalk;}for(const f of s.fields){if(f.clear_when_hidden&&!visible(f,value.params,s.fields))delete value.params[f.name];if(f.choices_by){const [k,m]=Object.entries(f.choices_by)[0];const opts=m[value.params[k]];if(opts&&!opts.includes(value.params[f.name]))value.params[f.name]=opts[0];}}}setter(value);const deps=new Set(s.fields.flatMap(f=>[...Object.keys(f.visible_when||{}),...Object.keys(f.visible_when_contains||{}),...Object.keys(f.visible_when_any_contains||{}),...Object.keys(f.choices_by||{})]));if(deps.size||s.id==='features.WarmStart'||s.id==='evaluation.AllCombinations'||s.id==='graphs.StatisticsForecast')queueMicrotask(draw);};const basic=fs.filter(f=>f.required||Object.hasOwn(value.params,f.name)||f.primary);const extra=fs.filter(f=>!basic.includes(f));detail.append(fieldsEditor(basic,value.params,changedField));if(extra.length)detail.append(el('details',{class:'advanced'},el('summary',{text:'Additional settings'}),fieldsEditor(extra,value.params,changedField)));if(s.id==='features.Rating'&&Array.isArray(value.params.fields)){const allowed=fs.find(f=>f.name==='fields')?.choices||[],invalid=value.params.fields.filter(v=>!allowed.some(c=>optionValue(c)===v));if(invalid.length)detail.append(el('p',{class:'field-help',role:'alert',text:'Selected fields unavailable for this rating source: '+invalid.join(', ')+'. Remove them or choose a compatible source.'}));}if(s.id==='evaluation.AllCombinations'&&value.params.min_ev!=null&&(value.params.probability_mode??'none')!=='independent')detail.append(el('p',{class:'field-help',role:'alert',text:'Ticket EV filtering requires Independent probability mode. Select it explicitly, or disable Minimum ticket EV.'}));if(s.id==='graphs.StatisticsForecast'||s.id==='graphs.StatisticTarget'||s.id==='graphs.NumericStatisticTarget')detail.append(el('p',{class:'field-help',role:'status',text:statisticsOutputPreview(value)}));if(s.id==='input.OddsSeries')detail.append(oddsMappingTools(value,setter,draw));};select.onchange=()=>{value=select.value?makeNode(select.value):null;update(setter,value);draw();};box.append(select,detail);draw();return box;}
export function mapEditor(value,setter,{componentCategory=null,itemFields=null,defaultValue='',key_discovery=null,item={}}={}){const box=el('div');value??={};const draw=()=>{box.replaceChildren();for(const key of Object.keys(value)){let current=key;const rename=next=>{if(!next||next!==current&&Object.hasOwn(value,next))return;value=Object.fromEntries(Object.entries(value).map(([k,v])=>[k===current?next:k,v]));current=next;update(setter,value);};const name=key_discovery?valueEditor(key,rename,{title:'Selected item',kind:'select',discovery:key_discovery}):el('input',{class:'entry-name',value:key,'aria-label':'Entry name',onchange:e=>rename(e.target.value.trim())});const remove=el('button',{class:'small danger',text:'Remove',onclick:()=>{delete value[current];update(setter,value);draw();}});const content=componentCategory?componentEditor(value[key],v=>{value[current]=v;setter(value);},componentCategory,null,{bet_outcomes:Object.entries(value).slice(0,Object.keys(value).indexOf(key)).filter(([,v])=>v?.component==='reporting.BetOutcomeReporter').map(([k])=>k),correlations:Object.entries(value).filter(([,v])=>v?.component==='reporting.CorrelationAnalysis').map(([k])=>k),selectors:Object.entries(value).filter(([,v])=>v?.component==='reporting.TopKCorrelationSelector').map(([k])=>k)}):itemFields?fieldsEditor(itemFields,value[key],v=>{value[current]=v;setter(value);}):valueEditor(value[key],v=>{value[current]=v;setter(value);},item);box.append(el('div',{class:'map-row'},el('div',{class:'inline'},name,remove),content));}box.append(el('button',{text:'+ Add',onclick:()=>{let key;if(key_discovery){key=(discovery[key_discovery]||[]).map(optionValue).find(k=>!Object.hasOwn(value,k));if(key===undefined)return;}else{let n=1;while(Object.hasOwn(value,'item_'+n))n++;key='item_'+n;}value[key]=componentCategory?null:itemFields?{}:item.kind?initial(item):clone(defaultValue);update(setter,value);draw();}}));};draw();return box;}
export function listEditor(value,setter,{categories=null,item={}}={}){const box=el('div');value??=[];const draw=()=>{box.replaceChildren();value.forEach((v,i)=>box.append(el('div',{class:'list-row'},categories?componentEditor(v,v=>{value[i]=v;setter(value);},categories):valueEditor(v,v=>{value[i]=v;setter(value);},item),el('button',{class:'small',text:'↑',disabled:i===0,onclick:()=>{[value[i-1],value[i]]=[value[i],value[i-1]];update(setter,value);draw();}}),el('button',{class:'small danger',text:'Remove',onclick:()=>{value.splice(i,1);update(setter,value);draw();}}))));box.append(el('button',{text:'+ Add',onclick:()=>{value.push(categories?null:initial(item));update(setter,value);draw();}}));};draw();return box;}
function metricsEditor(value,setter){const box=el('div');value??=[];const draw=()=>{box.replaceChildren();value.forEach((v,i)=>{const p=typeof v==='string'?{name:v}:v.params;const definition=metrics.find(m=>m.name===p.name);const row=el('div',{class:'metric-card'});row.append(el('div',{class:'inline'},valueEditor(p.name,name=>{value[i]=name;update(setter,value);draw();},{title:'Metric',kind:'select',choices:metrics.map(m=>m.name)}),el('button',{class:'small danger',text:'Remove',onclick:()=>{value.splice(i,1);update(setter,value);draw();}})),el('p',{class:'field-help',text:definition?.description||''}));if(definition?.fields.length){p.parameters??={};const previousDistribution=p.parameters.distribution??'categorical';row.append(fieldsEditor(definition.fields,p.parameters,()=>{const outputs=definition.output_by_distribution;if(outputs&&(p.output==null||p.output===outputs[previousDistribution]))p.output=outputs[p.parameters.distribution??'categorical'];value[i]={component:'evaluation.Metric',params:p};setter(value);draw();}));}box.append(row);});box.append(el('button',{text:'+ Add metric',onclick:()=>{const name=metrics.find(m=>!value.some(v=>(typeof v==='string'?v:v.params.name)===m.name))?.name;if(name){value.push(name);update(setter,value);draw();}}}));};draw();return box;}
export function valueEditor(value,setter,f={}){if(f.kind==='optional_number'){return el('input',{type:'number',value:value??'',placeholder:f.null_label,'aria-label':f.title,step:'any',onchange:e=>update(setter,e.target.value===''?null:Number(e.target.value))});}if(f.kind==='typed_scalar')return typedScalarEditor(value,setter,f);if(f.kind==='odds')return oddsEditor(value,setter);if(f.kind==='stat_pairs'){const available=(discovery.stats||[]).map(s=>[s.group_name,s.key]);const pairs=[...new Map([...available,...(value||[])].map(v=>[JSON.stringify(v),v])).values()];return valueEditor((value||[]).map(v=>JSON.stringify(v)),v=>setter(v.map(s=>JSON.parse(s))),{kind:'multiselect',title:f.title,choices:pairs.map(v=>({value:JSON.stringify(v),label:human(v[1])+(pairs.filter(p=>p[1]===v[1]).length>1?' · '+v[0]:'')+(available.some(p=>p[0]===v[0]&&p[1]===v[1])?'':' (not in selected exports)')}))});}const box=el('div',{class:'value'});if(f.kind==='rule_number'){const draw=()=>{box.replaceChildren();const custom=typeof value==='number';box.append(valueEditor(custom?'custom':value,v=>{value=v==='custom'?f.number_default||1:v;update(setter,value);draw();},{title:f.title,choices:[...(f.rules||[]),{value:'custom',label:'Set a numeric value…'}]}));if(custom)box.append(valueEditor(value,v=>{value=v;setter(v);},{kind:'number',title:f.title,min:f.min,step:f.step}));};draw();return box;}if(f.kind==='factory'){return componentEditor(value?.factory,v=>setter({factory:v}),null,f.components);}if(f.kind==='record'){const arr=Array.isArray(value)?value:[];return fieldsEditor(f.fields,arr,setter);}if(f.kind==='attempts'){const draw=()=>{box.replaceChildren();box.append(valueEditor(Array.isArray(value)?'numbers':value??'all',v=>{value=v==='numbers'?[0]:v==='all'?null:v;update(setter,value);draw();},{title:'Training attempts',choices:[{value:'all',label:'All attempts'},{value:'selected',label:'Retained attempt'},{value:'numbers',label:'Choose attempt numbers'}]}));if(Array.isArray(value))box.append(listEditor(value,v=>{value=v;setter(v);},{item:{kind:'number',default:0,min:0,step:1}}));};draw();return box;}if(f.kind==='range'){const pair=Array.isArray(value)?[...value]:[null,null];for(const [i,title] of ['First round','Last round'].entries())box.append(el('label',{},title,el('input',{type:'number',class:'numeric',value:pair[i]??'','aria-label':title,placeholder:'Unbounded',onchange:e=>{pair[i]=e.target.value===''?null:Number(e.target.value);update(setter,pair);}})));return box;}if(f.kind==='metrics')return metricsEditor(value,setter);if(f.kind==='stat_triples'){const values=(value||[]).map(([period,group,key])=>({component:'features.Stat',params:{period,group,key}}));return listEditor(values,items=>setter(items.filter(Boolean).map(v=>[v.params.period,v.params.group,v.params.key])),{item:{kind:'component',components:['features.Stat'],initial_component:'features.Stat'}});}if(f.kind==='multiselect'){const opts=choices(f),vals=Array.isArray(value)?[...value]:f.all_when_null?opts.map(optionValue):[];const search=el('input',{type:'search',placeholder:'Filter choices…','aria-label':'Filter '+(f.title||'choices')});const items=el('div',{class:'choice-grid'});const all=[...opts,...vals.filter(v=>!opts.some(c=>optionValue(c)===v)).map(v=>({value:v,label:human(v)+' (saved)'}))];const draw=()=>{items.replaceChildren();const shown=all.filter(v=>String(optionLabel(v)).toLowerCase().includes(search.value.toLowerCase()));for(const c of shown){const v=optionValue(c);items.append(el('label',{},el('input',{type:'checkbox',checked:vals.includes(v),onchange:e=>{if(e.target.checked&&!vals.includes(v))vals.push(v);else if(!e.target.checked)vals.splice(vals.indexOf(v),1);update(setter,[...vals]);}}),optionLabel(c)));}if(!shown.length)items.append(el('p',{class:'field-help',text:'No choices available. Configure the data or prepare the dataset first.'}));};search.oninput=draw;if(all.length>10)box.append(search);box.append(items);draw();return box;}
if(f.choices||f.kind==='select'||f.discovery){const select=el('select',{'aria-label':f.title||'Choice'});const cs=choices(f);select.append(el('option',{value:'',text:'Select…',disabled:true}));cs.forEach((c,i)=>select.append(el('option',{value:String(i),text:optionLabel(c)})));const index=cs.findIndex(c=>optionValue(c)===value);if(index<0&&value!=null&&value!==''){select.append(el('option',{value:'saved',text:human(value)+' (saved)'}));select.value='saved';}else select.value=index<0?'':String(index);select.onchange=()=>update(setter,optionValue(cs[Number(select.value)]));box.append(select);return box;}
if(f.kind==='callable')return valueEditor(value?.callable||'',id=>setter({callable:id}),{kind:'select',title:f.title||'Registered callback',choices:catalog.filter(s=>s.category==='callback').map(s=>({value:s.id,label:s.title}))});if(f.kind==='component'||value?.component)return componentEditor(value,setter,f.categories,f.components,f.localChoices);
if(value?.ref||f.kind==='reference'){box.append(el('span',{class:'field-help',text:'Supplied automatically: '+(value?.ref||f.initial?.ref||'prepared data')}));return box;}
if(value?.constant){box.append(el('span',{class:'field-help',text:human(value.constant)}));return box;}
if(Array.isArray(value)||f.kind==='list')return listEditor(value,setter,f);
if(value&&typeof value==='object'||f.kind==='map')return mapEditor(value,setter,f);
if(typeof value==='boolean'||f.kind==='boolean'){box.append(el('input',{type:'checkbox',checked:!!value,'aria-label':f.title||'Enabled',onchange:e=>update(setter,e.target.checked)}));return box;}
const numeric=f.kind==='number'||typeof value==='number';box.append(el('input',{type:numeric?'number':f.kind==='datetime'?'datetime-local':'text',class:numeric?'numeric':'text-value',value:value??'','aria-label':f.title||'Value',step:f.step??'any',...(f.min!==undefined?{min:f.min}:{}),...(f.max!==undefined?{max:f.max}:{}),onchange:e=>{if(numeric&&(e.target.value===''||!Number.isFinite(Number(e.target.value))))return;update(setter,numeric?Number(e.target.value):e.target.value);}}));return box;}

function typedScalarEditor(value,setter,f){
  const box=el('div');
  const draw=()=>{
    box.replaceChildren();
    box.append(valueEditor(typeof value,next=>{
      value=next==='number'?0:next==='boolean'?false:'';
      update(setter,value);draw();
    },{title:'Value type',choices:[{value:'number',label:'Number'},{value:'string',label:'Text'},{value:'boolean',label:'Boolean'}]}));
    box.append(valueEditor(value,next=>{value=next;setter(next);},{title:f.title||'Label value',kind:typeof value==='number'?'number':typeof value==='boolean'?'boolean':'text'}));
  };
  draw();return box;
}
