// Exercise standalone team features with the saved widgets and actual form renderer.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {configure, componentEditor, makeNode} from '../../src/xdiyo_analytics/ui/static/forms.js';

class Element {
 constructor(tag) { this.tag=tag; this.nodeType=1; this.children=[]; this.value=''; this.checked=false; this.type=''; this.events={}; }
 append(...items) { this.children.push(...items); }
 prepend(...items) { this.children.unshift(...items); }
 replaceChildren(...items) { this.children=items; }
 setAttribute(key,value) { this[key]=value; }
 addEventListener(key,handler) { this.events[key]=handler; }
}
globalThis.document={createElement:tag=>new Element(tag),createTextNode:text=>({nodeType:3,text})};
const components=Object.values(JSON.parse(readFileSync(new URL('../../src/xdiyo_analytics/ui/inventory.json',import.meta.url),'utf8')).components);
configure(components,()=>{});
const walk=node=>[node,...(node.children||[]).flatMap(walk)];
const find=(root,label,tag)=>walk(root).find(n=>n['aria-label']===label&&(!tag||n.tag===tag));

test('the team form source and its numeric parameters are editable in real forms',async()=>{
 let feature=makeNode('features.DecayedTeamHistory');
 assert.equal(feature.params.source.component,'features.RegulationGoals');
 const root=componentEditor(feature,v=>{feature=v;},['feature']);
 const choices=walk(root).filter(e=>e.tag==='select'&&e['aria-label']==='Component');
 assert.ok(choices[0].children.some(n=>n.value==='features.OpponentWalk'));
 const source=choices[1];
 assert.ok(source.children.some(n=>n.value==='features.Stat'));
 source.value='features.Stat';source.onchange();await Promise.resolve();
 assert.equal(feature.params.source.params.key,'cornerKicks');
 const spec=components.find(e=>e.id==='features.DecayedTeamHistory');
 const title=spec.fields.find(e=>e.name==='half_life').title;
 const life=find(root,title,'input');
 life.value='75';life.events.change({target:life});await Promise.resolve();
 assert.equal(feature.params.half_life,75);
});

test('all operations in the portable example render in the ordinary feature editor',()=>{
 const {features}=JSON.parse(readFileSync(new URL('../../examples/recipes/team-form-features/team-form.json',import.meta.url),'utf8'));
 for(const feature of Object.values(features)){
  const editor=componentEditor(feature,()=>{},['feature']);
  assert.equal(find(editor,'Component','select').value,feature.component);
  for(const selector of walk(editor).filter(n=>n['aria-label']==='Component')){
   assert.ok(selector.children.some(n=>n.value===selector.value&&n.value));
  }
 }
});
