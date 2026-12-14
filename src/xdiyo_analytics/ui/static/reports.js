const $ = id => document.getElementById(id);
const hash = location.hash;
$('builder').href = '/' + hash;
const hints = {
  saved:'Additional run directories, one per line',
  evidence:'Path to an exported table directory or evidence manifest',
  euro13:'Path to the complete Euro 13 development ZIP or extracted folder',
  gat_heads:'Path to the GAT development archive folder containing analysis/'
};
let selected, session, url;
const status = message => $('status').textContent = message;
async function api(route, request = {}) {
  const res = await fetch('/api/' + route, {method:'POST', headers:{
    'Content-Type':'application/json','X-Builder-Token':hash.slice(1)},body:JSON.stringify(request)});
  if (!res.ok) throw Error((await res.json()).error);
  return route === 'saved-render' ? res.blob() : res.json();
}
function preset() {
  $('choices').hidden = $('preset').value !== 'saved';
  $('hint').textContent = hints[$('preset').value];
}
function load(value) {
  if (value.schema_version !== 'xdiyo.report/v1' || value.preset && !Object.hasOwn(hints,value.preset))
    throw Error('Choose an xDiyo report configuration, version 1.');
  const {title, preset:source, ...layout} = value;
  if (source) $('preset').value = source;
  $('title').value = title || '';
  $('config').value = JSON.stringify(layout,null,2);
  preset();
}
function config() {
  const value = JSON.parse($('config').value);
  if (value.schema_version !== 'xdiyo.report/v1') throw Error('Expected xdiyo.report/v1.');
  value.preset = $('preset').value;
  if ($('title').value.trim()) value.title = $('title').value.trim();
  return value;
}
async function build(force) {
  $('build').disabled = $('reload').disabled = true;
  $('document').hidden = $('export').hidden = true;
  try {
    const cfg = config();
    const inputs = $('sources').value.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
    if (cfg.preset === 'saved') {
      for (const box of $('choices').querySelectorAll(':checked')) inputs.push(box.value);
    }
    if (!inputs.length) throw Error('Select saved results or enter a local path.');
    const key = JSON.stringify([inputs,cfg.preset,cfg.analysis || []]);
    if (force || key !== selected) {
      status('Reading saved evidence…');
      session = await api('saved-open',{inputs,config:cfg});
      selected = key;
      $('fields').textContent = 'Available tables · ' + session.tables.join(' · ');
    }
    status('Rendering offline report…');
    const html = await api('saved-render',{token:session.token,config:cfg});
    if (url) URL.revokeObjectURL(url);
    url = URL.createObjectURL(html);
    $('export').href = $('document').src = url;
    $('document').hidden = $('export').hidden = false;
    status((cfg.title || session.title) + ' · Ready');
  } catch (error) { status(error.message); }
  finally { $('build').disabled = $('reload').disabled = false; }
}
$('preset').onchange = () => {preset(); $('sources').value = '';};
$('build').onclick = () => build(false);
$('reload').onclick = () => build(true);
$('reset').onclick = () => load({schema_version:'xdiyo.report/v1'});
$('load').onclick = () => $('file').click();
$('file').onchange = async () => {
  try {
    load(JSON.parse(await $('file').files[0].text()));
    status('Report configuration loaded. Choose the saved inputs to build it.');
  } catch (error) {status(error.message);}
  $('file').value = '';
};
$('save').onclick = async () => {
  try {
    const cfg = await api('saved-config',{config:config()});
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([JSON.stringify(cfg,null,2)],{type:'application/json'}));
    a.download = cfg.preset + '-report-v1.json';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href),1000);
  } catch (error) {status(error.message);}
};
$('reset').click();
try {
  const runs = await api('saved-runs');
  for (const run of runs) {
    const label = document.createElement('label'), box = document.createElement('input');
    box.type = 'checkbox';
    box.value = run.path;
    label.append(box, ' '+run.name+' · '+run.role+' · '+run.id);
    $('choices').append(label);
  }
  if (!runs.length) $('choices').textContent = 'No published runs in this workspace. Enter a run directory below.';
} catch (error) {status(error.message);}
