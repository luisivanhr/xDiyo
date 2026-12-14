// Every page and curve is a projection of one retained table. No scoring runs here.
(() => {
  const shared = [];
  function node(parent, tag, text, cls) {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent = text;
    if (cls) el.className = cls;
    parent.append(el);
    return el;
  }
  function button(parent, label, action) {
    const b = node(parent, 'button', label);
    b.type = 'button';
    b.onclick = action;
    return b;
  }
  function display(raw, col) {
    if (raw === null) return '—';
    if (col.type === 'percent') return (100 * Number(raw)).toFixed(col.digits) + '%';
    if (col.type === 'number') return Number(raw).toFixed(col.digits);
    return raw;
  }
  function compare(a, b, type, desc) {
    if (a === null || b === null) return Number(a === null) - Number(b === null);
    const convert = {integer:BigInt, number:Number, percent:Number, date:Date.parse, text:String}[type];
    const x = convert(a), y = convert(b);
    return (x < y ? -1 : x > y ? 1 : 0) * (desc ? -1 : 1);
  }
  function line(id, link) {
    const t = link.traces[id], x = link.calendars[t.calendar];
    let j = 0;
    const y = x.map((_, i) => {
      if (i === t.positions[j+1]) j++;
      return t.values[j];
    });
    return {x, y, name:t.name, uid:id, type:'scatter', mode:'lines',
      connectgaps:false, line:{color:t.color, dash:t.dash, width:1.8},
      hovertemplate:'%{x}<br>%{y:,.4f}<extra>%{fullData.name}</extra>'};
  }
  function bindPlot(el, link) {
    const policy = el.dataset.linkedPolicy, panel = el.closest('details');
    const controls = document.createElement('div');
    controls.className = 'toolbar';
    el.before(controls);
    const group = link.overlay && node(node(controls, 'label', link.overlay + ' '), 'select');
    const pick = node(node(controls, 'label', 'Strategy '), 'select');
    pick.onchange = () => {focus = pick.value || null; update();};
    const status = node(controls,'span','','muted');
    const restore = button(controls, 'Compare all', () => {focus = null; update();});
    const spec = JSON.parse(document.getElementById(el.dataset.spec).textContent);
    let members = [], focus = null, dirty = true;
    if (group) group.onchange = () => {focus = null; update();};
    function update() {
      dirty = true;
      restore.hidden = focus === null;
      if (group) group.disabled = focus !== null;
      requestAnimationFrame(visiblePlots);
    }
    el.drawLinked = () => {
      if (!dirty) {if (el.data) Plotly.Plots.resize(el); return;}
      dirty = false;
      const eligible = members.filter(id =>
        !group || link.traces[id].overlay_by === group.value);
      pick.replaceChildren(new Option('All matching strategies', ''));
      for (const id of eligible) pick.add(new Option(link.traces[id].name, id));
      pick.value = focus ?? '';
      const ids = focus !== null ? [focus] : eligible;
      status.textContent = focus !== null ? 'Selected · ' + link.traces[focus].name :
        ids.length ? ids.length + ' strategies · Click a legend entry to hide or restore' : 'No matching results';
      const traces = ids.map(id => line(id, link));
      const layout = {...spec.layout, showlegend:true, title:{...spec.layout.title,
        text:policy + (group ? ' · ' + link.overlay + ' ' + group.value : '')}};
      Plotly.react(el, traces, layout, {responsive:true, displaylogo:false,
        toImageButtonOptions:{format:'svg',filename:policy}});
    };
    return {
      refresh(allowed) {
        members = link.policies[policy].filter(id => allowed.has(id));
        focus = null;
        if (group) {
          const current = group.value;
          group.replaceChildren();
          const values = new Set(members.map(id => link.traces[id].overlay_by));
          for (const v of values) group.add(new Option(v,v));
          if (values.has(current)) group.value = current;
        }
        update();
      },
      pick(id) {
        if (!members.includes(id)) return false;
        focus = id;
        if (group) group.value = link.traces[id].overlay_by;
        panel.open = true;
        update();
        panel.scrollIntoView({block:'start'});
        return true;
      }
    };
  }
  document.querySelectorAll('.result-table').forEach(root => {
    const {columns, data, key, page, filters, group, link, sort} =
      JSON.parse(root.querySelector('script').textContent);
    const plots = link ? Array.from(root.closest('.variant').querySelectorAll('[data-linked-policy]'),
      el => bindPlot(el,link)) : [];
    const choices = [], headers = new Map();
    const visible = columns.filter(c => !c.hidden);
    const types = new Map(columns.map(c => [c.field,c.type]));
    const indices = data[columns[0].field].map((_,i) => i);
    let order = sort, start = 0, rows = [];
    const tools = node(root,'div',undefined,'toolbar');
    for (const filter of filters) {
      const field = filter.field;
      const select = node(node(tools,'label',(filter.label || field)+' '),'select');
      const values = [...new Set(data[field])];
      select.add(new Option('All',''));
      values.forEach((v,i) => {
        select.add(new Option(v ?? 'Missing',String(i)));
        if (filter.value !== undefined && String(filter.value) === v) select.value = String(i);
      });
      const choice = {group,field,select,values,refresh,
        read:() => select.value === '' ? undefined : values[Number(select.value)]};
      choices.push(choice);
      shared.push(choice);
      select.onchange = () => {
        refresh();
        for (const peer of shared) {
          if (!group || peer.group !== group || peer.field !== field || peer === choice) continue;
          const value = choice.read();
          let index = peer.values.indexOf(value);
          if (value !== undefined && index < 0) {
            index = peer.values.push(value)-1;
            peer.select.add(new Option(value ?? 'Missing',String(index)));
          }
          peer.select.value = value === undefined ? '' : String(index);
          peer.refresh();
        }
      };
    }
    const prev = button(tools, 'Previous', () => {start -= page; paint();});
    const next = button(tools, 'Next', () => {start += page; paint();});
    const summary = node(tools, 'span','','muted');
    summary.setAttribute('aria-live','polite');
    const table = node(node(root,'div',undefined,'table-scroll'),'table');
    const head = node(node(table,'thead'),'tr'), body = node(table,'tbody');
    const details = node(root, 'pre');
    details.hidden = true;
    for (const col of visible) {
      const th = node(head,'th'), field = col.field;
      headers.set(field,th);
      button(th, col.label + (col.unit ? ' ('+col.unit+')' : ''), () => {
        const desc = order[0]?.field === field && order[0].direction !== 'desc';
        order = [{field, direction:desc?'desc':'asc'}];
        sortRows();
      });
    }
    function sortRows() {
      rows.sort((i,j) => {
        for (const {field,direction} of order) {
          const diff = compare(data[field][i],data[field][j],types.get(field),direction === 'desc');
          if (diff) return diff;
        }
        return i-j;
      });
      headers.forEach((th,field) => {
        th.setAttribute('aria-sort',order[0]?.field !== field ?
          'none' : order[0].direction === 'desc' ? 'descending' : 'ascending');
        th.style.color = order[0]?.field === field ? 'var(--accent)' : '';
      });
      start = 0;
      paint();
    }
    function refresh() {
      rows = indices.filter(i => choices.every(c => c.read() === undefined || c.read() === data[c.field][i]));
      details.hidden = true;
      sortRows();
      if (link) {
        const allowed = new Set(rows.map(i => data[key][i]));
        plots.forEach(p => p.refresh(allowed));
      }
    }
    function paint() {
      body.replaceChildren();
      table.parentElement.scrollTop = 0;
      prev.disabled = start === 0;
      next.disabled = start+page >= rows.length;
      summary.textContent = (rows.length ? start+1 : 0)+'–'+Math.min(start+page,rows.length)+
        ' of '+rows.length.toLocaleString('en-US')+' · CSV includes all rows';
      for (const i of rows.slice(start,start+page)) {
        const tr = node(body,'tr');
        if (key) {
          const id = data[key][i];
          tr.dataset.rowKey = id;
          tr.tabIndex = 0;
          tr.style.cursor = 'pointer';
          tr.title = link ? 'View PnL path' : 'View details';
          tr.onclick = () => {
            if (!plots.some(p => p.pick(id))) {
              details.textContent = columns.map(c => c.label+'   '+(data[c.field][i] ?? '—')).join('\n');
              details.hidden = false;
            }
          };
          tr.onkeydown = e => {if (e.key === 'Enter' || e.key === ' ') {e.preventDefault(); tr.click();}};
        }
        for (const col of visible) {
          const raw = data[col.field][i];
          const td = node(tr,'td',display(raw,col));
          if (raw !== null) td.title = raw;
          if (col.type !== 'text' && col.type !== 'date') td.style.textAlign = 'right';
        }
      }
    }
    refresh();
  });
})();
