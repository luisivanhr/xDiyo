(() => {
  const panel = document.currentScript.closest('.binned-explorer');
  const data = JSON.parse(panel.dataset.frames);
  const find = selector => panel.querySelector(selector);
  const slider = find('input[type=range]');
  const select = find('.bin-reducer');
  const play = find('.bin-play');
  const last = data.frames.length - 1;
  const number = new Intl.NumberFormat(undefined, {maximumSignificantDigits: 10});
  let index = 0, timer = null, focused = null;
  panel.style.setProperty('--bins', data.bins);
  slider.max = last;
  // Keep one occupancy scale throughout playback and reducer switches.
  const peak = data.frames.reduce((maximum, frame) =>
    frame.occupancy.reduce((m, count) => Math.max(m, count), maximum), 1);
  find('.bin-axis').textContent = 'Bin occupancy · 0–' + peak + ' matches';
  function interval(edges, k) {
    if (edges === null) return 'Awaiting reference';
    const low = k === 0 ? '−∞' : number.format(edges[k-1]);
    const high = k === edges.length ? '+∞' : number.format(edges[k]);
    return (k === 0 ? '(' : '[') + low + ', ' + high + ')';
  }
  const cells = Array.from({length:data.bins}, (_, k) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'bin-cell';
    const bar = document.createElement('span');
    bar.className = 'bin-bar';
    const label = document.createElement('span');
    label.className = 'bin-label';
    button.append(bar, label);
    find('.bin-chart').append(button);
    const value = document.createElement('span');
    find('.bin-selected').append(value);
    const raw = document.createElement('span');
    if (data.shrinkage) find('.bin-raw-values').append(raw);
    function inspect() {focused = k; find('.bin-detail').textContent = button.title;}
    button.addEventListener('mouseenter', inspect);
    button.addEventListener('focus', inspect);
    return {button, bar, label, value, raw};
  });
  function draw() {
    const f = data.frames[index], prev = data.frames[index-1];
    const reducer = select.value, title = select.selectedOptions[0].text;
    const unit = reducer === 'count' ? 'valid observations' : data.unit;
    const adjusted = reducer === 'mean' && data.shrinkage > 0;
    const metric = adjusted ? 'Shrinkage-adjusted mean (k = ' + data.shrinkage + ')' : title;
    find('.bin-metric').textContent = metric + ' · ' + data.value + ' (' + unit + ')';
    find('.bin-raw').hidden = !adjusted;
    find('.bin-raw-label').textContent = 'Arithmetic mean · ' + data.value + ' (' + unit + ')';
    cells.forEach(({button, bar, label, value, raw}, k) => {
      const range = interval(f.edges, k), count = f.occupancy[k];
      const agg = f.aggregates[reducer][k];
      bar.style.height = (100 * count / peak) + '%';
      label.textContent = range + ' · ' + count;
      value.textContent = agg === null ? 'Missing' : number.format(agg);
      if (adjusted) {
        const mean = f.raw_mean?.[k];
        raw.textContent = mean == null ? (f.raw_mean ? 'Missing' : 'Unavailable') : number.format(mean);
      }
      button.title = data.by + ' ' + range + ' · occupancy ' + count + ' · valid A ' + f.valid[k]
        + (adjusted ? ' · Arithmetic mean ' + raw.textContent + ' ' + unit : '')
        + ' · ' + metric + ' ' + value.textContent + ' ' + unit;
      button.setAttribute('aria-label', button.title);
    });
    const previous = prev ? prev.window : [];
    const entering = f.window.filter(id => !previous.includes(id));
    const leaving = previous.filter(id => !f.window.includes(id));
    find('.bin-window').textContent = 'Before fixture ' + f.target + ' · ' + f.window.length + '/' + data.window
      + ' matches · Entered ' + (entering.join(', ') || '—') + ' · Left ' + (leaving.join(', ') || '—');
    const changed = prev && JSON.stringify(prev.edges) !== JSON.stringify(f.edges);
    const tied = f.edges && new Set(f.edges).size < f.edges.length;
    find('.bin-boundaries').textContent = (changed ? 'Boundaries moved · ' : 'Boundaries · ')
      + (f.edges === null ? 'Awaiting historical reference' : f.edges.map(x => number.format(x)).join(' / ') || 'One bin')
      + (tied ? ' · Coincident cuts retain empty classes' : '');
    find('.bin-detail').textContent = focused === null ? 'Focus a bin to inspect its counts.' : cells[focused].button.title;
    slider.value = index;
    find('output').textContent = (index + 1) + ' / ' + data.frames.length;
    find('.bin-back').disabled = index === 0;
    find('.bin-next').disabled = index === last;
  }
  function pause() {clearInterval(timer); timer = null; play.textContent = 'Play';}
  function go(i) {index = Math.min(last, Math.max(0, i)); draw(); if(index === last) pause();}
  play.onclick = () => {
    if (timer !== null) {pause(); return;}
    if (index === last) go(0);
    play.textContent = 'Pause';
    timer = setInterval(() => go(index+1), 800);
  };
  find('.bin-next').onclick = () => {pause(); go(index+1);};
  find('.bin-back').onclick = () => {pause(); go(index-1);};
  find('.bin-reset').onclick = () => {pause(); go(0);};
  slider.oninput = () => {pause(); go(Number(slider.value));};
  select.onchange = draw;
  draw();
})();
