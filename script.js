const animatedElements = document.querySelectorAll('.poster-question, .probability-chart, .main-results tbody tr');

if ('IntersectionObserver' in window && !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
  const observer = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (entry.isIntersecting) {
        entry.target.classList.add('in-view');
        observer.unobserve(entry.target);
      }
    }
  }, { threshold: 0.25 });

  animatedElements.forEach((element) => observer.observe(element));
}

const chart = document.querySelector('#results-chart');
const tableRows = document.querySelectorAll('.main-results tbody tr');
const groups = [];
for (const row of tableRows) {
  if (row.classList.contains('benchmark-group')) {
    groups.push([]);
  } else {
    groups[groups.length - 1].push({
      name: row.querySelector('th').textContent.trim(),
      values: Array.from(row.querySelectorAll('td'), (cell) => Number(cell.textContent.trim())),
      ours: row.classList.contains('ours-row'),
    });
  }
}

if (chart && groups.length === 3) {
  const groupSelect = document.querySelector('#results-group');
  const metricSelect = document.querySelector('#results-metric');
  const container = document.querySelector('#results-bars');
  const note = document.querySelector('#results-note');
  const models = ['Qwen3-VL-2B', 'Qwen3-VL-4B', 'Qwen3-VL-8B', 'InternVL3.5-1B'];

  function renderResults() {
    const group = groups[Number(groupSelect.value)];
    const metric = Number(metricSelect.value);
    const lowerIsBetter = metric === 2;
    const ours = group.find((row) => row.ours);
    note.textContent = lowerIsBetter ? 'FPR@95: lower is better.' : `${metric === 0 ? 'AUROC' : 'Average precision'}: higher is better.`;
    container.replaceChildren();

    models.forEach((model, index) => {
      const column = index * 3 + metric;
      const competitors = group.filter((row) => !row.ours);
      const bestValue = (lowerIsBetter ? Math.min : Math.max)(...competitors.map((row) => row.values[column]));
      const bestNames = competitors.filter((row) => row.values[column] === bestValue).map((row) => row.name).join(' / ');
      const value = ours.values[column];
      const improvement = (lowerIsBetter ? bestValue - value : value - bestValue);
      const panel = document.createElement('div');
      panel.className = 'result-model';
      const heading = document.createElement('h3');
      heading.textContent = model;
      panel.append(heading);
      for (const [label, score, kind] of [[`Best: ${bestNames}`, bestValue, 'baseline'], ['CoMet', value, 'comet']]) {
        const line = document.createElement('div');
        line.className = `result-line ${kind}`;
        const name = document.createElement('span');
        name.className = 'result-name';
        name.textContent = label;
        const track = document.createElement('span');
        track.className = 'result-track';
        const bar = document.createElement('span');
        bar.style.width = `${score * 100}%`;
        track.append(bar);
        const number = document.createElement('strong');
        number.textContent = score.toFixed(3);
        line.append(name, track, number);
        panel.append(line);
      }
      const delta = document.createElement('p');
      delta.className = 'result-difference';
      delta.textContent = `CoMet advantage: ${improvement >= 0 ? '+' : '−'}${Math.abs(improvement).toFixed(3)}`;
      panel.append(delta);
      container.append(panel);
    });
  }

  groupSelect.addEventListener('change', renderResults);
  metricSelect.addEventListener('change', renderResults);
  renderResults();
  chart.hidden = false;
}
