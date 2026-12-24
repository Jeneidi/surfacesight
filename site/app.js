const formatPercent = (value) => `${(value * 100).toFixed(1)}%`;
const formatMs = (value) => `${value.toFixed(2)} ms`;
const formatBytes = (value) => `${(value / 1024 / 1024).toFixed(2)} MiB`;

function renderMetrics(metrics) {
  document.querySelector('#metric-finetuned').textContent = formatPercent(metrics.finetuned_f1);
  document.querySelector('#metric-baseline').textContent = formatPercent(metrics.baseline_f1);
  document.querySelector('#metric-size').textContent = formatBytes(metrics.onnx_int8_bytes);
  document.querySelector('#metric-latency').textContent = formatMs(metrics.onnx_int8_latency_ms_median);
  const rows = [
    ['Simpler check', metrics.baseline_f1, null, null],
    ['Original SurfaceSight', metrics.finetuned_f1, metrics.pytorch_model_bytes, metrics.pytorch_latency_ms_median],
    ['Full-size copy', metrics.fp32_f1, metrics.onnx_fp32_bytes, metrics.onnx_fp32_latency_ms_median],
    ['Compressed copy', metrics.int8_f1, metrics.onnx_int8_bytes, metrics.onnx_int8_latency_ms_median],
  ];
  document.querySelector('#metrics-body').innerHTML = rows.map(([name, f1, size, latency]) => `<tr><td>${name}</td><td>${formatPercent(f1)}</td><td>${size ? formatBytes(size) : 'not measured'}</td><td>${latency ? formatMs(latency) : 'not measured'}</td></tr>`).join('');
}

function renderDemo(results) {
  const select = document.querySelector('#demo-select');
  const items = results.demo;
  select.innerHTML = items.map((item) => `<option value="${item.id}">Photo ${item.id + 1}: ${item.actual}</option>`).join('');
  document.querySelector('#demo-count').textContent = `${items.length} sample photos`;
  document.querySelector('#miss-count').textContent = `Test photos judged incorrectly: ${results.misclassified.length}`;
  document.querySelector('#errors-grid').innerHTML = results.misclassified.length ? results.misclassified.map((item) => `<article><div class="photo"><img src="${item.image}" alt="Test photo the model got wrong"><strong class="stamp bad">Wrong</strong></div><div><h4 class="h3">Bottle was ${item.actual}. Tool said ${item.predicted}.</h4><p class="prose">How sure the tool was: ${formatPercent(item.confidence)}</p></div></article>`).join('') : '<p class="prose">No wrong answers on the test photos in this run.</p>';
  const update = () => {
    const item = items.find((candidate) => candidate.id === Number(select.value));
    const correct = item.actual === item.predicted;
    document.querySelector('#demo-image').src = item.image;
    const verdict = document.querySelector('#demo-prediction');
    verdict.textContent = item.predicted === 'defective' ? 'Defective' : 'Acceptable';
    verdict.classList.toggle('bad', item.predicted === 'defective');
    document.querySelector('#demo-explanation').classList.toggle('error', !correct);
    document.querySelector('#demo-confidence').textContent = `How sure the tool was: ${formatPercent(item.confidence)}`;
    document.querySelector('#demo-explanation').textContent = correct ? `Right answer. This bottle really is ${item.actual}.` : `Wrong answer. This bottle really is ${item.actual}.`;
  };
  select.addEventListener('change', update);
  update();
}

fetch('data/results.json').then((response) => {
  if (!response.ok) throw new Error('Results unavailable');
  return response.json();
}).then((results) => {
  renderMetrics(results.metrics);
  renderDemo(results);
}).catch(() => {
  document.querySelectorAll('.stat b, #miss-count, #demo-prediction').forEach((el) => {
    el.textContent = 'N/A';
  });
  document.querySelector('#demo-select').disabled = true;
  document.querySelector('#demo-explanation').textContent = 'The saved results could not be loaded.';
});
