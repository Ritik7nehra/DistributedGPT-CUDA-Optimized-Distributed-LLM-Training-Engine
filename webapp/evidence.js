/* Fills the "measured" evidence cards from evidence.json, which benchmarks/report.py generates
   from the recorded result files. Numbers are never typed into the HTML. */
(function () {
  function card(id, label, big, title, text, bars) {
    var el = document.getElementById(id);
    if (!el) return;
    el.innerHTML = '';
    el.classList.remove('locked'); // a measured card replaces the "awaiting GPU" placeholder
    function add(tag, cls, txt) {
      var n = document.createElement(tag);
      if (cls) n.className = cls;
      n.textContent = txt;
      el.appendChild(n);
      return n;
    }
    add('span', 'metric-label', label);
    add('div', 'big-number', big);
    add('h3', '', title);
    add('p', '', text);
    if (bars) {
      var wrap = document.createElement('div');
      wrap.className = 'bars';
      var max = Math.max.apply(null, bars.map(function (b) { return b[1]; }));
      bars.forEach(function (b) {
        var row = document.createElement('div');
        var lab = document.createElement('label');
        lab.textContent = b[0] + ' ';
        var val = document.createElement('b');
        val.textContent = Math.round(b[1]).toLocaleString();
        lab.appendChild(val);
        var bar = document.createElement('i');
        bar.style.setProperty('--w', (100 * b[1] / max).toFixed(0) + '%');
        row.appendChild(lab);
        row.appendChild(bar);
        wrap.appendChild(row);
      });
      el.appendChild(wrap);
    }
  }

  function fmtx(x) { return (x >= 10 ? x.toFixed(0) : x.toFixed(1)) + '×'; }

  fetch('evidence.json')
    .then(function (r) { return r.json(); })
    .then(function (e) {
      if (e.decode) {
        var d = e.decode;
        // The same configuration on every recorded device, so a win on one chip is not shown alone.
        var others = (d.others || []).map(function (o) {
          return o.hardware + ': ' + fmtx(o.speedup) + ' (' + Math.round(o.no_cache_tps) + ' → ' + Math.round(o.cache_tps) + ' tok/s)';
        }).join('; ');
        card('ev-decode', 'KV-cache decoding · measured on ' + d.hardware, fmtx(d.speedup),
          'Identical output; speed depends on the hardware',
          d.model + ' model, batch ' + d.batch + ', ' + d.new_tokens + ' new tokens (tokens/sec). Greedy output matches the uncached path token for token.' +
            (others ? ' The same configuration elsewhere — ' + others + '. The speedup varies a lot with hardware, model size and batch; the full table is in RESULTS.md.' : ''),
          [['No cache', d.no_cache_tps], ['KV cache', d.cache_tps]]);
      }
      if (e.kernel) {
        var k = e.kernel, vc = k.vs_compile;
        var rel = !vc ? '' : (vc[1] <= 1.15 && vc[0] >= 0.75
          ? ' torch.compile reaches similar speed (' + vc[0].toFixed(2) + '×–' + vc[1].toFixed(2) + '×, above 1 = kernel faster), so the hand-written kernel is not a clear win over it.'
          : ' Versus torch.compile: ' + vc[0].toFixed(2) + '×–' + vc[1].toFixed(2) + '× (above 1 = kernel faster).');
        card('ev-kernel', 'Custom CUDA kernel · measured on ' + k.hardware,
          fmtx(k.vs_eager[0]) + '–' + fmtx(k.vs_eager[1]),
          'RMSNorm kernel vs PyTorch eager',
          'fp32, ' + k.shapes.length + ' shapes (' + k.shapes.join(', ') + '). Best ' + Math.round(k.kernel_gbps) + ' GB/s' +
            (k.peak_gbps ? ' = ' + Math.round(100 * k.kernel_gbps / k.peak_gbps) + '% of the ' + k.peak_gbps + ' GB/s peak' : '') + '.' + rel +
            ' Forward pass only; the backward is the analytic PyTorch gradient.',
          k.compile_gbps ? [['torch eager GB/s', k.eager_gbps], ['torch.compile GB/s', k.compile_gbps], ['CUDA kernel GB/s', k.kernel_gbps]] : null);
      }
      if (e.equivalence) {
        var q = e.equivalence;
        card('ev-equiv', 'Distributed correctness · measured on ' + q.hardware, q.max_diff.toExponential(1),
          'Max parameter difference vs one process',
          q.configs + ' DDP / FSDP2 configurations (' + q.backend + ', up to ' + q.max_world + ' ranks, with gradient accumulation) trained the same batches as a single process; every parameter compared. ' + q.passed + '/' + q.configs + ' passed. ' + (q.backend === 'gloo' ? 'CPU/Gloo only — NCCL on real GPUs is still to be recorded.' : ''));
      }
      if (e.precision) {
        var p = e.precision;
        card('ev-precision', 'Mixed precision · measured', p.headline,
          p.title, p.text, p.bars);
      }
    })
    .catch(function () { /* opened from file:// — the placeholder text explains how to serve it */ });
})();
