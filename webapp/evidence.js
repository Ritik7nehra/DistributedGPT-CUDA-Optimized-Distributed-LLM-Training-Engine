/* Fills the "measured" evidence cards from evidence.json, which benchmarks/report.py generates
   from the recorded result files. Numbers are never typed into the HTML. */
(function () {
  function card(id, label, big, title, text, bars) {
    var el = document.getElementById(id);
    if (!el) return;
    el.innerHTML = '';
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
        card('ev-decode', 'KV-cache decoding · measured on ' + d.hardware, fmtx(d.speedup),
          'Faster generation, identical output',
          d.model + ' model, batch ' + d.batch + ', ' + d.new_tokens + ' new tokens (tokens/sec). Greedy output matches the uncached path token for token.',
          [['No cache', d.no_cache_tps], ['KV cache', d.cache_tps]]);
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
