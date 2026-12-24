"use strict";

const VizCharts = (() => {

  const MARGIN = { top: 10, right: 15, left: 50, bottom: 30 };
  const plainTick = d3.format("~g"), sciTick = d3.format(".2~e");
  const tickLabel = v => {
    const a = Math.abs(v);
    return a === 0 || (a >= 1e-3 && a < 1e5) ? plainTick(v) : sciTick(v);
  };

  const SERIES = {
    get training()   { return tok("--series-train"); },
    get testing()    { return tok("--series-test"); },
    get validation() { return tok("--series-val"); },
  };

  function smoothSeries(values, weight) {
    if (!weight || weight <= 0) return values.slice();
    const out = new Array(values.length);
    let last = 0, numAccum = 0;
    for (let i = 0; i < values.length; i++) {
      const v = values[i];
      if (v == null || !isFinite(v)) { out[i] = v; continue; }
      last = last * weight + (1 - weight) * v;
      numAccum++;
      out[i] = last / (1 - Math.pow(weight, numAccum));
    }
    return out;
  }

  function downsample(data, maxPoints) {
    const n = data.length;
    if (!maxPoints || n <= maxPoints) return data;
    const stride = Math.ceil(n / maxPoints);
    const out = [];
    for (let i = 0; i < n; i += stride) out.push(data[i]);
    if (out[out.length - 1] !== data[n - 1]) out.push(data[n - 1]);
    return out;
  }

  function positiveFloor(values) {
    const pos = values.filter(v => v != null && isFinite(v) && v > 0);
    return pos.length ? Math.min(...pos) : 1e-6;
  }

  function createPlot(container, W, H, M, x, y, xTicks, yAxis) {
    const w = W - M.left - M.right, h = H - M.top - M.bottom;
    const g = d3.select(container).append("svg").attr("width", W).attr("height", H)
      .append("g").attr("transform", `translate(${M.left},${M.top})`);
    g.append("g").attr("class", "grid").attr("transform", `translate(0,${h})`)
      .call(d3.axisBottom(x).tickSize(-h).tickFormat(""));
    g.append("g").attr("class", "grid")
      .call(d3.axisLeft(y).tickSize(-w).tickFormat(""));
    g.append("g").attr("class", "axis").attr("transform", `translate(0,${h})`)
      .call(d3.axisBottom(x).ticks(xTicks).tickFormat(d3.format("d")));
    g.append("g").attr("class", "axis").call(yAxis);
    return g;
  }

  function createDistributionChart(container, dist, opts) {
    const o = opts || {};
    container.innerHTML = "";
    if (!dist || !dist.p50 || dist.p50.length === 0) return;

    const rect = container.getBoundingClientRect();
    const W = rect.width || 400;
    const H = rect.height || 260;
    const w = W - MARGIN.left - MARGIN.right;
    const h = H - MARGIN.top - MARGIN.bottom;
    if (w <= 0 || h <= 0) return;

    const n = dist.p50.length;
    let idx = downsample(d3.range(n), o.maxPoints || 600);

    const at = (arr, i) => (arr && arr[i] != null && isFinite(arr[i])) ? arr[i] : NaN;
    const lo = idx.map(i => at(dist.min, i));
    const hi = idx.map(i => at(dist.max, i));
    const yMin = d3.min(lo), yMax = d3.max(hi);
    if (yMin == null || yMax == null) return;

    const x = d3.scaleLinear().domain([1, n]).range([0, w]);
    const pad = (yMax - yMin) * 0.05 || 1e-6;
    const y = d3.scaleLinear().domain([yMin - pad, yMax + pad]).range([h, 0]).nice();

    const g = createPlot(container, W, H, MARGIN, x, y, Math.min(n, 10),
      d3.axisLeft(y).ticks(6).tickFormat(tickLabel));

    const color = o.color || SERIES.training;
    const band = (loArr, hiArr, opacity) => {
      const area = d3.area()
        .defined((d, k) => isFinite(loArr[k]) && isFinite(hiArr[k]))
        .x((d, k) => x(idx[k] + 1))
        .y0((d, k) => y(loArr[k]))
        .y1((d, k) => y(hiArr[k]))
        .curve(d3.curveMonotoneX);
      g.append("path").datum(idx).attr("fill", color).attr("opacity", opacity).attr("d", area);
    };

    band(lo, hi, 0.15);
    band(idx.map(i => at(dist.p25, i)), idx.map(i => at(dist.p75, i)), 0.35);

    const median = d3.line()
      .defined(d => isFinite(at(dist.p50, d)))
      .x((d, k) => x(idx[k] + 1))
      .y((d, k) => y(at(dist.p50, d)))
      .curve(d3.curveMonotoneX);
    g.append("path").datum(idx).attr("fill", "none").attr("stroke", color)
      .attr("stroke-width", 2).attr("d", median);
  }

  function createChart(container, chartData, opts) {
    const { type, visible } = opts;
    const isAccuracy = type === "accuracy";
    const smoothing = opts.smoothing || 0;
    const logScale = !!opts.logScale && !isAccuracy;

    container.innerHTML = "";

    const suffix = isAccuracy ? "Accuracy" : "Loss";
    const series = [
      { label: "Training", key: "training" + suffix, color: SERIES.training, on: visible.training },
      { label: "Testing", key: "testing" + suffix, color: SERIES.testing, on: visible.testing, dashed: true },
      { label: "Validation", key: "validation" + suffix, color: SERIES.validation, on: visible.validation },
    ].filter(s => s.on);

    chartData = downsample(chartData, opts.maxPoints || 1000);

    if (smoothing > 0) {
      const keys = series.map(s => s.key);
      const smoothed = {};
      keys.forEach(k => { smoothed[k] = smoothSeries(chartData.map(d => d[k]), smoothing); });
      chartData = chartData.map((d, i) => {
        const c = Object.assign({}, d);
        keys.forEach(k => { c["raw_" + k] = d[k]; c[k] = smoothed[k][i]; });
        return c;
      });
    }

    const rect = container.getBoundingClientRect();
    const W = rect.width || 400;
    const H = rect.height || 280;
    const M = Object.assign({}, MARGIN, { right: 72 });
    const w = W - M.left - M.right;
    const h = H - M.top - M.bottom;

    if (w <= 0 || h <= 0) return;

    let yVals = series.flatMap(s => chartData.map(d => d[s.key]).filter(v => v != null));
    if (yVals.length === 0) yVals = [0, 1];

    const yMin = d3.min(yVals);
    const yMax = d3.max(yVals);
    const yPad = (yMax - yMin) * 0.05 || 0.1;

    const x = d3.scaleLinear()
      .domain([1, d3.max(chartData, d => d.epoch) || 1])
      .range([0, w]);

    const y = logScale
      ? d3.scaleLog()
          .domain([positiveFloor(yVals), yMax * 1.1 || 1])
          .range([h, 0])
          .clamp(true)
      : d3.scaleLinear()
          .domain([Math.max(0, yMin - yPad), yMax + yPad])
          .range([h, 0])
          .nice();

    const yTicks = y.ticks(6);
    const pctFmt = d3.format(`.${d3.precisionFixed(yTicks.length > 1 ? yTicks[1] - yTicks[0] : 1)}f`);
    const yAxis = isAccuracy
      ? d3.axisLeft(y).ticks(6).tickFormat(v => `${pctFmt(v)}%`)
      : logScale
        ? d3.axisLeft(y).ticks(6, "~g")
        : d3.axisLeft(y).ticks(6);

    const g = createPlot(container, W, H, M, x, y, Math.min(chartData.length, 10), yAxis);

    const line = d3.line()
      .defined(d => d != null)
      .curve(d3.curveMonotoneX)
      .x((d, i) => x(chartData[i].epoch))
      .y(d => y(d));

    function drawSeries({ key, color, dashed }) {
      const vals = chartData.map(d => d[key]);
      const defined = vals.map((v, i) => ({ v, i })).filter(d => d.v != null);
      if (defined.length === 0) return;

      const path = g.append("path")
        .datum(vals)
        .attr("fill", "none")
        .attr("stroke", color)
        .attr("stroke-width", 2)
        .attr("stroke-linejoin", "round")
        .attr("stroke-linecap", "round")
        .attr("d", line);

      if (dashed) path.attr("stroke-dasharray", "6 4");
    }

    series.forEach(drawSeries);

    const ends = [];
    series.forEach(({ key, color }) => {
      for (let i = chartData.length - 1; i >= 0; i--) {
        const v = chartData[i][key];
        if (v == null || !isFinite(v)) continue;
        const raw = chartData[i]["raw_" + key];
        const shown = raw != null && isFinite(raw) ? raw : v;
        ends.push({ color, px: x(chartData[i].epoch), py: y(v), ly: y(v),
                    text: isAccuracy ? `${shown.toFixed(1)}%` : shown.toPrecision(4) });
        break;
      }
    });
    ends.sort((a, b) => a.ly - b.ly);
    for (let k = 1; k < ends.length; k++) {
      ends[k].ly = Math.max(ends[k].ly, ends[k - 1].ly + 15);
    }
    const overflow = ends.length ? ends[ends.length - 1].ly - h : 0;
    if (overflow > 0) ends.forEach(e => { e.ly -= overflow; });
    ends.forEach(e => {
      g.append("path").attr("fill", "none").attr("stroke", e.color).attr("stroke-width", 1)
        .attr("d", `M${e.px + 4},${e.py} L${e.px + 10},${e.ly} L${e.px + 13},${e.ly}`);
      g.append("circle").attr("cx", e.px).attr("cy", e.py).attr("r", 3.5)
        .attr("fill", e.color);
      g.append("text").attr("class", "end-label")
        .attr("x", e.px + 16).attr("y", e.ly).text(e.text);
    });

    const tooltipClass = isAccuracy ? "accuracy" : "loss";
    let tooltip = container.querySelector(".chart-tooltip");
    if (!tooltip) {
      tooltip = document.createElement("div");
      tooltip.className = `chart-tooltip ${tooltipClass}`;
      tooltip.style.display = "none";
      container.appendChild(tooltip);
    }

    const bisect = d3.bisector(d => d.epoch).left;

    const overlay = g.append("rect")
      .attr("width", w)
      .attr("height", h)
      .attr("fill", "none")
      .attr("pointer-events", "all");

    const surfaceRing = tok("--bg-elev");
    series.forEach(s => {
      s.dot = g.append("circle")
        .attr("r", 5)
        .attr("fill", s.color)
        .attr("stroke", surfaceRing)
        .attr("stroke-width", 2)
        .style("display", "none");
    });

    overlay
      .on("mousemove", function(event) {
        const [mx] = d3.pointer(event);
        const epoch = x.invert(mx);
        const idx = Math.min(bisect(chartData, epoch), chartData.length - 1);
        const d = chartData[idx];
        if (!d) return;

        let lines = [`<b>Epoch: ${d.epoch}</b>`];
        series.forEach(({ label, key, dot }) => {
          const v = d[key];
          if (v == null) return;
          lines.push(`${label}: ${isAccuracy ? `${v.toFixed(2)}%` : v.toPrecision(4)}`);
          dot.attr("cx", x(d.epoch)).attr("cy", y(v)).style("display", null);
        });

        tooltip.innerHTML = lines.join("<br>");
        tooltip.style.display = "block";

        const tipW = tooltip.offsetWidth;
        const tipH = tooltip.offsetHeight;
        let tx = mx + M.left + 12;
        let ty = event.offsetY - tipH / 2;
        if (tx + tipW > W) tx = mx + M.left - tipW - 12;
        if (ty < 0) ty = 4;
        if (ty + tipH > H) ty = H - tipH - 4;
        tooltip.style.left = tx + "px";
        tooltip.style.top = ty + "px";
      })
      .on("mouseleave", function() {
        tooltip.style.display = "none";
        series.forEach(s => s.dot.style("display", "none"));
      });
  }

  function observeResize(container, renderFn) {
    const ro = new ResizeObserver(() => renderFn());
    ro.observe(container);
    return ro;
  }

  return { createChart, createDistributionChart, observeResize, SERIES };
})();
