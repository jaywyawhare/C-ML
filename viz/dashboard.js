(function () {
  "use strict";

  var VIEWS = {
    experiments: { frame: "experiments", src: "exp.html?embed=1" },
    graph:       { frame: "viz", src: "viz.html?embed=1", vizTab: "graph" },
    training:    { frame: "viz", src: "viz.html?embed=1", vizTab: "training" },
    kernels:     { frame: "viz", src: "viz.html?embed=1", vizTab: "codegen" },
    rewrites:    { frame: "viz", src: "viz.html?embed=1", vizTab: "rewrites" },
    profile:     { frame: "viz", src: "viz.html?embed=1", vizTab: "flamegraph" },
  };
  var ORDER = ["experiments", "graph", "training", "kernels", "rewrites", "profile"];

  var frameExp = document.getElementById("frame-experiments");
  var frameViz = document.getElementById("frame-viz");
  var navItems = Array.prototype.slice.call(document.querySelectorAll(".shell-nav-item"));
  var viewLabel = document.getElementById("shell-view");
  var loaded = { experiments: false, viz: false };
  var current = null;

  function ensureLoaded(which, vizTab) {
    if (loaded[which]) return;
    if (which === "experiments") { frameExp.src = VIEWS.experiments.src; }
    else if (which === "viz")    { frameViz.src = VIEWS.graph.src + "#" + (vizTab || "graph"); }
    loaded[which] = true;
  }

  function postVizTab(tab) {
    try { frameViz.contentWindow.postMessage({ type: "cml-view", tab: tab }, "*"); }
    catch (e) { }
  }

  function show(view) {
    if (!VIEWS[view]) view = "experiments";
    current = view;
    var v = VIEWS[view];

    navItems.forEach(function (b) {
      var on = b.dataset.view === view;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    viewLabel.textContent = view;

    frameExp.classList.toggle("active", v.frame === "experiments");
    frameViz.classList.toggle("active", v.frame === "viz");
    ensureLoaded(v.frame === "viz" ? "viz" : "experiments", v.vizTab);

    if (v.frame === "viz") {
      if (frameViz.contentWindow && frameViz.contentWindow.location) {
        try { frameViz.contentWindow.location.hash = v.vizTab; } catch (e) {}
      }
      postVizTab(v.vizTab);
    }
    if (location.hash.slice(1) !== view) history.replaceState(null, "", "#" + view);
    document.title = view.charAt(0).toUpperCase() + view.slice(1) + " - C-ML";
  }

  navItems.forEach(function (b) {
    b.addEventListener("click", function () { show(b.dataset.view); });
  });

  document.addEventListener("keydown", function (e) {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    var t = e.target;
    if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA")) return;
    var i = parseInt(e.key, 10);
    if (i >= 1 && i <= ORDER.length) show(ORDER[i - 1]);
  });

  window.addEventListener("hashchange", function () {
    var v = location.hash.slice(1);
    if (v && v !== current) show(v);
  });

  window.addEventListener("message", function (e) {
    if (e && e.data && e.data.type === "cml-viz-ready" && current && VIEWS[current].vizTab) {
      postVizTab(VIEWS[current].vizTab);
    }
  });

  var pill = document.getElementById("shell-conn");
  var label = pill.querySelector(".shell-conn-label");
  function ping() {
    fetch("/status", { cache: "no-store" })
      .then(function (r) { return r.ok ? r.json() : Promise.reject(); })
      .then(function () { pill.classList.remove("down"); pill.classList.add("live"); label.textContent = "Connected"; })
      .catch(function () { pill.classList.remove("live"); pill.classList.add("down"); label.textContent = "Server offline"; });
  }
  ping(); setInterval(ping, 4000);

  var themeBtn = document.getElementById("shell-theme");
  function paintTheme() {
    var t = cmlTheme();
    applyTheme(t);
    if (themeBtn) themeBtn.textContent = t === "light" ? "☾" : "☀";
  }
  if (themeBtn) themeBtn.addEventListener("click", function () {
    setTheme(cmlTheme() === "light" ? "dark" : "light");
    paintTheme();
  });
  window.addEventListener("storage", function (e) { if (e.key === "cml-theme") paintTheme(); });
  paintTheme();

  show(location.hash.slice(1) || "experiments");
})();
