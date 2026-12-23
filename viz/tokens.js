"use strict";

function tok(name) {
  return getComputedStyle(document.body || document.documentElement).getPropertyValue(name).trim();
}

function resolveTokens(value) {
  if (typeof value === "string") return value.replace(/var\((--[\w-]+)\)/g, (m, n) => tok(n) || m);
  if (Array.isArray(value)) return value.map(resolveTokens);
  if (value && typeof value === "object") {
    const out = {};
    for (const k in value) out[k] = resolveTokens(value[k]);
    return out;
  }
  return value;
}

function seriesColor(i) {
  if (i < 8) return tok("--cat-" + (i + 1));
  const hue = ((i - 8) * 137.508) % 360;
  const light = (document.body || document.documentElement).getAttribute("data-theme") === "light";
  return `hsl(${hue.toFixed(1)}, 60%, ${light ? "40%" : "64%"})`;
}

function cmlTheme() {
  try { return localStorage.getItem("cml-theme") === "light" ? "light" : "dark"; } catch { return "dark"; }
}
function applyTheme(t) { (document.body || document.documentElement).setAttribute("data-theme", t || cmlTheme()); }
function setTheme(t) { try { localStorage.setItem("cml-theme", t); } catch (e) { } applyTheme(t); }
function onThemeChange(fn) { window.addEventListener("storage", e => { if (e.key === "cml-theme") fn(cmlTheme()); }); }
