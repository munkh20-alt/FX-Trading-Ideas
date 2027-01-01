// Самбарын жинхэнэ скриптийг (fivers_bot/static/index.html) хөтөчгүйгээр, хуурамч DOM дээр ажиллуулна.
// stdin-ээс JS код уншиж, утгыг нь JSON-оор хэвлэнэ. handlers(html): HTML доторх бүх on…="…" үйлдлийг хөтчийн адил
// тайлж ажиллуулаад, window-ийн аль функцийг ямар утгаар дуудсаныг буцаана.
const fs = require("fs"), path = require("path"), vm = require("vm");
const page = fs.readFileSync(path.join(__dirname, "..", "fivers_bot", "static", "index.html"), "utf8");
const script = [...page.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join("\n");
const nodes = {};
const node = () => new Proxy({innerHTML: "", textContent: "", value: "", dataset: {}, style: {},
  classList: {add() {}, remove() {}, toggle() {}, contains: () => false}},
  {get: (t, k) => k in t || typeof k === "symbol" ? t[k] : () => []});
const find = s => nodes[s] ??= node();
const none = () => undefined, never = () => new Promise(() => {});
const ctx = {console, URL, TextEncoder, TextDecoder, fetch: never, setTimeout: none, setInterval: none, clearTimeout: none,
  clearInterval: none, requestAnimationFrame: none, addEventListener: none, confirm: () => true,
  location: {hash: "", protocol: "http:", host: "localhost", reload: none}, history: {replaceState: none},
  localStorage: {getItem: () => null, setItem: none, removeItem: none}, sessionStorage: {getItem: () => null, setItem: none},
  navigator: {}, getComputedStyle: () => ({getPropertyValue: () => ""}), matchMedia: () => ({matches: false, addEventListener: none}),
  WebSocket: class {}, ResizeObserver: class { observe() {} }, LightweightCharts: {},
  document: {querySelector: find, getElementById: id => find("#" + id), querySelectorAll: () => [], createElement: node,
    addEventListener: none, documentElement: node(), body: node()}};
ctx.window = ctx;
ctx.globalThis = ctx;
vm.createContext(ctx);
vm.runInContext(script, ctx, {filename: "index.html"});

const decode = s => s.replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&");
ctx.handlers = html => {
  const calls = [], spy = name => (...a) => { calls.push([name, ...a.filter(x => typeof x !== "object")]); };
  const saved = {};
  for (const k of Object.keys(ctx)) if (typeof ctx[k] === "function" && k !== "handlers") { saved[k] = ctx[k]; ctx[k] = spy(k); }
  ctx.alert = spy("alert");
  for (const m of html.matchAll(/\son[a-z]+="([^"]*)"/g)) {
    try { vm.runInContext(`(function () { ${decode(m[1])} }).call({value: "утга"})`, ctx); } catch (e) { calls.push(["алдаа", String(e)]); }
  }
  delete ctx.alert;
  Object.assign(ctx, saved);
  return calls;
};
process.stdout.write(JSON.stringify(vm.runInContext(fs.readFileSync(0, "utf8"), ctx) ?? null));
