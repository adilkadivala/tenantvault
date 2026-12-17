// Vanilla JS client: tenant handling, uploads with status polling, SSE chat with citations.
const $ = (id) => document.getElementById(id);
const state = { key: localStorage.getItem("rag_key") || "", config: {}, poll: null, sources: [] };

function headers(extra = {}) { return { Authorization: `Bearer ${state.key}`, ...extra }; }

async function api(path, opts = {}) {
  const r = await fetch(path, { ...opts, headers: headers(opts.headers || {}) });
  if (!r.ok) {
    let detail = r.statusText;
    try { detail = (await r.json()).detail || detail; } catch {}
    throw new Error(`${r.status}: ${typeof detail === "string" ? detail : JSON.stringify(detail)}`);
  }
  return r.status === 204 ? null : r.json();
}

function el(tag, attrs = {}, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v; else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v);
  }
  for (const c of children.flat()) if (c != null) n.append(c instanceof Node ? c : document.createTextNode(c));
  return n;
}

async function connect(key) {
  state.key = key;
  try {
    const me = await api("/me");
    localStorage.setItem("rag_key", key);
    $("tenantInfo").className = "tenant";
    $("tenantInfo").replaceChildren(
      el("div", {}, el("b", {}, me.name), me.read_only ? " · read-only" : ""),
      el("div", { class: "muted small" }, `tenant ${me.tenant_id.slice(0, 8)}… · spent today $${me.spend_today_usd.toFixed(4)}`),
    );
    $("uploadBtn").disabled = me.read_only;
    $("uploadHint").textContent = me.read_only
      ? "The shared demo tenant is read-only. Create your own tenant to upload."
      : `PDF, Markdown, HTML or text · max ${state.config.max_upload_mb} MB · ${state.config.max_docs_per_tenant} docs per tenant.`;
    refreshDocs();
  } catch (e) {
    state.key = "";
    localStorage.removeItem("rag_key");
    $("tenantInfo").textContent = `Could not connect: ${e.message}`;
  }
}

async function refreshDocs() {
  if (!state.key) return;
  let docs = [];
  try { docs = await api("/documents"); } catch (e) { return; }
  const busy = docs.some((d) => !["ready", "failed"].includes(d.status));
  $("docList").replaceChildren(...docs.map((d) => {
    const cls = d.status === "ready" ? "" : d.status === "failed" ? "failed" : "busy";
    const label = d.status === "ready" ? "ready" : d.status === "failed" ? "failed" : (d.stage || d.status);
    const meta = d.status === "ready"
      ? `${d.chunk_count} chunks · ${d.entity_count} entities · ${d.relation_count} relations · ${d.chunking}`
      : d.error || `${(d.size_bytes / 1024).toFixed(1)} KB · ${d.chunking}`;
    return el("li", {},
      el("div", { class: "head" }, el("span", { class: "name" }, d.filename), " ", el("span", { class: `badge ${cls}` }, label)),
      el("div", { class: "meta" }, meta),
      d.status === "ready" && d.error ? el("div", { class: "meta" }, d.error) : null);
  }));
  clearTimeout(state.poll);
  if (busy) state.poll = setTimeout(refreshDocs, 1500);
}

$("useDemo").onclick = () => state.config.demo_api_key && connect(state.config.demo_api_key);
$("useKey").onclick = () => $("keyInput").value.trim() && connect($("keyInput").value.trim());
$("newTenant").onclick = async () => {
  const name = prompt("Name for your workspace", "My workspace");
  if (!name) return;
  try {
    const r = await fetch("/tenants", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }) });
    const body = await r.json();
    if (!r.ok) throw new Error(body.detail || r.statusText);
    const reveal = $("keyReveal");
    reveal.hidden = false;
    reveal.replaceChildren("Your API key (shown once, saved in this browser): ", el("code", {}, body.api_key));
    connect(body.api_key);
  } catch (e) { alert(`Could not create tenant: ${e.message}`); }
};

$("uploadForm").onsubmit = async (ev) => {
  ev.preventDefault();
  const f = $("fileInput").files[0];
  if (!f || !state.key) return;
  const fd = new FormData();
  fd.append("file", f);
  fd.append("chunking", $("chunking").value);
  $("uploadBtn").disabled = true;
  try {
    const r = await api("/documents", { method: "POST", body: fd });
    if (r.duplicate) alert("This file was already uploaded.");
    $("fileInput").value = "";
    refreshDocs();
  } catch (e) { alert(`Upload failed: ${e.message}`); }
  $("uploadBtn").disabled = false;
};

function renderSources(sources, cited = []) {
  state.sources = sources;
  $("sourcesHint").hidden = sources.length > 0;
  $("sourceList").replaceChildren(...sources.map((s) => {
    const label = s.filename + (s.section ? ` › ${s.section}` : "") + (s.page ? ` (p. ${s.page})` : "");
    const scores = [];
    if (s.rerank != null) scores.push(`rerank ${s.rerank.toFixed(3)}`);
    if (s.rrf != null) scores.push(`rrf ${s.rrf.toFixed(4)}`);
    if (s.scores?.bm25 != null) scores.push(`bm25 ${s.scores.bm25}`);
    if (s.scores?.vector_sim != null) scores.push(`cos ${s.scores.vector_sim}`);
    const li = el("li", { id: `src-${s.n}`, class: cited.includes(s.n) ? "cited" : "" },
      el("div", { class: "head" }, el("span", { class: "num" }, `[${s.n}]`), el("span", { class: "label" }, label),
        s.via_graph ? el("span", { class: "badge graph" }, "graph") : null),
      scores.length ? el("div", { class: "scores" }, scores.join(" · ")) : null,
      el("div", { class: "text" }, s.content),
      el("button", { class: "more", onclick: (e) => { li.classList.toggle("open"); e.target.textContent = li.classList.contains("open") ? "less" : "more"; } }, "more"));
    return li;
  }));
}

function flashSource(n) {
  const li = $(`src-${n}`);
  if (!li) return;
  li.scrollIntoView({ behavior: "smooth", block: "center" });
  li.classList.add("flash");
  setTimeout(() => li.classList.remove("flash"), 1200);
}

function renderAnswer(node, text) {
  const parts = text.split(/(\[\d+\])/g);
  node.replaceChildren(...parts.map((p) => {
    const m = p.match(/^\[(\d+)\]$/);
    if (m && state.sources.some((s) => s.n === +m[1])) {
      return el("button", { class: "cite", onclick: () => flashSource(+m[1]) }, m[1]);
    }
    return p;
  }));
}

async function ask(question) {
  if (!state.key) { alert("Connect to a tenant first (try the demo tenant)."); return; }
  $("empty")?.remove();
  const msgs = $("messages");
  msgs.append(el("div", { class: "q" }, question));
  const trace = el("div", { class: "trace" }, el("span", { class: "pill" }, "analysing…"));
  const answer = el("div", { class: "answer cursor" });
  const usage = el("div", { class: "usage" });
  const box = el("div", { class: "a" }, trace, answer, usage);
  msgs.append(box);
  msgs.scrollTop = msgs.scrollHeight;
  renderSources([]);
  $("askBtn").disabled = true;
  let text = "";
  try {
    const body = { question, mode: $("mode").value };
    if ($("reranker").value) body.reranker = $("reranker").value;
    const r = await fetch("/query", { method: "POST", headers: headers({ "Content-Type": "application/json" }), body: JSON.stringify(body) });
    if (!r.ok) {
      let d = r.statusText; try { d = (await r.json()).detail; } catch {}
      throw new Error(d);
    }
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, i); buf = buf.slice(i + 2);
        const ev = /^event: (.*)$/m.exec(block)?.[1];
        const data = JSON.parse(/^data: (.*)$/m.exec(block)?.[1] || "null");
        if (ev === "route") {
          trace.replaceChildren(
            el("span", { class: "pill route" }, `route: ${data.route}`),
            data.entities.length ? el("span", { class: "pill" }, `entities: ${data.entities.join(", ")}`) : null,
            el("details", {}, el("summary", {}, data.reason || "router decision"),
              data.rewrites.length ? el("ul", {}, data.rewrites.map((q) => el("li", {}, `rewrite: ${q}`))) : null));
        } else if (ev === "graph") {
          trace.querySelector("details")?.append(el("ul", {},
            el("li", {}, `graph seeds: ${data.matched_entities.join(", ") || "none matched"}`),
            data.facts.map((f) => el("li", {}, f))));
        } else if (ev === "sources") {
          renderSources(data);
        } else if (ev === "token") {
          text += data.text; renderAnswer(answer, text);
          msgs.scrollTop = msgs.scrollHeight;
        } else if (ev === "done") {
          answer.classList.toggle("refused", data.refused);
          renderSources(state.sources, data.cited);
          const u = data.usage || {};
          if (u.input_tokens != null) usage.textContent =
            `in ${u.input_tokens} · out ${u.output_tokens} · cache read ${u.cache_read_input_tokens ?? 0}`;
        } else if (ev === "error") {
          box.append(el("div", { class: "error" }, `Error: ${data.detail}`));
        }
      }
    }
  } catch (e) {
    box.append(el("div", { class: "error" }, e.message));
  }
  answer.classList.remove("cursor");
  $("askBtn").disabled = false;
}

$("askForm").onsubmit = (ev) => { ev.preventDefault(); const q = $("question").value.trim(); if (q) { $("question").value = ""; ask(q); } };
$("question").addEventListener("keydown", (ev) => { if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); $("askForm").requestSubmit(); } });
document.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => ask(c.textContent)));

(async () => {
  state.config = await (await fetch("/config")).json();
  if (state.key) connect(state.key);
  else if (state.config.demo_api_key) connect(state.config.demo_api_key);
})();
