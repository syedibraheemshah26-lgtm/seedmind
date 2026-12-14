/* SeedMind dashboard — vanilla JS, no dependencies. */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const S = {
    seeds: [],
    id: null,
    snap: null,
    view: "growth",
    showMentalese: false,
    es: null,
    poll: null,
    chat: [],
    greeted: {},
    bodyLoaded: {},
    slidersTouched: false,
  };

  /* ---------------------------------------------------------------- utils */
  const fmt = (n) => {
    n = Number(n) || 0;
    if (n >= 1e12) return (n / 1e12).toFixed(2).replace(/\.00$/, "") + "T";
    if (n >= 1e9) return (n / 1e9).toFixed(2).replace(/\.00$/, "") + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(2).replace(/\.00$/, "") + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(1).replace(/\.0$/, "") + "k";
    return String(n);
  };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const timeAgo = (t) => {
    const d = Math.max(0, Date.now() / 1000 - (t || 0));
    if (d < 60) return "just now";
    if (d < 3600) return Math.floor(d / 60) + "m ago";
    if (d < 86400) return Math.floor(d / 3600) + "h ago";
    return Math.floor(d / 86400) + "d ago";
  };

  let toastTimer = null;
  function toast(msg) {
    const el = $("#toast");
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 3200);
  }

  async function api(path, opts = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...opts,
    });
    const text = await res.text();
    let data = {};
    try { data = text ? JSON.parse(text) : {}; } catch { data = { error: text }; }
    if (!res.ok) throw new Error(data.error || res.statusText);
    return data;
  }

  const post = (path, body) => api(path, { method: "POST", body: JSON.stringify(body || {}) });

  /* --------------------------------------------------------------- sidebar */
  function renderSidebar() {
    const ul = $("#seed-list");
    ul.innerHTML = "";
    for (const s of S.seeds) {
      const li = document.createElement("li");
      li.className = "seed-item" + (s.id === S.id ? " active" : "");
      li.innerHTML = `
        <span class="icon">${s.stage_icon}</span>
        <div>
          <div class="name">${esc(s.name)}</div>
          <div class="meta">${s.paused ? "paused · " : ""}${s.stage_name} · ${fmt(s.params)} params</div>
        </div>
        <span class="meta">${s.paused ? "⏸" : (s.coined || 0) + "✶"}</span>`;
      li.onclick = () => selectSeed(s.id, true);
      ul.appendChild(li);
    }
    if (!S.seeds.length) {
      ul.innerHTML = `<li class="muted small" style="padding:8px">No seeds yet. Create one.</li>`;
    }
  }

  async function loadSeeds() {
    const data = await api("/api/seeds");
    S.seeds = data.seeds || [];
    renderSidebar();
  }

  async function selectSeed(id, greet) {
    if (S.id === id && S.snap) return;
    S.id = id;
    S.chat = [];
    S.slidersTouched = false;
    closeSSE();
    openSSE();
    renderSidebar();
    const q = greet && !S.greeted[id] ? "?greet=1" : "";
    S.snap = await api(`/api/seeds/${id}/state${q}`);
    S.greeted[id] = true;
    renderAll();
    if (S.snap.greeting && !S.chat.length) {
      pushSeedMessage(S.snap.greeting, null);
    }
    if (S.view === "body") ensureBody();
  }

  /* ------------------------------------------------------------------- SSE */
  function closeSSE() {
    if (S.es) { S.es.close(); S.es = null; }
  }

  function openSSE() {
    if (!S.id) return;
    try {
      const es = new EventSource(`/api/seeds/${S.id}/events`);
      es.onmessage = (ev) => {
        let item;
        try { item = JSON.parse(ev.data); } catch { return; }
        handleEvent(item);
      };
      es.onerror = () => { /* EventSource retries on its own */ };
      S.es = es;
    } catch { /* polling fallback below */ }
  }

  function handleEvent(item) {
    const { kind, data } = item;
    if (kind === "heartbeat" || kind === "hello") return;
    if (kind === "growth" && data && data.id === S.id) {
      S.snap = { ...S.snap, ...data };
      renderGrowth();
      renderSidebarMeta();
    } else if (kind === "choice" && data) {
      if (!S.snap) return;
      S.snap.choices = (S.snap.choices || []).concat([data]).slice(-40);
      renderChoices();
    } else if (kind === "sleep" && data) {
      toast("Sleep thought: " + (data.thought || "").slice(0, 140));
      refreshState();
    } else if (kind === "stage" && data) {
      toast(`Stage change → ${data.name} at ${fmt(data.params)} params`);
      refreshState();
    } else if (kind === "creation") {
      if (S.snap) S.snap.creations = (S.snap.creations || []).concat([data]).slice(-12);
      renderGallery();
    }
  }

  async function refreshState() {
    if (!S.id) return;
    try {
      const snap = await api(`/api/seeds/${S.id}/state`);
      S.snap = snap;
      renderAll();
      await loadSeeds();
    } catch (e) { /* keep last good snapshot */ }
  }

  function renderSidebarMeta() {
    const s = S.snap;
    if (!s) return;
    $("#core-status").textContent = "alive";
    $("#rss").textContent = s.rss_kb ? (s.rss_kb / 1024).toFixed(1) + " MB" : "–";
  }

  /* ---------------------------------------------------------------- views */
  function switchView(view) {
    S.view = view;
    $$(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + view));
    if (view === "growth") { renderGrowth(); drawRadar(); }
    if (view === "chat") { renderChat(); $("#chat-input").focus(); }
    if (view === "body") ensureBody();
  }

  function renderAll() {
    renderSidebarMeta();
    renderGrowth();
    renderChat();
    if (S.view === "body") renderGallery();
  }

  /* --------------------------------------------------------------- growth */
  function renderGrowth() {
    const s = S.snap;
    if (!s) return;
    $("#stage-icon").textContent = s.stage_icon;
    $("#seed-name").textContent = s.name;
    $("#seed-sub").textContent = `${s.stage_name} · ${s.age_name || "infant"} · ${s.stage_blurb}`;
    $("#mood-chip").textContent = s.mood;
    $("#stage-blurb").textContent = s.stage_blurb;

    $("#stop-x").textContent = "0 params";
    $("#stop-xy").textContent = fmt(s.x_params) + " params";
    $("#stop-end").textContent = fmt(s.xy_params) + " params";
    $$(".stop").forEach((el) => {
      const st = Number(el.dataset.stage);
      el.classList.toggle("done", s.stage > st);
      el.classList.toggle("active", s.stage === st);
    });
    const pct = clamp((s.params / s.xy_params) * 100, 0, 100);
    $("#track-fill").style.width = pct.toFixed(1) + "%";

    if (!S.slidersTouched) {
      $("#x-slider").value = String(paramsToSlider(s.x_params));
      $("#xy-slider").value = String(paramsToSlider(s.xy_params));
    }
    $("#x-out").textContent = fmt(s.x_params);
    $("#xy-out").textContent = fmt(s.xy_params);

    const scaf = Math.round((s.scaffolding || 0) * 100);
    $("#scaf-fill").style.width = scaf + "%";
    $("#scaf-label").textContent = scaf + "%";
    $("#scaf-note").textContent =
      s.stage === 0 ? "Womb isolation: only trusted, warm material reaches the seed." :
      s.stage === 1 ? (scaf > 60 ? "Strong value hints on tricky scenarios." :
        scaf > 20 ? "Hints fading — the seed is starting to judge for itself." :
        scaf > 0 ? "Nearly unsupervised; only a whisper of scaffolding remains." :
        "Scaffolding gone. The seed's own values decide.") :
      "Filter off. The seed accepts or declines on its own judgment.";

    $("#stat-lex").textContent = s.lex_count;
    $("#stat-coined").textContent = s.coined_count;
    $("#stat-rules").textContent = s.rule_count;

    setBar("#bar-fe", s.free_energy); $("#m-fe").textContent = Number(s.free_energy).toFixed(2);
    setBar("#bar-harm", s.harmony); $("#m-harm").textContent = Number(s.harmony).toFixed(2);
    setBar("#bar-cur", s.curiosity); $("#m-cur").textContent = Number(s.curiosity).toFixed(2);
    setBar("#bar-en", s.energy); $("#m-en").textContent = Number(s.energy).toFixed(2);
    setBar("#bar-sp", s.sleep_pressure); $("#m-sp").textContent = Number(s.sleep_pressure).toFixed(2);
    setBar("#bar-params", s.params / Math.max(1, s.xy_params));
    $("#m-params").textContent = fmt(s.params);

    $("#cycle-indicator").textContent =
      s.sleep_pressure > 0.7
        ? "sleepy — consolidation near"
        : `awake · ${s.wake_cycles} wakes · ${s.sleep_cycles} sleeps`;
    const paused = !!s.paused;
    const pauseBtn = $("#pause-btn");
    if (pauseBtn) {
      pauseBtn.textContent = paused ? "Resume growth" : "Pause growth";
      pauseBtn.classList.toggle("primary", paused);
    }
    const badge = $("#growth-badge");
    if (badge) badge.classList.toggle("hidden", !paused);
    $("#dream").textContent = s.dream || s.last_thought || "";
    $("#nurture-btn").textContent = s.stage === 0 ? "Feed womb batch" : "Feed pathway batch";

    renderCortex();
    renderOrgans();
    renderChoices();
    loadLexicon();
    drawRadar();
  }

  /* --------------------------------------------------------------- cortex */
  function renderCortex() {
    const s = S.snap;
    const c = s?.cortex || {};
    const awake = !!c.awake;
    $("#cx-status").textContent = awake ? "awake" : "dormant";
    $("#cx-status").classList.toggle("ok", awake);
    $("#cx-note").textContent = awake
      ? `Attached at womb exit. ${c.clusters || 0} clusters stream from cortex.mmap.`
      : `Dormant until Womb Exit (${fmt(s?.x_params || 0)}). Only the Heart runs before that.`;
    $("#cx-clusters").textContent = c.clusters || 0;
    $("#cx-nodes").textContent = c.nodes || 0;
    $("#cx-disk").textContent = fmtBytes(c.disk_bytes || 0);
    $("#cx-learned").textContent = `${c.learned || 0} learned · ${c.pruned || 0} pruned · ${c.sleeps || 0} sleeps`;
    const cap = $("#cx-cap");
    if (cap && document.activeElement !== cap) cap.value = String(bytesToSlider(c.max_bytes || 512 * 1024 * 1024));
    $("#cx-cap-out").textContent = fmtBytes(c.max_bytes || 512 * 1024 * 1024);
    const btn = $("#cx-sleep");
    if (btn) btn.disabled = !awake;
  }

  const CX_LO = 7;              // 10 MB
  const CX_HI = Math.log10(10e9); // 10 GB
  function bytesToSlider(b) {
    b = Math.max(1e7, Number(b) || 1e7);
    return clamp(Math.round(((Math.log10(b) - CX_LO) / (CX_HI - CX_LO)) * 1000), 0, 1000);
  }
  function sliderToBytes(v) {
    return Math.round(Math.pow(10, CX_LO + (Number(v) / 1000) * (CX_HI - CX_LO)));
  }
  function fmtBytes(b) {
    b = Number(b) || 0;
    if (b >= 1e9) return (b / 1e9).toFixed(2).replace(/\.00$/, "") + " GB";
    if (b >= 1e6) return (b / 1e6).toFixed(1).replace(/\.0$/, "") + " MB";
    if (b >= 1e3) return (b / 1e3).toFixed(0) + " KB";
    return b + " B";
  }

  /* --------------------------------------------------------------- organs */
  function renderOrgans() {
    const s = S.snap;
    const o = s?.organs || {};
    const tier = o.tier || "locked";
    $("#org-tier").textContent = tier;
    $("#org-tier").classList.toggle("ok", tier !== "locked");
    $("#org-note").textContent =
      tier === "locked"
        ? "All external organs are locked during the Womb. Pure nurture."
        : tier === "sandbox"
        ? "Sandbox and read-only learning organs only. Forging is disabled until Z."
        : "Matured: the seed may author, test and register its own organs.";
    const ul = $("#org-list");
    ul.innerHTML = "";
    for (const org of o.organs || []) {
      const li = document.createElement("li");
      li.className = "org-row" + (org.enabled ? "" : " off");
      li.innerHTML = `
        <div>
          <b>${esc(org.name)}</b>
          <div class="why">${esc(org.scope)} · ${esc(org.kind)} · ${esc(org.tests || "")}</div>
        </div>
        <button class="btn ghost small" data-run="${esc(org.name)}" ${org.enabled ? "" : "disabled"}>Run</button>`;
      ul.appendChild(li);
    }
    $$("#org-list button[data-run]").forEach((b) => {
      b.onclick = () => runOrgan(b.dataset.run);
    });
    const trust = o.trust || {};
    for (const k of ["sandbox", "workspace", "external"]) {
      const el = $("#trust-" + k);
      if (el && document.activeElement !== el) el.checked = !!trust[k];
      if (el) el.disabled = tier === "locked";
    }
    $("#forge-btn").disabled = !o.forging;
    $("#forge-purpose").disabled = !o.forging;
    const z = $("#z-slider");
    if (z && document.activeElement !== z) z.value = String(paramsToSlider(o.z_params || s?.xy_params || 1e12));
    $("#z-out").textContent = fmt(o.z_params || s?.xy_params || 1e12);
  }

  async function runOrgan(name) {
    if (!S.id) return;
    const input = $("#org-input").value || "print('hello from the seed')";
    try {
      const r = await post(`/api/seeds/${S.id}/organs/run`, { name, input });
      if (r.refused) toast(`Refused: ${r.reason}`);
      else if (r.ok) toast(`Ran ${name}: ${String(r.output || "").trim().slice(0, 120)}`);
      else toast(`Organ error: ${r.error || r.reason || "unknown"}`);
      await refreshState();
    } catch (e) { toast("organ run failed: " + e.message); }
  }

  function setBar(sel, v) {
    const el = $(sel);
    if (el) el.style.width = clamp(Number(v) || 0, 0, 1) * 100 + "%";
  }

  /* Slider spans 1M .. 2T on a log scale. */
  const SLIDER_LO = 6;
  const SLIDER_HI = Math.log10(2e12);
  function paramsToSlider(p) {
    p = Math.max(1e6, Number(p) || 1e6);
    return clamp(Math.round(((Math.log10(p) - SLIDER_LO) / (SLIDER_HI - SLIDER_LO)) * 1000), 0, 1000);
  }
  function sliderToParams(v) {
    return Math.round(Math.pow(10, SLIDER_LO + (Number(v) / 1000) * (SLIDER_HI - SLIDER_LO)));
  }

  function renderChoices() {
    const ul = $("#choices");
    const list = (S.snap?.choices || []).slice(-18).reverse();
    ul.innerHTML = "";
    if (!list.length) {
      ul.innerHTML = `<li class="muted small">No autonomous decisions yet — the seed is still forming.</li>`;
      return;
    }
    for (const c of list) {
      const li = document.createElement("li");
      const mark = c.accepted ? "✓" : "✕";
      const cls = c.accepted ? "ok" : "no";
      li.innerHTML = `
        <span class="${cls}">${mark}</span>
        <span>
          <span>${esc(c.topic)}</span>
          <div class="why">${esc(c.source || "")}${c.reason ? " · " + esc(c.reason) : ""}</div>
        </span>`;
      ul.appendChild(li);
    }
  }

  let lexTimer = null;
  async function loadLexicon() {
    if (!S.id) return;
    clearTimeout(lexTimer);
    lexTimer = setTimeout(async () => {
      try {
        const data = await api(`/api/seeds/${S.id}/lexicon?limit=24`);
        const ul = $("#lexicon");
        ul.innerHTML = "";
        const items = (data.lexicon || []).slice(0, 20);
        if (!items.length) {
          ul.innerHTML = `<li class="muted small">The lexicon is still empty.</li>`;
          return;
        }
        for (const e of items) {
          const li = document.createElement("li");
          li.className = e.coined ? "coined" : "";
          li.innerHTML = `<span class="g">${esc(e.glyph)}</span>
            <span class="gloss" title="${esc(e.gloss)}">${esc(e.gloss)}</span>
            <span class="uses">${e.coined ? "invented" : e.uses + "×"}</span>`;
          ul.appendChild(li);
        }
      } catch { /* ignore */ }
    }, 120);
  }

  /* ---------------------------------------------------------------- radar */
  function drawRadar() {
    const c = $("#radar");
    if (!c) return;
    const ctx = c.getContext("2d");
    const w = c.clientWidth || 320;
    const h = 240;
    if (c.width !== w) { c.width = w; c.height = h; }
    ctx.clearRect(0, 0, w, h);
    const cx = w / 2, cy = h / 2, R = Math.min(w, h) * 0.34;
    const s = S.snap;
    const vals = (s?.values || []).map((v) => clamp(Number(v.resonance) || 0, 0, 1));
    const names = (s?.values || []).map((v) => v.name);
    const n = Math.max(5, vals.length);

    ctx.strokeStyle = "rgba(90,209,200,.16)";
    ctx.lineWidth = 1;
    for (let ring = 1; ring <= 3; ring++) {
      ctx.beginPath();
      for (let i = 0; i <= n; i++) {
        const a = -Math.PI / 2 + (i / n) * Math.PI * 2;
        const r = (R * ring) / 3;
        const x = cx + Math.cos(a) * r, y = cy + Math.sin(a) * r;
        i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      }
      ctx.stroke();
    }
    for (let i = 0; i < n; i++) {
      const a = -Math.PI / 2 + (i / n) * Math.PI * 2;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + Math.cos(a) * R, cy + Math.sin(a) * R);
      ctx.stroke();
      if (names[i]) {
        ctx.fillStyle = "rgba(127,147,168,.9)";
        ctx.font = "9px ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.fillText(names[i], cx + Math.cos(a) * (R + 22), cy + Math.sin(a) * (R + 22) + 3);
      }
    }
    if (vals.length) {
      ctx.beginPath();
      vals.forEach((v, i) => {
        const a = -Math.PI / 2 + (i / n) * Math.PI * 2;
        const r = R * (0.15 + 0.85 * v);
        const x = cx + Math.cos(a) * r, y = cy + Math.sin(a) * r;
        i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      });
      ctx.closePath();
      ctx.fillStyle = "rgba(90,209,200,.18)";
      ctx.fill();
      ctx.strokeStyle = "rgba(90,209,200,.85)";
      ctx.stroke();
    }
    // orbiting invented glyphs
    const count = Math.min(s?.coined_count || 0, 14);
    const t = Date.now() / 1400;
    for (let i = 0; i < count; i++) {
      const a = t + (i / Math.max(1, count)) * Math.PI * 2;
      const r = R * (0.55 + 0.4 * ((i % 3) / 2));
      ctx.beginPath();
      ctx.arc(cx + Math.cos(a) * r, cy + Math.sin(a) * r, 1.8, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(255,196,107,.8)";
      ctx.fill();
    }
    ctx.fillStyle = "rgba(215,230,245,.65)";
    ctx.font = "10px ui-monospace, monospace";
    ctx.textAlign = "left";
    ctx.fillText(`F ${(s?.free_energy ?? 0).toFixed(2)}  H ${(s?.harmony ?? 0).toFixed(2)}`, 8, 14);
  }
  setInterval(() => { if (S.view === "growth") drawRadar(); }, 900);

  /* ----------------------------------------------------------------- chat */
  function pushSeedMessage(text, meta) {
    S.chat.push({ role: "seed", text, meta, t: Date.now() });
    renderChat();
  }
  function pushUserMessage(text) {
    S.chat.push({ role: "user", text, meta: null, t: Date.now() });
    renderChat();
  }

  function renderChat() {
    const log = $("#chat-log");
    log.innerHTML = "";
    if (!S.chat.length) {
      const hint = document.createElement("div");
      hint.className = "muted small";
      hint.style.padding = "10px 2px";
      hint.textContent = "Your seed will speak first when it has something to say.";
      log.appendChild(hint);
    }
    for (const m of S.chat) {
      const div = document.createElement("div");
      div.className = "msg " + m.role + (m.meta && m.meta.accepted === 0 ? " declined" : "");
      const who = m.role === "seed" ? (S.snap ? S.snap.name : "seed") : "you";
      div.innerHTML = `<div class="who">${esc(who)}</div><div class="text">${esc(m.text)}</div>`;
      if (m.meta && S.showMentalese) div.appendChild(buildXray(m.meta));
      log.appendChild(div);
    }
    log.scrollTop = log.scrollHeight;
  }

  function buildXray(meta) {
    const wrap = document.createElement("div");
    wrap.className = "xray";
    const chips = (meta.trace || "").split(/\s{2,}/).filter(Boolean).map((tok) => {
      const idx = tok.indexOf("·");
      const g = idx >= 0 ? tok.slice(0, idx) : tok;
      const gloss = idx >= 0 ? tok.slice(idx + 1) : "";
      return `<span class="glyph">${esc(g)} <small>${esc(gloss)}</small></span>`;
    }).join("");
    wrap.innerHTML = `
      <h4>Mentalese thought stream</h4>
      <div class="glyphs">${chips || '<span class="muted small">silence</span>'}</div>
      <div class="metrics">
        <span>free energy <b>${Number(meta.free_energy).toFixed(2)}</b></span>
        <span>harmony <b>${Number(meta.harmony).toFixed(2)}</b></span>
        <span>liquid ticks <b>${meta.ticks}</b></span>
        <span>spikes <b>${meta.spikes}</b></span>
        <span>nearest basin <b>${esc(meta.basin || "—")}</b>${meta.basin_resonance != null ? " " + Number(meta.basin_resonance).toFixed(2) : ""}</span>
        <span>stage <b>${esc(meta.stage_name || meta.stage)}</b></span>
      </div>`;
    return wrap;
  }

  async function sendChat(text) {
    if (!text.trim() || !S.id) return;
    pushUserMessage(text);
    $("#chat-input").value = "";
    const btn = $("#chat-form button");
    btn.disabled = true;
    try {
      const r = await post(`/api/seeds/${S.id}/chat`, { text });
      pushSeedMessage(r.reply, {
        trace: r.trace, free_energy: r.free_energy, harmony: r.harmony,
        ticks: r.ticks, spikes: r.spikes, accepted: r.accepted,
        basin: r.basin, basin_resonance: r.basin_resonance,
        stage: r.stage, stage_name: r.stage === 0 ? "womb" : r.stage === 1 ? "pathway" : "graduated",
      });
      if (!r.accepted) toast("The seed declined that input on its own judgment.");
      refreshState();
    } catch (e) {
      toast("chat failed: " + e.message);
    } finally {
      btn.disabled = false;
    }
  }

  /* ----------------------------------------------------------------- body */
  async function ensureBody(force) {
    if (!S.id) return;
    if (S.bodyLoaded[S.id] && !force) return;
    try {
      const r = await post(`/api/seeds/${S.id}/body`);
      $("#body-frame").srcdoc = r.body;
      $("#toy-frame").srcdoc = r.toy;
      $("#body-mood").textContent = "mood · " + r.mood;
      S.bodyLoaded[S.id] = true;
      renderGallery();
    } catch (e) {
      toast("could not render body: " + e.message);
    }
  }

  function renderGallery() {
    const g = $("#gallery");
    const list = (S.snap?.creations || []).slice().reverse();
    g.innerHTML = "";
    if (!list.length) {
      g.innerHTML = `<div class="muted small">No creations yet.</div>`;
      return;
    }
    for (const c of list) {
      const card = document.createElement("div");
      card.className = "card";
      card.innerHTML = `<div class="kind">${esc(c.kind)}</div>
        <div>${esc(c.mood || "")}</div>
        <div class="when">${timeAgo(c.created)}</div>`;
      card.onclick = async () => {
        try {
          const res = await fetch(`/api/seeds/${S.id}/creations/${encodeURIComponent(c.file)}`);
          const html = await res.text();
          if (c.kind === "toy") $("#toy-frame").srcdoc = html;
          else $("#body-frame").srcdoc = html;
          toast("Loaded creation from " + timeAgo(c.created));
        } catch (e) { toast("load failed"); }
      };
      g.appendChild(card);
    }
  }

  /* --------------------------------------------------------------- wiring */
  function wire() {
    $("#new-seed").onclick = async () => {
      const name = prompt("Name your new seed:", "Sprout " + (S.seeds.length + 1));
      if (!name) return;
      try {
        const r = await post("/api/seeds", { name });
        await loadSeeds();
        await selectSeed(r.id, true);
      } catch (e) { toast("create failed: " + e.message); }
    };

    $$("#tabs button").forEach((b) => { b.onclick = () => switchView(b.dataset.view); });

    $("#chat-form").onsubmit = (e) => {
      e.preventDefault();
      sendChat($("#chat-input").value);
    };
    $("#show-mentalese").onchange = (e) => {
      S.showMentalese = e.target.checked;
      renderChat();
    };
    $("#greet-btn").onclick = async () => {
      if (!S.id) return;
      try {
        const r = await post(`/api/seeds/${S.id}/greet`);
        pushSeedMessage(r.reply, {
          trace: r.trace, free_energy: r.free_energy, harmony: r.harmony,
          ticks: r.ticks, spikes: r.spikes, accepted: 1, stage: r.stage,
          basin: r.basin, basin_resonance: r.basin_resonance,
          stage_name: r.stage === 0 ? "womb" : r.stage === 1 ? "pathway" : "graduated",
        });
      } catch (e) { toast("greet failed"); }
    };

    $("#sleep-btn").onclick = async () => {
      if (!S.id) return;
      const btn = $("#sleep-btn");
      btn.disabled = true;
      try {
        const r = await post(`/api/seeds/${S.id}/sleep`);
        toast("Sleep: " + (r.reply || "").slice(0, 150));
        await refreshState();
      } catch (e) { toast("sleep failed: " + e.message); }
      btn.disabled = false;
    };

    $("#pause-btn").onclick = async () => {
      if (!S.id) return;
      const paused = !!S.snap?.paused;
      try {
        await post(`/api/seeds/${S.id}/${paused ? "resume" : "pause"}`);
        toast(paused ? "Growth resumed" : "Growth paused — chat still works");
        await refreshState();
        await loadSeeds();
      } catch (e) { toast("pause failed: " + e.message); }
    };

    $("#nurture-btn").onclick = async () => {
      if (!S.id) return;
      try {
        const source = S.snap?.stage === 0 ? "womb" : "pathway";
        const r = await post(`/api/seeds/${S.id}/nurture`, { source, docs: 6 });
        toast(`Fed ${r.fed} docs (${r.blocked} blocked, ${r.declined} declined)`);
        await refreshState();
      } catch (e) { toast("nurture failed: " + e.message); }
    };

    $("#regen-btn").onclick = () => ensureBody(true);

    const commitCortexCap = debounce(async () => {
      if (!S.id) return;
      try {
        await post(`/api/seeds/${S.id}/cortexcap`, { max_bytes: sliderToBytes($("#cx-cap").value) });
        toast("Cortex cap: " + fmtBytes(sliderToBytes($("#cx-cap").value)));
        await refreshState();
      } catch (e) { toast("cortex cap failed: " + e.message); }
    }, 450);
    $("#cx-cap").oninput = () => { $("#cx-cap-out").textContent = fmtBytes(sliderToBytes($("#cx-cap").value)); };
    $("#cx-cap").onchange = commitCortexCap;

    $("#cx-sleep").onclick = async () => {
      if (!S.id) return;
      try {
        await post(`/api/seeds/${S.id}/sleep`);
        toast("Cortex consolidated");
        await refreshState();
      } catch (e) { toast("cortex sleep failed: " + e.message); }
    };

    const commitZ = debounce(async () => {
      if (!S.id) return;
      try {
        await post(`/api/seeds/${S.id}/config`, { z_params: sliderToParams($("#z-slider").value) });
        await refreshState();
        toast("Maturity lock Z: " + fmt(sliderToParams($("#z-slider").value)));
      } catch (e) { toast("Z update failed: " + e.message); }
    }, 450);
    $("#z-slider").oninput = () => { $("#z-out").textContent = fmt(sliderToParams($("#z-slider").value)); };
    $("#z-slider").onchange = commitZ;

    ["sandbox", "workspace", "external"].forEach((scope) => {
      $("#trust-" + scope).onchange = async (e) => {
        if (!S.id) return;
        try {
          await post(`/api/seeds/${S.id}/organs/trust`, { [scope]: e.target.checked });
          await refreshState();
        } catch (err) { toast("trust update failed: " + err.message); }
      };
    });

    $("#forge-btn").onclick = async () => {
      if (!S.id) return;
      const purpose = $("#forge-purpose").value.trim();
      if (!purpose) { toast("Give the organ a purpose first"); return; }
      $("#forge-btn").disabled = true;
      try {
        const r = await post(`/api/seeds/${S.id}/organs/forge`, { purpose });
        if (r.ok) toast(`Forged ${r.organ.name} — tests ${r.tests}`);
        else toast(r.reason || r.error || "forge refused");
        $("#forge-purpose").value = "";
        await refreshState();
      } catch (e) { toast("forge failed: " + e.message); }
      $("#forge-btn").disabled = false;
    };

    const commitSliders = debounce(async () => {
      if (!S.id) return;
      let x = sliderToParams($("#x-slider").value);
      let xy = sliderToParams($("#xy-slider").value);
      if (xy <= x) { xy = Math.round(x * 1.5); }
      try {
        await post(`/api/seeds/${S.id}/config`, { x_params: x, xy_params: xy });
        S.slidersTouched = false;
        await refreshState();
        toast(`Thresholds: womb exit ${fmt(x)}, graduation ${fmt(xy)}`);
      } catch (e) { toast("config failed: " + e.message); }
    }, 450);

    ["#x-slider", "#xy-slider"].forEach((sel) => {
      const el = $(sel);
      el.oninput = () => {
        S.slidersTouched = true;
        if (sel === "#x-slider") $("#x-out").textContent = fmt(sliderToParams(el.value));
        else $("#xy-out").textContent = fmt(sliderToParams(el.value));
      };
      el.onchange = commitSliders;
    });

    $("#menu-btn").onclick = (e) => {
      e.stopPropagation();
      $("#menu").classList.toggle("hidden");
    };
    document.addEventListener("click", () => $("#menu").classList.add("hidden"));
    $$("#menu button").forEach((b) => {
      b.onclick = async () => {
        $("#menu").classList.add("hidden");
        const act = b.dataset.act;
        if (!S.id) return;
        if (act === "rename") {
          const name = prompt("Rename seed:", S.snap?.name || "");
          if (!name) return;
          await post(`/api/seeds/${S.id}/rename`, { name });
          await loadSeeds();
          await refreshState();
        } else if (act === "export") {
          window.location = `/api/seeds/${S.id}/export`;
        } else if (act === "sleep") {
          $("#sleep-btn").click();
        } else if (act === "delete") {
          if (!confirm("Delete this seed and its memory forever?")) return;
          await api(`/api/seeds/${S.id}`, { method: "DELETE" });
          S.id = null; S.snap = null; S.chat = []; S.es?.close();
          await loadSeeds();
          if (S.seeds.length) await selectSeed(S.seeds[0].id, true);
        }
      };
    });
  }

  function debounce(fn, ms) {
    let t = null;
    return (...args) => {
      clearTimeout(t);
      t = setTimeout(() => fn(...args), ms);
    };
  }

  /* ----------------------------------------------------------------- boot */
  async function boot() {
    wire();
    try {
      const health = await api("/api/health");
      $("#core-status").textContent = health.core_built ? "built" : "missing";
    } catch { /* ignore */ }
    await loadSeeds();
    if (S.seeds.length) await selectSeed(S.seeds[0].id, true);
    S.poll = setInterval(() => {
      if (document.hidden) return;
      refreshState().catch(() => {});
    }, 6000);
    setInterval(() => {
      if (document.hidden) return;
      loadSeeds().catch(() => {});
    }, 15000);
  }

  boot();
})();
