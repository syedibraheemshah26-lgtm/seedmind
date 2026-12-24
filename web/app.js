/* SeedMind dashboard — vanilla JS, no dependencies. */
(() => {
  "use strict";

  const STAGE_NAME = ["womb", "child", "academy", "graduated"];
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
    micStream: null,
    micNode: null,
    audioCtx: null,
    micBuf: null,
    camStream: null,
    camTimer: null,
    prevLum: null,
    voiceOn: false,
    hearing: null,
    choiceLimit: 8,
    lexLimit: 20,
    region: null,
    seen: new Map(),
    train: { i: 0, data: null },
    refreshing: false,
    chatBusy: false,
  };

  /* ---------------------------------------------------------------- utils */
  const fmt = (n) => {
    n = Number(n) || 0;
    if (n >= 1e15) return (n / 1e15).toFixed(2).replace(/\.00$/, "") + "Q";
    if (n >= 1e12) return (n / 1e12).toFixed(2).replace(/\.00$/, "") + "T";
    if (n >= 1e9) return (n / 1e9).toFixed(2).replace(/\.00$/, "") + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(2).replace(/\.00$/, "") + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(1).replace(/\.0$/, "") + "k";
    return String(n);
  };

  /* Thresholds are typed as well as dragged: 50B, 1T, 100T, 1Q or raw digits. */
  const COUNT_UNITS = { k: 1e3, m: 1e6, b: 1e9, t: 1e12, q: 1e15 };
  const ARC_MIN = 1e6;
  const ARC_MAX = 1e16;
  function parseCount(v) {
    if (typeof v === "number") return v;
    const text = String(v || "").trim().toLowerCase().replace(/[,_ ]/g, "");
    const m = text.match(/^([0-9]*\.?[0-9]+)([kmbtq]?)$/);
    if (!m) return NaN;
    return Math.round(parseFloat(m[1]) * (COUNT_UNITS[m[2]] || 1));
  }
  function fmtHorizon(p) {
    p = Math.max(0, Number(p) || 0);
    for (const [v, u] of [[1e15, "Q"], [1e12, "T"], [1e9, "B"], [1e6, "M"]]) {
      if (p >= v) {
        const n = p / v;
        return (n >= 100 ? n.toFixed(0) : n >= 10 ? n.toFixed(1) : n.toFixed(2))
          .replace(/\.0+$/, "") + u;
      }
    }
    return String(Math.round(p));
  }
  function setNum(sel, p) {
    const el = $(sel);
    if (el && document.activeElement !== el) el.value = fmtHorizon(p);
  }

  /* Heavy panels are rebuilt only when their own data changed. A half-second
   * SSE tick must never re-create hundreds of nodes on a weak laptop. */
  function changed(key, value) {
    const fp = typeof value === "string" ? value : JSON.stringify(value);
    if (S.seen.get(key) === fp) return false;
    S.seen.set(key, fp);
    return true;
  }
  function forget(key) { S.seen.delete(key); }

  /* The milestones are absolute; the arc is whatever the user chose. Forging
     is not on the row because it is never locked. */
  function renderMilestones(s) {
    const p = Number(s?.params) || 0;
    const rows = [
      ["#ms-cortex", 50e9, "cortex"],
      ["#ms-speech", 250e9, "fluent speech"],
      ["#ms-web", 5e12, "supervised web"],
      ["#ms-grad", Number(s?.xy_params) || 15e12, "feed taper"],
    ];
    for (const [sel, value] of rows) {
      const el = $(sel);
      if (!el || !value) continue;
      el.textContent = fmtHorizon(value);
      el.parentElement?.classList.toggle("reached", p >= Number(value));
    }
  }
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

  /* ------------------------------------------------------------ portability */
  function exportSeed() {
    if (!S.id) return;
    const a = document.createElement("a");
    a.href = `/api/seeds/${S.id}/export`;
    a.rel = "noopener";
    document.body.appendChild(a);
    a.click();
    a.remove();
    toast("Packing this seed — brain, cortex, lexicon, bond, creations…");
  }

  function bondLine(bond) {
    const b = bond || {};
    const warmth = Math.round((b.warmth ?? 0) * 100);
    const trust = Math.round((b.trust ?? 0) * 100);
    const call = (b.callsign || "").trim();
    return `${call ? call + " · " : ""}bond ${warmth}% warm, ${trust}% trust`;
  }

  let bannerTimer = null;
  function showImportBanner(seed) {
    const el = $("#import-banner");
    if (!el) return;
    el.innerHTML = `
      <div class="ib-title">Restored <b>${esc(seed.name || "seed")}</b></div>
      <div class="ib-sub">${fmtHorizon(seed.weights_speaking || 0)} speak · ${esc(bondLine(seed.bond))}
        · ${seed.cortex?.awake ? "cortex attached" : "cortex still asleep"}</div>`;
    el.classList.remove("hidden");
    clearTimeout(bannerTimer);
    bannerTimer = setTimeout(() => el.classList.add("hidden"), 9000);
  }

  async function importSeed(file) {
    if (!file) return;
    const btn = $("#import-seed");
    btn.disabled = true;
    btn.textContent = "⬆ Importing…";
    try {
      const res = await fetch("/api/seeds/import", {
        method: "POST",
        headers: { "Content-Type": "application/zip" },
        body: file,
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || res.statusText);
      const seed = data.seed || {};
      await loadSeeds();
      await selectSeed(seed.id, false);
      showImportBanner(seed);
      toast(`Imported ${seed.name || "seed"} — it is awake on this device.`);
    } catch (e) {
      toast("import failed: " + e.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "⬆ Import .zip";
      $("#import-file").value = "";
    }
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
          <div class="meta">${s.paused ? "paused · " : ""}${s.stage_name} · ${fmtHorizon(s.weights_speaking)} speak</div>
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
    S.selected = data.selected || "";
    renderSidebar();
  }

  async function selectSeed(id, greet) {
    if (S.id === id && S.snap) return;
    stopSenses();
    S.id = id;
    S.selected = id;
    post(`/api/seeds/${id}/select`, {}).catch(() => {});
    S.chat = [];
    S.slidersTouched = false;
    S.seen.clear();
    S.choiceLimit = 8;
    S.lexLimit = 20;
    closeSSE();
    openSSE();
    renderSidebar();
    const wantsGreet = !!greet && !S.greeted[id];
    S.snap = await api(`/api/seeds/${id}/state`);
    S.greeted[id] = true;
    renderAll();
    if (wantsGreet) {
      /* Greeting is a real decode; never hold the first paint behind it. */
      post(`/api/seeds/${id}/greet`).then((r) => {
        if (S.id !== id || !r || !r.reply || S.chat.length) return;
        pushSeedMessage(r.reply, r.invention ? { invention: r.invention } : null);
      }).catch(() => {});
    }
    // Moments it started on its own belong in the log when you come back.
    const pastEnt = S.snap.entity || {};
    for (const m of (pastEnt.outbox || []).slice(-2)) {
      if (m.text) S.chat.push({ role: "seed", text: m.text, t: (m.t || 0) * 1000,
        meta: { proactive: true, mood: m.mood, reason: m.source } });
    }
    if ((pastEnt.outbox || []).length) renderChat();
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
    } else if (kind === "chat" && data) {
      applyChatReply(data.rid || "", data);
    } else if (kind === "report" && data) {
      if (S.snap) {
        const tr = { ...(S.snap.training_report || {}) };
        tr.enabled = true;
        tr.every = Number(data.every || tr.every || 4);
        if (data.phase === "start") {
          tr.running = true; tr.phase = "start"; tr.beat = Number(data.beat);
        } else if (data.phase === "done" || data.phase === "failed") {
          tr.running = false; tr.phase = ""; tr.last_beat = Number(data.beat);
        } else {
          tr.running = true; tr.phase = data.phase; tr.beat = Number(data.beat);
        }
        S.snap.training_report = tr;
        renderTrainStatus();
        if (data.phase === "done" && S.view === "train") loadTraining(true).catch(() => {});
      }
    } else if (kind === "entity" && data) {
      // The self spoke first, or changed its mind. It belongs in the same
      // conversation as everything else: one life, not a separate feed.
      if (data.event === "reach_out" && data.text) {
        pushSeedMessage(data.text, {
          proactive: true, mood: data.mood, lesion: data.lesion,
          lesion_note: data.lesion_note, reason: data.reason, goal: data.goal,
        });
      }
      refreshState();
    } else if (kind === "choice" && data) {
      if (!S.snap) return;
      S.snap.choices = (S.snap.choices || []).concat([data]).slice(-40);
      renderChoices();
    } else if (kind === "sleep" && data) {
      // A digest runs several nights back to back; the badge says so, so only
      // an ordinary night gets its own toast.
      if (!data.quiet) toast("Sleep thought: " + (data.thought || "").slice(0, 140));
      refreshState();
    } else if (kind === "sleeping" && data) {
      const p = Number(data.passes || 0);
      const g = Number(data.gap_ms || 0);
      toast(`Night ${data.blocks || 2} blocks · ${p} passes${g ? ` · ${g.toFixed(0)} ms reflection gap` : ""}`);
      refreshState();
    } else if (kind === "stage" && data) {
      toast(`Stage change → ${data.name || "stage " + data.stage} at ${fmt(data.params)} development`);
      refreshState();
    } else if (kind === "workspace" && data) {
      toast(`Workspace ${fmt(data.ram_mb)} MB · ${data.workspace?.super_k || 8} hypotheses/step`);
      refreshState();
    } else if (kind === "invention" && data) {
      toast("It invented: " + (data.title || "something new"));
      refreshState();
    } else if (kind === "hearing" && data) {
      S.hearing = data;
      renderSenses();
    } else if (kind === "visitor" && data) {
      toast(data.stranger ? "An unrecognised visitor is in view — staying quiet." : "Visitor noted.");
      refreshState();
    } else if (kind === "social" && data) {
      if (S.snap) S.snap.social = data;
      renderSenses();
    } else if (kind === "sensors" && data) {
      if (S.snap) S.snap.sensors = data;
      renderSenses();
    } else if (kind === "digest" && data) {
      if (S.snap) {
        const d = { ...(S.snap.digest || {}) };
        if (data.phase === "start") { d.digesting = true; d.rounds = 0; }
        if (data.phase === "round") { d.digesting = true; d.rounds = Number(data.round || 0); }
        if (data.phase === "held") { d.held = Number(data.held || 0); }
        if (data.phase === "done") {
          d.digesting = false; d.held = 0;
          d.last = data;
          d.count = Number(d.count || 0) + 1;
        }
        S.snap.digest = d;
        renderDigest(S.snap);
      }
    } else if (kind === "desk" || kind === "device") {
      refreshState();
    } else if (kind === "tutor" && data) {
      // The exchange belongs in the conversation: the tutor asked, the seed
      // answered, and the pair was filed into the dialogue trunk.
      if (S.snap && S.snap.tutor) S.snap.tutor.last = data;
      renderTutor(S.snap && S.snap.tutor);
      if (data.text) S.chat.push({ role: "tutor", text: data.text, meta: null, t: Date.now() });
      if (data.reply) pushSeedMessage(data.reply, null);
      else renderChat();
    } else if (kind === "creation") {
      if (S.snap) S.snap.creations = (S.snap.creations || []).concat([data]).slice(-12);
      renderGallery();
    }
  }

  async function refreshState() {
    if (!S.id || S.refreshing) return;
    const id = S.id;
    S.refreshing = true;
    try {
      const snap = await api(`/api/seeds/${id}/state`);
      if (S.id !== id) return;
      S.snap = snap;
      renderAll();
      await loadSeeds();
    } catch (e) { /* keep last good snapshot */ }
    finally { S.refreshing = false; }
  }

  function renderSidebarMeta() {
    const s = S.snap;
    if (!s) return;
    $("#core-status").textContent = "alive";
    $("#rss").textContent = s.rss_kb ? (s.rss_kb / 1024).toFixed(1) + " MB" : "–";
  }

  /* ------------------------------------------------------------- controls
   * Below 768px the sidebar is a slide-down drawer behind one button; the
   * markup is the same one the desktop grid uses, so nothing else moves. */
  function setDrawer(open) {
    const bar = $("#sidebar");
    const back = $("#sidebar-backdrop");
    const btn = $("#controls-btn");
    if (!bar) return;
    bar.classList.toggle("open", !!open);
    if (back) back.hidden = !open;
    if (btn) btn.setAttribute("aria-expanded", open ? "true" : "false");
  }

  function drawerOpen() {
    return !!$("#sidebar")?.classList.contains("open");
  }

  /* ---------------------------------------------------------------- views */
  function switchView(view) {
    S.view = view;
    setDrawer(false);
    $$(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + view));
    if (view === "growth") { renderGrowth(); drawRadar(); }
    if (view === "train") loadTraining(true);
    if (view === "chat") { renderChat(); $("#chat-input").focus(); }
    if (view === "body") ensureBody();
  }

  function renderAll() {
    renderSidebarMeta();
    renderGrowth();
    renderTrainStatus();
    renderChat();
    const snap = S.snap || {};
    if (snap.tutor) {
      renderTutor(snap.tutor);
      if (snap.tutor.pool) renderPool(snap.tutor.pool);
    }
    if (S.view === "body") renderGallery();
  }

  /* ------------------------------------------------------------ cognition
   * The five systems underneath the liquid mind, read straight from the
   * engine. Every number here was measured, none is a placeholder. */
  function renderCognition(s) {
    const c = s.cognition || {};
    const cb = c.cerebellum || {};
    const set = (sel, v) => { const el = $(sel); if (el) el.textContent = v; };
    set("#cb-err", cb.preds ? Number(cb.err_ema).toFixed(3) : "learning…");
    set("#cb-best", cb.preds ? Number(cb.best_err).toFixed(3) : "—");
    set("#cb-organ", cb.organs ? Number(cb.organ_err).toFixed(3) : "no actions yet");
    set("#cb-fixes", `${cb.fixes || 0} / ${cb.preds || 0}`);

    const b = c.binding || {};
    set("#bind-edges", b.edges || 0);
    set("#bind-strong", b.strong || 0);
    const top = $("#bind-top");
    if (top) {
      const rows = (b.top || []).map((e) =>
        `<li><span class="glyph">${esc(e.glyph || "·")}</span> ${esc(e.word || "")}
         <small>${esc(e.kind)} · ${Number(e.strength).toFixed(2)}${e.tag ? " · " + esc(e.tag) : ""}</small></li>`);
      top.innerHTML = rows.join("") ||
        `<li class="muted small">No fused senses yet — it binds what it sees and hears to what it can say, from 50B.</li>`;
    }

    const wm = c.working_memory || {};
    set("#wm-depth", `${wm.depth || 0} / ${wm.capacity || 0}`);
    set("#wm-delta", wm.depth ? (wm.delta > 0 ? "+" : "") + Number(wm.delta).toFixed(3) : "—");
    const chain = $("#wm-chain");
    if (chain) {
      const rows = (wm.chain || []).map((w, i) =>
        `<li><b>${i}</b> <span class="glyph">${esc(w.glyph || "?")}</span> ${esc(w.gloss || "")}
         <small>F ${Number(w.fe).toFixed(2)}${i ? " · Δ " + Number(w.delta).toFixed(3) : ""}</small></li>`);
      chain.innerHTML = rows.join("") ||
        `<li class="muted small">Silent until it has concepts to walk through.</li>`;
    }

    const it = c.intentions || {};
    set("#int-open", it.open || 0);
    set("#int-resolved", it.resolved || 0);
    const ilist = $("#int-list");
    if (ilist) {
      const rows = (it.list || []).map((q) =>
        `<li><span class="glyph">${esc(q.glyph || "?")}</span> ${esc(q.gloss || "")}
         <small>${q.resolved ? "answered" : "open"} · ${q.age_sleeps || 0} nights · FE ${Number(q.origin_fe).toFixed(2)}→${Number(q.best_fe).toFixed(2)}</small></li>`);
      ilist.innerHTML = rows.join("") ||
        `<li class="muted small">No open questions yet — it starts carrying them in the academy (1T).</li>`;
    }

    const sk = c.skills || {};
    set("#sk-count", sk.skills || 0);
    set("#sk-reinf", sk.skills ? Number(sk.reinf).toFixed(3) : "—");
    set("#sk-steps", sk.steps ? `${sk.steps} steps · ${sk.uses} uses` : "—");
  }

  /* ------------------------------------------------------------ the life
   * The hero is the one place the whole mind is shown as a living thing: its
   * pulse (drawn from the numbers it is actually holding), the weights it
   * speaks with, the loss falling, and the curve of both. */
  let ORB = { phase: 0, raf: 0, energy: 0.5, asleep: false };

  function renderLife(s) {
    if (!s) return;
    const sp = s.speaking || {};
    const ws = Number(s.weights_speaking || sp.params || 0);
    const set = (sel, v) => { const el = $(sel); if (el) el.textContent = v; };
    const loss = Number(sp.loss || 0);
    const tokens = Number(sp.tokens || 0);
    const u = s.unseen || null;
    set("#hero-weights", fmt(ws));
    set("#hero-loss", loss > 0 ? loss.toFixed(2) : "—");
    set("#hero-arch", sp.arch ? `${sp.arch} · ${sp.window || 0}` : "—");
    set("#hero-tokens", fmt(tokens));
    set("#hero-passes", fmt(Number((s.stream && s.stream.passes) || 0)));
    set("#hero-unseen", u && u.count ? `${u.good || 0}/${u.count} useful` : (sp.ready ? "ready" : "learning"));
    const line = $("#hero-line");
    if (line) {
      const bits = [];
      bits.push(s.stage_name || "womb");
      if (ws) bits.push(`${fmt(ws)} speaking params`);
      if (loss > 0) bits.push(`loss ${loss.toFixed(2)}`);
      line.textContent = bits.join(" · ");
    }
    const sub = $("#hero-sub");
    if (sub) {
      const grown = Number(sp.growth || 0);
      const growLine = grown ? `${grown} growth step${grown === 1 ? "" : "s"} taken, keeping what it learned.` : "Every word is learned from text it actually read.";
      sub.textContent = s.sleeping
        ? `Asleep — sorting what it read. ${growLine}`
        : (s.dream ? `${s.dream} ` : "") + growLine;
    }
    ORB.energy = clamp(Number(s.energy != null ? s.energy : 0.5) + 0.4 * (1 - clamp(Number(s.free_energy != null ? s.free_energy : 0.5), 0, 1)), 0.1, 1.4);
    ORB.asleep = !!s.sleeping;
    const hist = Array.isArray(s.learning) ? s.learning : [];
    drawCurve($("#hero-curve"), hist, { light: true });
    drawCurve($("#curve-canvas"), hist, { light: false });
    set("#grow-weights", fmt(ws));
    set("#grow-tokens", fmt(tokens));
    set("#grow-vocab", fmt(sp.vocab || 0));
    set("#grow-window", sp.window || 0);
    set("#grow-growth", sp.growth || 0);
    set("#grow-passes", fmt(Number((s.stream && s.stream.passes) || 0)));
    set("#grow-loss", loss > 0 ? loss.toFixed(2) : "—");
    const chip = $("#curve-chip");
    if (chip) {
      chip.textContent = sp.growth ? `${sp.growth} growth` : (hist.length > 1 ? "learning" : "starting");
      chip.classList.toggle("ok", !!sp.growth);
    }
    const note = $("#curve-note");
    if (note) {
      note.textContent = hist.length > 1
        ? `${hist.length} points · loss ${Number(hist[0].loss || 0).toFixed(2)} → ${Number(hist[hist.length - 1].loss || 0).toFixed(2)} nats · `
          + `params ${fmt(hist[0].params || 0)} → ${fmt(hist[hist.length - 1].params || 0)} · `
          + `tokens ${fmt(hist[hist.length - 1].tokens || 0)}. Params are learned weights; an epoch is one full pass over the lessons. The line is the speaking region's own error; the bars are its real params.`
        : "As it reads and talks, its next-word loss falls and its speaking params grow. Params are learned weights, not a clock; an epoch is one full pass over the lessons. The line appears after the first few passages.";
    }
    const list = $("#unseen-history");
    if (list) {
      const rows = (s.unseen_history || []).slice(-6).reverse();
      list.innerHTML = rows.length ? rows.map((r) => {
        const when = timeAgo(r.at);
        return `<li><span>${esc(when)}</span><b>${fmt(r.good || 0)}/${fmt(r.count || 0)} useful</b>`
          + `<em>clean ${fmt(r.clean || 0)} · topic ${fmt(r.on_topic || 0)}`
          + `${r.held_out_loss != null ? ` · loss ${Number(r.held_out_loss).toFixed(2)}` : ""}</em></li>`;
      }).join("") : `<li class="muted small">No unseen run yet. The scoreboard asks prompts the seed was never taught.</li>`;
    }
  }

  /* Draw the learning curve: loss (the line, left scale) and speaking
   * weights (the soft bars, right scale). When the model grows, the bars step
   * up and the line keeps going — that is the whole point of the picture. */
  function drawCurve(canvas, hist, opts) {
    if (!canvas) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(160, rect.width || canvas.clientWidth || 360);
    const cssH = Math.max(60, opts && opts.light ? 96 : 190);
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    const light = !!(opts && opts.light);
    const pad = light ? 6 : 14;
    const w = cssW - pad * 2, h = cssH - pad * 2;
    const pts = (hist || []).filter((p) => p && (Number(p.loss) > 0 || Number(p.params) > 0));
    if (pts.length < 2) {
      ctx.strokeStyle = light ? "rgba(139,152,168,.25)" : "rgba(139,152,168,.22)";
      ctx.setLineDash([4, 5]);
      ctx.beginPath();
      ctx.moveTo(pad, pad + h);
      ctx.lineTo(pad + w, pad + h);
      ctx.stroke();
      ctx.setLineDash([]);
      return;
    }
    const maxParams = Math.max(...pts.map((p) => Number(p.params) || 0), 1);
    const losses = pts.map((p) => Number(p.loss) || 0).filter((v) => v > 0);
    const minLoss = losses.length ? Math.max(0, Math.min(...losses) - 0.15) : 0;
    const maxLoss = losses.length ? Math.max(...losses) + 0.15 : 1;
    ctx.strokeStyle = light ? "rgba(255,255,255,.06)" : "rgba(255,255,255,.055)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 3; i++) {
      const y = pad + (h * i) / 3;
      ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(pad + w, y); ctx.stroke();
    }
    const barW = Math.max(2, w / pts.length - 1);
    for (let i = 0; i < pts.length; i++) {
      const v = (Number(pts[i].params) || 0) / maxParams;
      const bh = Math.max(1, v * h * 0.45);
      const x = pad + (w * i) / (pts.length - 1) - barW / 2;
      ctx.fillStyle = light ? "rgba(88,166,255,.16)" : "rgba(88,166,255,.14)";
      ctx.fillRect(x, pad + h - bh, barW, bh);
    }
    const grad = ctx.createLinearGradient(pad, 0, pad + w, 0);
    grad.addColorStop(0, "#58a6ff");
    grad.addColorStop(0.55, "#39d0a8");
    grad.addColorStop(1, "#7ee787");
    ctx.strokeStyle = grad;
    ctx.lineWidth = light ? 2 : 2.4;
    ctx.lineJoin = "round";
    ctx.beginPath();
    let started = false;
    const total = pts.length - 1 || 1;
    for (let i = 0; i < pts.length; i++) {
      const l = Number(pts[i].loss) || 0;
      if (l <= 0) { started = false; continue; }
      const x = pad + (w * i) / total;
      const y = pad + h - ((l - minLoss) / Math.max(0.2, maxLoss - minLoss)) * h;
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    }
    ctx.stroke();
    const last = pts[pts.length - 1];
    const lastLoss = Number(last.loss) || 0;
    if (lastLoss > 0) {
      const x = pad + w;
      const y = pad + h - ((lastLoss - minLoss) / Math.max(0.2, maxLoss - minLoss)) * h;
      ctx.fillStyle = "#7ee787";
      ctx.beginPath(); ctx.arc(x, y, light ? 3 : 4, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "rgba(126,231,135,.18)";
      ctx.beginPath(); ctx.arc(x, y, light ? 7 : 9, 0, Math.PI * 2); ctx.fill();
    }
  }

  /* The living orb: a soft pulsing seed whose size and colour follow the
   * energy and rest the engine reports. It is pure decoration over real
   * numbers — it never draws anything the mind did not measure. */
  function drawOrb(nowMs) {
    const canvas = $("#life-orb");
    if (!canvas) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const size = 112;
    if (canvas.width !== size * dpr) { canvas.width = size * dpr; canvas.height = size * dpr; }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size, size);
    const t = nowMs / 1000;
    const sleep = ORB.asleep ? 0.35 : 1;
    const breath = 0.5 + 0.5 * Math.sin(t * (ORB.asleep ? 0.9 : 1.7));
    const e = clamp(ORB.energy, 0.2, 1.3);
    const cx = size / 2, cy = size / 2;
    const glow = ctx.createRadialGradient(cx, cy, 2, cx, cy, 52);
    const hue = ORB.asleep ? "124, 92, 255" : "57, 208, 168";
    glow.addColorStop(0, `rgba(${hue}, ${0.55 * e * sleep})`);
    glow.addColorStop(0.55, `rgba(${hue}, ${0.12 * e * sleep})`);
    glow.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = glow;
    ctx.beginPath(); ctx.arc(cx, cy, 52, 0, Math.PI * 2); ctx.fill();
    const r = 20 + breath * 5 * e * sleep;
    const core = ctx.createRadialGradient(cx - 6, cy - 7, 2, cx, cy, r);
    core.addColorStop(0, "#d9ffe9");
    core.addColorStop(0.45, ORB.asleep ? "#7c5cff" : "#39d0a8");
    core.addColorStop(1, ORB.asleep ? "#2b1d6b" : "#0f4d43");
    ctx.fillStyle = core;
    ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.fill();
    for (let i = 0; i < 3; i++) {
      const p = (t * 0.35 + i / 3) % 1;
      ctx.strokeStyle = `rgba(${hue}, ${(1 - p) * 0.35 * sleep})`;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(cx, cy, 24 + p * 28, 0, Math.PI * 2);
      ctx.stroke();
    }
  }

  function orbLoop(ms) {
    drawOrb(ms);
    if (!document.hidden) ORB.raf = requestAnimationFrame(orbLoop);
  }

  /* --------------------------------------------------------------- growth */
  function renderGrowth() {
    const s = S.snap;
    if (!s) return;
    $("#stage-icon").textContent = s.stage_icon;
    $("#seed-name").textContent = s.name;
    $("#seed-sub").textContent =
      `${s.stage_name} · ${s.age_name || "infant"} · ${s.stage_blurb}` +
      (s.bond && s.bond.callsign ? ` · with ${s.bond.callsign}` : "");
    { const mc = $("#mood-chip"); if (mc) mc.textContent = s.mood; }
    renderLife(s);
    const mparams = $("#seed-params");
    if (mparams) {
      // `params` is the stage clock that paces the womb/child/academy arc;
      // the numbers the model actually holds are the speaking/study weights,
      // so those are what the header shows.
      const ws = Number(s.weights_speaking || 0);
      // Only the speaking region is shown: it is the one that talks and
      // keeps learning after talk. The old study mirror is frozen (it was a
      // silent region that never fed replies), so a second counter would
      // only look stuck.
      mparams.textContent = `${fmt(ws)} speak`;
      mparams.title = `learned weights in the speaking region: ${ws}. ` +
        `The silent study mirror is retired and frozen. ` +
        `Stage clock (development counter): ${s.params} — paces the stage arc, not model size.`;
    }
    $("#stage-blurb").textContent = s.stage_blurb;

    $("#stop-x").textContent = "0 params";
    $("#stop-y").textContent = fmt(s.x_params) + " params";
    $("#stop-xy").textContent = fmt(s.y_params) + " params";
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
      $("#y-slider").value = String(paramsToSlider(s.y_params || s.x_params));
      $("#xy-slider").value = String(paramsToSlider(s.xy_params));
    }
    setNum("#x-num", s.x_params);
    setNum("#y-num", s.y_params || s.x_params);
    setNum("#xy-num", s.xy_params);
    renderMilestones(s);

    if (s.pace != null && document.activeElement !== $("#pace-slider")) {
      $("#pace-slider").value = String(paceToSlider(s.pace));
      $("#pace-out").textContent = fmtPace(s.pace);
    }

    const st = s.stream || {};
    const chip = $("#stream-chip");
    if (chip) {
      const q = st.queue_total || 0;
      chip.textContent = q ? `${fmt(q)} waiting` : "open";
      chip.classList.toggle("ok", !!st.online);
    }
    const streamNote = $("#stream-note");
    if (streamNote) {
      streamNote.textContent =
        `${fmt(st.docs_in || 0)} documents in · ${fmt(st.docs_deduped || 0)} repeats dropped` +
        ` · ${fmt(st.urls_seen || 0)} pages read once` +
        ` · ${fmt(st.tokens_in || 0)} tokens (${Number(st.tokens_per_sec || 0).toFixed(1)}/s)` +
        ` · fed ${fmt(st.fed_total || 0)} · declined ${fmt(st.declined_total || 0)}`;
    }

    renderGate(s);
    renderUnseen(s);
    renderDrip(s);
    renderUpbringing(s);
    renderDigest(s);
    renderDesk(s);
    renderRam(s);
    renderWeb(s);
    renderTree(s.tree);
    renderEye();

    $("#stat-lex").textContent = s.lex_count;
    $("#stat-coined").textContent = s.coined_count;
    $("#stat-rules").textContent = s.rule_count;

    // The grammar the seed induced for itself, read from word order alone.
    const g = s.syntax || {};
    const note = $("#syntax-note");
    if (note) {
      note.textContent = (g.induced || 0) === 0
        ? "No grammar yet: the seed has not read enough clauses."
        : `${g.clauses || 0} clauses read · ${g.hubs || 0} glue words · `
          + `${g.entities || 0} subjects · ${g.verbs || 0} verbs · ${g.objects || 0} objects`
          + (g.coherence ? ` · last reply held topic at ${Math.round(g.coherence * 100)}%` : "");
    }

    renderCognition(s);
    renderAnchors(s);
    setBar("#bar-fe", s.free_energy); $("#m-fe").textContent = Number(s.free_energy).toFixed(2);
    setBar("#bar-harm", s.harmony); $("#m-harm").textContent = Number(s.harmony).toFixed(2);
    setBar("#bar-cur", s.curiosity); $("#m-cur").textContent = Number(s.curiosity).toFixed(2);
    setBar("#bar-en", s.energy); $("#m-en").textContent = Number(s.energy).toFixed(2);
    setBar("#bar-sp", s.sleep_pressure); $("#m-sp").textContent = Number(s.sleep_pressure).toFixed(2);
    setBar("#bar-params", s.params / Math.max(1, s.xy_params));
    const stagePct = Math.round(100 * Math.min(1, s.params / Math.max(1, s.xy_params)));
    const mp = $("#m-params");
    if (mp) {
      mp.textContent = `${s.stage_name || "womb"} ${stagePct}%`;
      mp.title = `stage clock ${s.params} of ${fmt(s.xy_params)} (paces the stage arc, not model size)`;
    }

    // Sleep is a lived interval, not a statistic: show it while it lasts.
    const sleeping = !!s.sleeping;
    const blocks = Number(s.sleep_blocks || 2);
    const passes = Number(s.sleep_passes || 0);
    const share = Math.round(Number(s.sleep_share || 0) * 100);
    const cycleText = sleeping
      ? `asleep · ${blocks} blocks · ${passes} passes · ${Number(s.sleep_left || 0).toFixed(1)}s left`
      : s.sleep_pressure > 0.85
        ? "very sleepy — consolidation imminent"
        : s.sleep_pressure > 0.6
          ? "drowsy — consolidation near"
          : `awake · ${s.wake_cycles} wakes · ${s.sleep_cycles} sleeps`;
    for (const sel of ["#cycle-indicator", "#cycle-state"]) {
      const el = $(sel);
      if (!el) continue;
      el.textContent = cycleText;
      el.classList.toggle("asleep", sleeping);
    }
    const cycleBar = $("#bar-cycle");
    if (cycleBar) cycleBar.style.width = (clamp(Number(s.sleep_pressure) || 0, 0, 1) * 100).toFixed(0) + "%";
    const cycleNote = $("#cycle-note");
    if (cycleNote) {
      cycleNote.textContent = sleeping
        ? `${blocks} blocks · ${Number(s.sleep_gap_ms || 0).toFixed(0)} ms reflection gap · ${share}% of life asleep`
        : `sleep pressure ${Number(s.sleep_pressure || 0).toFixed(2)} · ${Number(s.sleep_cycles) || 0} nights · ${share}% of life asleep`;
    }
    const cycleDream = $("#cycle-dream");
    if (cycleDream) cycleDream.textContent = s.dream ? `Last night: ${s.dream}` : "No night yet.";
    document.body.classList.toggle("seed-asleep", sleeping);
    const paused = !!s.paused;
    const pauseBtn = $("#pause-btn");
    if (pauseBtn) {
      pauseBtn.textContent = paused ? "Resume growth" : "Pause growth";
      pauseBtn.classList.toggle("paused", paused);
    }
    const badge = $("#growth-badge");
    if (badge) badge.classList.toggle("hidden", !paused);
    const off = s.offline || {};
    const offBadge = $("#offline-badge");
    if (offBadge) {
      offBadge.classList.toggle("hidden", !(off.paused && !paused));
      if (off.paused) {
        const secs = Number(off.since || 0);
        offBadge.textContent = `🌙 Paused — offline and idle for ${secs < 60 ? Math.round(secs) + "s" : Math.round(secs / 60) + " min"}. It wakes the moment the network or new material arrives.`;
      }
    }
    const auto = $("#autopause");
    if (auto && document.activeElement !== auto) auto.checked = off.auto !== false;
    // The disk guard: free space against the floor the user set, and the
    // pause it causes when the floor is crossed.
    const disk = s.disk || {};
    const diskBadge = $("#disk-badge");
    if (diskBadge) {
      diskBadge.classList.toggle("hidden", !(disk.paused && !paused));
      if (disk.paused) {
        diskBadge.textContent = `💾 Paused — ${disk.free_mb} MB free, floor ${disk.min_mb} MB. It resumes as soon as there is room.`;
      }
    }
    const autoDisk = $("#autodisk");
    if (autoDisk && document.activeElement !== autoDisk) autoDisk.checked = disk.auto !== false;
    const floor = $("#disk-floor");
    if (floor && document.activeElement !== floor && disk.min_mb !== undefined) {
      floor.value = String(disk.min_mb);
    }
    $("#dream").textContent = s.dream || s.last_thought || "";
    $("#nurture-btn").textContent = s.stage === 0 ? "Feed womb batch"
      : s.stage === 1 ? "Feed childhood batch"
      : s.stage === 2 ? "Feed academy batch" : "Feed batch";

    renderCortex();
    renderOrgans();
    renderBond();
    renderInvention();
    renderSenses();
    renderChoices();
    loadLexicon();
    drawRadar();
    if (!S.libAt || Date.now() - S.libAt > 5000) { S.libAt = Date.now(); loadLibrary(); }
  }

  /* ---------------------------------------------------- upbringing & RAM */
  /* ---------------------------------------------------------- one tree
   * The wedges are not seven separate dials. Three of them are the trunk the
   * seed stands on, three are bridges that carry one kind of traffic between
   * the heart map and the cortex map, and the last is the canopy read from the
   * whole. The strip shows the coherence of each, because a tree that cannot
   * hold itself together cannot read its own crown.
   */
  function renderTree(tree) {
    const bars = $("#tree-bars");
    if (!bars || !tree) return;
    const parts = [];
    parts.push(bar("trunk", tree.trunk_coherence || 0,
      Math.round((tree.trunk_coherence || 0) * 100) + "%"));
    for (const b of tree.bridges || []) {
      parts.push(bar(b.name + " ♥", b.heart || 0, Math.round((b.heart || 0) * 100) + "%"));
      parts.push(bar(b.name + " ⌘", b.cortex || 0, Math.round((b.cortex || 0) * 100) + "%"));
    }
    parts.push(bar("canopy", tree.canopy_coherence || 0,
      Math.round((tree.canopy_coherence || 0) * 100) + "%"));
    bars.replaceChildren(...parts);
    const note = $("#tree-note");
    if (note) {
      note.textContent = `trunk ${(tree.trunk || []).join(" · ")} · coupling `
        + `${Math.round((tree.bridge_coupling || 0) * 100)}% · canopy ${tree.canopy || "—"}`
        + ` · etched ${fmt(tree.trunk_etch || 0)} · kept through forgetting ${fmt(tree.trunk_preserved || 0)}`;
    }
  }

  /* ------------------------------------------------------------- its eye
   * The engine writes the frame it perceived; the card shows that frame at
   * the retina's own size, never a pooled thumbnail of it.
   */
  function renderEye() {
    const canvas = $("#sim-eyes");
    if (!canvas) return;
    const { w, h } = retinaShape(null);
    const chip = $("#sim-chip");
    if (chip) chip.textContent = w && h ? `retina ${w}x${h}` : "no frame yet";
    refreshRetina(null);
  }

  function bar(label, value, text) {
    const row = document.createElement("div");
    row.className = "sim-bar";
    const name = document.createElement("span");
    name.textContent = label;
    const track = document.createElement("i");
    const fill = document.createElement("b");
    fill.style.width = Math.max(0, Math.min(1, Number(value) || 0)) * 100 + "%";
    track.append(fill);
    const num = document.createElement("em");
    num.textContent = text;
    row.append(name, track, num);
    return row;
  }

  /* ------------------------------------------------------------- the room
   * What is actually happening around the seed: the three streams running at
   * once, how much of the speech is aimed at it rather than overheard, and
   * the numbers behind its own choice of what to attend to. */
  /* --------------------------------------------------------- the model pool
   * Optional, and quiet about it: an empty pool is the normal state. */
  function renderPool(pool) {
    const note = $("#llm-note");
    if (!pool) { note.textContent = ""; return; }
    const rows = Array.isArray(pool.endpoints) ? pool.endpoints : [];
    const total = rows.length;
    const answering = Number(pool.healthy || 0);
    note.textContent = answering
      ? `${answering} of ${total} endpoint${total === 1 ? "" : "s"} answering.`
      : total
        ? "No endpoint is answering; the world is being composed offline."
        : "No endpoints. The world is composed offline, which is the default.";
    const list = $("#llm-list");
    if (!changed("pool", rows)) return;
    list.innerHTML = "";
    if (!rows.length) return;
    for (const ep of rows) {
      const row = document.createElement("div");
      row.className = "llm-ep";
      const left = document.createElement("div");
      const dot = document.createElement("span");
      dot.className = "dot " + (ep.cooling ? "cool" : ep.enabled ? "up" : "");
      const b = document.createElement("b");
      b.textContent = ep.label || ep.provider;
      const meta = document.createElement("div");
      meta.className = "meta";
      meta.textContent = `${ep.provider} · ${ep.model || "default"} · ${ep.url || ""}` +
        (ep.cooldown_left ? ` · cooling ${ep.cooldown_left}s` : "") +
        (ep.last_latency ? ` · ${Math.round(ep.last_latency * 1000)} ms` : "");
      left.append(dot, b, meta);
      const t = document.createElement("button");
      t.className = "btn ghost small";
      t.textContent = ep.enabled ? "pause" : "use";
      t.addEventListener("click", () => poolAction("toggle", { id: ep.id, enabled: !ep.enabled }));
      const x = document.createElement("button");
      x.className = "btn ghost small";
      x.textContent = "remove";
      x.addEventListener("click", () => poolAction("remove", { id: ep.id }));
      row.append(left, t, x);
      list.append(row);
    }
  }

  /* ------------------------------------------------------------ the tutor
   * Optional, and the only place a prompt is ever written down. The textarea
   * holds the *model's* instructions; the seed never gets a system prompt.
   * The prompt and both switches live in the seed's own tutor.json, so they
   * survive a restart exactly as they were left. */
  function renderTutor(t) {
    const card = $("#tutor-card");
    if (!card) return;
    t = t || {};
    const on = $("#tutor-on");
    const paused = $("#tutor-pause");
    if (on && document.activeElement !== on) on.checked = !!t.enabled;
    if (paused && document.activeElement !== paused) paused.checked = !!t.paused;
    const prompt = $("#tutor-prompt");
    if (prompt && document.activeElement !== prompt && prompt.value !== (t.prompt || "")) {
      prompt.value = t.prompt || "";
    }
    const pool = t.pool || {};
    const answering = Number(pool.healthy || 0);
    const total = Array.isArray(pool.endpoints)
      ? pool.endpoints.length
      : Number(pool.endpoints || 0);
    const note = $("#tutor-note");
    if (note) {
      note.textContent = !t.enabled
        ? "off — it will not speak"
        : t.paused
          ? "paused"
          : answering
            ? `connected · ${answering}/${total} endpoint${total === 1 ? "" : "s"} answering`
            : total
              ? "no endpoint is answering; it asks its own question instead"
              : "no endpoint yet — it asks its own question from the stream";
    }
    const turns = $("#tutor-turns");
    if (turns) turns.textContent = `${t.turns || 0} turn${Number(t.turns) === 1 ? "" : "s"}` +
      (t.custom ? " · custom prompt" : " · default prompt");
    const last = $("#tutor-last");
    if (last) {
      const l = t.last || {};
      last.textContent = l.text
        ? `${l.local ? "asked by the seed" : "asked by the tutor"}: ${l.text}`.slice(0, 220)
        : t.last_error ? "last error: " + t.last_error : "it has not spoken yet.";
    }
    const speak = $("#tutor-turn");
    if (speak) speak.disabled = !t.enabled;
  }

  async function tutorAction(action, body) {
    if (!S.id) return null;
    try {
      const r = await post(`/api/seeds/${S.id}/tutor/${action}`, body || {});
      if (r.tutor) {
        if (S.snap) S.snap.tutor = r.tutor;
        renderTutor(r.tutor);
      }
      return r;
    } catch (e) {
      toast("could not reach the tutor: " + e.message);
      return null;
    }
  }

  async function poolAction(action, body) {
    try {
      const r = await post(`/api/llm/${action}`, body);
      forget("pool");
      if (r.pool) renderPool(r.pool);
      toast("pool updated");
    } catch (e) {
      toast("could not change the pool: " + e.message);
    }
  }

  /* ------------------------------------------------------- the caregiver
   * The prompt is the *model's* instructions, never the seed's. The seed has
   * no system prompt at all; it answers from what it has lived. */
  function renderUpbringing(s) {
    const u = s.upbringing || {};
    const set = (id, v) => { const el = $(id); if (el) el.style.width = Math.round((v || 0) * 100) + "%"; };
    set("#bar-warmth", u.warmth);
    set("#bar-explore", u.explore);
    set("#bar-grit", u.grit);
    $("#upbringing-chip").textContent = u.label || "steady";
    $("#upbringing-note").textContent =
      u.state === "adversity"
        ? "Comfortable for too long: a harder task is being offered, then recovery."
        : u.state === "grounding"
          ? "Dissonance is high: the wave is grounding the seed in warmth before pushing again."
          : `warmth ${Math.round((u.warmth || 0) * 100)}% · explore ${Math.round((u.explore || 0) * 100)}% · grit ${Math.round((u.grit || 0) * 100)}%`;
    const bias = Number(s.grit_bias || 0);
    if (document.activeElement !== $("#grit-slider")) {
      $("#grit-slider").value = String(Math.round(bias * 100));
    }
    $("#grit-out").textContent =
      bias < -0.25 ? "nurture" : bias > 0.25 ? "high grit" : "balanced";
  }

  /* The digest gate: a progress bar for how much of the received reading has
     been compressed into concept lines that the speaking region may learn.
     Raw reading stays in the study region; the bar is the share processed. */
  function renderGate(s) {
    const g = (s && s.gate) || {};
    const pct = clamp(Number(g.percent || 0), 0, 100);
    const fill = $("#gate-fill"), bar = $("#gate-progress");
    const pctEl = $("#gate-pct"), note = $("#gate-note");
    if (fill) fill.style.width = pct.toFixed(1) + "%";
    if (bar) bar.setAttribute("aria-valuenow", String(Math.round(pct)));
    if (pctEl) pctEl.textContent = pct >= 100 ? "100%" : pct.toFixed(1) + "%";
    if (!note) return;
    const kb = (n) => {
      n = Number(n) || 0;
      return n >= 1048576 ? (n / 1048576).toFixed(2) + " MB" : (n / 1024).toFixed(1) + " KB";
    };
    const d = (s && s.diet) || {};
    const talkStage = d.stage === "talk";
    const talkNote = talkStage
      ? `talk stage (${fmt(d.talk_pairs || 0)}/${fmt(d.talk_pairs_ready || 0)} dialogue pairs): concepts held back · `
      : "";
    if (!(g.received_bytes > 0)) {
      note.textContent = talkNote + "Nothing received yet. After talk, reading trains the speaking region directly.";
      return;
    }
    let t = talkNote + `${kb(g.received_bytes)} read → ${fmt(g.concepts || 0)} concepts ` +
      `(${kb(g.concept_bytes)}) from ${fmt(g.digested_docs || 0)}/${fmt(g.received_docs || 0)} docs`;
    if (g.pending_docs) t += ` · ${fmt(g.pending_docs)} queued (${kb(g.pending_bytes)})`;
    if (g.compression) t += ` · ${Number(g.compression).toFixed(1)}× compressed`;
    if (g.dropped_bytes) t += ` · ${kb(g.dropped_bytes)} skipped`;
    t += " · rule-based extractor, gate trains the speaking region only";
    note.textContent = t;
  }

  /* The unseen scoreboard: the one number repetition cannot earn. */
  function renderUnseen(s) {
    const chip = $("#unseen-chip"), note = $("#unseen-note");
    if (!note) return;
    const u = (s && s.unseen) || null;
    if (!u || !u.count) {
      if (chip) chip.textContent = "no run yet";
      note.textContent = "Short prompts about things outside every corpus it has read. Nothing is learned while answering them; only the speaking region speaks.";
      return;
    }
    const m = Number(u.count) || 0;
    if (chip) chip.textContent = `${fmt(u.good || 0)}/${m} useful`;
    let t = `useful (a real answer) ${fmt(u.good || 0)}/${m} · clean sentences ${fmt(u.clean || 0)}/${m} ` +
      `· on topic ${fmt(u.on_topic || 0)}/${m} · answered ${fmt(u.answered || 0)}/${m} · babble ${fmt(u.babble || 0)}/${m}`;
    if (u.held_out_loss != null) t += ` · held-out loss ${Number(u.held_out_loss).toFixed(2)}`;
    if (u.top1_acc != null) t += ` · next-token hit ${Math.round(Number(u.top1_acc) * 100)}%`;
    if (u.arch) t += ` · ${u.arch} ${fmt(u.params || 0)} params after ${fmt(u.tokens || 0)} tokens`;
    note.textContent = t;
  }

  /* The chocolate drip: what has set, what is still soft, what was reflowed. */
  function renderDrip(s) {
    const chip = $("#drip-chip"), note = $("#drip-note"), list = $("#drip-list");
    if (!note || !list) return;
    const d = (s && s.drip) || null;
    if (!d || !d.entries) {
      if (chip) chip.textContent = "no layer yet";
      note.textContent = "Answers it was taught or spoke drip onto this layer, harden a little as they are confirmed, and soften or reflow when falsified. It never speaks: talk still comes only from the speaking region.";
      list.innerHTML = "";
      return;
    }
    if (chip) chip.textContent = `${fmt(d.hard || 0)} set · ${fmt(d.soft || 0)} soft · ${fmt(d.reopened || 0)} reopened`;
    note.textContent = `${fmt(d.entries || 0)} beliefs on the layer · ${fmt(d.coats || 0)} coats · ` +
      `${fmt(d.reflows || 0)} reflows · ${fmt(d.superseded || 0)} old answers kept underneath. ` +
      `Hardens with confirmation, softens and reflows when falsified. Never speaks.`;
    list.innerHTML = "";
    for (const it of (d.top || [])) {
      const li = document.createElement("li");
      const q = document.createElement("span"); q.className = "drip-q"; q.textContent = it.q || "";
      const a = document.createElement("span"); a.className = "drip-a"; a.textContent = it.a || "";
      const st = document.createElement("span"); st.className = "drip-s";
      const tag = it.state === "hard" ? "set" : it.state === "reopened" ? "reopened" : "soft";
      st.textContent = `${tag} ${Number(it.strength || 0).toFixed(2)}`;
      li.append(q, a, st);
      list.appendChild(li);
    }
  }

  /* The autonomic rhythm, as a phase of life rather than a statistic: a
     badge while it digests, the debt it owes, and what the last one paid. */
  function renderDigest(s) {
    const d = s.digest || {};
    const debt = clamp(Number(d.debt_core != null ? d.debt_core : d.debt) || 0, 0, 1);
    const thr = Number(d.threshold) || 0.45;
    const badge = $("#digest-badge");
    if (badge) badge.classList.toggle("hidden", !d.digesting);
    document.body.classList.toggle("seed-digesting", !!d.digesting);
    setBar("#bar-debt", debt / Math.max(0.2, thr));
    const m = $("#m-debt");
    if (m) m.textContent = debt.toFixed(2);
    const note = $("#digest-note");
    if (!note) return;
    const last = d.last || {};
    if (d.digesting) {
      const part = Object.entries(d.parts || {})
        .filter(([, v]) => Number(v) > 0.02)
        .sort((a, b) => Number(b[1]) - Number(a[1]))
        .map(([k]) => k)[0];
      note.textContent = `Round ${d.rounds || 1} of ${d.milestones_pending ? "a milestone digest" : "a backlog digest"}`
        + (part ? ` · paying down ${part} debt` : "")
        + (d.held > 0 ? " · holding for you" : "")
        + ` · debt ${debt.toFixed(2)} of ${thr.toFixed(2)}`;
    } else if (last && last.rounds) {
      const when = last.at ? new Date(last.at * 1000).toLocaleTimeString() : "";
      note.textContent = `Last digest ${when}: ${last.rounds} round${last.rounds === 1 ? "" : "s"}, `
        + `${Number(last.debt_before || 0).toFixed(2)} → ${Number(last.debt_after || 0).toFixed(2)} debt`
        + (last.milestones ? ` · absorbed ${last.milestones} milestone${last.milestones === 1 ? "" : "s"}` : "")
        + ` · ${d.count || 1} in its life`;
    } else {
      note.textContent = debt > 0.01
        ? `Owing ${debt.toFixed(2)} of ${thr.toFixed(2)}: it digests on its own when the backlog is deeper than that.`
        : "Nothing owed: it is reading faster than it forgets.";
    }
  }

  /* The desk: the two rooms the seed keeps from its first breath. */
  function renderDesk(s) {
    const desk = s.desk || {};
    const ready = !!desk.ready;
    const chip = $("#desk-chip");
    if (chip) {
      chip.textContent = ready ? `${desk.count || 0} on the desk` : "open";
      chip.classList.toggle("on", ready);
    }
    for (const [id, area] of [["#desk-work", "work"], ["#desk-play", "play"]]) {
      const ul = $(id);
      if (!ul) continue;
      const items = (desk.areas || {})[area] || [];
      ul.textContent = "";
      if (!items.length) {
        const li = document.createElement("li");
        li.className = "empty";
        li.textContent = "nothing here yet";
        ul.appendChild(li);
        continue;
      }
      for (const f of items.slice(0, 12)) {
        const li = document.createElement("li");
        li.className = "desk-item";
        const b = document.createElement("b");
        b.textContent = f.name.replace(/^\d+-/, "");
        const span = document.createElement("span");
        span.textContent = `${f.kind} · ${fmt(Math.max(1, Math.round((f.bytes || 0) / 1024)))}k · ${timeAgo(f.modified)}`;
        li.append(b, span);
        if (f.viewable) {
          li.onclick = () => {
            const frame = $("#desk-frame");
            if (!frame) return;
            frame.hidden = false;
            frame.src = `/api/seeds/${S.id}/desk/${area}/${encodeURIComponent(f.name)}`;
          };
        }
        ul.appendChild(li);
      }
    }
  }

  const RAM_LO = Math.log(120);
  const RAM_HI_DEFAULT = Math.log(8192);
  let ramCeiling = 8192;
  function ramToSlider(mb) {
    const hi = Math.log(Math.max(ramCeiling, 240));
    return clamp(Math.round(((Math.log(Math.max(120, mb)) - RAM_LO) / (hi - RAM_LO)) * 1000), 0, 1000);
  }
  function sliderToRam(v) {
    const hi = Math.log(Math.max(ramCeiling, 240));
    return Math.round(Math.exp(RAM_LO + (Number(v) / 1000) * (hi - RAM_LO)));
  }

  function renderRam(s) {
    const w = s.workspace || {};
    const mb = Number(s.ram_mb || 120);
    if (document.activeElement !== $("#ram-slider")) {
      $("#ram-slider").value = String(ramToSlider(mb));
    }
    $("#ram-out").textContent = fmt(mb) + " MB";
    $("#ram-chip").textContent = "ceiling " + fmt(ramCeiling) + " MB";
    const max = Number(s.max_ram_mb || 0);
    const maxSlider = $("#maxram-slider");
    if (maxSlider && document.activeElement !== maxSlider) {
      maxSlider.value = max ? String(ramToSlider(max)) : "0";
    }
    const maxOut = $("#maxram-out");
    if (maxOut) maxOut.textContent = max ? fmt(max) + " MB" : "off — floor only";
    const maxNote = $("#maxram-note");
    if (maxNote) {
      maxNote.textContent = max
        ? `Granted: a graduated seed may scale its own workspace between `
          + `${fmt(120)} and ${fmt(max)} MB as its memory fills and its nights deepen.`
        : "Off by default: the seed stays on its 120 MB floor. Grant a ceiling and a "
          + "graduated seed scales its own workspace with what it is carrying.";
    }
    $("#ram-k").textContent = String(w.super_k || 8);
    $("#ram-coins").textContent = String(w.sleep_coins || 24);
    $("#ram-pinned").textContent = fmt(Math.round((w.pinned_bytes || 0) / (1024 * 1024)));
    const threads = Number(w.threads || 1);
    renderPresets(s, mb, threads, w);
    const note = $("#ram-note");
    if (note) {
      note.textContent = threads > 1
        ? `More RAM widens the superposition, deepens each sleep and keeps hot pages resident. ` +
          `${threads} worker thread${threads === 1 ? "" : "s"} sweep the branches in parallel; ` +
          `pace may rise to ${fmtPace(s.pace_ceiling || 5)} when you ask for it.`
        : "More RAM widens the superposition, deepens each sleep and keeps hot pages resident. " +
          "It never caps what the seed can learn.";
    }
  }

  /* The guide under the rails: what this workspace carries, and which preset
     (if any) the seed is currently sitting on. */
  function renderPresets(s, mb, threads, w) {
    const rec = Number(s?.pace_recommended || recommendedPace(mb));
    const ceil = Number(s?.pace_ceiling || 5);
    const hint = $("#ratio-hint");
    if (hint) {
      hint.textContent = `Optimal for ${fmt(mb)} MB: up to ${fmtPace(rec)}` +
        ` (ceiling ${fmtPace(ceil)} · ${w.super_k || 8} hypotheses · ` +
        `${threads} thread${threads === 1 ? "" : "s"})`;
    }
    const pace = Number(s?.pace || 1);
    document.querySelectorAll("#preset-strip .preset").forEach((btn) => {
      const ram = Number(btn.dataset.ram);
      const want = Number(btn.dataset.pace);
      const fitsHost = ram <= Math.max(ramCeiling, 120);
      btn.disabled = !fitsHost;
      btn.title = fitsHost ? `Set ${fmt(ram)} MB and ${fmtPace(want)}`
        : `Needs ${fmt(ram)} MB of free RAM; this host offers ${fmt(ramCeiling)} MB`;
      const on = Math.abs(mb - Math.min(ram, ramCeiling)) <= Math.max(2, ram * 0.01)
        && Math.abs(pace - want) < 0.05;
      btn.classList.toggle("on", on && fitsHost);
    });
  }

  function renderWeb(s) {
    const st = (s && s.stream) || {};
    const chip = $("#web-mode");
    if (chip) {
      chip.textContent = st.online ? "external" : "local";
      chip.classList.toggle("ok", !!st.online);
    }
    const count = $("#web-count");
    if (count) count.textContent = fmt(st.pages || st.docs_in || 0);
    const topics = $("#web-declined");
    if (topics) topics.textContent = fmt((st.topics || []).length);
    const last = $("#web-last");
    if (last) {
      const t = (st.topics || []).slice(0, 3).join(", ");
      const u = (st.urls || []).slice(0, 2).join(", ");
      last.textContent = t || u
        ? `following: ${[t, u].filter(Boolean).join(" · ")}`
        : "Nothing followed yet: the stream is reading its own corpora.";
    }
    const box = $("#web-online");
    if (box && document.activeElement !== box) box.checked = !!st.online;
  }

  async function streamDo(do_, value) {
    if (!S.id) return null;
    try {
      const r = await post(`/api/seeds/${S.id}/stream`, { do: do_, value });
      if (r.stream && S.snap) S.snap.stream = r.stream;
      renderWeb(S.snap);
      renderGrowth(S.snap);
      return r;
    } catch (e) {
      toast("stream: " + e.message);
      return null;
    }
  }

  async function addToStream() {
    const field = $("#web-topic");
    if (!field) return;
    const value = field.value.trim();
    if (!value) return;
    const isUrl = /^https?:\/\//i.test(value);
    const r = await streamDo(isUrl ? "url" : "topic", value);
    if (r && r.ok !== false) { field.value = ""; toast(isUrl ? "url added to the stream" : "topic added to the stream"); }
  }

  async function loadHost() {
    try {
      const host = await api("/api/host");
      if (host && host.ram_ceiling_mb) {
        ramCeiling = host.ram_ceiling_mb;
        const line = $("#ram-host");
        if (line) {
          line.textContent =
            `Host offers ${fmt(host.ram_ceiling_mb)} MB free of ${fmt(host.ram_total_mb)} MB.`;
        }
        if (S.snap) renderRam(S.snap);
      }
    } catch (e) { /* host info is optional */ }
  }

  /* ------------------------------------------------------ nurture library */
  const STAGE_TAG = ["🥚 Womb", "🌱 Childhood", "🏛️ Academy"];

  async function loadLibrary() {
    if (!S.id) return;
    try {
      const r = await api(`/api/seeds/${S.id}/library`);
      const packs = r.packs || [];
      $("#lib-chip").textContent = `${packs.length} packs · ${fmt(r.stats?.words || 0)} words`;
      const list = $("#lib-list");
      list.innerHTML = packs.length
        ? packs.map((p) => `
            <li class="lib-item" data-id="${esc(p.id)}">
              <div class="lib-meta">
                <span class="lib-title">${esc(p.title)}</span>
                <span class="lib-tag">${esc(STAGE_TAG[p.stage] || "womb")} · ${fmt(p.words)} words</span>
              </div>
              <button class="ghost" data-remove="${esc(p.id)}">remove</button>
            </li>`).join("")
        : `<li class="muted small">No packs yet. What you add here becomes lived experience for this seed.</li>`;
      $$("#lib-list [data-remove]").forEach((b) => {
        b.onclick = async () => {
          try {
            await post(`/api/seeds/${S.id}/library`, { remove: b.dataset.remove });
            await loadLibrary();
            toast("Pack removed");
          } catch (e) { toast("remove failed: " + e.message); }
        };
      });
    } catch (e) { /* library panel is optional */ }
  }

  /* --------------------------------------------------------------- senses */
  function b64FromInt16(arr) {
    const bytes = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
    let bin = "";
    const chunk = 0x8000;
    for (let i = 0; i < bytes.length; i += chunk) {
      bin += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    }
    return btoa(bin);
  }

  function renderSenses() {
    const s = S.snap;
    if (!s) return;
    const sen = s.sensors || {};
    const senses = s.senses || {};
    const audio = senses.audio || S.hearing || {};
    const vision = senses.vision || {};
    const hw = sen.hardware || {};
    const soc = s.social || senses.social || {};

    const chip = $("#sense-chip");
    if (chip) {
      const micOn = !!sen.mic_active, camOn = !!sen.cam_active;
      chip.textContent = micOn || camOn ? (micOn && camOn ? "hearing + seeing" : micOn ? "hearing" : "seeing") : "no senses";
      chip.classList.toggle("ok", micOn || camOn);
    }
    const note = $("#sense-note");
    if (note) {
      const devices = []
        .concat((hw.mic_devices || []).slice(0, 2).map((d) => "mic: " + d))
        .concat((hw.cam_devices || []).slice(0, 2).map((d) => "cam: " + d));
      note.textContent = devices.length
        ? `${hw.backend || "native"} · ${devices.join(" · ")}`
        : `${hw.backend || "native"} · no microphone or camera detected (browser capture still works)`;
    }
    const micSel = $("#mic-perm");
    if (micSel && document.activeElement !== micSel) micSel.value = String(sen.mic_permission ?? 0);
    const camSel = $("#cam-perm");
    if (camSel && document.activeElement !== camSel) camSel.value = String(sen.cam_permission ?? 0);

    const micChip = $("#mic-status");
    if (micChip) {
      micChip.textContent = sen.mic_permission === 2 ? "revoked" : sen.mic_active ? (S.micStream ? "live" : "ready") : "idle";
      micChip.classList.toggle("ok", !!sen.mic_active);
      micChip.classList.toggle("alert", sen.mic_permission === 2);
    }
    const camChip = $("#cam-status");
    if (camChip) {
      camChip.textContent = sen.cam_permission === 2
        ? "revoked"
        : S.screenStream
          ? "watching screen"
          : sen.cam_active
            ? (S.camStream ? "live" : "ready")
            : "idle";
      camChip.classList.toggle("ok", !!sen.cam_active);
      camChip.classList.toggle("alert", sen.cam_permission === 2);
    }
    const micBtn = $("#mic-btn");
    if (micBtn) micBtn.textContent = S.micStream ? "Stop listening" : "Listen";
    const camBtn = $("#cam-btn");
    if (camBtn) camBtn.textContent = S.camStream ? "Close eyes" : "Open eyes";
    const screenBtn = $("#screen-btn");
    if (screenBtn && !screenBtn.hidden)
      screenBtn.textContent = S.screenStream ? "Stop watching" : "Watch screen";
    const voiceBtn = $("#voice-btn");
    if (voiceBtn) voiceBtn.textContent = "Voice: " + (S.voiceOn ? "on" : "off");

    const bar = $("#bar-mic");
    if (bar) bar.style.width = Math.round(clamp((audio.energy || 0) * 260, 0, 100)) + "%";

    /* Raw measurements only: the engine hands over numbers, not status words. */
    const num = (v, d) => Number(v || 0).toFixed(d);
    const hearing = $("#hearing-out");
    if (hearing) {
      if (audio.frames) {
        hearing.textContent = `${num(audio.pitch, 0)} Hz · phase ${num(audio.phase, 2)} · attention ${num(audio.attention, 2)} · tension ${num(audio.tension, 2)}`;
      } else {
        hearing.textContent = sen.mic_permission === 2
          ? "Microphone revoked — no signal."
          : "No signal in the frame.";
      }
    }
    const visionOut = $("#vision-out");
    if (visionOut) {
      if (vision.frames) {
        visionOut.textContent = `motion ${num(vision.motion, 2)} · bond match ${num(vision.match, 2)} · pressure ${num(vision.pressure, 2)}`;
      } else {
        visionOut.textContent = sen.cam_permission === 2 ? "Camera disabled — no signal." : "No frame yet.";
      }
    }
    /* What the visual organ itself reports: adapted detail, contours, depth
     * and the sampling rate it asked the browser for. */
    const per = (S.snap && S.snap.perception) || {};
    const perOut = $("#perception-out");
    if (perOut) {
      if (per.frames) {
        const src = ["camera", "screen", "imagination"][Number(per.source) || 0] || "camera";
        perOut.textContent =
          `${src} ${per.grid_w}×${per.grid_h} · detail ${num(per.detail, 2)} · contours ${per.contours || 0}` +
          ` · depth ${num(per.depth, 2)} · ${num(per.rate, 1)} fps · imagined ${per.practice_cycles || 0}`;
      } else {
        perOut.textContent = "Visual cortex idle.";
      }
    }

    /* The continuous social gradient the seed computed for itself. */
    const restraint = clamp(Number(soc.restraint || 0), 0, 1);
    const rbar = $("#bar-restraint");
    if (rbar) rbar.style.width = Math.round(restraint * 100) + "%";
    const rval = $("#restraint-value");
    if (rval) rval.textContent = restraint.toFixed(2);
    const rnote = $("#restraint-note");
    if (rnote) {
      rnote.textContent = `${soc.stance_word || "open"} · free energy ${num(soc.free_energy, 2)} · bond resonance ${num(soc.bond_resonance, 2)} · voice ${Math.round(Number(soc.voice_gain ?? 1) * 100)}%`;
    }
    const refl = $("#reflection-out");
    if (refl) {
      refl.textContent = soc.reflection || "Nothing perceived yet.";
      refl.classList.toggle("hidden", !soc.reflection);
    }
  }

  async function setPermission(kind, value) {
    if (!S.id) return;
    const body = kind === "mic" ? { mic_permission: Number(value) } : { cam_permission: Number(value) };
    try {
      const r = await post(`/api/seeds/${S.id}/sensors`, body);
      if (S.snap) S.snap.sensors = r.sensors;
      if (Number(value) === 2) {
        if (kind === "mic") stopMic();
        else stopCam();
      }
      renderSenses();
      toast(`${kind === "mic" ? "Microphone" : "Camera"} access: ${["auto", "always on", "revoked"][Number(value)]}`);
      await refreshState();
    } catch (e) { toast("sensor setting failed: " + e.message); }
  }

  async function sendAudio(samples, rate) {
    if (!S.id) return;
    const i16 = new Int16Array(samples.length);
    for (let i = 0; i < samples.length; i++) {
      i16[i] = Math.max(-1, Math.min(1, samples[i])) * 32767;
    }
    try {
      const r = await post(`/api/seeds/${S.id}/audio`, { pcm: b64FromInt16(i16), rate });
      if (r.audio) {
        S.hearing = r.audio;
        if (r.audio.heard && r.audio.glyph) {
          const out = $("#hearing-out");
          if (out) out.textContent = `${r.audio.glyph} ${r.audio.prosody} · attention ${Number(r.audio.attention).toFixed(2)}`;
        }
        renderSenses();
      }
    } catch (e) {
      if (String(e.message).includes("microphone")) { stopMic(); toast("Microphone is muted."); }
    }
  }

  async function startMic() {
    if (!S.id) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      toast("This browser has no microphone capture (MediaDevices missing).");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      S.micStream = stream;
      const Ctx = window.AudioContext || window.webkitAudioContext;
      const ctx = S.audioCtx || new Ctx();
      S.audioCtx = ctx;
      if (ctx.state === "suspended") await ctx.resume();
      const src = ctx.createMediaStreamSource(stream);
      const node = ctx.createScriptProcessor(4096, 1, 1);
      const mute = ctx.createGain();
      mute.gain.value = 0;
      S.micBuf = new Float32Array(0);
      node.onaudioprocess = (e) => {
        const input = e.inputBuffer.getChannelData(0);
        const merged = new Float32Array(S.micBuf.length + input.length);
        merged.set(S.micBuf);
        merged.set(input, S.micBuf.length);
        S.micBuf = merged;
        if (S.micBuf.length >= ctx.sampleRate * 0.6) {
          const frame = S.micBuf;
          S.micBuf = new Float32Array(0);
          sendAudio(frame, ctx.sampleRate).catch(() => {});
        }
      };
      src.connect(node);
      node.connect(mute);
      mute.connect(ctx.destination);
      S.micNode = node;
      await post(`/api/seeds/${S.id}/sensors`, { mic_live: true });
      toast("Listening. Speak, and it hears the voice itself — not a transcript.");
      renderSenses();
      await refreshState();
    } catch (err) {
      toast("Microphone unavailable: " + (err.message || err));
      stopMic();
    }
  }

  function stopMic() {
    if (S.micNode) { try { S.micNode.disconnect(); } catch { /* already gone */ } S.micNode = null; }
    if (S.micStream) { S.micStream.getTracks().forEach((t) => t.stop()); S.micStream = null; }
    S.micBuf = new Float32Array(0);
    if (S.id) post(`/api/seeds/${S.id}/sensors`, { mic_live: false }).catch(() => {});
    renderSenses();
  }

  /* ---- the retina, at its own size -----------------------------------
   * The engine writes what it saw; this fetches that PNG and draws it into a
   * canvas whose backing store is the retina itself, so a 1024x768 eye is
   * 1024x768 pixels on screen rather than sixteen blurred blocks. */
  let retinaAt = 0;

  function retinaShape(sim) {
    const snap = S.snap || {};
    const ret = snap.retina || (sim && sim.retina) || {};
    const ac = (snap.acuity || (sim && sim.acuity) || {});
    const w = Number(ret.w || ac.grid_w || 0);
    const h = Number(ret.h || ac.grid_h || 0);
    return { w, h, url: ret.url || (S.id ? `/api/seeds/${S.id}/retina` : "") };
  }

  function drawRetinaImage(canvas, w, h, url, force) {
    if (!canvas || !url || !w || !h) return;
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    const stamp = Math.floor(Date.now() / 900);
    if (!force && canvas.dataset.stamp === String(stamp)) return;
    const img = new Image();
    img.onload = () => {
      const g = canvas.getContext("2d");
      g.imageSmoothingEnabled = true;
      g.imageSmoothingQuality = "high";
      g.drawImage(img, 0, 0, w, h);
      canvas.dataset.stamp = String(stamp);
      canvas.dataset.live = "1";
    };
    img.onerror = () => { canvas.dataset.live = ""; };
    img.src = `${url}?t=${Date.now()}`;
  }

  function refreshRetina(sim) {
    const canvas = $("#sim-eyes");
    if (!canvas) return;
    const { w, h, url } = retinaShape(sim);
    const label = $("#sim-eyes-label");
    if (label) {
      label.textContent = w && h ? `retina ${w}×${h} · full frame` : "retina · waiting for a look";
    }
    if (!w || !h) return;
    const now = Date.now();
    if (now - retinaAt > 900) {
      retinaAt = now;
      drawRetinaImage(canvas, w, h, url, true);
    }
    const note = $("#sim-eyes-note");
    const per = (S.snap && S.snap.perception) || {};
    if (note) {
      note.textContent = per.frames
        ? `detail ${Number(per.detail || 0).toFixed(2)} · contours ${per.contours || 0}`
          + ` · depth ${Number(per.depth || 0).toFixed(2)} · ${Number(per.rate || 0).toFixed(1)} fps`
        : "no frame yet";
    }
    const full = $("#retina-full");
    if (full && !$("#retina-modal").hidden) drawRetinaImage(full, w, h, url, true);
  }

  function openRetina() {
    const modal = $("#retina-modal");
    const canvas = $("#retina-full");
    if (!modal || !canvas) return;
    const { w, h, url } = retinaShape(null);
    const label = $("#retina-modal-label");
    if (label) {
      label.textContent = w && h
        ? `retina ${w}×${h} · the exact frame the seed perceived`
        : "retina · no frame yet";
    }
    if (w && h) drawRetinaImage(canvas, w, h, url, true);
    modal.hidden = false;
  }

  function closeRetina() {
    const modal = $("#retina-modal");
    if (modal) modal.hidden = true;
  }

  /* Frame deltas: 64x48 luminance, 8x8 blocks, one 48-bit face hash. */
  function frameStats() {
    const video = $("#cam-video");
    const work = $("#cam-work");
    if (!video || !work || !video.videoWidth) return null;
    const ctx = work.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(video, 0, 0, 64, 48);
    const px = ctx.getImageData(0, 0, 64, 48).data;
    const lum = new Float32Array(64 * 48);
    let mean = 0;
    for (let i = 0; i < lum.length; i++) {
      const v = (px[i * 4] * 0.299 + px[i * 4 + 1] * 0.587 + px[i * 4 + 2] * 0.114) / 255;
      lum[i] = v;
      mean += v;
    }
    mean /= lum.length;
    let changed = 0, total = 0, sx = 0, sy = 0, sw = 0;
    if (S.prevLum) {
      for (let by = 0; by < 6; by++) {
        for (let bx = 0; bx < 8; bx++) {
          let d = 0;
          for (let y = 0; y < 8; y++) {
            for (let x = 0; x < 8; x++) {
              const i = (by * 8 + y) * 64 + (bx * 8 + x);
              d += Math.abs(lum[i] - S.prevLum[i]);
            }
          }
          d /= 64;
          total++;
          if (d > 0.045) { changed++; sx += bx * d; sy += by * d; sw += d; }
        }
      }
    }
    const motion = S.prevLum ? clamp((changed / Math.max(1, total)) * 1.8, 0, 1) : 0;
    const salience = S.prevLum ? clamp(Math.abs(mean - (S.prevMean || mean)) * 6 + motion * 0.4, 0, 1) : 0;
    const dx = sw > 0 ? (sx / sw) / 8 - 0.5 : 0;
    const dy = sw > 0 ? (sy / sw) / 6 - 0.5 : 0;

    let face = 0;
    let n = 0;
    for (let gy = 0; gy < 3; gy++) {
      for (let gx = 0; gx < 4; gx++) {
        let sum = 0, count = 0;
        for (let y = 0; y < 8; y++) {
          for (let x = 0; x < 8; x++) {
            const px0 = 16 + gx * 8 + x, py0 = 12 + gy * 8 + y;
            sum += lum[py0 * 64 + px0];
            count++;
          }
        }
        const q = Math.max(0, Math.min(15, Math.round((sum / count) * 15)));
        face += q * Math.pow(16, n);
        n++;
      }
    }
    /* The retina the engine reads: the video reduced to one luminance byte
     * per cell of the eye the seed has grown into. A 1024x768 eye gets
     * 1024x768 of real detail; the browser does the reduction and no image
     * ever leaves the page. The upload is capped at 1024 wide so a phone's
     * camera loop stays light - the engine accepts any frame up to its eye. */
    const ac = (S.snap && S.snap.acuity) || {};
    const eyeW = Math.max(4, Number(ac.grid_w) || 4);
    const eyeH = Math.max(3, Number(ac.grid_h) || 3);
    const GW = Math.min(eyeW, 1024);
    const GH = Math.max(3, Math.round(GW * eyeH / eyeW));
    if (!S.gridWork) {
      S.gridWork = document.createElement("canvas");
    }
    S.gridWork.width = GW;
    S.gridWork.height = GH;
    const gctx = S.gridWork.getContext("2d", { willReadFrequently: true });
    gctx.imageSmoothingEnabled = true;
    gctx.imageSmoothingQuality = "high";
    gctx.drawImage(video, 0, 0, GW, GH);
    const gpx = gctx.getImageData(0, 0, GW, GH).data;
    const gray = new Uint8Array(GW * GH);
    for (let i = 0; i < gray.length; i++) {
      gray[i] = Math.round(gpx[i * 4] * 0.299 + gpx[i * 4 + 1] * 0.587 + gpx[i * 4 + 2] * 0.114);
    }
    return { motion, presence: clamp((mean - 0.05) * 1.4, 0, 1), salience, dx, dy, face,
             gray: b64Bytes(gray), w: GW, h: GH };
  }

  /* A Uint8Array as base64, in chunks small enough for fromCharCode. */
  function b64Bytes(u8) {
    let out = "";
    const chunk = 0x8000;
    for (let i = 0; i < u8.length; i += chunk) {
      out += String.fromCharCode.apply(null, u8.subarray(i, i + chunk));
    }
    return btoa(out);
  }

  /* The engine publishes the sampling rate it wants, so the organ sharpens by
   * asking for frames more often as the seed grows. Never a stage switch. */
  function visionDelay() {
    const rate = Number((S.snap?.perception || {}).rate || 4) || 4;
    return Math.max(60, Math.min(500, Math.round(1000 / rate)));
  }

  async function visionTick() {
    const source = S.screenStream ? "screen" : "camera";
    if (!S.id || (!S.camStream && !S.screenStream)) return;
    const stats = frameStats();
    if (!stats) return;
    try {
      const preview = $("#cam-preview");
      if (preview && S.gridWork) {
        const pw = Math.min(256, S.gridWork.width);
        const ph = Math.max(3, Math.round(pw * S.gridWork.height / S.gridWork.width));
        if (preview.width !== pw) preview.width = pw;
        if (preview.height !== ph) preview.height = ph;
        const pctx = preview.getContext("2d");
        pctx.imageSmoothingEnabled = true;
        pctx.drawImage(S.gridWork, 0, 0, pw, ph);
      }
      const r = await post(`/api/seeds/${S.id}/vision`, { ...stats, source });
      if (r.vision) {
        const v = r.vision;
        const out = $("#vision-out");
        if (out) {
          out.textContent = `motion ${Number(v.motion).toFixed(2)} · bond match ${Number(v.match).toFixed(2)} · pressure ${Number(v.pressure || 0).toFixed(2)}`;
        }
        if (S.snap) {
          S.snap.senses = { ...(S.snap.senses || {}), vision: v };
          if (r.perception) S.snap.perception = r.perception;
          if (r.social) S.snap.social = r.social;
        }
        renderSenses();
      }
    } catch (e) {
      if (String(e.message).includes("disabled")) { stopVision(); toast("Camera and screen are disabled."); }
    }
  }

  function visionLoop() {
    if (S.visionTimer) { clearTimeout(S.visionTimer); S.visionTimer = null; }
    const step = async () => {
      if (!S.camStream && !S.screenStream) return;
      await visionTick().catch(() => {});
      if (!S.camStream && !S.screenStream) return;
      S.visionTimer = setTimeout(step, visionDelay());
    };
    S.visionTimer = setTimeout(step, 0);
  }

  async function startCam() {
    if (!S.id) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      toast("This browser has no camera capture (MediaDevices missing).");
      return;
    }
    if (Number((S.snap?.sensors || {}).cam_permission) === 2) {
      toast("Camera and screen are revoked — allow them in Sensory Organs first.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 320, height: 240 } });
      stopVision(true);
      S.camStream = stream;
      const video = $("#cam-video");
      video.srcObject = stream;
      await video.play();
      S.prevLum = null;
      await post(`/api/seeds/${S.id}/sensors`, { cam_live: true });
      visionLoop();
      toast("Eyes open. It sees motion, presence and faces — never stored images.");
      renderSenses();
      await refreshState();
    } catch (err) {
      toast("Camera unavailable: " + (err.message || err));
      stopVision();
    }
  }

  /* Watch Screen: the user shares a desktop window or tab. Same frame deltas,
   * same region grid, no screenshots kept anywhere. */
  async function startScreen() {
    if (!S.id) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
      toast("This browser cannot share a screen (getDisplayMedia missing).");
      return;
    }
    if (Number((S.snap?.sensors || {}).cam_permission) === 2) {
      toast("Camera and screen are revoked — allow them in Sensory Organs first.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getDisplayMedia({ video: true });
      stopVision(true);
      S.screenStream = stream;
      const track = stream.getVideoTracks()[0];
      if (track) track.addEventListener("ended", () => stopVision());
      const video = $("#cam-video");
      video.srcObject = stream;
      await video.play();
      S.prevLum = null;
      await post(`/api/seeds/${S.id}/sensors`, { screen_live: true, cam_live: true });
      visionLoop();
      toast("Watching the screen. It reads layout, contours and motion — never pixels.");
      renderSenses();
      await refreshState();
    } catch (err) {
      toast("Screen share cancelled: " + (err.message || err));
      stopVision();
    }
  }

  function stopVision(keepStream) {
    if (S.visionTimer) { clearTimeout(S.visionTimer); S.visionTimer = null; }
    if (S.camTimer) { clearInterval(S.camTimer); S.camTimer = null; }
    if (!keepStream) {
      if (S.camStream) { S.camStream.getTracks().forEach((t) => t.stop()); S.camStream = null; }
      if (S.screenStream) { S.screenStream.getTracks().forEach((t) => t.stop()); S.screenStream = null; }
      const video = $("#cam-video");
      if (video) video.srcObject = null;
    }
    S.prevLum = null;
    if (S.id) post(`/api/seeds/${S.id}/sensors`, { cam_live: false, screen_live: false }).catch(() => {});
    renderSenses();
  }

  const stopCam = () => stopVision();

  function playPcm(b64, rate) {
    try {
      const bin = atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      const i16 = new Int16Array(bytes.buffer);
      const Ctx = window.AudioContext || window.webkitAudioContext;
      const ctx = S.audioCtx || new Ctx();
      S.audioCtx = ctx;
      const buf = ctx.createBuffer(1, i16.length, rate || 16000);
      const ch = buf.getChannelData(0);
      for (let i = 0; i < i16.length; i++) ch[i] = i16[i] / 32768;
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(ctx.destination);
      src.start();
    } catch { /* audio unavailable */ }
  }

  /* The tract streams 40 ms frames. They go into a small WebAudio ring buffer
   * so pitch, breath and warmth run continuously across frames instead of
   * restarting at every chunk boundary. The microphone stays open throughout. */
  function tractCtx() {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!S.tractCtx) { S.tractCtx = new Ctx(); S.tractNext = 0; S.tractNodes = []; }
    if (S.tractCtx.state === "suspended") S.tractCtx.resume();
    return S.tractCtx;
  }

  function tractPush(b64, rate) {
    if (!b64) return;
    const ctx = tractCtx();
    const bin = atob(b64);
    if (!bin.length) return;
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const i16 = new Int16Array(bytes.buffer);
    const buf = ctx.createBuffer(1, i16.length, rate || 16000);
    const ch = buf.getChannelData(0);
    for (let i = 0; i < i16.length; i++) ch[i] = i16[i] / 32768;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    const at = Math.max(ctx.currentTime + 0.05, S.tractNext || 0);
    src.start(at);
    S.tractNext = at + buf.duration;
    S.tractNodes.push(src);
    src.onended = () => { S.tractNodes = S.tractNodes.filter((n) => n !== src); };
  }

  function stopSpeech() {
    if (S.tractStream) { try { S.tractStream.close(); } catch { /* already gone */ } S.tractStream = null; }
    (S.tractNodes || []).forEach((n) => { try { n.stop(); } catch { /* not started */ } });
    S.tractNodes = [];
    S.tractNext = 0;
    if (S.id) post(`/api/seeds/${S.id}/speech/stop`, {}).catch(() => {});
  }

  function tractOut(text) {
    const el = $("#tract-out");
    if (el) el.textContent = text;
  }

  async function speak(text) {
    if (!S.id || !text) return;
    const trimmed = String(text).slice(0, 400);
    stopSpeech();
    const url = `/api/seeds/${S.id}/speech/stream?text=${encodeURIComponent(trimmed)}`;
    const es = new EventSource(url);
    S.tractStream = es;
    S.tractFrames = 0;
    S.tractInterjects = 0;
    es.onmessage = (ev) => {
      let d;
      try { d = JSON.parse(ev.data); } catch { return; }
      if (d.held) {
        toast("Staying quiet — its restraint is high right now.");
        tractOut("Vocal tract: held back.");
        es.close();
        S.tractStream = null;
        return;
      }
      if (d.begin) {
        S.tractNext = 0;
        const ipa = String(d.ipa || "").trim();
        const shown = ipa.length > 72 ? ipa.slice(0, 72) + "…" : ipa;
        tractOut(`Vocal tract: ${d.plan} words · /${shown}/ · articulation ${Number(d.artic || 0).toFixed(2)}`);
        return;
      }
      if (d.pcm) { tractPush(d.pcm, d.rate); S.tractFrames++; }
      if (d.interjects) S.tractInterjects = d.interjects;
      if (d.pcm || d.interjects) {
        const bits = [`frame ${S.tractFrames}`];
        if (d.ph) bits.push(`/${d.ph}/ ${Math.round(d.f0 || 0)} Hz`);
        if (S.tractInterjects) bits.push(`yielded ${S.tractInterjects}× to your voice`);
        tractOut(`Vocal tract: ${bits.join(" · ")}`);
      }
      if (d.done) {
        es.close();
        S.tractStream = null;
        tractOut(`Vocal tract: silent · ${S.tractFrames} frames (${(S.tractFrames * 40 / 1000).toFixed(1)} s)` +
                 (S.tractInterjects ? ` · wove your voice in ${S.tractInterjects}×` : ""));
        if (S.tractInterjects) toast("It paused mid-thought to hear you, then wove your voice in.");
      }
    };
    es.onerror = () => {
      es.close();
      S.tractStream = null;
      tractOut("Vocal tract: stream closed.");
    };
  }

  /* Record 2.5 s of the user's own voice and anchor it to the bond. */
  async function bondVoice() {
    if (!S.id) return;
    const btn = $("#bond-voice-btn");
    let stream = null;
    try {
      if (btn) { btn.disabled = true; btn.textContent = "Listening…"; }
      stream = S.micStream || await navigator.mediaDevices.getUserMedia({ audio: true });
      const Ctx = window.AudioContext || window.webkitAudioContext;
      const ctx = new Ctx();
      const rate = ctx.sampleRate;
      if (ctx.state === "suspended") await ctx.resume();
      const src = ctx.createMediaStreamSource(stream);
      const node = ctx.createScriptProcessor(4096, 1, 1);
      const mute = ctx.createGain();
      mute.gain.value = 0;
      const chunks = [];
      node.onaudioprocess = (e) => chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
      src.connect(node);
      node.connect(mute);
      mute.connect(ctx.destination);
      await new Promise((resolve) => setTimeout(resolve, 2500));
      node.onaudioprocess = null;
      try { node.disconnect(); src.disconnect(); mute.disconnect(); } catch { /* already gone */ }
      await ctx.close();
      const total = chunks.reduce((n, c) => n + c.length, 0);
      if (total < rate * 0.6) throw new Error("that was too short — speak for a moment");
      const pcm = new Int16Array(total);
      let o = 0;
      for (const c of chunks) {
        for (let i = 0; i < c.length; i++) {
          const v = clamp(c[i], -1, 1);
          pcm[o++] = v < 0 ? v * 0x8000 : v * 0x7fff;
        }
      }
      const res = await post(`/api/seeds/${S.id}/bond_voice`, { pcm: b64FromInt16(pcm), rate });
      if (res && res.ok) {
        toast("Bonded. It knows your voice now — training audio can never overwrite it.");
        await refreshState();
      } else {
        toast((res && res.error) || "Could not bond that voice.");
      }
    } catch (e) {
      toast("Bond my voice: " + (e.message || e));
    } finally {
      if (stream && !S.micStream) stream.getTracks().forEach((t) => t.stop());
      if (btn) { btn.disabled = false; btn.textContent = "Bond My Voice"; }
      renderSenses();
    }
  }

  function initSenses() {
    const micSel = $("#mic-perm");
    if (micSel) micSel.onchange = () => setPermission("mic", micSel.value);
    const camSel = $("#cam-perm");
    if (camSel) camSel.onchange = () => setPermission("cam", camSel.value);
    const micBtn = $("#mic-btn");
    if (micBtn) micBtn.onclick = () => (S.micStream ? stopMic() : startMic());
    const camBtn = $("#cam-btn");
    if (camBtn) camBtn.onclick = () => (S.camStream ? stopCam() : startCam());
    const screenBtn = $("#screen-btn");
    if (screenBtn) {
      const canShare = !!(navigator.mediaDevices && navigator.mediaDevices.getDisplayMedia);
      screenBtn.hidden = !canShare;
      screenBtn.onclick = () => (S.screenStream ? stopVision() : startScreen());
    }
    const bondBtn = $("#bond-voice-btn");
    if (bondBtn) bondBtn.onclick = () => bondVoice();
    const voiceBtn = $("#voice-btn");
    if (voiceBtn) {
      voiceBtn.onclick = async () => {
        S.voiceOn = !S.voiceOn;
        if (S.voiceOn) {
          const Ctx = window.AudioContext || window.webkitAudioContext;
          if (!S.audioCtx) S.audioCtx = new Ctx();
          if (S.audioCtx.state === "suspended") await S.audioCtx.resume();
          toast("Voice on — it will speak its replies aloud.");
        }
        renderSenses();
      };
    }
  }
  function stopSenses() {
    stopMic();
    stopCam();
  }

  /* --------------------------------------------------------------- cortex */
  const SEEN_ANCHORS = new Set();
  function renderAnchors(map) {
    const ul = $("#cx-anchors");
    if (!ul) return;
    const known = new Set(map.map((t) => t.label));
    if (!map.length) {
      ul.innerHTML = `<li class="innate">no anchors grown yet</li>`;
      return;
    }
    ul.innerHTML = map.map((t) => {
      const fresh = !SEEN_ANCHORS.has(t.label);
      return `<li class="${t.innate ? "innate" : "evolved"}${fresh ? " new" : ""}" title="${t.innate ? "innate anchor" : "grown by the seed"}: ${t.words || 0} words filed, ${t.subtree || 0} sub-clusters">`
        + `<b>${esc(t.label)}</b><span>${t.words || 0}</span></li>`;
    }).join("");
    for (const label of known) SEEN_ANCHORS.add(label);
    for (const label of [...SEEN_ANCHORS]) if (!known.has(label)) SEEN_ANCHORS.delete(label);
  }

  function renderCortex() {
    const s = S.snap;
    const c = s?.cortex || {};
    const awake = !!c.awake;
    $("#cx-status").textContent = awake ? "awake" : "dormant";
    $("#cx-status").classList.toggle("ok", awake);
    $("#cx-note").textContent = awake
      ? `${c.clusters || 0} clusters, ${c.trunks || 0} anchors and ${c.branches || 0} sub-clusters stream from cortex.mmap. It grows and folds its own anchors every night.`
      : `Dormant until Womb Exit (${fmt(s?.x_params || 0)}). Only the Heart runs before that.`;
    $("#cx-clusters").textContent = c.clusters || 0;
    $("#cx-nodes").textContent = c.nodes || 0;
    /* The anchors are whatever the seed holds right now, not a fixed seven:
     * it promotes dense wedges into anchors of its own and folds away the
     * ones it stopped using. */
    const trunks = Number(c.trunks || 0);
    const branches = Number(c.branches || 0);
    $("#cx-trunks").textContent = trunks;
    $("#cx-branches").textContent = branches;
    const splitEl = $("#cx-split");
    if (splitEl) {
      splitEl.textContent = c.split_at || "—";
      splitEl.title = "Adaptive: the organ buds a new sub-cluster sooner as it fills.";
    }
    const reshape = $("#cx-reshape");
    if (reshape) {
      const spawned = Number(c.spawned || 0);
      const merged = Number(c.merged || 0);
      const pruned = Number(c.pruned_roots || 0);
      const nights = Number(c.reshapes || 0);
      reshape.textContent = nights
        ? `${nights} night(s) reshaped · +${spawned} grown · ${merged} folded · ${pruned} pruned`
        : "no night has reshaped it yet";
    }
    /* The predictive core: how well it guesses the next word, and how much
     * it has read to get there. */
    const px = c.predict || {};
    const lossEl = $("#px-loss");
    if (lossEl) lossEl.textContent = px.ready ? Number(px.loss || 0).toFixed(2) : "—";
    const tokEl = $("#px-tokens");
    if (tokEl) tokEl.textContent = fmt(px.tokens || 0);
    const vocabEl = $("#px-vocab");
    if (vocabEl) vocabEl.textContent = fmt(px.vocab || 0);
    const shapeEl = $("#px-shape");
    if (shapeEl) {
      shapeEl.textContent = px.dim ? `${px.dim}-d · ${px.window} words` : "—";
      shapeEl.title = px.order ? `backoff down to ${px.order}-word contexts` : "";
    }
    renderAnchors(Array.isArray(c.trunk_map) ? c.trunk_map : []);
    $("#cx-disk").textContent = fmtBytes(c.disk_bytes || 0);
    $("#cx-learned").textContent = `${c.learned || 0} learned · ${c.pruned || 0} pruned · ${c.sleeps || 0} sleeps`;
    const budget = Number(c.budget_bytes || c.max_bytes || 10e9);
    const cap = $("#cx-cap");
    if (cap && document.activeElement !== cap) cap.value = String(bytesToSlider(budget));
    $("#cx-cap-out").textContent = fmtBytes(budget);
    const typed = $("#cx-budget");
    if (typed && document.activeElement !== typed) {
      typed.value = "";
      typed.placeholder = "e.g. " + fmtBytes(budget);
    }
    const dirInput = $("#cx-dir");
    if (dirInput && document.activeElement !== dirInput) dirInput.placeholder = c.dir || "storage folder (optional)";
    $("#cx-free").textContent = `free ${fmtBytes(c.free_bytes || 0)} · ${c.dir || ""}`;
    const btn = $("#cx-sleep");
    if (btn) btn.disabled = !awake;
  }

  const CX_LO = Math.log10(256e6);   // 256 MB
  const CX_HI = Math.log10(500e9);   // 500 GB (typed budgets may go higher)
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

  /* ---------------------------------------------------------------- bond */
  function renderBond() {
    const s = S.snap;
    const b = s?.bond || {};
    const chip = $("#bond-chip");
    chip.textContent = b.callsign || "unbound";
    chip.classList.toggle("ok", !!b.callsign);
    $("#bond-warmth").textContent = Number(b.warmth || 0).toFixed(2);
    $("#bond-trust").textContent = Number(b.trust || 0).toFixed(2);
    $("#bond-sessions").textContent = b.sessions || 0;
    $("#bond-note").textContent = b.callsign
      ? `Recognised across sessions. ${b.sessions || 0} return(s) remembered.`
      : "A bond forms from lived experience, never a forced role.";
    const input = $("#callsign");
    if (input && document.activeElement !== input) input.value = b.callsign || "";
    const glyphs = $("#bond-glyphs");
    glyphs.innerHTML = (b.shared_glyphs || [])
      .map((g) => `<span>${esc(g)}</span>`)
      .join("");
    const ul = $("#bond-projects");
    ul.innerHTML = "";
    for (const p of (b.projects || []).slice().reverse()) {
      const li = document.createElement("li");
      li.innerHTML = `<span>${esc(p.kind)}</span><b>${esc(p.title || "")}</b>`;
      ul.appendChild(li);
    }
  }

  /* ----------------------------------------------------------- inventions */
  function renderInvention() {
    const s = S.snap;
    const inv = s?.invention || {};
    const lv = Number(inv.level || 0);
    const chip = $("#inv-chip");
    chip.textContent = inv.level_name || "locked";
    chip.classList.toggle("ok", lv > 0);
    $("#inv-note").textContent =
      lv === 0
        ? `Locked until womb exit (${fmt(s?.x_params || 0)}). The loop stays dormant in the womb.`
        : lv === 1
        ? "Guided play: it experiments with visual bodies, SVG/Canvas art and widgets while it sleeps."
        : "Full studio: it conceives, codes, runs, repairs and saves its own mini-apps.";
    const toggle = $("#invention-toggle");
    if (toggle && document.activeElement !== toggle) toggle.checked = !!inv.enabled;
    if (toggle) toggle.disabled = lv === 0;
    $("#invention-note").textContent = lv === 0
      ? "locked until womb exit"
      : inv.enabled
      ? `on · ${inv.count || 0} built`
      : "off";
    const list = $("#invention-list");
    list.innerHTML = "";
    for (const c of (inv.inventions || []).slice().reverse()) {
      list.appendChild(creationCard(c, true));
    }
    if (!list.children.length) {
      list.innerHTML = `<div class="muted small">${
        lv === 0 ? "Nothing yet. It is still forming its first language." : "No inventions yet — give it a sleep."
      }</div>`;
    }
  }

  function creationCard(c, openInTab) {
    const card = document.createElement("div");
    card.className = "card";
    const label = c.kind === "invention" ? (c.title || "invention") : c.kind;
    card.innerHTML = `<div class="kind">${esc(label)}</div>
      <div>${esc(c.mood || "")}${c.tests ? " · " + esc(c.tests) : ""}</div>
      <div class="when">${timeAgo(c.created)}</div>`;
    card.onclick = async () => {
      const url = `/api/seeds/${S.id}/creations/${encodeURIComponent(c.file)}`;
      if (openInTab || c.kind === "invention") {
        window.open(url, "_blank", "noopener");
        return;
      }
      try {
        const res = await fetch(url);
        const html = await res.text();
        if (c.kind === "toy") $("#toy-frame").srcdoc = html;
        else $("#body-frame").srcdoc = html;
        toast("Loaded creation from " + timeAgo(c.created));
      } catch (e) { toast("load failed"); }
    };
    return card;
  }

  function parseBytes(text) {
    const m = String(text || "").trim().toLowerCase().match(/^([\d.]+)\s*(tb|gb|mb|kb|t|g|m|k|b)?$/);
    if (!m) return 0;
    const mult = { b: 1, k: 1e3, kb: 1e3, m: 1e6, mb: 1e6, g: 1e9, gb: 1e9, t: 1e12, tb: 1e12 };
    return Math.round(parseFloat(m[1]) * (mult[m[2] || "b"] || 1));
  }

  /* --------------------------------------------------------------- organs */
  function renderOrgans() {
    const s = S.snap;
    const o = s?.organs || {};
    $("#org-tier").textContent = o.tier || "open";
    $("#org-tier").classList.add("ok");
    $("#org-note").textContent =
      "Every organ is available from the first breath. Each call passes the value "
      + "gate and the sandbox, and the seed may author, test and register its own.";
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
    const og = s?.organogenesis || {};
    const grown = $("#org-grown");
    if (grown) {
      const list = og.organs || [];
      grown.textContent = og.grown
        ? `${og.grown} organ(s) grown by itself during sleep` + (list.length
          ? " · " + list.map((x) => x.kind || x.name).join(", ") : "")
        : (og.on === false ? "growing its own organs is switched off"
          : `it grows one when a bottleneck shows, every ${og.next_in || 3} night(s)`);
    }
    const trust = o.trust || {};
    for (const k of ["sandbox", "workspace", "external"]) {
      const el = $("#trust-" + k);
      if (el && document.activeElement !== el) el.checked = !!trust[k];
    }
    $("#forge-btn").disabled = !o.forging;
    $("#forge-purpose").disabled = !o.forging;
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

  /* Slider spans 1M .. 10Q on a log scale; the typed box accepts any value. */
  const SLIDER_LO = 6;
  const SLIDER_HI = Math.log10(1e16);
  function paramsToSlider(p) {
    p = Math.max(1e6, Number(p) || 1e6);
    return clamp(Math.round(((Math.log10(p) - SLIDER_LO) / (SLIDER_HI - SLIDER_LO)) * 1000), 0, 1000);
  }
  function sliderToParams(v) {
    return Math.round(Math.pow(10, SLIDER_LO + (Number(v) / 1000) * (SLIDER_HI - SLIDER_LO)));
  }

  const PACE_LO = Math.log(0.25);
  const PACE_CEIL = 20;
  /* A 2 GB+ workspace unlocks 20x. The ceiling comes from the server, so the
     slider never offers a pace the engine's workspace cannot carry. */
  function paceHi() {
    const ceil = Number(S.snap?.pace_ceiling || 5);
    return Math.log(clamp(ceil, 5, PACE_CEIL));
  }
  function sliderToPace(v) {
    const t = clamp(Number(v) / 100, 0, 1);
    return Math.round(Math.exp(PACE_LO + t * (paceHi() - PACE_LO)) * 100) / 100;
  }
  function paceToSlider(p) {
    const t = (Math.log(clamp(Number(p) || 1, 0.25, PACE_CEIL)) - PACE_LO) / (paceHi() - PACE_LO);
    return clamp(Math.round(t * 100), 0, 100);
  }
  /* The pace each size of machine carries at 1:1. The server owns the ladder;
     this mirror only fills the guide before the first snapshot arrives. */
  function recommendedPace(mb) {
    if (mb >= 16384) return 20;
    if (mb >= 8192) return 10;
    if (mb >= 2048) return 3;
    return 1;
  }

  function fmtPace(p) {
    const n = Number(p) || 1;
    return (n < 1 ? n.toFixed(2) : n.toFixed(1)).replace(/\.0$/, "") + "x";
  }

  function renderChoices() {
    const ul = $("#choices");
    const all = (S.snap?.choices || []).slice().reverse();
    const more = $("#choices-more");
    if (more) more.classList.toggle("hidden", all.length <= S.choiceLimit);
    const list = all.slice(0, S.choiceLimit);
    if (!changed("choices", [S.choiceLimit, list])) return;
    /* Re-rendering an open list must not jump it back to the top. */
    const keep = ul.scrollTop;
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
    ul.scrollTop = keep;
  }

  let lexTimer = null;
  let lexAt = 0;
  let lexCount = -1;
  async function loadLexicon(force) {
    if (!S.id) return;
    /* The lexicon only changes when the seed coins or learns a word, so the
     * panel is refreshed on that signal at most every few seconds. */
    const now = Date.now();
    const count = Number(S.snap?.lex_count ?? -1);
    if (!force && count === lexCount && now - lexAt < 4000) return;
    lexCount = count;
    lexAt = now;
    clearTimeout(lexTimer);
    lexTimer = setTimeout(async () => {
      try {
        const data = await api(`/api/seeds/${S.id}/lexicon?limit=${S.lexLimit}`);
        const items = (data.lexicon || []).slice(0, S.lexLimit);
        const more = $("#lex-more");
        if (more) more.classList.toggle("hidden", items.length < S.lexLimit);
        if (!changed("lexicon", [S.lexLimit, items])) return;
        const ul = $("#lexicon");
        const keep = ul.scrollTop;
        ul.innerHTML = "";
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
        ul.scrollTop = keep;
      } catch { /* ignore */ }
    }, 120);
  }

  /* -------------------------------------------------------------- anchors */
  /* The seven resonant wedges as the engine reports them: what each one hears
   * at, how deep it has grown, how far it reaches, how clearly it hears and
   * how many glyphs it has taken. Nothing is inferred here. */
  function renderAnchors(s) {
    const ul = $("#anchors");
    if (!ul) return;
    const a = s?.anchors || {};
    const list = a.list || [];
    if (!changed("anchors", [list.map((x) => [x.name, x.depth, x.clarity, x.captured]),
                             a.last_capture])) return;
    ul.innerHTML = "";
    for (let i = 0; i < list.length; i++) {
      const x = list[i];
      const li = document.createElement("li");
      li.className = Number(a.last_capture) === i ? "hot" : "";
      const hue = 190 - 150 * clamp((Number(x.omega) - 0.15) / 2.05, 0, 1);
      li.innerHTML = `<span class="dot" style="background:hsl(${hue.toFixed(0)},70%,58%);
          opacity:${(0.35 + 0.65 * clamp(Number(x.clarity) || 0, 0, 1)).toFixed(2)}"></span>
        <span class="nm">${esc(x.name)}</span>
        <span class="depth">${Number(x.depth || 0).toFixed(2)}</span>
        <span>${Number(x.radius || 0).toFixed(2)}r</span>
        <span class="heard">${x.captured || 0}×</span>`;
      li.title = `ω ${Number(x.omega).toFixed(2)} Hz · depth ${Number(x.depth).toFixed(3)}`
        + ` · radius ${Number(x.radius).toFixed(3)} · clarity ${Number(x.clarity).toFixed(2)}`;
      ul.appendChild(li);
    }
    const note = $("#anchor-note");
    if (note) {
      const n = Number(a.resonance_events || 0);
      note.textContent = n
        ? `${n} waves resolved · ${a.captures || 0} captured by a wedge · `
          + `${a.uncaptured || 0} passed through none`
        : "Seven resonant wedges, each on its own orbit.";
    }
  }

  /* ---------------------------------------------------------------- radar */
  function drawRadar() {
    const c = $("#radar");
    /* Nothing off-screen is drawn: an inactive tab costs zero frames. */
    if (!c || S.view !== "growth" || document.hidden) return;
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
    // The seven faculty anchors: their own orbit, their own depth, their own
    // frequency. A wedge that just took a wave glows.
    const anchors = (s?.anchors?.list || []);
    const lastCap = Number(s?.anchors?.last_capture ?? -1);
    for (let i = 0; i < anchors.length; i++) {
      const a = anchors[i];
      const ang = -Math.PI / 2 + ((Number(a.omega) - 0.15) / 2.05) * Math.PI * 2;
      const rr = R * clamp(Number(a.radius) || 0, 0, 0.98);
      const x = cx + Math.cos(ang) * rr, y = cy + Math.sin(ang) * rr;
      const depth = clamp(Number(a.depth) || 0, 0, 1);
      const clarity = clamp(Number(a.clarity) || 0, 0, 1);
      ctx.beginPath();
      ctx.arc(x, y, 2.2 + 3.4 * depth, 0, Math.PI * 2);
      ctx.fillStyle = `hsla(${(190 - 150 * clamp((Number(a.omega) - 0.15) / 2.05, 0, 1)).toFixed(0)},
        70%, 58%, ${(0.30 + 0.55 * clarity).toFixed(2)})`;
      ctx.fill();
      if (i === lastCap) {
        ctx.beginPath();
        ctx.arc(x, y, 6 + 4 * depth, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(255,196,107,.75)";
        ctx.lineWidth = 1;
        ctx.stroke();
      }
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
  setInterval(() => { drawRadar(); }, 1200);

  /* ----------------------------------------------------------------- chat */
  function pushSeedMessage(text, meta) {
    S.chat.push({ role: "seed", text, meta, t: Date.now() });
    renderChat();
    if (S.voiceOn && text) speak(text);
  }
  function pushUserMessage(text) {
    S.chat.push({ role: "user", text, meta: null, t: Date.now() });
    renderChat();
  }

  /* The log grows by appending, never by rebuilding: wiping innerHTML on every
   * tick reset the scroll position and yanked the reader back to the bottom.
   * Appending also keeps the DOM cheap on low-end devices. */
  let chatKey = "";
  let chatRendered = 0;
  function chatStuck(log) {
    return log.scrollHeight - log.scrollTop - log.clientHeight < 56;
  }
  function chatMessageNode(m) {
    const div = document.createElement("div");
    const pending = !!(m.meta && m.meta.pending);
    const quiet = !!(m.meta && m.meta.quiet);
    div.className = "msg " + m.role + (m.meta && m.meta.accepted === 0 ? " declined" : "")
      + (quiet ? " quiet" : "") + (pending ? " pending" : "");
    const who = m.role === "seed" ? (S.snap ? S.snap.name : "seed")
      : m.role === "tutor" ? "tutor" : "you";
    const tags = [];
    if (pending) tags.push('<span class="msg-tag">thinking…</span>');
    if (m.meta && m.meta.proactive) tags.push('<span class="msg-tag">spoke first</span>');
    if (m.meta && m.meta.lesion && m.meta.lesion !== "none") {
      tags.push(`<span class="msg-tag lesion">speech: ${esc(m.meta.lesion)}</span>`);
    }
    if (quiet) tags.push('<span class="msg-tag quiet">quiet · no words from the speaking region</span>');
    if (m.meta && m.meta.babble) tags.push('<span class="msg-tag babble">babble · not learned back</span>');
    const body = (pending || quiet) ? "…" : m.text;
    div.innerHTML = `<div class="who">${esc(who)} ${tags.join(" ")}</div><div class="text">${esc(body)}</div>`;
    /* Code the seed wrote is shown as code, not as a sentence with fences. */
    if (m.meta && m.meta.code) {
      const pre = document.createElement("pre");
      pre.className = "code" + (m.meta.code_ok === false ? " bad" : "");
      pre.textContent = m.meta.code;
      div.appendChild(pre);
      if (m.meta.code_ok === false && m.meta.code_error) {
        const note = document.createElement("div");
        note.className = "code-note";
        note.textContent = "does not parse yet: " + m.meta.code_error;
        div.appendChild(note);
      }
    }
    if (m.meta && S.showMentalese) div.appendChild(buildXray(m.meta));
    return div;
  }
  function renderChat() {
    const log = $("#chat-log");
    if (!log) return;
    const stick = chatStuck(log);
    const key = `${S.id}|${S.showMentalese ? 1 : 0}`;
    const rebuild = key !== chatKey || chatRendered > S.chat.length;
    if (rebuild) {
      chatKey = key;
      chatRendered = 0;
      log.innerHTML = "";
    }
    if (!S.chat.length) {
      if (rebuild || !log.firstChild) {
        const hint = document.createElement("div");
        hint.className = "muted small";
        hint.style.padding = "10px 2px";
        hint.textContent = "Your seed will speak first when it has something to say.";
        log.appendChild(hint);
      }
      return;
    }
    if (rebuild) log.innerHTML = "";
    const hint = log.firstChild;
    if (hint && hint.classList && hint.classList.contains("muted")) hint.remove();
    for (let i = chatRendered; i < S.chat.length; i++) log.appendChild(chatMessageNode(S.chat[i]));
    chatRendered = S.chat.length;
    /* Only follow the newest message when the reader is already at the bottom,
     * so scrolling back through the conversation is never interrupted. */
    if (stick) log.scrollTop = log.scrollHeight;
  }

  function buildXray(meta) {
    const wrap = document.createElement("details");
    wrap.className = "xray";
    wrap.open = true;
    const chips = (meta.trace || "").split(/\s{2,}/).filter(Boolean).map((tok) => {
      const idx = tok.indexOf("·");
      const g = idx >= 0 ? tok.slice(0, idx) : tok;
      const gloss = idx >= 0 ? tok.slice(idx + 1) : "";
      return `<span class="glyph">${esc(g)} <small>${esc(gloss)}</small></span>`;
    }).join("");
    wrap.innerHTML = `
      <summary>Mentalese thought stream</summary>
      <div class="glyphs">${chips || '<span class="muted small">silence</span>'}</div>
      <div class="metrics">
        <span>free energy <b>${Number(meta.free_energy).toFixed(2)}</b></span>
        <span>harmony <b>${Number(meta.harmony).toFixed(2)}</b></span>
        <span>liquid ticks <b>${meta.ticks}</b></span>
        <span>spikes <b>${meta.spikes}</b></span>
        <span>nearest basin <b>${esc(meta.basin || "—")}</b>${meta.basin_resonance != null ? " " + Number(meta.basin_resonance).toFixed(2) : ""}</span>
        <span>stage <b>${esc(meta.stage_name || meta.stage)}</b></span>
      </div>${xrayMind()}`;
    return wrap;
  }

  /* What the engine was holding while it spoke: the inner monologue it walked
   * and the senses it fused into the words. */
  function xrayMind() {
    const c = (S.snap && S.snap.cognition) || {};
    const wm = c.working_memory || {};
    const b = c.binding || {};
    const chain = (wm.chain || []).map((w) =>
      `<span class="glyph">${esc(w.glyph || "?")} <small>${esc(w.gloss || "")}</small></span>`).join("");
    const fused = (b.top || []).map((e) =>
      `<span class="glyph">${esc(e.glyph || "·")} <small>${esc(e.word || "")} · ${esc(e.kind)}</small></span>`).join("");
    if (!chain && !fused) return "";
    return `<h4>Behind the words</h4>
      <div class="glyphs">${chain || '<span class="muted small">no chain settled</span>'}</div>
      <div class="metrics">
        <span>monologue depth <b>${wm.depth || 0}/${wm.capacity || 0}</b></span>
        <span>Δ free energy <b>${wm.depth ? Number(wm.delta).toFixed(3) : "—"}</b></span>
        <span>fused senses <b>${b.edges || 0}</b></span>
        <span>strong bindings <b>${b.strong || 0}</b></span>
      </div>
      ${fused ? `<div class="glyphs">${fused}</div>` : ""}`;
  }

  function applyChatReply(rid, data) {
    const r = data || {};
    const quiet = !!r.quiet || !String(r.reply || "").trim();
    const meta = {
      trace: r.trace, free_energy: r.free_energy, harmony: r.harmony,
      ticks: r.ticks, spikes: r.spikes, accepted: r.accepted,
      basin: r.basin, basin_resonance: r.basin_resonance,
      stage: r.stage, stage_name: STAGE_NAME[r.stage] || "womb",
      source: r.source, code: r.code || "", code_ok: r.code_ok,
      code_error: r.code_error || "",
      lesion: r.lesion, lesion_note: r.lesion_note,
      mood: r.mood, goal: r.goal,
      quiet, quiet_source: quiet ? (r.quiet_source || "") : "",
      babble: !!r.babble,
    };
    const idx = S.chat.findIndex((m) => m && m.meta && m.meta.rid === rid);
    const msg = { role: "seed", text: quiet ? "…" : String(r.reply || "…"), meta, t: Date.now() };
    if (idx >= 0) S.chat[idx] = msg; else S.chat.push(msg);
    chatKey = "";
    renderChat();
    if (quiet) toast("Quiet — its speaking region produced no words.");
    if (r.error) toast("chat failed: " + r.error);
    if (r.accepted === false) toast("The seed declined that input on its own judgment.");
    refreshState();
  }

  async function sendChat(text) {
    if (!text.trim() || !S.id || S.chatBusy) return;
    S.chatBusy = true;
    const rid = "c" + Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
    pushUserMessage(text);
    pushSeedMessage("", { pending: true, rid });
    $("#chat-input").value = "";
    const btn = $("#chat-form button");
    const label = btn ? btn.textContent : "Send";
    if (btn) { btn.disabled = true; btn.textContent = "Sending…"; }
    try {
      const r = await post(`/api/seeds/${S.id}/chat`, { text, rid });
      if (!r.pending && (r.reply !== undefined || r.quiet !== undefined)) {
        const ent = r.entity || {};
        applyChatReply(rid, Object.assign({}, r, {
          lesion: ent.lesion, lesion_note: ent.lesion_note,
          mood: ent.mood, goal: ent.goal,
        }));
      }
    } catch (e) {
      const idx = S.chat.findIndex((m) => m && m.meta && m.meta.rid === rid);
      if (idx >= 0) S.chat.splice(idx, 1);
      chatKey = "";
      renderChat();
      toast("chat failed: " + e.message);
    } finally {
      S.chatBusy = false;
      if (btn) { btn.disabled = false; btn.textContent = label || "Send"; }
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
    if (!changed("gallery", list.map((c) => c.id || c.title))) return;
    g.innerHTML = "";
    if (!list.length) {
      g.innerHTML = `<div class="muted small">No creations yet.</div>`;
      return;
    }
    for (const c of list) g.appendChild(creationCard(c, false));
  }

  /* --------------------------------------------------------------- wiring */
  function wire() {
    initSenses();
    $("#new-seed").onclick = async () => {
      const name = prompt("Name your new seed:", "Sprout " + (S.seeds.length + 1));
      if (!name) return;
      try {
        const r = await post("/api/seeds", { name });
        await loadSeeds();
        await selectSeed(r.id, true);
      } catch (e) { toast("create failed: " + e.message); }
    };

    // The eye opens the retina at full size; the modal is the same pixels,
    // drawn as large as the screen allows.
    const eye = $("#sim-eyes");
    if (eye) {
      eye.onclick = openRetina;
      eye.style.cursor = "zoom-in";
      eye.title = "open the full retina";
    }
    const eyeFull = $("#sim-eyes-full");
    if (eyeFull) {
      eyeFull.onclick = (e) => { e.preventDefault(); openRetina(); };
    }
    const eyeClose = $("#retina-modal-close");
    if (eyeClose) eyeClose.onclick = closeRetina;
    const modal = $("#retina-modal");
    if (modal) {
      modal.addEventListener("click", (e) => { if (e.target === modal) closeRetina(); });
    }
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeRetina(); });

    $("#export-seed").onclick = exportSeed;
    $("#import-seed").onclick = () => $("#import-file").click();
    $("#import-file").onchange = (e) => importSeed(e.target.files && e.target.files[0]);

    $$("#tabs button").forEach((b) => { b.onclick = () => switchView(b.dataset.view); });

    $("#chat-form").onsubmit = (e) => {
      e.preventDefault();
      sendChat($("#chat-input").value);
    };
    $$("#chat-chips button").forEach((b) => {
      b.onclick = () => {
        const input = $("#chat-input");
        if (input) input.value = b.dataset.say || "";
        sendChat(b.dataset.say || "");
      };
    });
    $("#show-mentalese").onchange = (e) => {
      S.showMentalese = e.target.checked;
      renderChat();
    };
    $("#greet-btn").onclick = async () => {
      if (!S.id) return;
      try {
        const r = await post(`/api/seeds/${S.id}/greet`);
        const meta = {
          trace: r.trace, free_energy: r.free_energy, harmony: r.harmony,
          ticks: r.ticks, spikes: r.spikes, accepted: 1, stage: r.stage,
          basin: r.basin, basin_resonance: r.basin_resonance,
          stage_name: STAGE_NAME[r.stage] || "womb",
        };
        if (r.invention) meta.invention = r.invention;
        pushSeedMessage(r.reply, meta);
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

    $("#web-btn").onclick = () => addToStream();
    const topic = $("#web-topic");
    if (topic) topic.addEventListener("keydown", (e) => { if (e.key === "Enter") addToStream(); });
    const online = $("#web-online");
    if (online) online.onchange = () => streamDo("online", online.checked);
    const probeBtn = $("#unseen-run");
    if (probeBtn) probeBtn.onclick = async () => {
      probeBtn.disabled = true;
      try {
        const r = await streamDo("probe");
        if (r && S.snap) {
          const { rows, ...summary } = r;
          S.snap.unseen = summary;
          renderUnseen(S.snap);
          toast(`Unseen: ${summary.good || 0}/${summary.count || 0} useful answers.`);
        }
      } finally { probeBtn.disabled = false; }
    };

    $("#choices-more").onclick = () => {
      S.choiceLimit = Math.min(40, S.choiceLimit + 8);
      forget("choices");
      renderChoices();
    };
    $("#lex-more").onclick = () => {
      S.lexLimit = Math.min(120, S.lexLimit + 20);
      forget("lexicon");
      loadLexicon(true);
    };
    $("#controls-btn").onclick = () => setDrawer(!drawerOpen());
    $("#drawer-close").onclick = () => setDrawer(false);
    $("#sidebar-backdrop").onclick = () => setDrawer(false);
    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape") return;
      if (drawerOpen()) setDrawer(false);
    });

    // The fields follow the provider: cloudflare names an account and a token,
    // everything else names a base url. The gateway path is composed by the
    // server, never typed here.
    const CF_GATEWAY = "https://api.cloudflare.com/client/v4/accounts/<account id>/ai/v1/chat/completions";
    function syncLlmFields() {
      const provider = $("#llm-provider").value;
      const cf = provider === "cloudflare";
      const base = $("#llm-base");
      const account = $("#llm-account");
      const key = $("#llm-key");
      const model = $("#llm-model");
      if (base) {
        base.hidden = cf;
        base.placeholder = provider === "local" ? "http://127.0.0.1:11434/v1"
                                                : "https://api.example.com/v1";
      }
      if (account) {
        account.hidden = !cf;
        account.placeholder = "account id (32 characters)";
      }
      if (key) key.placeholder = cf ? "api token (required)" : "api token (optional)";
      if (model) {
        model.placeholder = cf ? "@cf/meta/llama-3.2-3b-instruct" : "model";
      }
      const hint = $("#llm-hint");
      if (hint) {
        hint.textContent = cf
          ? `Posts to ${CF_GATEWAY} with your token as a Bearer header. Paste the id on its own, `
            + "quoted, or the whole gateway url — all three are read."
          : "Any OpenAI-compatible /v1 base url. Nothing is sent anywhere until you add it.";
      }
    }
    $("#llm-provider").onchange = syncLlmFields;
    syncLlmFields();

    $("#llm-add-btn").onclick = () => {
      const provider = $("#llm-provider").value;
      const body = {
        provider,
        label: $("#llm-label").value.trim() || provider,
        base_url: $("#llm-base").value.trim(),
        model: $("#llm-model").value.trim(),
      };
      const key = $("#llm-key").value.trim();
      if (provider === "cloudflare") {
        const account = ($("#llm-account").value || "").trim();
        if (!account) {
          $("#llm-note").textContent = "paste the account id (32 characters) or the gateway url";
          return;
        }
        if (!key) {
          $("#llm-note").textContent = "paste the api token for this account";
          return;
        }
        body.account_id = account;
        body.api_token = key;
        delete body.base_url;
        delete body.api_key;
      } else if (key) {
        body.api_key = key;
      }
      $("#llm-key").value = "";
      poolAction("add", body);
    };
    const tutorOn = $("#tutor-on");
    if (tutorOn) tutorOn.onchange = () => tutorAction("enable", { value: tutorOn.checked });
    const tutorPause = $("#tutor-pause");
    if (tutorPause) tutorPause.onchange = () => tutorAction("pause", { value: tutorPause.checked });
    const tutorSave = $("#tutor-save");
    if (tutorSave) {
      tutorSave.onclick = async () => {
        const text = ($("#tutor-prompt").value || "").trim();
        const r = await tutorAction("prompt", { text });
        if (r) toast(text ? "tutor prompt saved" : "empty prompt — the default is used");
      };
    }
    const tutorReset = $("#tutor-reset");
    if (tutorReset) {
      tutorReset.onclick = async () => {
        const r = await tutorAction("reset", {});
        if (r && r.tutor) {
          const box = $("#tutor-prompt");
          if (box) box.value = r.tutor.prompt || "";
          toast("tutor prompt reset to the default");
        }
      };
    }
    const tutorTurn = $("#tutor-turn");
    if (tutorTurn) {
      tutorTurn.onclick = async () => {
        tutorTurn.disabled = true;
        tutorTurn.textContent = "speaking…";
        const r = await tutorAction("turn", {});
        tutorTurn.textContent = "Speak now";
        tutorTurn.disabled = false;
        if (r && !r.ok) toast(r.reason || "the tutor did not answer");
      };
    }

    $("#llm-discover-btn").onclick = async () => {
      try {
        const r = await api("/api/llm/discover");
        const found = r.found || [];
        $("#llm-note").textContent = found.length
          ? `found ${found.length}: ` + found.map((f) => `${f.kind} on ${f.port}`).join(", ")
          : "no local model answered on the usual ports";
        for (const f of found) {
          await post("/api/llm/add", {
            provider: "local", label: f.kind, base_url: f.base_url, model: f.model,
          });
        }
        forget("pool");
      } catch (e) {
        $("#llm-note").textContent = "could not look: " + e.message;
      }
    };
    $("#llm-test-btn").onclick = async () => {
      $("#llm-note").textContent = "testing…";
      try {
        const r = await api("/api/llm/test");
        const rows = r.results || [];
        $("#llm-note").textContent = rows.length
          ? rows.map((x) => `${x.label}: ${x.ok ? "ok" : "no"} ${Math.round(x.ms)}ms`).join(" · ")
          : "no endpoints to test";
        forget("pool");
      } catch (e) {
        $("#llm-note").textContent = "test failed: " + e.message;
      }
    };

    const autoDisk = $("#autodisk");
    if (autoDisk) {
      autoDisk.onchange = async () => {
        if (!S.id) return;
        try {
          await post(`/api/seeds/${S.id}/config`, { auto_pause_disk: autoDisk.checked });
          toast(autoDisk.checked
            ? "It will stop growing before the disk fills."
            : "It will keep growing whatever the disk says.");
          await refreshState();
        } catch (e) { toast("could not change that: " + e.message); }
      };
    }
    const floor = $("#disk-floor");
    if (floor) {
      const applyFloor = async () => {
        if (!S.id) return;
        const mb = Math.max(0, Math.min(1000000, parseInt(floor.value || "0", 10) || 0));
        try {
          await post(`/api/seeds/${S.id}/config`, { min_free_disk_mb: mb });
          toast(`It will keep at least ${mb} MB free.`);
          await refreshState();
        } catch (e) { toast("could not change that: " + e.message); }
      };
      floor.onchange = applyFloor;
      floor.onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); applyFloor(); } };
    }
    const autoPause = $("#autopause");
    if (autoPause) {
      autoPause.onchange = async () => {
        if (!S.id) return;
        try {
          await post(`/api/seeds/${S.id}/config`, { auto_pause_offline: autoPause.checked });
          toast(autoPause.checked
            ? "It will pause itself when offline and idle."
            : "It will keep ticking even offline and idle.");
          await refreshState();
        } catch (e) { toast("could not change that: " + e.message); }
      };
    }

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
        const source = S.snap?.stage === 0 ? "womb" : "auto";
        const r = await post(`/api/seeds/${S.id}/nurture`, { source, docs: 6 });
        const held = r.held ? `, ${r.held} held` : "";
        toast(`Fed ${r.fed} passages (${r.blocked} blocked${held}, ${r.declined} declined)`);
        await refreshState();
      } catch (e) { toast("nurture failed: " + e.message); }
    };

    $("#regen-btn").onclick = () => ensureBody(true);

    const applyCortex = async () => {
      if (!S.id) return;
      const typed = $("#cx-budget").value.trim();
      const bytes = typed ? parseBytes(typed) : sliderToBytes($("#cx-cap").value);
      if (!bytes) { toast("could not read that disk size"); return; }
      try {
        const r = await post(`/api/seeds/${S.id}/cortexcap`, {
          max_bytes: bytes,
          dir: $("#cx-dir").value.trim() || null,
        });
        toast(`Cortex budget: ${fmtBytes(r.budget)}${r.clamped ? " (limited by free disk)" : ""}`);
        await refreshState();
      } catch (e) { toast("cortex budget failed: " + e.message); }
    };
    $("#cx-cap").oninput = () => {
      $("#cx-cap-out").textContent = fmtBytes(sliderToBytes($("#cx-cap").value));
      $("#cx-budget").value = "";
    };
    $("#cx-cap").onchange = applyCortex;
    $("#cx-apply").onclick = applyCortex;
    $("#cx-budget").onkeydown = (e) => { if (e.key === "Enter") applyCortex(); };
    $("#cx-dir").onkeydown = (e) => { if (e.key === "Enter") applyCortex(); };

    $("#bond-save").onclick = async () => {
      if (!S.id) return;
      try {
        const r = await post(`/api/seeds/${S.id}/bond`, { callsign: $("#callsign").value });
        toast(r.bond.callsign ? `Bonded as ${r.bond.callsign}` : "Bond cleared");
        await refreshState();
      } catch (e) { toast("bond failed: " + e.message); }
    };
    $("#callsign").onkeydown = (e) => { if (e.key === "Enter") $("#bond-save").click(); };

    $("#invention-toggle").onchange = async (e) => {
      if (!S.id) return;
      try {
        await post(`/api/seeds/${S.id}/invention`, { enabled: e.target.checked });
        toast(e.target.checked ? "Autonomous invention on" : "Autonomous invention off");
        await refreshState();
      } catch (err) { toast("toggle failed: " + err.message); }
    };

    $("#cx-sleep").onclick = async () => {
      if (!S.id) return;
      try {
        await post(`/api/seeds/${S.id}/sleep`);
        toast("Cortex consolidated");
        await refreshState();
      } catch (e) { toast("cortex sleep failed: " + e.message); }
    };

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
      let y = sliderToParams($("#y-slider").value);
      let xy = sliderToParams($("#xy-slider").value);
      if (y <= x) y = Math.round(x * 3);
      if (xy <= y) xy = Math.round(y * 2);
      try {
        await post(`/api/seeds/${S.id}/config`, { x_params: x, y_params: y, xy_params: xy });
        S.slidersTouched = false;
        await refreshState();
        toast(`Arc: womb exit ${fmt(x)} · academy ${fmt(y)} · graduation ${fmt(xy)}`);
      } catch (e) { toast("config failed: " + e.message); }
    }, 450);

    $("#pace-slider").oninput = () => {
      $("#pace-out").textContent = fmtPace(sliderToPace($("#pace-slider").value));
    };
    $("#pace-slider").onchange = debounce(async () => {
      if (!S.id) return;
      const pace = sliderToPace($("#pace-slider").value);
      try {
        await post(`/api/seeds/${S.id}/pace`, { pace });
        toast(`Growth pace ${fmtPace(pace)}`);
        await refreshState();
      } catch (e) { toast("pace failed: " + e.message); }
    }, 300);

    [["#x-slider", "#x-num", "x_params"], ["#y-slider", "#y-num", "y_params"],
     ["#xy-slider", "#xy-num", "xy_params"]]
      .forEach(([sel, numSel, field]) => {
        const el = $(sel);
        if (!el) return;
        el.oninput = () => {
          S.slidersTouched = true;
          setNum(numSel, sliderToParams(el.value));
        };
        el.onchange = commitSliders;
        const num = $(numSel);
        if (!num) return;
        // A typed horizon is exact: send only that field, so the other two
        // keep the precision the user chose instead of the slider's rounding.
        num.onchange = async () => {
          const p = parseCount(num.value);
          if (!isFinite(p) || p < ARC_MIN || p > ARC_MAX) {
            toast("Type 1M … 10Q, e.g. 250B, 100T or 1Q");
            refreshState();
            return;
          }
          el.value = String(paramsToSlider(p));
          S.slidersTouched = false;
          const body = { [field]: p };
          // A lock that was sitting exactly on graduation is tracking it, so
          // it follows: shortening the academy also brings forging back in.
          if (field === "xy_params" && S.snap?.z_params === S.snap?.xy_params) {
            body.z_params = p;
          }
          try {
            await post(`/api/seeds/${S.id}/config`, body);
            await refreshState();
            toast(`${field.replace("_params", "").toUpperCase()} = ${fmtHorizon(p)}`);
          } catch (e) { toast("config failed: " + e.message); }
        };
      });

    const grit = $("#grit-slider");
    if (grit) {
      grit.oninput = () => {
        const v = Number(grit.value) / 100;
        $("#grit-out").textContent = v < -0.25 ? "nurture" : v > 0.25 ? "high grit" : "balanced";
      };
      grit.onchange = debounce(async () => {
        if (!S.id) return;
        try {
          const r = await post(`/api/seeds/${S.id}/upbringing`, { bias: Number(grit.value) / 100 });
          toast("Upbringing: " + (r.upbringing?.label || "adjusted"));
          await refreshState();
        } catch (e) { toast("upbringing failed: " + e.message); }
      }, 300);
    }

    const ram = $("#ram-slider");
    if (ram) {
      ram.oninput = () => {
        $("#ram-out").textContent = fmt(sliderToRam(ram.value)) + " MB";
      };
      ram.onchange = debounce(async () => {
        if (!S.id) return;
        try {
          const r = await post(`/api/seeds/${S.id}/rambudget`, { mb: sliderToRam(ram.value) });
          toast(`Workspace ${fmt(r.ram_mb)} MB · ${r.workspace?.super_k || 8} hypotheses/step` +
                (r.clamped ? " (clamped to free RAM)" : "") +
                (r.pace_clamped ? ` · pace back to ${fmtPace(r.pace)}` : ""));
          await refreshState();
        } catch (e) { toast("RAM budget failed: " + e.message); }
      }, 300);
    }

    const maxRam = $("#maxram-slider");
    if (maxRam) {
      maxRam.oninput = () => {
        const v = Number(maxRam.value);
        const out = $("#maxram-out");
        if (out) out.textContent = v ? fmt(sliderToRam(v)) + " MB" : "off — floor only";
      };
      maxRam.onchange = debounce(async () => {
        if (!S.id) return;
        const v = Number(maxRam.value);
        try {
          const r = await post(`/api/seeds/${S.id}/ram_ceiling`, { mb: v ? sliderToRam(v) : 0 });
          toast(r.max_ram_mb
            ? `Ceiling granted: ${fmt(r.max_ram_mb)} MB (the seed scales inside it)`
            : "Ceiling revoked: back to the floor");
          await refreshState();
        } catch (e) { toast("Ceiling failed: " + e.message); }
      }, 300);
    }

    const ramAuto = $("#ram-auto");
    if (ramAuto) {
      ramAuto.onclick = async () => {
        if (!S.id) return;
        ramAuto.disabled = true;
        try {
          const r = await post(`/api/seeds/${S.id}/rambudget`, { auto: true });
          const ws = r.workspace || {};
          toast(r.pending
            ? `Harvested ${fmt(r.ram_mb)} MB — applying at the next free beat`
            : `Harvested ${fmt(r.ram_mb)} MB of free RAM · ` +
              `${ws.threads || 1} threads · ${ws.super_k || 8} hypotheses`);
          await refreshState();
        } catch (e) { toast("Auto-harvest failed: " + e.message); }
        ramAuto.disabled = false;
      };
    }

    /* One click sets both rails. The sliders stay independent afterwards: a
       preset is a request for a pair, never a mode the dashboard stays in. */
    document.querySelectorAll("#preset-strip .preset").forEach((btn) => {
      btn.onclick = async () => {
        if (!S.id || btn.disabled) return;
        const ram = Number(btn.dataset.ram);
        const pace = Number(btn.dataset.pace);
        const label = (btn.querySelector("b") || {}).textContent || "Preset";
        try {
          const r = await post(`/api/seeds/${S.id}/preset`, { ram_mb: ram, pace });
          toast(`${label}: ${fmt(r.ram_mb)} MB · ${fmtPace(r.preset?.pace ?? pace)}` +
                (r.clamped ? " (clamped to free RAM)" : "") +
                (r.pace_clamped ? ` · pace clamped to ${fmtPace(r.pace)}` : ""));
          await refreshState();
        } catch (e) { toast("Preset failed: " + e.message); }
      };
    });

    const libAdd = $("#lib-add");
    if (libAdd) {
      libAdd.onclick = async () => {
        if (!S.id) return;
        const text = $("#lib-text").value.trim();
        if (text.length < 40) { toast("A pack needs at least 40 characters"); return; }
        libAdd.disabled = true;
        try {
          await post(`/api/seeds/${S.id}/library`, {
            title: $("#lib-title").value.trim() || "untitled pack",
            stage: Number($("#lib-stage").value),
            text,
          });
          $("#lib-title").value = "";
          $("#lib-text").value = "";
          await loadLibrary();
          toast("Pack added to the nurture library");
        } catch (e) { toast("library failed: " + e.message); }
        libAdd.disabled = false;
      };
    }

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
          exportSeed();
        } else if (act === "sleep") {
          $("#sleep-btn").click();
        } else if (act === "delete") {
          if (!confirm("Delete this seed and its memory forever?")) return;
          await api(`/api/seeds/${S.id}`, { method: "DELETE" });
          S.id = null; S.snap = null; S.chat = []; S.es?.close();
          await loadSeeds();
          const open = S.seeds.find((x) => x.id === S.selected) || S.seeds[0];
          if (open) await selectSeed(open.id, true);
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

  /* ------------------------------------------------------- training log
   * The measurements that used to live only in a console report: held-out
   * loss, the fixed web-question check, speech samples and token sources.
   * Values come from /api/training-log, which reads the real JSONL report
   * logs written by live_loop.py or by a living seed in this app. */
  const REPORT_PHASE = {
    start: "starting",
    held_out: "held-out loss",
    questions: "web questions",
    speech: "speech samples",
  };
  function renderTrainStatus() {
    const el = $("#tr-live");
    if (!el) return;
    const tr = (S.snap && S.snap.training_report) || null;
    if (!tr) { el.textContent = ""; return; }
    if (!tr.enabled) {
      el.textContent = "Periodic reports are off (SEEDMIND_TRAIN_REPORT=0).";
      return;
    }
    if (tr.running) {
      const phase = REPORT_PHASE[tr.phase] || tr.phase || "starting";
      const beat = Number(tr.beat) >= 0 ? `beat ${tr.beat}` : "the next beat";
      el.textContent = `Measuring report at ${beat} — ${phase}… ` +
        `${Number(tr.elapsed_s || 0).toFixed(0)}s elapsed. The seed keeps answering while this runs.`;
      return;
    }
    const every = Math.max(1, Number(tr.every) || 4);
    const last = Number(tr.last_beat);
    const nowBeat = Number(tr.living_beat);
    const scheduled = Number(tr.next_beat);
    if (last >= 0 && nowBeat >= 0) {
      const next = scheduled > 0 ? scheduled : last + every;
      const left = Math.max(0, next - nowBeat);
      el.textContent = `Living beat ${nowBeat} · this seed reports every ${every} beats · ` +
        (left > 0 ? `next report after beat ${next} (${left} beat${left === 1 ? "" : "s"} left)`
                  : "next report due on the next living beat");
    } else {
      el.textContent = `Living beat ${nowBeat >= 0 ? nowBeat : "—"} · report every ${every} beats`;
    }
    if (S.snap && S.snap.busy) el.textContent += " · the seed is reading or training now";
  }

  async function loadTraining(force) {
    if (S.view !== "train" && !force) return;
    try {
      const data = await api(`/api/training-log?i=${S.train.i || 0}`);
      S.train.data = data;
      const sources = data.sources || [];
      const idx = Number(data.index) || 0;
      if (sources.length && idx >= sources.length) { S.train.i = 0; return loadTraining(true); }
      renderTraining(data);
    } catch (e) { /* keep the last good report */ }
  }

  function setTxt(sel, text, cls) {
    const el = $(sel);
    if (!el) return;
    el.textContent = text;
    if (cls !== undefined) {
      el.classList.toggle("good", cls === "good");
      el.classList.toggle("bad", cls === "bad");
    }
  }

  function drawTrainChart(canvas, rows) {
    if (!canvas) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(240, rect.width || canvas.clientWidth || 640);
    const cssH = 210;
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    const padL = 46, padR = 14, padT = 16, padB = 26;
    const w = cssW - padL - padR, h = cssH - padT - padB;
    const pts = Array.isArray(rows) ? rows : [];
    const hl = pts.map((r) => Number(r.held_out_loss)).filter((v) => v > 0);
    const qa = pts.map((r) => (r.web_qa ? Number(r.web_qa.answer_loss) : NaN)).filter((v) => v > 0);
    const all = hl.concat(qa);
    if (pts.length < 2 || !all.length) {
      ctx.fillStyle = "rgba(139,152,168,.85)";
      ctx.font = "12px sans-serif";
      ctx.fillText("The trend line appears after two reports.", padL, padT + h / 2);
      return;
    }
    const minV = Math.max(0, Math.min(...all) - 0.15);
    const maxV = Math.max(...all) + 0.15;
    const xAt = (i) => padL + (pts.length <= 1 ? 0 : (i / (pts.length - 1)) * w);
    const yAt = (v) => padT + (1 - (v - minV) / Math.max(1e-6, maxV - minV)) * h;
    ctx.lineWidth = 1;
    ctx.font = "10px ui-monospace, monospace";
    for (let i = 0; i <= 4; i++) {
      const v = minV + (maxV - minV) * i / 4;
      const y = yAt(v);
      ctx.strokeStyle = "rgba(139,152,168,.18)";
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + w, y); ctx.stroke();
      ctx.fillStyle = "rgba(139,152,168,.9)";
      ctx.fillText(v.toFixed(2), 4, y + 3);
    }
    const first = pts[0] || {}, last = pts[pts.length - 1] || {};
    ctx.fillStyle = "rgba(139,152,168,.9)";
    ctx.fillText(`beat ${first.beat ?? ""}`, padL, cssH - 8);
    const endLabel = `beat ${last.beat ?? ""}`;
    ctx.fillText(endLabel, Math.max(padL, padL + w - ctx.measureText(endLabel).width), cssH - 8);
    const draw = (pick, color) => {
      let started = false;
      ctx.beginPath();
      pts.forEach((r, i) => {
        const v = Number(pick(r));
        if (!(v > 0)) { started = false; return; }
        const x = xAt(i), y = yAt(v);
        if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.stroke();
      pts.forEach((r, i) => {
        const v = Number(pick(r));
        if (!(v > 0)) return;
        ctx.beginPath(); ctx.arc(xAt(i), yAt(v), 2.4, 0, Math.PI * 2);
        ctx.fillStyle = color; ctx.fill();
      });
    };
    draw((r) => r.held_out_loss, "#58a6ff");
    draw((r) => (r.web_qa ? r.web_qa.answer_loss : NaN), "#39d0a8");
  }

  function renderTraining(data) {
    const rows = (data && Array.isArray(data.rows)) ? data.rows : [];
    const sources = (data && Array.isArray(data.sources)) ? data.sources : [];
    const sel = $("#train-source");
    if (sel) {
      const key = JSON.stringify(sources.map((s) => `${s.path}:${s.mtime}`));
      if (changed("train-sources", key)) {
        sel.innerHTML = sources.length
          ? sources.map((s, i) => `<option value="${i}">${esc(s.label)} — ${esc(s.path)}</option>`).join("")
          : `<option value="0">No training log found yet</option>`;
      }
      sel.value = String(Math.min(Number(data && data.index) || 0, Math.max(0, sources.length - 1)));
      sel.onchange = () => {
        S.train.i = Number(sel.value) || 0;
        loadTraining(true).catch(() => {});
      };
    }
    const chart = $("#tr-chart");
    if (!rows.length) {
      setTxt("#tr-loss", "—", "");
      setTxt("#tr-loss-sub", "No report yet. Start live_loop.py with --log, or run a seed here for a few living beats.", "");
      setTxt("#tr-qa", "—", "");
      setTxt("#tr-qa-sub", "No report yet.", "");
      setTxt("#tr-speak", "—", "");
      setTxt("#tr-speak-sub", "No report yet.", "");
      setTxt("#tr-model", "—", "");
      setTxt("#tr-model-sub", "No report yet.", "");
      setTxt("#tr-tok-total", "—");
      const tokEl = $("#tr-tokens"); if (tokEl) tokEl.innerHTML = "";
      const tbl = $("#tr-table"); if (tbl) tbl.innerHTML = "";
      const sl = $("#tr-speech");
      if (sl) sl.innerHTML = `<li class="muted small">No report yet.</li>`;
      const ql = $("#tr-qa-samples");
      if (ql) ql.innerHTML = `<li class="muted small">No report yet.</li>`;
      setTxt("#tr-qa-note", "—");
      setTxt("#tr-table-note", "—");
      drawTrainChart(chart, []);
      return;
    }
    const last = rows[rows.length - 1];
    const prev = rows.length > 1 ? rows[rows.length - 2] : null;
    const first = rows[0];
    const num = (v) => (v === null || v === undefined || !isFinite(Number(v)) ? null : Number(v));
    const lossOf = (r) => { const v = num(r && r.held_out_loss); return v && v > 0 ? v : null; };
    const qaOf = (r) => { const q = r && r.web_qa; const v = q ? num(q.answer_loss) : null; return v && v > 0 ? v : null; };

    // Held-out loss
    const hlVals = rows.map(lossOf).filter((v) => v !== null);
    const hl = lossOf(last);
    const hlPrev = lossOf(prev);
    const hlBest = hlVals.length ? Math.min(...hlVals) : null;
    const hlAtBest = hl !== null && hlBest !== null && hl <= hlBest + 1e-9;
    let hlCls = "";
    if (hl !== null && hlPrev !== null) hlCls = hl < hlPrev - 1e-4 ? "good" : (hl > hlPrev + 1e-4 ? "bad" : "");
    setTxt("#tr-loss", hl === null ? "—" : hl.toFixed(4), hlCls);
    if (hl !== null) {
      const d = hlPrev === null ? 0 : hl - hlPrev;
      const arrow = d < -1e-4 ? "↓ falling" : (d > 1e-4 ? "↑ rising" : "→ steady");
      const bpc = num(last.held_out_bpc);
      const unit = bpc && bpc > 0 ? ` · ${bpc.toFixed(3)} bits/byte (${(8 / bpc).toFixed(2)}× smaller than raw bytes)` : "";
      setTxt("#tr-loss-sub", `${arrow} since last report · best ${hlBest.toFixed(4)}${hlAtBest ? " (now)" : ""} · beat ${last.beat}${unit}`);
    } else {
      setTxt("#tr-loss-sub", "Not measured in this log.");
    }

    // Web-question check
    const qaRow = [...rows].reverse().find((r) => r.web_qa && qaOf(r) !== null) || null;
    const qa = qaRow ? qaOf(qaRow) : null;
    const qaPrevRow = qaRow ? rows.slice(0, rows.indexOf(qaRow)).reverse().find((r) => qaOf(r) !== null) : null;
    const qaPrev = qaPrevRow ? qaOf(qaPrevRow) : null;
    const qaVals = rows.map(qaOf).filter((v) => v !== null);
    const qaBest = qaVals.length ? Math.min(...qaVals) : null;
    let qaCls = "";
    if (qa !== null && qaPrev !== null) qaCls = qa < qaPrev - 1e-4 ? "good" : (qa > qaPrev + 1e-4 ? "bad" : "");
    setTxt("#tr-qa", qa === null ? "—" : qa.toFixed(4), qaCls);
    if (qa !== null && qaRow) {
      const q = qaRow.web_qa;
      const d = qaPrev === null ? 0 : qa - qaPrev;
      const arrow = d < -1e-4 ? "↓ falling" : (d > 1e-4 ? "↑ rising" : "→ steady");
      const f1 = num(q.word_f1);
      setTxt("#tr-qa-sub", `${arrow} · best ${qaBest.toFixed(4)} · word overlap ${f1 === null ? "—" : f1.toFixed(3)} · ${q.answered}/${q.n} answered`);
      setTxt("#tr-qa-note", `${q.answered}/${q.n} answered · word overlap ${f1 === null ? "—" : f1.toFixed(3)}`);
    } else {
      setTxt("#tr-qa-sub", "No digested web questions to check yet.");
      setTxt("#tr-qa-note", "—");
    }

    // Speech samples across this log
    let spokenCount = 0, quietCount = 0;
    const speechItems = [];
    rows.forEach((r) => {
      (r.replies || []).forEach((rep) => {
        if (!rep || typeof rep !== "object") return;
        const txt = String(rep.reply || "").trim();
        if (rep.quiet || !txt) { quietCount++; speechItems.push({ beat: r.beat, quiet: true }); }
        else { spokenCount++; speechItems.push({ beat: r.beat, quiet: false, text: txt, own: rep.own_loss, source: rep.source }); }
      });
    });
    const lastReplies = Array.isArray(last.replies) ? last.replies : [];
    const lastSpoken = lastReplies.filter((rep) => rep && !rep.quiet && String(rep.reply || "").trim());
    setTxt("#tr-speak", lastSpoken.length ? `“${String(lastSpoken[lastSpoken.length - 1].reply).slice(0, 60)}”` : "quiet", lastSpoken.length ? "good" : "");
    setTxt("#tr-speak-sub", lastSpoken.length
      ? `${lastSpoken.length} of ${lastReplies.length} sampled replies spoken at beat ${last.beat} · this log: ${spokenCount} spoken, ${quietCount} quiet`
      : `0 of ${lastReplies.length} sampled replies spoken at beat ${last.beat} · this log: ${spokenCount} spoken, ${quietCount} quiet`);

    // Model size and the amount of experience behind it
    const m = last.model || {};
    const mp = Number(m.params) || 0;
    const mt = Number(m.tokens) || 0;
    const gm = last.growth || {};
    const tpp = Number(gm.tokens_per_param || (mp && mt ? mt / mp : 0));
    const flops = Number(gm.compute_flops || (mp && mt ? 6 * mp * mt : 0));
    setTxt("#tr-model", String(m.arch || "—"), "");
    setTxt("#tr-model-sub",
      `${fmt(mp)} params · ${fmt(mt)} tokens · growth ${m.growth ?? "—"} · merges ${m.merges ?? "—"}`
      + (tpp ? ` · ${tpp.toFixed(2)} tokens/param` : "")
      + (flops ? ` · ≈${(flops / 1e12).toFixed(1)} TFLOPs` : "")
      + (m.loss != null ? ` · recent loss ${Number(m.loss).toFixed(3)}` : ""));

    // Tokens by source
    const tt = last.trained_tokens || {};
    const total = Object.values(tt).reduce((a, b) => a + (Number(b) || 0), 0);
    const names = { digest: "Digested web lessons", web_raw: "Raw web pages", local: "Local corpus", other: "Other" };
    const tokEl = $("#tr-tokens");
    const tokKey = JSON.stringify(tt);
    if (tokEl && changed("train-tokens", tokKey)) {
      tokEl.innerHTML = Object.keys(names).map((k) => {
        const n = Number(tt[k]) || 0;
        const pct = total ? (100 * n / total) : 0;
        return `<div class="tr-tok-row ${k}">`
          + `<div class="tr-tok-head"><span>${names[k]}</span><b>${fmt(n)} · ${pct.toFixed(1)}%</b></div>`
          + `<div class="tr-tok-bar"><i style="width:${pct.toFixed(1)}%"></i></div></div>`;
      }).join("");
    }
    const dg = total ? (100 * (Number(tt.digest) || 0) / total) : 0;
    setTxt("#tr-tok-total", total ? `${fmt(total)} tokens · ${dg.toFixed(1)}% digested` : "—");

    // Trend chart
    drawTrainChart(chart, rows);
    const hlNow = lossOf(last), qaNow = qaOf(last);
    setTxt("#tr-trend-note", `${rows.length} report${rows.length === 1 ? "" : "s"} · beats ${first.beat}–${last.beat}`);
    setTxt("#tr-trend-sub",
      `Latest held-out ${hlNow === null ? "—" : hlNow.toFixed(4)} · latest answer loss ${qaNow === null ? "—" : qaNow.toFixed(4)}. Lower is better for both.`);

    // Table
    const tbl = $("#tr-table");
    const shown = rows.slice(-12).reverse();
    const tableKey = JSON.stringify(shown.map((r) => [r.beat, r.held_out_loss, r.held_out_bpc, r.web_qa && r.web_qa.answer_loss, r.model && r.model.params, r.model && r.model.tokens, r.model && r.model.growth, (r.replies || []).filter((x) => x && !x.quiet && String(x.reply || "").trim()).length]));
    if (tbl && changed("train-table", tableKey)) {
      const head = `<thead><tr><th>Beat</th><th>Held-out nats</th><th>Bits/byte</th><th>Answer loss</th><th>Word F1</th><th>Params</th><th>Tokens</th><th>Growth</th><th>Spoken</th></tr></thead>`;
      const body = shown.map((r) => {
        const reps = (r.replies || []).filter((x) => x && typeof x === "object");
        const spoke = reps.filter((x) => !x.quiet && String(x.reply || "").trim()).length;
        const q = r.web_qa || {};
        const mm = r.model || {};
        const bpc = num(r.held_out_bpc);
        return `<tr><td>${esc(r.beat)}</td>`
          + `<td>${lossOf(r) === null ? "—" : lossOf(r).toFixed(4)}</td>`
          + `<td>${bpc === null ? "—" : bpc.toFixed(3)}</td>`
          + `<td>${qaOf(r) === null ? "—" : qaOf(r).toFixed(4)}</td>`
          + `<td>${num(q.word_f1) === null ? "—" : num(q.word_f1).toFixed(3)}</td>`
          + `<td>${fmt(Number(mm.params) || 0)}</td>`
          + `<td>${fmt(Number(mm.tokens) || 0)}</td>`
          + `<td>${esc(mm.growth ?? "—")}</td>`
          + `<td>${spoke}/${reps.length}</td></tr>`;
      }).join("");
      tbl.innerHTML = head + `<tbody>${body}</tbody>`;
    }
    setTxt("#tr-table-note", `latest ${Math.min(12, rows.length)} of ${Number(data.total) || rows.length} reports`);

    // Speech samples (newest first, up to 8)
    const sl = $("#tr-speech");
    const speechKey = JSON.stringify(speechItems.slice(-8).reverse());
    if (sl && changed("train-speech", speechKey)) {
      const recent = speechItems.slice(-8).reverse();
      sl.innerHTML = recent.length ? recent.map((it) => {
        if (it.quiet) return `<li><span class="meta">beat ${esc(it.beat)} · quiet</span><span class="q">It did not speak unprompted.</span></li>`;
        return `<li><span class="meta">beat ${esc(it.beat)} · spoken${it.own != null ? ` · own loss ${Number(it.own).toFixed(2)}` : ""}</span>`
          + `<span class="a">“${esc(it.text)}”</span></li>`;
      }).join("") : `<li class="muted small">This log has no sampled replies.</li>`;
    }

    // Question check samples (latest report with samples)
    const ql = $("#tr-qa-samples");
    const qaSampleRow = [...rows].reverse().find((r) => r.web_qa && Array.isArray(r.web_qa.samples) && r.web_qa.samples.length) || null;
    const samples = qaSampleRow ? qaSampleRow.web_qa.samples : [];
    const qaKey = JSON.stringify(samples);
    if (ql && changed("train-qa-samples", qaKey)) {
      ql.innerHTML = samples.length ? samples.map((s) => `<li><span class="q">Q: ${esc(s.q)}</span>`
        + `<span class="a">It said: “${esc(s.answer || "")}”</span>`
        + `<span class="ref">Real answer: ${esc(s.ref || "")}</span></li>`).join("")
        : `<li class="muted small">The latest report has no question samples yet.</li>`;
    }
  }

  /* ----------------------------------------------------------------- boot */
  async function boot() {
    wire();
    if (!ORB.raf) ORB.raf = requestAnimationFrame(orbLoop);
    loadHost().catch(() => {});
    try {
      const health = await api("/api/health");
      $("#core-status").textContent = health.core_built ? "built" : "missing";
    } catch { /* ignore */ }
    await loadSeeds();
    // The shelf remembers which seed lived last; open that one, not the first.
    const open = S.seeds.find((x) => x.id === S.selected) || S.seeds[0];
    if (open) await selectSeed(open.id, true);
    S.poll = setInterval(() => {
      if (document.hidden) return;
      refreshState().catch(() => {});
      if (S.view === "train") loadTraining().catch(() => {});
    }, 6000);
    setInterval(() => {
      if (document.hidden) return;
      loadSeeds().catch(() => {});
    }, 15000);
  }

  boot();
})();
