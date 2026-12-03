// Trustable desktop dashboard.
//
// Subscribes to the local server's /events (Server-Sent Events) stream for a
// live feed of pages the browser extension scores, with a /history polling
// fallback. Each record is rendered with the same trust-ring + grouped reasons
// UI as the browser-extension widget (adapted from renderResult in content.js).

(() => {
  "use strict";

  const CIRCUMFERENCE = 339.292; // 2 * PI * r (r = 54)

  const feedEl = document.getElementById("feed");
  const emptyEl = document.getElementById("empty-state");
  const countEl = document.getElementById("feed-count");
  const pillServer = document.getElementById("pill-server");
  const pillExt = document.getElementById("pill-ext");
  const modelNameEl = document.getElementById("model-name");
  const settingsDrawer = document.getElementById("settings-drawer");
  const settingsBody = document.getElementById("settings-body");

  let lastId = 0;
  let total = 0;
  let lastRecordTs = 0; // client time we last saw a record (for Extension pill)
  let sse = null;
  let pollTimer = null;
  let apiToken = null;
  const TOKEN_HEADER = "X-Trustable-Token";

  // ------------------------------------------------------------------- utils
  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  async function ensureToken() {
    if (apiToken) return apiToken;
    const resp = await fetch("/session", { cache: "no-store" });
    if (!resp.ok) throw new Error("session " + resp.status);
    const data = await resp.json();
    if (!data.token) throw new Error("no token");
    apiToken = data.token;
    return apiToken;
  }

  async function apiFetch(path, options = {}) {
    const token = await ensureToken();
    const headers = { ...(options.headers || {}), [TOKEN_HEADER]: token };
    return fetch(path, { ...options, headers });
  }

  function prettyUrl(url) {
    try {
      const u = new URL(url);
      return { host: u.host, path: u.pathname + u.search };
    } catch {
      return { host: "", path: url || "" };
    }
  }

  function timeAgo(ts) {
    const d = new Date(ts * 1000);
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }

  function animateNumber(el, from, to, duration) {
    const start = performance.now();
    function frame(now) {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      el.textContent = (from + (to - from) * eased).toFixed(2);
      if (t < 1) requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  }

  // ----------------------------------------------------------------- pills
  function setPill(pill, cls, label) {
    pill.classList.remove("ok", "warn", "bad", "live");
    if (cls) pill.classList.add(cls);
    if (label) {
      const l = pill.querySelector(".pill-label");
      if (l) l.textContent = label;
    }
  }

  function refreshExtPill() {
    const since = (Date.now() - lastRecordTs) / 1000;
    if (lastRecordTs && since < 25) setPill(pillExt, "live", "Extension active");
    else if (total > 0) setPill(pillExt, "ok", "Extension idle");
    else setPill(pillExt, "", "Extension");
  }
  setInterval(refreshExtPill, 3000);

  // --------------------------------------------------------------- reasons
  const strengthPct = (s) => (s === "high" ? 100 : s === "medium" ? 66 : 33);

  function reasonRow(r, i) {
    const strength = String(r.strength || "low").toLowerCase();
    const dir = r.direction === "safe" ? "pos" : "neg";
    const chip = strength.charAt(0).toUpperCase() + strength.slice(1);
    return `
      <div class="feature" style="animation-delay:${0.06 + i * 0.05}s">
        <div class="feature-head">
          <span class="feature-name">${escapeHtml(String(r.text || ""))}</span>
          <span class="feature-meta"><span class="strength-chip ${dir}">${chip}</span></span>
        </div>
        <div class="feature-track">
          <div class="feature-fill ${dir}" data-pct="${strengthPct(strength)}"></div>
        </div>
      </div>`;
  }

  function reasonsHtml(reasonList, isBad, cardId) {
    if (!reasonList.length) return "";
    const primary = reasonList.filter((r) => r.role !== "minor");
    const minor = reasonList.filter((r) => r.role === "minor");
    const primaryTitle = isBad ? "Why this looks risky" : "Why this looks safe";
    const primaryClass = isBad ? "risky" : "safe";
    const minorTitle = isBad ? "Mitigating factors" : "Minor flags";
    let groups = "";
    if (primary.length) {
      groups +=
        `<div class="features-title ${primaryClass}">${primaryTitle}</div>` +
        primary.map(reasonRow).join("");
    }
    if (minor.length) {
      groups +=
        `<div class="features-title minor">${minorTitle}</div>` +
        `<div class="features-minor">${minor.map(reasonRow).join("")}</div>`;
    }
    return `
      <div class="features" id="reasons-${cardId}">
        <button class="features-toggle" type="button" data-toggle="${cardId}">
          <span>Why this verdict (${reasonList.length})</span>
          <svg class="caret" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"/></svg>
        </button>
        <div class="features-panel">${groups}</div>
      </div>`;
  }

  // ------------------------------------------------------------------ cards
  function buildCard(item) {
    const prediction = String(item.prediction || "unknown");
    const isBad = prediction.toLowerCase() === "phishing";
    const tone = isBad ? "bad" : "good";
    const verdictText = isBad
      ? "Phishing"
      : prediction.toLowerCase() === "safe"
        ? "Safe"
        : prediction;
    const icon = isBad ? "\u26A0\uFE0F" : "\u2713";

    const score = Number(item.trust_score);
    const scorePct = Math.max(0, Math.min(100, Math.round(score * 100)));
    const { host, path } = prettyUrl(item.url);
    const reasonList = Array.isArray(item.reasons) ? item.reasons : [];

    const card = document.createElement("div");
    card.className = "tr-card flash";
    card.dataset.id = item.id;
    card.innerHTML = `
      <div class="score-ring">
        <svg viewBox="0 0 120 120">
          <circle class="ring-track" cx="60" cy="60" r="54"></circle>
          <circle class="ring-progress ${tone}" cx="60" cy="60" r="54" data-ring="1"></circle>
        </svg>
        <div class="ring-center">
          <div class="ring-score ${tone}" data-score="1">0.00</div>
          <div class="ring-label">Trust</div>
        </div>
      </div>
      <div class="card-main">
        <div class="card-url" data-url="1">
          <span class="card-host">${escapeHtml(host)}</span>${escapeHtml(path)}
        </div>
        <div class="card-time">${timeAgo(item.ts)}</div>
        <div class="card-verdict-row">
          <span class="verdict-chip ${tone}">${icon} ${escapeHtml(verdictText)}</span>
        </div>
        ${reasonsHtml(reasonList, isBad, item.id)}
      </div>`;

    const urlEl = card.querySelector("[data-url]");
    if (urlEl) urlEl.title = String(item.url || "");

    requestAnimationFrame(() => {
      const ring = card.querySelector("[data-ring]");
      if (ring) ring.style.strokeDashoffset = String(CIRCUMFERENCE * (1 - scorePct / 100));
      const valueEl = card.querySelector("[data-score]");
      if (valueEl && Number.isFinite(score)) animateNumber(valueEl, 0, score, 900);
      setTimeout(() => card.classList.remove("flash"), 900);
    });

    return card;
  }

  // Reason dropdown toggles (event delegation; (re)animates bars on open).
  feedEl.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-toggle]");
    if (!btn) return;
    const reasons = document.getElementById(`reasons-${btn.dataset.toggle}`);
    if (!reasons) return;
    const nowOpen = reasons.classList.toggle("open");
    if (nowOpen) {
      reasons.querySelectorAll(".feature-fill").forEach((el) => {
        const pct = el.getAttribute("data-pct");
        el.style.width = "0%";
        requestAnimationFrame(() => (el.style.width = `${pct}%`));
      });
    }
  });

  function addRecord(item, prepend) {
    if (item.id <= lastId && prepend) {
      // Out-of-order safety: skip duplicates.
      if (feedEl.querySelector(`[data-id="${item.id}"]`)) return;
    }
    const card = buildCard(item);
    if (prepend) feedEl.insertBefore(card, feedEl.firstChild);
    else feedEl.appendChild(card);
    lastId = Math.max(lastId, item.id);
    total += 1;
    lastRecordTs = Date.now();
    countEl.textContent = `${total} page${total === 1 ? "" : "s"}`;
    emptyEl.classList.add("hidden");
    if (accent) accent(item);
    refreshExtPill();
  }

  function accent(item) {
    const isBad = String(item.prediction).toLowerCase() === "phishing";
    if (netCtl) netCtl.setAccent(isBad ? "239,68,68" : "34,197,94");
  }

  // --------------------------------------------------------------- feed src
  async function connectSSE() {
    try {
      await ensureToken();
      // EventSource cannot set headers; token query is loopback-only on the server.
      sse = new EventSource(`/events?token=${encodeURIComponent(apiToken)}`);
    } catch {
      startPolling();
      return;
    }

    sse.addEventListener("open", () => {
      setPill(pillServer, "ok", "Server connected");
      if (pollTimer) {
        clearInterval(pollTimer);
        pollTimer = null;
      }
    });

    sse.addEventListener("snapshot", (ev) => {
      let backlog = [];
      try {
        backlog = JSON.parse(ev.data) || [];
      } catch {
        backlog = [];
      }
      backlog.forEach((item) => addRecord(item, false));
      const cards = Array.from(feedEl.children);
      cards.reverse().forEach((c) => feedEl.appendChild(c));
    });

    sse.addEventListener("record", (ev) => {
      try {
        const item = JSON.parse(ev.data);
        addRecord(item, true);
      } catch {
        /* ignore malformed */
      }
    });

    sse.addEventListener("error", () => {
      setPill(pillServer, "bad", "Server reconnecting");
      if (!pollTimer) startPolling();
    });
  }

  function startPolling() {
    if (pollTimer) return;
    const poll = async () => {
      try {
        const resp = await apiFetch(`/history?since=${lastId}`, { cache: "no-store" });
        if (!resp.ok) throw new Error(String(resp.status));
        const data = await resp.json();
        setPill(pillServer, "ok", "Server connected");
        (data.items || []).forEach((item) => addRecord(item, true));
      } catch {
        setPill(pillServer, "bad", "Server offline");
      }
    };
    poll();
    pollTimer = setInterval(poll, 3000);
  }

  // --------------------------------------------------------------- browsers
  const browsersList = document.getElementById("browsers-list");

  async function loadBrowsers() {
    try {
      const resp = await apiFetch("/browsers", { cache: "no-store" });
      if (!resp.ok) throw new Error(String(resp.status));
      const data = await resp.json();
      const items = data.items || [];
      if (!items.length) {
        browsersList.innerHTML =
          `<div class="message">No Chromium browsers found. Install Chrome, Edge, Brave, or Chromium.</div>`;
        return;
      }
      browsersList.innerHTML = items
        .map(
          (b) => `
        <div class="browser-row" data-id="${escapeHtml(b.id)}">
          <div class="browser-name">
            ${escapeHtml(b.name)}
            <span class="browser-path">${escapeHtml(b.path)}</span>
          </div>
          <button class="launch-btn" type="button" data-launch="${escapeHtml(b.id)}">Launch</button>
        </div>`,
        )
        .join("");
    } catch {
      browsersList.innerHTML = `<div class="message">Could not list browsers.</div>`;
    }
  }

  browsersList.addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-launch]");
    if (!btn) return;
    btn.disabled = true;
    btn.textContent = "Launching…";
    try {
      const resp = await apiFetch("/browsers/launch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: btn.dataset.launch }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        btn.textContent = "Failed";
        setTimeout(() => {
          btn.disabled = false;
          btn.textContent = "Launch";
        }, 1600);
        return;
      }
      btn.textContent = "Opened";
      setTimeout(() => {
        btn.disabled = false;
        btn.textContent = "Launch";
      }, 1600);
    } catch {
      btn.textContent = "Failed";
      setTimeout(() => {
        btn.disabled = false;
        btn.textContent = "Launch";
      }, 1600);
    }
  });

  // --------------------------------------------------------------- settings
  async function loadSettingsPanel() {
    try {
      const [cfgResp, ovResp, setResp] = await Promise.all([
        apiFetch("/config", { cache: "no-store" }),
        apiFetch("/overrides", { cache: "no-store" }),
        apiFetch("/settings", { cache: "no-store" }),
      ]);
      const cfg = cfgResp.ok ? await cfgResp.json() : {};
      const overrides = ovResp.ok ? (await ovResp.json()).items || [] : [];
      const settings = setResp.ok ? await setResp.json() : {};
      // Do not overwrite the pack pill with architecture name (distilbert-…).
      // refreshModelStatus() owns the top-bar model label.
      renderSettings(cfg, overrides, settings, lastModelStatus);
    } catch {
      if (!modelReady) modelNameEl.textContent = "offline";
      settingsBody.innerHTML = `<div class="message">Could not load settings.</div>`;
    }
  }

  function renderSettings(cfg, overrides, settings, modelStatus) {
    const depth = settings.explain_depth || "balanced";
    const st = modelStatus || lastModelStatus || {};
    const rows = [
      ["Architecture", cfg.model_name],
      ["Pack version", st.version ? `v${st.version}` : "—"],
      ["Pack ready", st.ready ? "yes" : "no"],
      ["Install dir", st.install_dir || "—"],
      ["Explain methods", (cfg.explain_methods || []).join(", ") || "none"],
      ["Cache TTL (s)", cfg.cache_ttl_seconds],
    ];

    const depthHtml = `
      <div class="settings-section-title">Explain depth</div>
      <div class="depth-options">
        <label class="depth-option"><input type="radio" name="depth" value="fast" ${depth === "fast" ? "checked" : ""}/> Fast (LIME, lighter)</label>
        <label class="depth-option"><input type="radio" name="depth" value="balanced" ${depth === "balanced" ? "checked" : ""}/> Balanced (LIME, default)</label>
        <label class="depth-option"><input type="radio" name="depth" value="deep" ${depth === "deep" ? "checked" : ""}/> Deep (LIME + SHAP)</label>
      </div>`;

    const ovHtml = overrides.length
      ? overrides
          .map(
            (o) => `
        <div class="override-row" data-ovid="${o.id}">
          <div class="override-key">${escapeHtml(o.key)} <span class="cfg-key">(${escapeHtml(o.verdict)})</span></div>
          <button class="override-del" type="button" data-del-ov="${o.id}">Remove</button>
        </div>`,
          )
          .join("")
      : `<div class="message">No trusted sites yet. Use “This page is safe” in the widget.</div>`;

    settingsBody.innerHTML =
      depthHtml +
      `<div class="settings-section-title">Trusted sites</div>${ovHtml}` +
      `<div class="settings-section-title">Maintenance</div>
       <div class="settings-actions">
         <button class="ghost-btn" id="btn-clear-cache" type="button">Clear result cache</button>
         <button class="ghost-btn" id="btn-clear-overrides" type="button">Clear all trusted sites</button>
       </div>` +
      `<div class="settings-section-title">Model pack</div>
       <div class="settings-actions">
         <button class="ghost-btn" id="btn-replace-model" type="button">Replace model pack…</button>
       </div>` +
      `<div class="settings-section-title">Model config</div>` +
      rows
        .map(
          ([k, v]) =>
            `<div class="cfg-row"><span class="cfg-key">${escapeHtml(k)}</span><span class="cfg-val">${escapeHtml(String(v))}</span></div>`,
        )
        .join("");
  }

  settingsBody.addEventListener("change", async (e) => {
    const input = e.target.closest('input[name="depth"]');
    if (!input) return;
    await apiFetch("/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ explain_depth: input.value }),
    });
    loadSettingsPanel();
  });

  settingsBody.addEventListener("click", async (e) => {
    const del = e.target.closest("[data-del-ov]");
    if (del) {
      await apiFetch(`/overrides/${del.dataset.delOv}`, { method: "DELETE" });
      loadSettingsPanel();
      return;
    }
    if (e.target.id === "btn-clear-cache") {
      await apiFetch("/cache", { method: "DELETE" });
      e.target.textContent = "Cache cleared";
      setTimeout(() => (e.target.textContent = "Clear result cache"), 1200);
      return;
    }
    if (e.target.id === "btn-clear-overrides") {
      await apiFetch("/overrides", { method: "DELETE" });
      loadSettingsPanel();
      return;
    }
    if (e.target.id === "btn-replace-model") {
      settingsDrawer.classList.remove("open");
      openModelGate({ replace: true });
    }
  });

  // --------------------------------------------------------------- controls
  document.getElementById("btn-settings").addEventListener("click", () => {
    settingsDrawer.classList.add("open");
    loadSettingsPanel();
  });
  document.getElementById("btn-settings-close").addEventListener("click", () => {
    settingsDrawer.classList.remove("open");
  });
  document.getElementById("btn-clear").addEventListener("click", () => {
    feedEl.innerHTML = "";
    total = 0;
    countEl.textContent = "0 pages";
    emptyEl.classList.remove("hidden");
  });

  // --------------------------------------------------------------- network bg
  let netCtl = null;
  const netCanvas = document.getElementById("tr-net");
  if (globalThis.TrustableNetwork && netCanvas) {
    netCtl = globalThis.TrustableNetwork.start(netCanvas, {
      lineRGB: "148,163,184",
      accentRGB: "107,114,128",
      density: 0.00009,
    });
  }

  // ---------------------------------------------------------- model install
  const modelGate = document.getElementById("model-gate");
  const modelGateTitle = document.getElementById("model-gate-title");
  const modelGateSub = document.getElementById("model-gate-sub");
  const modelGateLink = document.getElementById("model-gate-link");
  const modelGatePackName = document.getElementById("model-gate-pack-name");
  const modelGateInput = document.getElementById("model-gate-input");
  const modelGateFileLabel = document.getElementById("model-gate-file-label");
  const modelGateInstall = document.getElementById("model-gate-install");
  const modelGateCancel = document.getElementById("model-gate-cancel");
  const modelGateStatus = document.getElementById("model-gate-status");
  const pillModel = document.getElementById("pill-model");
  let selectedPackFile = null;
  let modelReady = false;
  let lastModelStatus = null;
  let modelGateReplace = false;

  function setModelGateStatus(text, cls) {
    modelGateStatus.textContent = text || "";
    modelGateStatus.classList.remove("err", "ok");
    if (cls) modelGateStatus.classList.add(cls);
  }

  function showModelGate(status, opts = {}) {
    const replace = !!opts.replace;
    modelGateReplace = replace;
    modelGate.hidden = false;
    if (modelGateTitle) {
      modelGateTitle.textContent = replace ? "Replace model pack" : "Install model pack";
    }
    if (modelGateCancel) modelGateCancel.hidden = !replace;
    if (status.pack_name) modelGatePackName.textContent = status.pack_name;
    if (status.release_url) {
      modelGateLink.href = status.release_url;
      modelGateLink.textContent = `model-v${status.version || ""} release`;
    }
    const sha = status.expected_sha256
      ? `SHA256 <code>${escapeHtml(String(status.expected_sha256).slice(0, 12))}…</code>`
      : "the pinned SHA256";
    if (replace) {
      modelGateSub.innerHTML =
        `Choose a new official <code>.tar.gz</code> for pack ` +
        `<code>v${escapeHtml(String(status.version || ""))}</code>. ` +
        `The app verifies ${sha} and overwrites the install on this device.`;
    } else if (status.expected_sha256) {
      modelGateSub.innerHTML =
        `Trustable looks for pack <code>v${escapeHtml(String(status.version || ""))}</code> ` +
        `on this device. Choose the official <code>.tar.gz</code> — the app checks ` +
        `${sha} and extracts it for you.`;
    }
    if (!replace) {
      pillModel.classList.add("missing");
      if (modelNameEl) modelNameEl.textContent = "model missing";
    }
    selectedPackFile = null;
    if (modelGateInput) modelGateInput.value = "";
    modelGateFileLabel.textContent = "Choose model pack…";
    modelGateInstall.disabled = true;
    setModelGateStatus("");
  }

  function hideModelGate() {
    modelGate.hidden = true;
    modelGateReplace = false;
    if (modelGateCancel) modelGateCancel.hidden = true;
    pillModel.classList.remove("missing");
  }

  async function openModelGate(opts = {}) {
    let status = lastModelStatus;
    try {
      const resp = await fetch("/model/status", { cache: "no-store" });
      if (resp.ok) status = await resp.json();
    } catch {
      /* use cached status */
    }
    status = status || {
      version: "?",
      pack_name: "trustable-model-….tar.gz",
      expected_sha256: "",
      release_url: "#",
    };
    lastModelStatus = status;
    showModelGate(status, opts);
  }

  async function refreshModelStatus() {
    const resp = await fetch("/model/status", { cache: "no-store" });
    if (!resp.ok) throw new Error("model status " + resp.status);
    const status = await resp.json();
    lastModelStatus = status;
    modelReady = !!status.ready;
    // Don't auto-hide while user is explicitly replacing a pack.
    if (modelReady && !modelGateReplace) {
      hideModelGate();
      if (modelNameEl) {
        modelNameEl.textContent = status.version
          ? `model v${status.version}`
          : "model ready";
      }
    } else if (!modelReady) {
      showModelGate(status, { replace: false });
    }
    return status;
  }

  modelGateInput.addEventListener("change", () => {
    selectedPackFile = modelGateInput.files && modelGateInput.files[0] ? modelGateInput.files[0] : null;
    modelGateFileLabel.textContent = selectedPackFile
      ? selectedPackFile.name
      : "Choose model pack…";
    modelGateInstall.disabled = !selectedPackFile;
    setModelGateStatus("");
  });

  if (modelGateCancel) {
    modelGateCancel.addEventListener("click", () => {
      hideModelGate();
      if (modelReady && modelNameEl && lastModelStatus?.version) {
        modelNameEl.textContent = `model v${lastModelStatus.version}`;
      }
    });
  }

  modelGateInstall.addEventListener("click", async () => {
    if (!selectedPackFile) return;
    modelGateInstall.disabled = true;
    if (modelGateCancel) modelGateCancel.disabled = true;
    setModelGateStatus("Verifying SHA256 and extracting… this can take a minute.");
    try {
      const form = new FormData();
      form.append("pack", selectedPackFile, selectedPackFile.name);
      // Always force so Settings → Replace overwrites a broken/partial install
      // (harmless on first install too). Works the same on Win/macOS/Linux.
      form.append("force", "1");
      const resp = await apiFetch("/model/install", { method: "POST", body: form });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data.error || `install failed (${resp.status})`);
      }
      modelGateReplace = false;
      setModelGateStatus("Installed. Loading model into memory…", "ok");
      // Poll until ready (warm-up thread).
      for (let i = 0; i < 120; i++) {
        await new Promise((r) => setTimeout(r, 1000));
        const st = await refreshModelStatus();
        if (st.ready) {
          setModelGateStatus("Model ready.", "ok");
          hideModelGate();
          return;
        }
      }
      setModelGateStatus("Installed, but model warm-up is still running. You can use the app shortly.", "ok");
      hideModelGate();
    } catch (err) {
      setModelGateStatus(String(err.message || err), "err");
      modelGateInstall.disabled = !selectedPackFile;
    } finally {
      if (modelGateCancel) modelGateCancel.disabled = false;
    }
  });

  // --------------------------------------------------------------- boot
  (async () => {
    try {
      await ensureToken();
      await refreshModelStatus();
    } catch (err) {
      setPill(pillServer, "bad", "Server error");
      console.warn("model status", err);
    }
    await loadSettingsPanel();
    // Re-apply pack pill after settings (settings must not clobber it).
    try {
      await refreshModelStatus();
    } catch {
      /* ignore */
    }
    loadBrowsers();
    connectSSE();
    setTimeout(() => {
      if (sse && sse.readyState !== 1 && !pollTimer) startPolling();
    }, 4000);
  })();
})();
