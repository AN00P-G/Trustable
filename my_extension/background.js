// Service worker: toolbar toggle, session storage access, and authenticated
// proxy to the local Trustable API (content scripts never call the API).

const API_BASES = ["http://127.0.0.1:8000", "http://localhost:8000"];
const TOKEN_HEADER = "X-Trustable-Token";

let cachedToken = null;

function grantSessionAccess() {
  try {
    chrome.storage.session.setAccessLevel({
      accessLevel: "TRUSTED_AND_UNTRUSTED_CONTEXTS",
    });
  } catch (e) {
    /* older Chrome without setAccessLevel */
  }
}

chrome.runtime.onInstalled.addListener(grantSessionAccess);
chrome.runtime.onStartup.addListener(grantSessionAccess);

chrome.action.onClicked.addListener((tab) => {
  if (!tab || tab.id == null) return;

  chrome.tabs.sendMessage(tab.id, { action: "toggleWidget" }, () => {
    if (chrome.runtime.lastError) {
      chrome.scripting.executeScript(
        { target: { tabId: tab.id }, files: ["network.js", "content.js"] },
        () => {
          if (chrome.runtime.lastError) return;
          chrome.tabs.sendMessage(tab.id, { action: "toggleWidget" }, () => {
            void chrome.runtime.lastError;
          });
        },
      );
    }
  });
});

async function fetchSessionToken() {
  if (cachedToken) return cachedToken;
  let lastErr = "";
  for (const base of API_BASES) {
    try {
      const resp = await fetch(`${base}/session`, { cache: "no-store" });
      if (!resp.ok) {
        lastErr = String(resp.status);
        continue;
      }
      const data = await resp.json();
      if (data && data.token) {
        cachedToken = data.token;
        return cachedToken;
      }
      lastErr = "no token";
    } catch (err) {
      lastErr = err?.message || "network error";
    }
  }
  throw new Error(lastErr || "session unavailable");
}

async function apiFetch(path, options = {}) {
  const token = await fetchSessionToken();
  const headers = {
    ...(options.headers || {}),
    [TOKEN_HEADER]: token,
  };
  let lastErr = "";
  for (const base of API_BASES) {
    try {
      const resp = await fetch(`${base}${path}`, { ...options, headers });
      if (resp.status === 401) {
        cachedToken = null;
        lastErr = "401";
        continue;
      }
      const text = await resp.text();
      let data = null;
      try {
        data = text ? JSON.parse(text) : null;
      } catch {
        data = { raw: text };
      }
      if (!resp.ok) {
        lastErr = `${resp.status}`;
        continue;
      }
      return { ok: true, data, status: resp.status };
    } catch (err) {
      lastErr = err?.message || "network error";
    }
  }
  return { ok: false, error: lastErr || "request failed" };
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || typeof msg.action !== "string") return;

  if (msg.action === "apiClassify") {
    const explain = msg.explain ? "1" : "0";
    apiFetch(`/classify?explain=${explain}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        url: msg.url || "",
        html: msg.html || "",
        text: msg.text || "",
        explain: !!msg.explain,
      }),
    })
      .then((r) => sendResponse(r))
      .catch((e) => sendResponse({ ok: false, error: e?.message || "error" }));
    return true;
  }

  if (msg.action === "apiMarkSafe") {
    apiFetch("/overrides", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        url: msg.url || "",
        verdict: "safe",
        scope: msg.scope || "origin",
      }),
    })
      .then((r) => sendResponse(r))
      .catch((e) => sendResponse({ ok: false, error: e?.message || "error" }));
    return true;
  }

  if (msg.action === "apiRemoveTrust") {
    const id = msg.id;
    if (id == null) {
      sendResponse({ ok: false, error: "missing id" });
      return;
    }
    apiFetch(`/overrides/${id}`, { method: "DELETE" })
      .then((r) => sendResponse(r))
      .catch((e) => sendResponse({ ok: false, error: e?.message || "error" }));
    return true;
  }

  return undefined;
});
