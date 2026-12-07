const API_BASE = "http://127.0.0.1:8000";

const DEFAULT_SETTINGS = {
  enabled: true,
  sensitivity: "medium",
  blockedKeywords: [],
};

chrome.runtime.onInstalled.addListener(() => {
  chrome.storage.local.get(Object.keys(DEFAULT_SETTINGS), (existing) => {
    const toSet = {};
    for (const [key, value] of Object.entries(DEFAULT_SETTINGS)) {
      if (existing[key] === undefined) {
        toSet[key] = value;
      }
    }
    if (Object.keys(toSet).length > 0) {
      chrome.storage.local.set(toSet);
    }
  });
});

async function apiRequest(path, options = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 5000);
  try {
    const response = await fetch(`${API_BASE}${path}`, {
      ...options,
      signal: controller.signal,
      headers: {
        "Content-Type": "application/json",
        ...(options.headers || {}),
      },
    });
    if (!response.ok) {
      return { ok: false, error: `HTTP ${response.status}` };
    }
    const data = await response.json();
    return { ok: true, data };
  } catch (err) {
    return { ok: false, error: err?.message || "Backend unreachable" };
  } finally {
    clearTimeout(timer);
  }
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (!message || !message.type) {
    return false;
  }

  if (message.type === "CLASSIFY_BATCH") {
    apiRequest("/predict-batch", {
      method: "POST",
      body: JSON.stringify(message.payload),
    }).then(sendResponse);
    return true;
  }

  if (message.type === "HEALTH_CHECK") {
    apiRequest("/health", { method: "GET" }).then(sendResponse);
    return true;
  }

  if (message.type === "GET_SESSION_STATS") {
    apiRequest("/session/stats", { method: "GET" }).then(sendResponse);
    return true;
  }

  if (message.type === "RESET_SESSION") {
    apiRequest("/session/reset", { method: "POST" }).then(sendResponse);
    return true;
  }

  return false;
});
