(() => {
  "use strict";

  const statusPill = document.getElementById("backend-status");
  const statusText = document.getElementById("status-text");
  const enabledToggle = document.getElementById("enabled-toggle");
  const enabledSubtext = document.getElementById("enabled-subtext");
  const emaScoreEl = document.getElementById("ema-score");
  const emaBarEl = document.getElementById("ema-bar");
  const trendBadgeEl = document.getElementById("trend-badge");
  const scannedEl = document.getElementById("posts-scanned");
  const blurredEl = document.getElementById("posts-blurred");
  const resetBtn = document.getElementById("reset-btn");
  const sensitivityBtns = document.querySelectorAll(".seg-btn");
  const keywordForm = document.getElementById("keyword-form");
  const keywordInput = document.getElementById("keyword-input");
  const chipsContainer = document.getElementById("keyword-chips");

  let currentKeywords = [];

  function sendRuntimeMessage(type) {
    return new Promise((resolve) => {
      chrome.runtime.sendMessage({ type }, (response) => {
        if (chrome.runtime.lastError || !response) {
          resolve({ ok: false });
          return;
        }
        resolve(response);
      });
    });
  }

  function renderKeywords() {
    chipsContainer.innerHTML = "";
    for (const kw of currentKeywords) {
      const chip = document.createElement("span");
      chip.className = "chip";

      const text = document.createElement("span");
      text.textContent = kw;

      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "chip-remove";
      removeBtn.textContent = "×";
      removeBtn.title = `Remove ${kw}`;
      removeBtn.addEventListener("click", () => {
        currentKeywords = currentKeywords.filter((item) => item !== kw);
        chrome.storage.local.set({ blockedKeywords: currentKeywords });
        renderKeywords();
      });

      chip.appendChild(text);
      chip.appendChild(removeBtn);
      chipsContainer.appendChild(chip);
    }
  }

  function renderSensitivity(sensitivity) {
    sensitivityBtns.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.value === sensitivity);
    });
  }

  function renderStats(stats) {
    if (!stats) return;
    const score = Math.round(Number(stats.ema_wellbeing ?? 100));
    emaScoreEl.textContent = String(score);
    emaBarEl.style.width = `${Math.max(0, Math.min(100, score))}%`;

    if (score >= 75) {
      emaBarEl.style.background = "#22c55e";
    } else if (score >= 45) {
      emaBarEl.style.background = "#f59e0b";
    } else {
      emaBarEl.style.background = "#ef4444";
    }

    const trend = stats.trend || "stable";
    trendBadgeEl.textContent = trend.charAt(0).toUpperCase() + trend.slice(1);
    trendBadgeEl.className = `trend-badge trend-${trend}`;

    scannedEl.textContent = String(stats.posts_scanned ?? 0);
    blurredEl.textContent = String(stats.posts_blurred ?? 0);
  }

  async function refreshBackendState() {
    const health = await sendRuntimeMessage("HEALTH_CHECK");
    if (health.ok && health.data?.models_loaded) {
      statusPill.className = "status-pill status-online";
      statusText.textContent = "Online";
      const statsRes = await sendRuntimeMessage("GET_SESSION_STATS");
      if (statsRes.ok) {
        renderStats(statsRes.data);
      }
    } else {
      statusPill.className = "status-pill status-offline";
      statusText.textContent = "Offline";
    }
  }

  function init() {
    chrome.storage.local.get(
      { enabled: true, sensitivity: "medium", blockedKeywords: [] },
      (items) => {
        const enabled = Boolean(items.enabled);
        enabledToggle.checked = enabled;
        enabledSubtext.textContent = enabled
          ? "Active on supported feeds"
          : "Paused (all blurs cleared)";

        renderSensitivity(items.sensitivity || "medium");
        currentKeywords = Array.isArray(items.blockedKeywords)
          ? items.blockedKeywords
          : [];
        renderKeywords();
      }
    );

    enabledToggle.addEventListener("change", () => {
      const enabled = enabledToggle.checked;
      enabledSubtext.textContent = enabled
        ? "Active on supported feeds"
        : "Paused (all blurs cleared)";
      chrome.storage.local.set({ enabled });
    });

    sensitivityBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const value = btn.dataset.value;
        renderSensitivity(value);
        chrome.storage.local.set({ sensitivity: value });
      });
    });

    keywordForm.addEventListener("submit", (ev) => {
      ev.preventDefault();
      const raw = keywordInput.value.trim();
      if (!raw) return;

      const parts = raw
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);

      for (const kw of parts) {
        if (!currentKeywords.some((k) => k.toLowerCase() === kw.toLowerCase())) {
          currentKeywords.push(kw);
        }
      }
      chrome.storage.local.set({ blockedKeywords: currentKeywords });
      keywordInput.value = "";
      renderKeywords();
    });

    resetBtn.addEventListener("click", async () => {
      const res = await sendRuntimeMessage("RESET_SESSION");
      if (res.ok) {
        renderStats(res.data);
      }
    });

    refreshBackendState();
    setInterval(refreshBackendState, 2500);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
