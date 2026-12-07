(() => {
  "use strict";

  const BATCH_DEBOUNCE_MS = 300;
  const MAX_BATCH_SIZE = 15;

  const POST_SELECTORS = [
    ".feed-post",
    "shreddit-post",
    '[data-testid="post-container"]',
    'div[data-testid="comment"]',
    'article[data-testid="tweet"]',
    "tr.athing",
    "div.commtext",
    "ytd-comment-renderer",
    "ytd-post-renderer",
  ];
  const COMBINED_SELECTOR = POST_SELECTORS.join(", ");

  let settings = {
    enabled: true,
    sensitivity: "medium",
    blockedKeywords: [],
  };

  let idCounter = 0;
  const elementRegistry = new Map();
  let pendingQueue = [];
  let flushTimer = null;

  function loadSettings(callback) {
    chrome.storage.local.get(
      { enabled: true, sensitivity: "medium", blockedKeywords: [] },
      (items) => {
        settings = {
          enabled: Boolean(items.enabled),
          sensitivity: items.sensitivity || "medium",
          blockedKeywords: Array.isArray(items.blockedKeywords)
            ? items.blockedKeywords
            : [],
        };
        if (callback) callback();
      }
    );
  }

  function extractPostText(el) {
    const clone = el.cloneNode(true);
    clone.querySelectorAll(".scrollsafe-overlay").forEach((n) => n.remove());
    return (clone.innerText || clone.textContent || "").replace(/\s+/g, " ").trim();
  }

  function getHostContainer(el) {
    if (el.tagName === "TR" && el.classList.contains("athing")) {
      return el.querySelector("td.title:last-of-type") || el.querySelector("td:last-child") || el;
    }
    return el;
  }

  function removeAllBlurs(clearProcessedAttr = false) {
    document.querySelectorAll(".scrollsafe-overlay").forEach((node) => node.remove());
    document
      .querySelectorAll(".scrollsafe-host, .scrollsafe-blurred, .scrollsafe-revealed")
      .forEach((node) => {
        node.classList.remove(
          "scrollsafe-host",
          "scrollsafe-blurred",
          "scrollsafe-revealed"
        );
      });
    if (clearProcessedAttr) {
      document
        .querySelectorAll('[data-scrollsafe-processed="true"]')
        .forEach((node) => {
          node.removeAttribute("data-scrollsafe-processed");
          node.removeAttribute("data-scrollsafe-id");
        });
      elementRegistry.clear();
      pendingQueue = [];
      if (flushTimer) {
        clearTimeout(flushTimer);
        flushTimer = null;
      }
    }
  }

  function applyBlurOverlay(el, reasons) {
    const host = getHostContainer(el);
    if (!host) return;

    // Wrap bare text nodes if host has no element children to blur
    if (host.children.length === 0 && host.textContent.trim().length > 0) {
      const span = document.createElement("span");
      span.textContent = host.textContent;
      host.textContent = "";
      host.appendChild(span);
    }

    const existingOverlay = host.querySelector(":scope > .scrollsafe-overlay");
    if (existingOverlay) {
      existingOverlay.remove();
    }

    host.classList.add("scrollsafe-host", "scrollsafe-blurred");
    host.classList.remove("scrollsafe-revealed");

    const overlay = document.createElement("div");
    overlay.className = "scrollsafe-overlay";

    const badge = document.createElement("span");
    badge.className = "scrollsafe-badge";

    const dot = document.createElement("span");
    dot.className = "scrollsafe-dot";

    const label = document.createElement("span");
    const reasonText = reasons && reasons.length > 0 ? reasons.join(", ") : "Filtered";
    label.textContent = `ScrollSafe: ${reasonText}`;

    badge.appendChild(dot);
    badge.appendChild(label);

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "scrollsafe-toggle-btn";
    btn.textContent = "Reveal Post";

    btn.addEventListener("click", (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      const isRevealed = host.classList.toggle("scrollsafe-revealed");
      btn.textContent = isRevealed ? "Re-blur" : "Reveal Post";
    });

    overlay.appendChild(badge);
    overlay.appendChild(btn);
    host.appendChild(overlay);
  }

  function flushBatch() {
    if (flushTimer) {
      clearTimeout(flushTimer);
      flushTimer = null;
    }
    if (!settings.enabled || pendingQueue.length === 0) {
      pendingQueue = [];
      return;
    }

    const batch = pendingQueue.splice(0, MAX_BATCH_SIZE);
    if (pendingQueue.length > 0) {
      flushTimer = setTimeout(flushBatch, BATCH_DEBOUNCE_MS);
    }

    chrome.runtime.sendMessage(
      {
        type: "CLASSIFY_BATCH",
        payload: {
          posts: batch,
          blocked_keywords: settings.blockedKeywords,
          sensitivity: settings.sensitivity,
        },
      },
      (response) => {
        if (chrome.runtime.lastError || !response || !response.ok) {
          // Fail gracefully when local FastAPI backend is offline
          return;
        }
        if (!settings.enabled) {
          return;
        }
        const predictions = response.data?.predictions || [];
        for (const pred of predictions) {
          if (!pred.should_blur) continue;
          const el = elementRegistry.get(pred.id);
          if (el && el.isConnected) {
            applyBlurOverlay(el, pred.reasons);
          }
        }
      }
    );
  }

  function enqueueElement(el) {
    if (!settings.enabled) return;
    if (!(el instanceof HTMLElement)) return;
    if (el.getAttribute("data-scrollsafe-processed") === "true") return;
    if (el.closest(".scrollsafe-overlay")) return;

    const text = extractPostText(el);
    if (!text || text.length < 2) {
      el.setAttribute("data-scrollsafe-processed", "true");
      return;
    }

    const id = `ss_${++idCounter}`;
    el.setAttribute("data-scrollsafe-processed", "true");
    el.setAttribute("data-scrollsafe-id", id);
    elementRegistry.set(id, el);
    pendingQueue.push({ id, text });

    if (pendingQueue.length >= MAX_BATCH_SIZE) {
      flushBatch();
    } else if (!flushTimer) {
      flushTimer = setTimeout(flushBatch, BATCH_DEBOUNCE_MS);
    }
  }

  function scanRoot(root) {
    if (!settings.enabled || !root) return;
    if (root instanceof HTMLElement && root.matches(COMBINED_SELECTOR)) {
      enqueueElement(root);
    }
    if (typeof root.querySelectorAll === "function") {
      root.querySelectorAll(COMBINED_SELECTOR).forEach(enqueueElement);
    }
  }

  function startObserver() {
    if (!document.body) return;
    const observer = new MutationObserver((mutations) => {
      if (!settings.enabled) return;
      for (const mutation of mutations) {
        for (const node of mutation.addedNodes) {
          if (node.nodeType === Node.ELEMENT_NODE) {
            scanRoot(node);
          }
        }
      }
    });

    observer.observe(document.body, {
      childList: true,
      subtree: true,
    });
  }

  chrome.storage.onChanged.addListener((changes, areaName) => {
    if (areaName !== "local") return;

    if (changes.enabled) {
      settings.enabled = Boolean(changes.enabled.newValue);
      if (!settings.enabled) {
        removeAllBlurs(true);
        return;
      }
      removeAllBlurs(true);
      scanRoot(document.body);
      return;
    }

    let needsRescan = false;
    if (changes.sensitivity) {
      settings.sensitivity = changes.sensitivity.newValue || "medium";
      needsRescan = true;
    }
    if (changes.blockedKeywords) {
      settings.blockedKeywords = Array.isArray(changes.blockedKeywords.newValue)
        ? changes.blockedKeywords.newValue
        : [];
      needsRescan = true;
    }
    if (needsRescan && settings.enabled) {
      removeAllBlurs(true);
      scanRoot(document.body);
    }
  });

  loadSettings(() => {
    startObserver();
    if (settings.enabled) {
      scanRoot(document.body);
    }
  });
})();
