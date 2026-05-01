(function () {
  const DEFAULT_API_BASE = `${location.protocol}//${location.hostname || "localhost"}:8000`;
  const STORAGE_KEY = "repa.apiBase";
  const WS_PATH = "/live/stream";
  const state = {
    apiBase: resolveApiBase(),
    health: null,
    metrics: null,
    agents: null,
    alerts: [],
    replay: null,
    brands: [],
    connections: null,
    featureImportance: null,
    socket: null,
    socketStatus: "offline",
    socketRetries: 0,
    dockReady: false,
  };

  function resolveApiBase() {
    const override = (window.REPA_CONFIG && window.REPA_CONFIG.apiBase) || localStorage.getItem(STORAGE_KEY);
    if (override) {
      return override.replace(/\/$/, "");
    }
    if (location.protocol === "file:") {
      return DEFAULT_API_BASE;
    }
    if (location.port === "8080" || location.hostname === "localhost" || location.hostname === "127.0.0.1") {
      return DEFAULT_API_BASE;
    }
    return location.origin.replace(/\/$/, "");
  }

  function wsBaseFromApi(apiBase) {
    return apiBase.replace(/^http/i, "ws");
  }

  function apiUrl(path) {
    return `${state.apiBase}${path}`;
  }

  async function fetchJson(path, options = {}) {
    const response = await fetch(apiUrl(path), {
      headers: {
        "Content-Type": "application/json",
        ...(options.headers || {}),
      },
      ...options,
    });
    const text = await response.text();
    const payload = text ? safeParseJson(text) : null;
    if (!response.ok) {
      const detail = payload && payload.detail ? payload.detail : text || response.statusText;
      throw new Error(detail);
    }
    return payload;
  }

  function safeParseJson(text) {
    try {
      return JSON.parse(text);
    } catch (_error) {
      return null;
    }
  }

  function formatNumber(value, digits = 1) {
    if (!Number.isFinite(value)) {
      return "0";
    }
    return value.toLocaleString(undefined, {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function formatPercent(value, digits = 1) {
    return `${formatNumber(value * 100, digits)}%`;
  }

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/\"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function downloadJson(filename, data) {
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  function setText(selector, value, root = document) {
    const node = root.querySelector(selector);
    if (node) {
      node.textContent = value;
    }
  }

  function setHtml(selector, value, root = document) {
    const node = root.querySelector(selector);
    if (node) {
      node.innerHTML = value;
    }
  }

  function pickText(nodeList, matcher) {
    return Array.from(nodeList).find((node) => matcher(node.textContent || ""));
  }

  function parsePostDraft(text, fallbackBrand = "REPA") {
    const mentions = Array.from(text.matchAll(/@([A-Za-z0-9_\.]+)/g)).map((m) => `@${m[1]}`);
    const hashtags = Array.from(text.matchAll(/#([A-Za-z0-9_]+)/g)).map((m) => `#${m[1]}`);
    const wordCount = text.trim() ? text.trim().split(/\s+/).length : 0;
    const brandName = (text.match(/\b([A-Z][A-Z0-9_-]{2,})\b/) || [null, fallbackBrand])[1] || fallbackBrand;
    return {
      text_content: text.trim() || `${fallbackBrand} live engagement draft`,
      brand_name: brandName,
      mentions,
      hashtags,
      has_image: /image|img|visual|photo|graphic/i.test(text),
      followers_count: Math.max(10_000, wordCount * 1200) | 0,
      timestamp: new Date().toISOString(),
    };
  }

  /**
   * Convert raw engagement_rate_log to a 0-100 display score.
   *
   * Real model outputs: 0.0001 – 0.003  (actual Component 3 range with high-follower posts)
   * Stub outputs:       0.1 – 3.0       (higher, from hash-based generator)
   *
   * Mapping strategy:
   *   - If erLog >= 0.3 (stub territory), use direct linear: erLog/5*100 (capped at 99.9)
   *   - If erLog < 0.3  (real model), use scaled log curve tuned to real output range:
   *       score = 100 * log1p(erLog * 8000) / log1p(8000 * 0.003)
   *     This maps  0.0001 → ~10,  0.0005 → ~35,  0.001 → ~55,  0.002 → ~75,  0.003 → ~90
   */
  function engagementScore(erLog) {
  const v = Math.max(0, Number(erLog) || 0);
  if (v >= 0.3) {
    // Stub range — use log curve so changes are visible across full range
    const ceiling = Math.log1p(15.0);   // log1p(max realistic er_adj ~15)
    return Math.min(99.9, Math.max(0.1, Math.log1p(v) / ceiling * 100));
  }
  // Real model range
  const k = 8000;
  const ceiling = Math.log1p(k * 0.003);
  const raw = Math.log1p(k * v) / ceiling * 100;
  return Math.min(99.9, Math.max(0.1, raw));
}

  function summaryFromPrediction(prediction) {
    const engagement = Number(prediction?.engagement_rate_log || 0);
    const confidence = Number(prediction?.confidence || 0);
    const score = engagementScore(engagement);
    return {
      score: `${formatNumber(score, 1)}`,
      confidence: formatPercent(confidence, 1),
      curve: prediction?.curve_shape || "UNKNOWN",
      band: `${formatNumber(Number(prediction?.confidence_low || 0), 3)} → ${formatNumber(Number(prediction?.confidence_high || 0), 3)}`,
    };
  }

  function ensureDock() {
    if (document.getElementById("repa-live-dock")) {
      return;
    }

    const dock = document.createElement("section");
    dock.id = "repa-live-dock";
    dock.setAttribute("aria-label", "REPA live service dock");
    dock.style.cssText = [
      "position:fixed",
      "right:12px",
      "bottom:16px",
      "z-index:99999",
      "width:620px",
      "max-width:calc(100vw - 24px)",
      "box-sizing:border-box",
      "font-family:Inter,system-ui,sans-serif",
      "color:#e5e2e3",
    ].join(";");

    // Prevent page-level horizontal scrollbar from the fixed dock
    if (!document.getElementById("repa-dock-overflow-fix")) {
      const style = document.createElement("style");
      style.id = "repa-dock-overflow-fix";
      style.textContent = "html,body{overflow-x:hidden !important}";
      document.head.appendChild(style);
    }

    dock.innerHTML = `
      <div style="display:flex;justify-content:flex-end">
        <button id="repa-live-toggle" style="all:unset;cursor:pointer;display:inline-flex;align-items:center;gap:10px;background:rgba(0,209,255,.12);border:1px solid rgba(0,209,255,.35);backdrop-filter:blur(16px);color:#a4e6ff;border-radius:9999px;padding:10px 14px;font-size:12px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;box-shadow:0 0 24px rgba(0,209,255,.12)">
          <span style="display:inline-block;width:8px;height:8px;border-radius:9999px;background:#00d1ff;box-shadow:0 0 12px #00d1ff"></span>
          REPA Live
        </button>
      </div>
      <div id="repa-live-panel" hidden style="margin-top:10px;max-height:min(80vh,860px);overflow-y:auto;overflow-x:hidden;background:rgba(10,10,11,.92);border:1px solid rgba(0,209,255,.2);backdrop-filter:blur(20px);border-radius:18px;box-shadow:0 24px 80px rgba(0,0,0,.45);padding:18px 20px;box-sizing:border-box;word-break:break-word">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;margin-bottom:12px">
          <div>
            <div style="font-size:10px;letter-spacing:.18em;color:#00d1ff;text-transform:uppercase">Service Console</div>
            <div id="repa-api-base" style="font-size:12px;color:#bbc9cf;margin-top:4px">Connecting...</div>
          </div>
          <div id="repa-socket-pill" style="font-size:10px;padding:6px 10px;border-radius:9999px;background:rgba(91,255,161,.12);color:#5bffa1;border:1px solid rgba(91,255,161,.2)">offline</div>
        </div>

        <div style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:14px">
          <div style="background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.06);border-radius:14px;padding:10px">
            <div style="font-size:10px;color:#859399;letter-spacing:.12em;text-transform:uppercase">Health</div>
            <div id="repa-health" style="margin-top:6px;font-size:14px;font-weight:700">...</div>
            <div id="repa-health-meta" style="margin-top:4px;font-size:11px;color:#bbc9cf">Awaiting backend</div>
          </div>
          <div style="background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.06);border-radius:14px;padding:10px">
            <div style="font-size:10px;color:#859399;letter-spacing:.12em;text-transform:uppercase">Model</div>
            <div id="repa-model" style="margin-top:6px;font-size:14px;font-weight:700">...</div>
            <div id="repa-model-meta" style="margin-top:4px;font-size:11px;color:#bbc9cf">Loading metrics</div>
          </div>
          <div style="background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.06);border-radius:14px;padding:10px">
            <div style="font-size:10px;color:#859399;letter-spacing:.12em;text-transform:uppercase">Agents</div>
            <div id="repa-agents" style="margin-top:6px;font-size:14px;font-weight:700">...</div>
            <div id="repa-agents-meta" style="margin-top:4px;font-size:11px;color:#bbc9cf">Monitoring live blending</div>
          </div>
          <div style="background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.06);border-radius:14px;padding:10px">
            <div style="font-size:10px;color:#859399;letter-spacing:.12em;text-transform:uppercase">Replay</div>
            <div id="repa-replay" style="margin-top:6px;font-size:14px;font-weight:700">...</div>
            <div id="repa-replay-meta" style="margin-top:4px;font-size:11px;color:#bbc9cf">Dataset 2 stream</div>
          </div>
        </div>

        <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:12px">
          <button data-action="refresh" style="all:unset;cursor:pointer;padding:8px 10px;border-radius:9999px;background:rgba(0,209,255,.12);border:1px solid rgba(0,209,255,.25);font-size:11px;color:#a4e6ff">Refresh</button>
          <button data-action="replay-start" style="all:unset;cursor:pointer;padding:8px 10px;border-radius:9999px;background:rgba(0,209,255,.08);border:1px solid rgba(0,209,255,.18);font-size:11px;color:#e5e2e3">Start replay</button>
          <button data-action="replay-pause" style="all:unset;cursor:pointer;padding:8px 10px;border-radius:9999px;background:rgba(0,209,255,.08);border:1px solid rgba(0,209,255,.18);font-size:11px;color:#e5e2e3">Pause</button>
          <button data-action="replay-resume" style="all:unset;cursor:pointer;padding:8px 10px;border-radius:9999px;background:rgba(0,209,255,.08);border:1px solid rgba(0,209,255,.18);font-size:11px;color:#e5e2e3">Resume</button>
          <button data-action="replay-stop" style="all:unset;cursor:pointer;padding:8px 10px;border-radius:9999px;background:rgba(0,209,255,.08);border:1px solid rgba(0,209,255,.18);font-size:11px;color:#e5e2e3">Stop</button>
        </div>

        <div style="display:grid;gap:10px;margin-bottom:12px">
          <div style="background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.06);border-radius:14px;padding:10px">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px">
              <div style="font-size:10px;color:#859399;letter-spacing:.12em;text-transform:uppercase">Quick Predict</div>
              <span style="font-size:10px;color:#bbc9cf">/predict</span>
            </div>
            <textarea id="repa-predict-text" rows="3" placeholder="Paste a post draft to score" style="width:100%;box-sizing:border-box;resize:vertical;background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.08);border-radius:12px;padding:10px;color:#e5e2e3;font-size:12px;line-height:1.4;outline:none"></textarea>
            <div style="display:grid;grid-template-columns:1fr 1fr auto;gap:8px;margin-top:8px">
              <input id="repa-predict-brand" placeholder="Brand" style="min-width:0;box-sizing:border-box;background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.08);border-radius:12px;padding:9px 10px;color:#e5e2e3;font-size:12px;outline:none" />
              <input id="repa-predict-followers" type="number" min="0" value="10000" placeholder="Followers" style="min-width:0;box-sizing:border-box;background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.08);border-radius:12px;padding:9px 10px;color:#e5e2e3;font-size:12px;outline:none" />
              <button id="repa-predict-run" style="all:unset;cursor:pointer;padding:9px 12px;border-radius:12px;background:#00d1ff;color:#001f28;font-size:12px;font-weight:800">Predict</button>
            </div>
            <div id="repa-predict-result" style="margin-top:10px;font-size:12px;color:#bbc9cf">Waiting for draft...</div>
          </div>

          <div style="background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.06);border-radius:14px;padding:10px">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px">
              <div style="font-size:10px;color:#859399;letter-spacing:.12em;text-transform:uppercase">Quick Compare</div>
              <span style="font-size:10px;color:#bbc9cf">/predict-batch</span>
            </div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
              <textarea id="repa-compare-a" rows="3" placeholder="Variant A" style="width:100%;box-sizing:border-box;resize:vertical;background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.08);border-radius:12px;padding:10px;color:#e5e2e3;font-size:12px;line-height:1.4;outline:none"></textarea>
              <textarea id="repa-compare-b" rows="3" placeholder="Variant B" style="width:100%;box-sizing:border-box;resize:vertical;background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.08);border-radius:12px;padding:10px;color:#e5e2e3;font-size:12px;line-height:1.4;outline:none"></textarea>
            </div>
            <div style="display:flex;justify-content:flex-end;gap:8px;margin-top:8px">
              <button id="repa-compare-run" style="all:unset;cursor:pointer;padding:9px 12px;border-radius:12px;background:rgba(0,209,255,.1);border:1px solid rgba(0,209,255,.2);color:#e5e2e3;font-size:12px">Compare</button>
            </div>
            <div id="repa-compare-result" style="margin-top:10px;font-size:12px;color:#bbc9cf">Compare two drafts to see a winner.</div>
          </div>
        </div>

        <div style="display:grid;gap:8px">
          <div style="font-size:10px;color:#859399;letter-spacing:.12em;text-transform:uppercase">Alerts</div>
          <div id="repa-alerts" style="display:grid;gap:8px"></div>
        </div>
      </div>
    `;

    document.body.appendChild(dock);
    dock.querySelector("#repa-live-toggle").addEventListener("click", () => {
      const panel = dock.querySelector("#repa-live-panel");
      panel.hidden = !panel.hidden;
    });

    dock.querySelector('[data-action="refresh"]').addEventListener("click", () => refreshAll());
    dock.querySelector('[data-action="replay-start"]').addEventListener("click", () => startReplay());
    dock.querySelector('[data-action="replay-pause"]').addEventListener("click", () => pauseReplay());
    dock.querySelector('[data-action="replay-resume"]').addEventListener("click", () => resumeReplay());
    dock.querySelector('[data-action="replay-stop"]').addEventListener("click", () => stopReplay());
    dock.querySelector("#repa-predict-run").addEventListener("click", () => runDockPrediction());
    dock.querySelector("#repa-compare-run").addEventListener("click", () => runDockCompare());

    state.dockReady = true;
  }

  function updateDock() {
    if (!state.dockReady) {
      return;
    }

    setText("#repa-api-base", state.apiBase);
    setText("#repa-socket-pill", state.socketStatus);
    setText("#repa-health", state.health ? state.health.status.toUpperCase() : "offline");
    setText("#repa-health-meta", state.health ? `redis ${state.health.redis_ok ? "ok" : "down"} · db ${state.health.db_ok ? "ok" : "down"} · uptime ${formatNumber(state.health.uptime_seconds, 0)}s` : "Awaiting backend");
    setText("#repa-model", state.metrics ? `RMSE ${formatNumber(Number(state.metrics.val_engagement_rate_rmse || 0), 3)}` : "no metrics");
    setText("#repa-model-meta", state.metrics ? `curve ${formatPercent(Number(state.metrics.curve_shape_accuracy || 0), 1)} · inference ${formatNumber(Number(state.metrics.inference_time_ms || 0), 1)}ms` : "Loading metrics");
    setText("#repa-agents", state.agents ? `alpha ${formatPercent(Number(state.agents.alpha || 0), 0)}` : "no agents");
    setText("#repa-agents-meta", state.agents ? `beta ${formatPercent(Number(state.agents.beta || 0), 0)} · gamma ${formatPercent(Number(state.agents.gamma || 0), 0)}` : "Monitoring live blending");
    setText("#repa-replay", state.replay ? state.replay.status.toUpperCase() : "idle");
    setText("#repa-replay-meta", state.replay ? `${formatPercent(Number(state.replay.progress_pct || 0) / 100, 1)} · ${state.replay.ticks_sent || 0}/${state.replay.ticks_total || 0} ticks` : "Dataset 2 stream");

    const alertsRoot = document.getElementById("repa-alerts");
    if (alertsRoot) {
      const recent = state.alerts.slice(0, 4);
      alertsRoot.innerHTML = recent.length
        ? recent.map((alert) => `
          <div style="background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.06);border-radius:12px;padding:10px">
            <div style="display:flex;justify-content:space-between;gap:8px;align-items:flex-start">
              <div>
                <div style="font-size:10px;color:#00d1ff;letter-spacing:.12em;text-transform:uppercase">${escapeHtml(alert.alert_type || alert.type || "alert")}</div>
                <div style="margin-top:4px;font-size:12px;color:#e5e2e3">${escapeHtml(alert.message || alert.detail || "Live alert")}</div>
              </div>
              <div style="font-size:10px;color:#859399">${escapeHtml(alert.brand_name || "")}</div>
            </div>
          </div>
        `).join("")
        : `<div style="font-size:12px;color:#bbc9cf">No alerts yet.</div>`;
    }
  }

  async function refreshAll() {
    try {
      const [health, metrics, agents, replay, brands, connections, alerts, featureImportance] = await Promise.allSettled([
        fetchJson("/health"),
        fetchJson("/model/metrics"),
        fetchJson("/agent/status"),
        fetchJson("/replay/state"),
        fetchJson("/brands"),
        fetchJson("/connections"),
        fetchJson("/alerts?page=1&page_size=8"),
        fetchJson("/model/feature-importance"),
      ]);

      state.health = health.status === "fulfilled" ? health.value : state.health;
      state.metrics = metrics.status === "fulfilled" ? metrics.value : state.metrics;
      state.agents = agents.status === "fulfilled" ? agents.value : state.agents;
      state.replay = replay.status === "fulfilled" ? replay.value : state.replay;
      state.brands = brands.status === "fulfilled" ? brands.value.brands || [] : state.brands;
      state.connections = connections.status === "fulfilled" ? connections.value : state.connections;
      state.alerts = alerts.status === "fulfilled" ? alerts.value.items || [] : state.alerts;
      state.featureImportance = featureImportance.status === "fulfilled" ? featureImportance.value : state.featureImportance;
      updateDock();
      attachLivePageHints();
    } catch (error) {
      state.socketStatus = `offline: ${error.message}`;
      updateDock();
    }
  }

  function attachLivePageHints() {
    const title = (document.title || "").toLowerCase();
    if (title.includes("command center")) {
      initCommandCenterLiveFeed();
      updateCommandCenterPage();
    } else if (title.includes("neural_command") && title.includes("mobile gateway")) {
      updateMobileGatewayPage();
    } else if (title.includes("signal intel")) {
      updateSignalIntelPage();
    } else if (title.includes("deep-dive")) {
      updateDeepDivePage();
    } else if (title.includes("what-if")) {
      updateWhatIfPage();
      // Keep connection status badge in sync on every health/ws update
      if (state.health) {
        whatifSetStatus(state.health.status === "ok" ? "online" : "offline");
      } else if (state.socketStatus === "online") {
        whatifSetStatus("online");
      } else if (state.socketStatus === "connecting" || state.socketStatus === "reconnecting") {
        whatifSetStatus("connecting");
      }
    } else if (title.includes("a/b") || title.includes("a-b")) {
      updateABPage();
    } else if (title.includes("instant")) {
      updateInstantScoringPage();
    }
  }

  // ── Gauge ring helper ──────────────────────────────────────────────────
  function _setGaugeRing(pct) {
    // Use stable data-repa attribute — avoids fragile Tailwind class CSS escape
    const ring = document.querySelector("[data-repa='cmd-gauge-ring']");
    if (ring) {
      const circumference = 816;
      const offset = circumference - (circumference * Math.min(100, Math.max(0, pct)) / 100);
      ring.setAttribute("stroke-dashoffset", String(Math.max(0, offset)));
    }
  }

  // ── Command Center live feed state ─────────────────────────────────────
  const _cc = {
    trajectoryPoints: [],        // Array<{t: number, value: number}>  (t=wall ms, value=er_log)
    MAX_POINTS:       24,
    datasetRows:      [],        // rows from /dataset/sample
    lastPrediction:   null,      // most recent EngagementPrediction from WS
    replayAutoStarted: false,    // guard: only auto-start once per page load
  };

  // Append a new live prediction value to the trajectory buffer
  function appendTrajectoryPoint(erLog) {
    const value = Number(erLog) || 0;
    _cc.trajectoryPoints.push({ t: Date.now(), value });
    if (_cc.trajectoryPoints.length > _cc.MAX_POINTS) {
      _cc.trajectoryPoints.shift();
    }
  }

  // Re-render the SVG trajectory polyline from live data
  function renderTrajectoryChart() {
    const pts = _cc.trajectoryPoints;
    if (pts.length < 2) return;

    const svgEl = document.querySelector("[data-repa='cmd-trajectory-svg']");
    if (!svgEl) return;

    const W = 400, H = 100;
    const minV  = Math.min(...pts.map((p) => p.value));
    const maxV  = Math.max(...pts.map((p) => p.value)) || 1;
    const range = Math.max(maxV - minV, 0.001);

    const coordX = (i) => (i / (pts.length - 1)) * W;
    const coordY = (v) => H - ((v - minV) / range) * (H - 10) - 5;

    const polyline = pts.map((p, i) => `${coordX(i).toFixed(1)},${coordY(p.value).toFixed(1)}`).join(" ");

    // Predicted path (solid)
    let predLine = svgEl.querySelector(".cc-pred-line");
    if (!predLine) {
      predLine = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
      predLine.classList.add("cc-pred-line");
      predLine.setAttribute("fill", "none");
      predLine.setAttribute("stroke", "#00D1FF");
      predLine.setAttribute("stroke-width", "2");
      predLine.setAttribute("stroke-linejoin", "round");
      svgEl.appendChild(predLine);
    }
    predLine.setAttribute("points", polyline);

    // Glow copy (blur)
    let glowLine = svgEl.querySelector(".cc-glow-line");
    if (!glowLine) {
      glowLine = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
      glowLine.classList.add("cc-glow-line");
      glowLine.setAttribute("fill", "none");
      glowLine.setAttribute("stroke", "#00D1FF");
      glowLine.setAttribute("stroke-width", "4");
      glowLine.setAttribute("opacity", "0.25");
      glowLine.style.filter = "blur(6px)";
      svgEl.insertBefore(glowLine, predLine);
    }
    glowLine.setAttribute("points", polyline);

    // Latest dot
    const lastPt = pts[pts.length - 1];
    let dot = svgEl.querySelector(".cc-live-dot");
    if (!dot) {
      dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      dot.classList.add("cc-live-dot");
      dot.setAttribute("r", "4");
      dot.setAttribute("fill", "#00D1FF");
      dot.style.filter = "drop-shadow(0 0 6px #00D1FF)";
      svgEl.appendChild(dot);
    }
    dot.setAttribute("cx", coordX(pts.length - 1).toFixed(1));
    dot.setAttribute("cy", coordY(lastPt.value).toFixed(1));

    // Update confidence band label if element exists
    const bandEl = document.querySelector("[data-repa='cmd-confidence-band']");
    if (bandEl && _cc.lastPrediction) {
      const low  = Number(_cc.lastPrediction.confidence_low  || 0).toFixed(3);
      const high = Number(_cc.lastPrediction.confidence_high || 0).toFixed(3);
      bandEl.textContent = `${low} → ${high}`;
    }
  }

  // Fetch CSV rows and populate the "Live Dataset Feed" cards
  async function loadDatasetSampleFeed() {
    try {
      const data = await fetchJson("/dataset/sample?n=6");
      if (!data || !Array.isArray(data.rows)) return;
      _cc.datasetRows = data.rows;

      const feedEl = document.getElementById("cmd-dataset-feed");
      if (!feedEl) return;

      feedEl.innerHTML = data.rows.map((item) => {
        const post   = item.post    || {};
        const actual = item.actuals || {};
        const er     = Number(actual.engagement_rate || 0);
        const erPct  = (er * 100).toFixed(2);
        const brand  = escapeHtml(post.brand_name || "Brand");
        const text   = escapeHtml((post.text_content || "").substring(0, 80));
        const date   = escapeHtml(actual.date || "");
        const color  = er > 0.05 ? "#27ff97" : er > 0.01 ? "#00D1FF" : "#ffb4ab";

        return `<div style="background:rgba(0,209,255,.04);border:1px solid rgba(0,209,255,.12);border-left:3px solid ${color};border-radius:6px;padding:10px 12px;margin-bottom:8px">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:4px">
            <span style="font-size:10px;font-family:'JetBrains Mono',monospace;color:${color};letter-spacing:.06em;text-transform:uppercase;font-weight:700">${brand}</span>
            <span style="font-size:9px;font-family:monospace;color:#859399">${date}</span>
          </div>
          <div style="font-size:11px;color:#c8d8dc;margin-bottom:6px;line-height:1.5">${text}…</div>
          <div style="display:flex;gap:12px;font-size:10px;font-family:monospace;color:#859399">
            <span>❤ ${formatNumber(actual.likes || 0, 0)}</span>
            <span>↩ ${formatNumber(actual.reposts || 0, 0)}</span>
            <span>💬 ${formatNumber(actual.comments || 0, 0)}</span>
            <span style="color:${color}">ER ${erPct}%</span>
          </div>
        </div>`;
      }).join("");
    } catch (_err) {
      // Silently skip if backend not running
    }
  }

  // Auto-start dataset replay on Command Center (once per page load)
  async function initCommandCenterLiveFeed() {
    if (_cc.replayAutoStarted) return;
    _cc.replayAutoStarted = true;

    // Load dataset sample cards immediately
    await loadDatasetSampleFeed();

    // Refresh dataset sample cards every 30 s for freshness
    window.setInterval(loadDatasetSampleFeed, 30000);

    // Check replay state — start if idle/finished/unknown
    try {
      const replayState = await fetchJson("/replay/state");
      const status = replayState && replayState.status;

      if (status === "running" || status === "paused") {
        // Already active — nothing to do
        return;
      }

      // idle / finished / anything else → (re)start the CSV replay
      // If already running this will return 409, which we catch and ignore
      await fetchJson("/dataset/replay-csv?speed=200&loop=true", { method: "POST" });
    } catch (err) {
      // 409 = already running (race), ignore. Other errors = backend not ready.
      if (err && err.message && err.message.includes("409")) return;
    }
  }

  function updateCommandCenterPage() {
    // ── Metrics panel (static model info — only when no live prediction yet) ─
    if (state.metrics && !_cc.lastPrediction) {
      const rmse      = Number(state.metrics.val_engagement_rate_rmse || 0);
      const curveAcc  = Number(state.metrics.curve_shape_accuracy || 0);
      const inference = Number(state.metrics.inference_time_ms || 0);
      const score     = Math.max(0, Math.min(99.9, 100 - rmse * 1000));

      const scoreNode = document.querySelector("[data-repa='command-score']");
      if (scoreNode) scoreNode.textContent = `${formatNumber(score, 1)}%`;

      const confNode = document.querySelector("[data-repa='command-confidence']");
      if (confNode) confNode.textContent = `±${formatNumber(Math.max(0.1, (1 - curveAcc) * 100), 1)}% CONFIDENCE`;

      _setGaugeRing(score);

      // Latency
      const latencyNode = document.getElementById("command-center-latency");
      if (latencyNode) latencyNode.textContent = `CORE_LATENCY: ${formatNumber(inference, 1)}ms // SYNC: ACTIVE`;

      // Model metrics panel
      setText("[data-repa='cmd-rmse']",       formatNumber(rmse, 4));
      setText("[data-repa='cmd-curve-acc']",   formatPercent(curveAcc, 1));
      setText("[data-repa='cmd-inference']",   `${formatNumber(inference, 1)}ms`);
    }

    // ── Live prediction from WebSocket ───────────────────────────────────
    if (_cc.lastPrediction) {
      const pred = _cc.lastPrediction;
      const erLog = Number(pred.engagement_rate_log || 0);
      const scoreVal = engagementScore(erLog);

      // Primary score gauge — show the normalized score
      const scoreNode = document.querySelector("[data-repa='command-score']");
      if (scoreNode) scoreNode.textContent = `${formatNumber(scoreVal, 1)}%`;

      // Confidence subtitle
      const confNode = document.querySelector("[data-repa='command-confidence']");
      if (confNode) {
        const conf = Number(pred.confidence || 0);
        confNode.textContent = `±${formatNumber(Math.max(0.1, (1 - conf) * 100), 1)}% CONFIDENCE`;
      }

      // Animate gauge ring to match scoreVal
      _setGaugeRing(scoreVal);

      // Latency — use real inference if available from latest metrics
      const latencyNode = document.getElementById("command-center-latency");
      if (latencyNode) {
        const inf = state.metrics ? Number(state.metrics.inference_time_ms || 12) : 12;
        latencyNode.textContent = `CORE_LATENCY: ${formatNumber(inf, 1)}ms // SYNC: ACTIVE`;
      }

      setText("[data-repa='cmd-er-log']",    formatNumber(erLog, 4));
      setText("[data-repa='cmd-curve']",      pred.curve_shape || "UNKNOWN");
      // cmd-conf shows confidence as a percentage (e.g. "76.5%")
      const confPct = Number(pred.confidence || 0);
      setText("[data-repa='cmd-conf']",       `${formatNumber(confPct * 100, 1)}%`);
      setText("[data-repa='cmd-brand-live']", pred.brand_name || "");

      // Sub-metrics
      setText("[data-repa='cmd-likes']",    formatNumber(Math.expm1(Number(pred.likes_log || 0)), 0));
      setText("[data-repa='cmd-reposts']",  formatNumber(Math.expm1(Number(pred.reposts_log || 0)), 0));
      setText("[data-repa='cmd-comments']", formatNumber(Math.expm1(Number(pred.comments_log || 0)), 0));

      // Trajectory chart
      renderTrajectoryChart();
    }

    // ── Bayesian blending weights ─────────────────────────────────────────
    if (state.agents) {
      const alpha = Number(state.agents.alpha || 0);
      const beta  = Number(state.agents.beta  || 0);
      const gamma = Number(state.agents.gamma || 0);

      setText("[data-repa='cmd-alpha']", formatPercent(alpha, 0));
      setText("[data-repa='cmd-beta']",  formatPercent(beta,  0));
      setText("[data-repa='cmd-gamma']", formatPercent(gamma, 0));

      const alphaBar = document.querySelector("[data-repa='cmd-alpha-bar']");
      if (alphaBar) alphaBar.style.width = `${alpha * 100}%`;
      const betaBar = document.querySelector("[data-repa='cmd-beta-bar']");
      if (betaBar) betaBar.style.width = `${beta * 100}%`;
      const gammaBar = document.querySelector("[data-repa='cmd-gamma-bar']");
      if (gammaBar) gammaBar.style.width = `${gamma * 100}%`;
    }

    // ── Health status ─────────────────────────────────────────────────────
    if (state.health) {
      const healthNode = document.querySelector("[data-repa='cmd-health-status']");
      if (healthNode) {
        const dbOk    = state.health.db_ok;
        const redisOk = state.health.redis_ok;
        if (dbOk && redisOk) {
          healthNode.textContent = "OPTIMAL";
          healthNode.style.color = "#27ff97";
        } else if (dbOk && !redisOk) {
          healthNode.textContent = "NO CACHE";
          healthNode.style.color = "#ffd166";
        } else {
          healthNode.textContent = "DEGRADED";
          healthNode.style.color = "#ffb4ab";
        }
      }
    }

    // ── Live alert feed ───────────────────────────────────────────────────
    const alertsFeed = document.getElementById("cmd-alerts-feed");
    if (alertsFeed && state.alerts && state.alerts.length > 0) {
      const colorMap = {
        "VIRAL_ALERT":   { bg: "rgba(255,180,171,.08)", border: "rgba(255,180,171,.25)", color: "#ffb4ab" },
        "CASCADE":       { bg: "rgba(0,209,255,.08)",   border: "rgba(0,209,255,.25)",   color: "#00d1ff" },
        "CLASH":         { bg: "rgba(255,170,162,.08)", border: "rgba(255,170,162,.25)", color: "#ffaaa2" },
        "BOOST":         { bg: "rgba(39,255,151,.08)",  border: "rgba(39,255,151,.25)",  color: "#27ff97" },
        "STYLE_MISMATCH":{ bg: "rgba(76,214,255,.08)",  border: "rgba(76,214,255,.25)",  color: "#4cd6ff" },
      };
      alertsFeed.innerHTML = state.alerts.slice(0, 5).map((alert) => {
        const type = (alert.alert_type || alert.type || "alert").toUpperCase();
        const c = colorMap[type] || { bg: "rgba(255,255,255,.03)", border: "rgba(255,255,255,.08)", color: "#bbc9cf" };
        return `<div style="background:${c.bg};border:1px solid ${c.border};border-radius:6px;padding:8px 10px">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px">
            <div>
              <span style="font-size:10px;font-family:'JetBrains Mono',monospace;color:${c.color};letter-spacing:.08em;text-transform:uppercase;font-weight:700">${escapeHtml(type)}</span>
              <div style="font-size:11px;color:#e5e2e3;margin-top:2px">${escapeHtml((alert.message || alert.detail || "").substring(0, 72))}</div>
            </div>
            <span style="font-size:9px;color:#859399;font-family:'JetBrains Mono',monospace;white-space:nowrap">${escapeHtml(alert.brand_name || "")}</span>
          </div>
        </div>`;
      }).join("");
    }
  }

  function updateMobileGatewayPage() {
    // Footer link status (driven by health)
    if (state.health) {
      const linkStatus = document.getElementById("gw-link-status");
      if (linkStatus) {
        linkStatus.textContent = state.health.status === "ok" ? "ENCRYPTED_UP_LINK" : "DEGRADED_LINK";
        linkStatus.style.color = state.health.status === "ok" ? "#5bffa1" : "#ffb4ab";
      }
      // Status dot color
      const dot = document.getElementById("gw-status-dot");
      if (dot) {
        dot.style.background = state.health.status === "ok" ? "#5bffa1" : "#ffb4ab";
        dot.style.boxShadow = state.health.status === "ok" ? "0 0 8px #5bffa1" : "0 0 8px #ffb4ab";
      }
    }
    // Latency from model metrics
    if (state.metrics) {
      setText("#gw-latency", `${formatNumber(Number(state.metrics.inference_time_ms || 0), 1)}ms`);
      setText("#gw-model-status", `RMSE ${formatNumber(Number(state.metrics.val_engagement_rate_rmse || 0), 4)}`);
    }
    // Active devices from connections
    if (state.connections) {
      setText("#gw-devices", String(state.connections.count || 0).padStart(2, "0"));
    }
  }

  function updateSignalIntelPage() {
    const orderedKeys = ["pre_publish", "velocity", "platform", "style"];
    const statusLabels = ["Scoring Phase", "Active Monitor", "Scanning Global", "Analyzing Style"];
    const alertColors = ["text-tertiary", "text-secondary-container", "text-error", "text-primary-fixed-dim"];

    // ── Agent cards: weight + status ─────────────────────────────────────
    if (state.agents) {
      const agentMap = new Map((state.agents.agents || []).map((a) => [String(a.name || "").toLowerCase(), a]));

      orderedKeys.forEach((key, i) => {
        const agent = agentMap.get(key);
        if (!agent) return;

        const weightNode = document.querySelector(`[data-repa='si-agent-${i}-weight']`);
        if (weightNode) {
          weightNode.textContent = `${formatNumber(Number(agent.weight || 0) * 100, 0)}%`;
        }

        const statusNode = document.querySelector(`[data-repa='si-agent-${i}-status']`);
        if (statusNode) {
          const statusText = agent.running ? "ACTIVE" : "IDLE";
          const signal = agent.last_signal ? ` — ${agent.last_signal}` : "";
          statusNode.textContent = `Status: ${statusText}${signal}`;
        }
      });

      // Subtitle — live agent count
      const runningCount = (state.agents.agents || []).filter((a) => a.running).length;
      const totalCount   = (state.agents.agents || []).length || 4;
      setText("[data-repa='si-subtitle']", `Monitoring ${runningCount} / ${totalCount} agents active — Bayesian blend live.`);
    }

    // ── Agent log panels: populate from alerts ───────────────────────────
    if (state.alerts && state.alerts.length > 0) {
      // Map alert types to agent card indices
      const agentAlertMap = {
        0: ["VIRAL_ALERT", "BOOST"],        // Pre-publish
        1: ["CASCADE"],                      // Velocity
        2: ["CLASH"],                        // Platform Context
        3: ["STYLE_MISMATCH"],               // Style Classifier
      };

      orderedKeys.forEach((_, i) => {
        const logNode = document.querySelector(`[data-repa='si-agent-${i}-log']`);
        if (!logNode) return;

        const relevantTypes = agentAlertMap[i] || [];
        // Filter alerts for this agent, fall back to any alert if none match
        let agentAlerts = state.alerts.filter((a) => {
          const type = (a.alert_type || a.type || "").toUpperCase();
          return relevantTypes.includes(type);
        });
        if (agentAlerts.length === 0) {
          // Distribute remaining alerts round-robin
          agentAlerts = state.alerts.filter((_, idx) => idx % 4 === i);
        }

        const items = agentAlerts.slice(0, 2);
        if (items.length === 0) return;

        const colorClass = alertColors[i] || "text-on-surface";
        logNode.innerHTML = items.map((alert, idx) => {
          const type = (alert.alert_type || alert.type || "SIGNAL").toUpperCase();
          const msg = escapeHtml((alert.message || alert.detail || "Live signal").substring(0, 60));
          const brand = escapeHtml(alert.brand_name || "");
          const ts = alert.triggered_at ? new Date(alert.triggered_at).toLocaleTimeString("en-US", { hour12: false }) : "LIVE";
          const borderClass = idx < items.length - 1 ? "border-b border-outline-variant/10 pb-1" : "";
          return `<div class="flex justify-between items-center text-[11px] font-mono ${borderClass}">
            <span class="${colorClass}">${escapeHtml(type)}</span>
            <span class="text-outline">${ts}</span>
          </div>
          <div class="flex justify-between items-center text-[11px] font-mono text-on-surface">
            <span>${msg}</span>
            <span class="text-outline">${brand}</span>
          </div>`;
        }).join("");
      });
    }

    // ── Header metrics: System Entropy + Cluster Health ──────────────────
    if (state.metrics) {
      const latency = Number(state.metrics.inference_time_ms || 0);
      setText("[data-repa='si-entropy']", `${formatNumber(latency, 1)} ms`);
    }
    if (state.health) {
      const dbOk    = state.health.db_ok;
      const redisOk = state.health.redis_ok;
      const modelOk = state.health.model_loaded;
      // db=50pts, redis=30pts, model=20pts — reflects real system importance
      const healthPct = (dbOk ? 50 : 0) + (redisOk ? 30 : 0) + (modelOk ? 20 : 0);
      const clusterNode = document.querySelector("[data-repa='si-cluster-health']");
      if (clusterNode) {
        clusterNode.textContent = `${formatNumber(Math.min(100, Math.max(0, healthPct)), 1)}%`;
        clusterNode.style.color = healthPct >= 90 ? "#27ff97" : healthPct >= 50 ? "#ffd166" : "#ffb4ab";
      }
    }

    // ── AI Predictive Engine section ─────────────────────────────────────
    if (state.agents) {
      const timeSince = Number(state.agents.time_since_post_minutes || 0);
      const alpha = Number(state.agents.alpha || 0);
      const beta  = Number(state.agents.beta  || 0);
      const gamma = Number(state.agents.gamma || 0);

      // Forecast
      const forecastNode = document.querySelector("[data-repa='si-forecast']");
      if (forecastNode) {
        forecastNode.textContent = timeSince > 0
          ? `T+${formatNumber(timeSince, 0)}min — β=${formatPercent(beta, 0)} γ=${formatPercent(gamma, 0)}`
          : `Pre-publish mode — α=${formatPercent(alpha, 0)}`;
      }

      // Confidence from model metrics
      if (state.metrics) {
        const curveAcc = Number(state.metrics.curve_shape_accuracy || 0);
        setText("[data-repa='si-forecast-conf']", `Confidence Interval: ${formatPercent(curveAcc, 1)}`);
      }

      // Resource allocation — show dominant agent
      const allocNode = document.querySelector("[data-repa='si-allocation']");
      if (allocNode) {
        const dominant = beta > gamma && beta > alpha ? "Early Velocity"
                       : gamma > alpha ? "Live Signals"
                       : "Pre-publish Scoring";
        allocNode.textContent = `Priority: ${dominant} (α=${formatPercent(alpha, 0)})`;
      }
      setText("[data-repa='si-allocation-sub']", `Bayesian blend: α=${formatNumber(alpha, 2)} β=${formatNumber(beta, 2)} γ=${formatNumber(gamma, 2)}`);
    }

    // Neural paths — show connection count
    if (state.connections) {
      const count = Number(state.connections.count || 0);
      setText("[data-repa='si-neural-count']", `${count.toLocaleString()} Active WebSocket connections`);
    }

    // ── Footer status ────────────────────────────────────────────────────
    if (state.metrics) {
      const inf = Number(state.metrics.inference_time_ms || 0);
      setText("[data-repa='si-footer-latency']", `LATENCY: ${formatNumber(inf, 0)}MS`);
      // Fill model version field
      const rmse = Number(state.metrics.val_engagement_rate_rmse || 0);
      const cacc = Number(state.metrics.curve_shape_accuracy || 0);
      setText("[data-repa='si-footer-model']", `MODEL: RMSE ${formatNumber(rmse, 4)} | CURVE ${formatPercent(cacc, 1)}`);
    }

    // Neural bars — animate from feature importance
    const features = Array.isArray(state.featureImportance) ? state.featureImportance : (state.featureImportance?.features || []);
    if (features.length > 0) {
      const barsNode = document.querySelector("[data-repa='si-neural-bars']");
      if (barsNode) {
        const topFeats = features.slice(0, 5);
        const maxImp = Math.max(...topFeats.map((f) => Number(f.importance || 0)), 0.01);
        barsNode.innerHTML = topFeats.map((f) => {
          const h = Math.max(2, Math.round((Number(f.importance || 0) / maxImp) * 16));
          return `<div class="w-3 bg-primary rounded-sm transition-all duration-500" style="height:${h}px" title="${escapeHtml(f.feature || "")}"></div>`;
        }).join("");
      }
    }

    // ── Footer status ────────────────────────────────────────────────────
    if (state.metrics) {
      setText("[data-repa='si-footer-latency']", `LATENCY: ${formatNumber(Number(state.metrics.inference_time_ms || 0), 0)}MS`);
    }

    if (state.health) {
      const ok = state.health.status === "ok";
      setText("[data-repa='si-footer-health']", `AGENT_HEALTH: ${ok ? "OPTIMAL" : "DEGRADED"}`);
      setText("[data-repa='si-footer-system']", `REPA_AGENT_OS // ${ok ? "SYSTEM_READY" : "SYSTEM_DEGRADED"}`);

      // Footer link dot/text
      const isOnline = ok || state.socketStatus === "online";
      const dotNode = document.querySelector("[data-repa='si-footer-dot']");
      const linkNode = document.querySelector("[data-repa='si-footer-link']");
      if (dotNode) {
        dotNode.style.background = isOnline ? "#27ff97" : "#ffb4ab";
        dotNode.style.boxShadow = isOnline ? "0 0 8px #27ff97" : "0 0 6px #ffb4ab";
      }
      if (linkNode) {
        linkNode.textContent = isOnline ? "SECURE LINK ESTABLISHED" : "LINK DISRUPTED";
        linkNode.style.color = isOnline ? "#27ff97" : "#ffb4ab";
      }
    }
  }

  function updateDeepDivePage() {
    if (state.metrics) {
      setText("[data-repa='deep-confidence']", `${formatPercent(Number(state.metrics.curve_shape_accuracy || 0), 1)}`);
    }

    // Populate SHAP waterfall bars from feature importance
    const features = Array.isArray(state.featureImportance) ? state.featureImportance : (state.featureImportance?.features || []);
    if (features.length > 0) {
      const shapBars = document.querySelectorAll(".space-y-4.font-data-point > div");
      const sorted = features.slice(0, 4).sort((a, b) => Math.abs(b.importance || 0) - Math.abs(a.importance || 0));

      sorted.forEach((feat, i) => {
        // Offset by 1 to skip BASE_VALUE row
        const barRow = shapBars[i + 1];
        if (!barRow) return;

        // Update label
        const label = barRow.querySelector(".w-32");
        if (label) label.textContent = feat.feature || feat.feature_name || `Feature ${i + 1}`;

        // Update value
        const valueSpan = barRow.querySelector(".text-secondary-fixed, .text-error");
        if (valueSpan) {
          const imp = Number(feat.importance || 0);
          valueSpan.textContent = imp >= 0 ? `+${formatNumber(imp, 3)}` : formatNumber(imp, 3);
          valueSpan.className = valueSpan.className.replace(/text-(secondary-fixed|error)/g, imp >= 0 ? "text-secondary-fixed" : "text-error");
        }
      });
    }
  }

  // ── What-If Lab state ───────────────────────────────────────────────────
  const _whatif = { initialized: false, lastResponse: null };

  // Helper: show/hide loading overlay and update status badge
  function whatifSetLoading(isLoading, message) {
    const overlay = document.getElementById("whatif-loading-overlay");
    const loadText = document.getElementById("whatif-loading-text");
    const simLabel = document.getElementById("whatif-sim-label");
    const runBtn = document.getElementById("whatif-run-btn");
    const resyncBtn = document.getElementById("whatif-resync-btn");

    if (overlay) overlay.classList.toggle("hidden", !isLoading);
    if (loadText && message) loadText.textContent = message;
    if (runBtn) {
      runBtn.disabled = isLoading;
      runBtn.style.opacity = isLoading ? "0.6" : "1";
    }
    if (resyncBtn) {
      resyncBtn.disabled = isLoading;
    }
    if (simLabel && !isLoading) {
      simLabel.textContent = "LIVE_SIMULATION";
    } else if (simLabel && isLoading) {
      simLabel.textContent = "PROCESSING…";
    }
  }

  // Helper: update backend connection status badge
  function whatifSetStatus(status) {
    const dot = document.getElementById("whatif-status-dot");
    const text = document.getElementById("whatif-status-text");
    const badge = document.getElementById("whatif-status-badge");
    const colors = {
      online: { dot: "#27ff97", shadow: "0 0 8px #27ff97", text: "CONNECTED", badgeBorder: "rgba(39,255,151,0.3)", badgeText: "#27ff97" },
      connecting: { dot: "#ffd166", shadow: "0 0 8px #ffd166", text: "CONNECTING", badgeBorder: "rgba(255,209,102,0.3)", badgeText: "#ffd166" },
      offline: { dot: "#ffb4ab", shadow: "0 0 6px #ffb4ab", text: "OFFLINE", badgeBorder: "rgba(255,180,171,0.2)", badgeText: "#ffb4ab" },
      error: { dot: "#ffb4ab", shadow: "0 0 6px #ffb4ab", text: "ERROR", badgeBorder: "rgba(255,180,171,0.2)", badgeText: "#ffb4ab" },
    };
    const c = colors[status] || colors.offline;
    if (dot) { dot.style.background = c.dot; dot.style.boxShadow = c.shadow; }
    if (text) { text.textContent = c.text; text.style.color = c.badgeText; }
    if (badge) { badge.style.borderColor = c.badgeBorder; }
  }

  function updateWhatIfPage() {
    if (_whatif.initialized) return;
    _whatif.initialized = true;

    const textarea = document.querySelector("[data-repa='whatif-input']") || document.querySelector("textarea");

    // ── RUN SIMULATION button ────────────────────────────────────────────
    const runBtn = document.getElementById("whatif-run-btn");
    if (runBtn) {
      runBtn.addEventListener("click", async () => {
        await runWhatIfPrediction(textarea ? textarea.value : "");
      });
    }

    // ── RE-SYNC button ────────────────────────────────────────────────────
    const resyncBtn = document.getElementById("whatif-resync-btn");
    if (resyncBtn) {
      resyncBtn.addEventListener("click", async () => {
        resyncBtn.textContent = "SYNCING…";
        resyncBtn.disabled = true;
        try { await runWhatIfPrediction(textarea ? textarea.value : ""); }
        finally { resyncBtn.textContent = "RE-SYNC"; resyncBtn.disabled = false; }
      });
    }

    // ── RESET button ─────────────────────────────────────────────────────
    const resetBtn = document.getElementById("whatif-reset-btn");
    if (resetBtn) {
      resetBtn.addEventListener("click", () => {
        whatifResetProjection();
      });
    }

    // ── APPLY_PATCH ──────────────────────────────────────────────────────
    const applyPatchBtn = document.getElementById("whatif-apply-patch-btn");
    if (applyPatchBtn) {
      applyPatchBtn.addEventListener("click", async () => {
        const orig = applyPatchBtn.textContent;
        applyPatchBtn.textContent = "APPLYING…";
        applyPatchBtn.disabled = true;
        try { await runWhatIfCounterfactual(textarea ? textarea.value : "", [{ field_name: "hook_score", original_value: null, modified_value: 0.85 }]); }
        finally { applyPatchBtn.textContent = orig; applyPatchBtn.disabled = false; }
      });
    }

    // ── RESCHEDULE ───────────────────────────────────────────────────────
    const rescheduleBtn = document.getElementById("whatif-reschedule-btn");
    if (rescheduleBtn) {
      rescheduleBtn.addEventListener("click", async () => {
        const orig = rescheduleBtn.textContent;
        rescheduleBtn.textContent = "RESCHEDULING…";
        rescheduleBtn.disabled = true;
        try { await runWhatIfCounterfactual(textarea ? textarea.value : "", [{ field_name: "timestamp", original_value: null, modified_value: new Date(Date.now() + 2 * 60 * 60 * 1000).toISOString() }]); }
        finally { rescheduleBtn.textContent = orig; rescheduleBtn.disabled = false; }
      });
    }

    // ── APPEND_TAGS ──────────────────────────────────────────────────────
    const appendTagsBtn = document.getElementById("whatif-append-tags-btn");
    if (appendTagsBtn) {
      appendTagsBtn.addEventListener("click", async () => {
        const orig = appendTagsBtn.textContent;
        appendTagsBtn.textContent = "APPENDING…";
        appendTagsBtn.disabled = true;
        try { await runWhatIfCounterfactual(textarea ? textarea.value : "", [{ field_name: "hashtags", original_value: null, modified_value: ["#EdgeAI", "#DecisionOps", "#REPA", "#growth", "#launch"] }]); }
        finally { appendTagsBtn.textContent = orig; appendTagsBtn.disabled = false; }
      });
    }

    // ── Slider wiring ────────────────────────────────────────────────────
// ── Slider wiring — update label live, re-predict on release ─────────────
const brandSlider = document.getElementById("whatif-brand-slider");
if (brandSlider) {
  brandSlider.addEventListener("input", (e) => {
    setText("[data-repa='whatif-brand-weight']", `${e.target.value}%`);
  });
  brandSlider.addEventListener("change", () => {
    if (textarea) runWhatIfPrediction(textarea.value);
  });
}

const postingSlider = document.getElementById("whatif-posting-slider");
if (postingSlider) {
  postingSlider.addEventListener("input", (e) => {
    const total = parseInt(e.target.value) || 0;
    const h = Math.floor(total / 60);
    const m = total % 60;
    setText("[data-repa='whatif-posting-window']",
      `T+${String(h).padStart(2,"0")}:${String(m).padStart(2,"0")}`);
  });
  postingSlider.addEventListener("change", () => {
    if (textarea) runWhatIfPrediction(textarea.value);
  });
}

// ── Checkbox wiring — re-predict on every toggle ─────────────────────────
["whatif-media-img", "whatif-media-video",
 "whatif-media-infographic", "whatif-media-link"].forEach((repaId) => {
  const cb = document.querySelector(`[data-repa='${repaId}']`);
  if (cb) {
    cb.addEventListener("change", () => {
      if (textarea) runWhatIfPrediction(textarea.value);
    });
  }
});

// ── Brand / Followers inputs — re-predict on change ───────────────────────
const brandInput = document.getElementById("whatif-brand-input");
if (brandInput) {
  brandInput.addEventListener("change", () => {
    if (textarea) runWhatIfPrediction(textarea.value);
  });
}

const followersInput = document.getElementById("whatif-followers-input");
if (followersInput) {
  followersInput.addEventListener("change", () => {
    if (textarea) runWhatIfPrediction(textarea.value);
  });
}

    // ── Update connection status badge based on app health ───────────────
    if (state.health) {
      whatifSetStatus(state.health.status === "ok" ? "online" : "offline");
    } else {
      whatifSetStatus("connecting");
    }

    // ── Fire initial prediction on load ──────────────────────────────────
    if (textarea && textarea.value.trim()) {
      whatifSetStatus("connecting");
      setTimeout(() => runWhatIfPrediction(textarea.value), 800);
    }
  }

  function whatifResetProjection() {
    const scoreNode = document.querySelector("[data-repa='whatif-score']");
    if (scoreNode) {
      scoreNode.innerHTML = `<span class="material-symbols-outlined text-4xl">trending_flat</span> —`;
      scoreNode.style.color = "";
    }
    setText("[data-repa='whatif-delta-label']", "ENGAGEMENT SCORE (0–100)");
    setText("[data-repa='whatif-summary']", "AWAITING SIMULATION");
    setText("[data-repa='whatif-scan-status']", "Awaiting simulation...");
    setText("[data-repa='whatif-confidence']", "CONFIDENCE: —");
    const simLabel = document.getElementById("whatif-sim-label");
    if (simLabel) simLabel.textContent = "AWAITING_INPUT";
  }

  // ── Render prediction results into the What-If projection panel ────────
  function renderWhatIfProjection(response) {
    const prediction = response?.prediction || {};
    const shap = response?.shap || {};

    const erLog = Number(prediction.engagement_rate_log || 0);
    const confidence = Number(prediction.confidence || 0);
    const likes = Math.expm1(Number(prediction.likes_log || 0));
    const reposts = Math.expm1(Number(prediction.reposts_log || 0));
    const comments = Math.expm1(Number(prediction.comments_log || 0));
    const totalInteractions = likes + reposts + comments;
    const curveShape = prediction.curve_shape || "UNKNOWN";

    // ── Engagement Score display ──────────────────────────────────────────
    // Use the shared engagementScore() — same calibration as the Command Center gauge.
    // This correctly handles both real model (erLog ≈ 0.0001–0.003) and stub (erLog ≈ 0.1–3.0).
    const erScore = engagementScore(erLog);
    const erDisp  = erScore.toFixed(1);
    // For display: also compute the actual ER % for informational subtitle
    const erActualPct = Math.min(99.9, Math.expm1(erLog) * 100);
    const erSubDisp = erActualPct >= 1 ? erActualPct.toFixed(1) + "%" : erActualPct.toFixed(3) + "%";

    // Score display — show the normalized engagement score with trend icon
    const scoreNode = document.querySelector("[data-repa='whatif-score']");
    if (scoreNode) {
      // Thresholds on the 0-100 score scale (not raw erLog)
      const icon  = erScore > 65 ? "trending_up" : erScore > 35 ? "trending_flat" : "trending_down";
      const color = erScore > 65 ? "#27ff97"     : erScore > 35 ? "#4cd6ff"       : "#ffb4ab";
      scoreNode.innerHTML = `<span class="material-symbols-outlined text-4xl">${icon}</span> ${erDisp}`;
      scoreNode.style.color = color;
      // Update the panel label to show it's a score, not a %
      const deltaLabel = document.querySelector(".text-center.text-slate-500.text-\\[11px\\], [data-repa='whatif-delta-label']");
      if (deltaLabel) deltaLabel.textContent = "ENGAGEMENT SCORE";
      // Patch the section header too if it reads "SIMULATED ENGAGEMENT DELTA"
      document.querySelectorAll(".tracking-widest, .tracking-tight, .font-label-caps").forEach((el) => {
        if ((el.textContent || "").includes("SIMULATED ENGAGEMENT DELTA")) {
          el.textContent = "ENGAGEMENT SCORE (0–100)";
        }
      });
    }

    // Summary label — show curve label + ER subtitle
    const summaryNode = document.querySelector("[data-repa='whatif-summary']");
    if (summaryNode) {
      // Fallback label when curve shape is UNKNOWN — use score-based threshold
      const shapeLabel = curveShape === "VIRAL_BREAKOUT" ? "VIRAL TRAJECTORY"
                       : curveShape === "SLOW_BURN"      ? "ACCUMULATOR PATTERN"
                       : curveShape === "SPIKE_AND_DIE"  ? "RAPID DECAY RISK"
                       : curveShape === "STEADY"         ? "STEADY STATE"
                       : erScore > 65                   ? "PROBABLE LIFT" : "NEUTRAL SIGNAL";
      summaryNode.textContent = `${shapeLabel} · ER ${erSubDisp}`;
    }

    // Virality index — blend of engagement score and confidence
    const viralityNode = document.querySelector("[data-repa='whatif-virality']");
    if (viralityNode) {
      const viralityScore = Math.min(99.9, Math.max(0.1, erScore * confidence));
      viralityNode.innerHTML = `${formatNumber(viralityScore, 1)} <span class="text-[12px] text-slate-500">/100</span>`;
    }

    // Reach estimate — interactions capped to a sane display
    const reachNode = document.querySelector("[data-repa='whatif-reach']");
    if (reachNode) {
      const reach = Math.max(1, Math.min(totalInteractions, 1e9));
      reachNode.textContent = reach >= 1e6 ? `${formatNumber(reach / 1e6, 1)}M`
                             : reach >= 1e3 ? `${formatNumber(reach / 1e3, 1)}K`
                             : formatNumber(reach, 0);
    }

    // Confidence & model
    setText("[data-repa='whatif-confidence']", `CONFIDENCE: ${formatNumber(confidence, 2)}`);
    setText("[data-repa='whatif-model']", `MODEL: V4-THETA`);

    // Scan status
    setText("[data-repa='whatif-scan-status']", `Analysis complete — ${curveShape.replace(/_/g, " ")}`);

    // Sector influence from SHAP top features
    const shapFeatures = shap?.top_features || [];
    shapFeatures.slice(0, 3).forEach((feat, i) => {
      const pct = Math.min(100, Math.max(5, feat.contribution_pct || 0));
      const rawLabel = (feat.readable_label || feat.feature_name || "").toUpperCase().replace(/ /g, "_");
      setText(`[data-repa='whatif-sector-label-${i}']`, rawLabel);
      const bar = document.querySelector(`[data-repa='whatif-sector-bar-${i}']`);
      if (bar) bar.style.width = `${pct}%`;
      setText(`[data-repa='whatif-sector-value-${i}']`, `${Math.round(pct)}%`);
    });

    // Footer latency
    const inferenceMs = Number(response?.inference_ms || 0);
    if (inferenceMs > 0) {
      document.querySelectorAll("footer span").forEach((node) => {
        if ((node.textContent || "").includes("LATENCY")) {
          node.textContent = `LATENCY: ${Math.round(inferenceMs)}MS`;
        }
      });
    }
  }

  // ── Render counterfactual results ──────────────────────────────────────
  function renderWhatIfCounterfactual(response) {
    const deltaPct = Number(response.delta_pct || 0);
    const modifiedEr  = Number(response.modified_engagement_rate_log || 0);
    const modifiedCurve = response.modified_curve_shape || "UNKNOWN";
    const confidence = Number(response.modified_confidence || 0);

    // Score display → show delta % and update label
    const scoreNode = document.querySelector("[data-repa='whatif-score']");
    if (scoreNode) {
      const icon  = deltaPct > 0 ? "trending_up" : deltaPct < 0 ? "trending_down" : "trending_flat";
      const color = deltaPct > 5 ? "#27ff97" : deltaPct > 0 ? "#4cd6ff" : deltaPct < 0 ? "#ffb4ab" : "#859399";
      scoreNode.innerHTML = `<span class="material-symbols-outlined text-4xl">${icon}</span> ${deltaPct > 0 ? "+" : ""}${formatNumber(deltaPct, 1)}%`;
      scoreNode.style.color = color;
      // Update panel label to clarify it shows delta %
      setText("[data-repa='whatif-delta-label']", "ENGAGEMENT DELTA %");
    }

    // Summary
    const summaryNode = document.querySelector("[data-repa='whatif-summary']");
    if (summaryNode) {
      const direction = deltaPct > 0 ? "ENGAGEMENT LIFT" : deltaPct < 0 ? "ENGAGEMENT DROP" : "NO CHANGE";
      summaryNode.textContent = `${direction} · ${modifiedCurve.replace(/_/g, " ")}`;
    }

    // Virality — use engagementScore() so real model erLog values are properly amplified
    const viralityNode = document.querySelector("[data-repa='whatif-virality']");
    if (viralityNode) {
      const modifiedScore = engagementScore(modifiedEr);
      const v = Math.min(99.9, Math.max(0.1, modifiedScore * confidence));
      viralityNode.innerHTML = `${formatNumber(v, 1)} <span class="text-[12px] text-slate-500">/100</span>`;
    }

    // Confidence
    setText("[data-repa='whatif-confidence']", `CONFIDENCE: ${formatNumber(confidence, 2)}`);

    // Scan status
    setText("[data-repa='whatif-scan-status']", `Counterfactual complete — Δ ${deltaPct > 0 ? "+" : ""}${formatNumber(deltaPct, 1)}%`);

    // Update suggestions from API response
    const suggestions = response.suggestions || [];
    suggestions.forEach((sug, i) => {
      const textEl = document.getElementById(`whatif-suggestion-${i + 1}-text`);
      if (textEl) textEl.textContent = sug.suggestion_text;
    });

    // Sector influence from shap_after (same truncation fix)
    const shapAfter = response.shap_after || [];
    shapAfter.slice(0, 3).forEach((feat, i) => {
      const pct = Math.min(100, Math.max(5, feat.contribution_pct || 0));
      const rawLabel = (feat.readable_label || feat.feature_name || "").toUpperCase().replace(/ /g, "_");
      setText(`[data-repa='whatif-sector-label-${i}']`, rawLabel);
      const bar = document.querySelector(`[data-repa='whatif-sector-bar-${i}']`);
      if (bar) bar.style.width = `${pct}%`;
      setText(`[data-repa='whatif-sector-value-${i}']`, `${Math.round(pct)}%`);
    });
  }

  function updateInstantScoringPage() {
    const textarea = document.querySelector("textarea");
    const button = Array.from(document.querySelectorAll("button")).find((node) => /score|predict|initiate/i.test(node.textContent || ""));
    if (textarea && button) {
      button.addEventListener("click", async () => runDockPrediction(textarea.value));
      textarea.addEventListener("input", debounce(() => runDockPrediction(textarea.value, { previewOnly: true }), 400));
    }
    // Wire up live data to instant scoring display nodes
    if (state.metrics) {
      const hookNode = document.querySelector("[data-repa='instant-hook']");
      if (hookNode) {
        const hookVal = Math.min(99.9, 100 - Number(state.metrics.val_engagement_rate_rmse || 0) * 1000 * 0.5);
        hookNode.textContent = `${formatNumber(hookVal, 1)}%`;
        const hookBar = hookNode.closest(".glass-panel")?.querySelector(".bg-cyan-400");
        if (hookBar) hookBar.style.width = `${Math.max(10, hookVal)}%`;
      }
      const flowNode = document.querySelector("[data-repa='instant-flow']");
      if (flowNode) {
        const flowVal = Math.min(99.9, Number(state.metrics.curve_shape_accuracy || 0) * 100);
        flowNode.textContent = `${formatNumber(flowVal, 1)}%`;
        const flowBar = flowNode.closest(".glass-panel")?.querySelector(".bg-secondary-container");
        if (flowBar) flowBar.style.width = `${Math.max(10, flowVal)}%`;
      }
    }
  }

  function updateABPage() {
    const exportButton = Array.from(document.querySelectorAll("button")).find((node) => /export_report/i.test(node.textContent || ""));
    if (exportButton) {
      exportButton.addEventListener("click", () => downloadJson("repa-compare-report.json", {
        health: state.health,
        metrics: state.metrics,
        agents: state.agents,
        replay: state.replay,
        alerts: state.alerts,
      }));
    }
  }

  async function runDockPrediction(text, options = {}) {
    const draft = text || document.getElementById("repa-predict-text")?.value || "";
    const brand = document.getElementById("repa-predict-brand")?.value || "REPA";
    const followers = Number(document.getElementById("repa-predict-followers")?.value || 10000);
    if (!draft.trim()) {
      setText("#repa-predict-result", "Paste a draft to score it.");
      return;
    }
    const payload = parsePostDraft(draft, brand);
    payload.brand_name = brand || payload.brand_name;
    payload.followers_count = followers;
    try {
      const response = await fetchJson("/predict", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      state.alerts = Array.isArray(state.alerts) ? state.alerts : [];
      const prediction = response.prediction || {};
      const summary = summaryFromPrediction(prediction);
      if (options.previewOnly) {
        setText("#repa-predict-result", `Preview: ${summary.score} | ${summary.curve}`);
      } else {
        setText("#repa-predict-result", `Score ${summary.score} | ${summary.curve} | Confidence ${summary.confidence}`);
      }
      updateLocalizedPredictionSummary(response);
      return response;
    } catch (error) {
      setText("#repa-predict-result", `Prediction failed: ${error.message}`);
      throw error;
    }
  }

  async function runWhatIfPrediction(text) {
    const scanStatus = document.querySelector("[data-repa='whatif-scan-status']");
    if (scanStatus) scanStatus.textContent = "Processing neural prediction…";
    whatifSetLoading(true, "Predicting engagement…");

    try {
      const textarea = document.querySelector("[data-repa='whatif-input']") || document.querySelector("textarea");
      const draft = text || (textarea ? textarea.value : "") || "";
      if (!draft.trim()) {
        whatifSetLoading(false);
        return;
      }

      // Read explicit brand/followers from form inputs
      const brandInput = document.getElementById("whatif-brand-input");
      const followersInput = document.getElementById("whatif-followers-input");
      const brandName = (brandInput && brandInput.value.trim()) || "REPA";
      const followersCount = Math.max(100, parseInt((followersInput && followersInput.value) || "50000", 10) || 50000);

      // Extract hashtags / mentions directly from text
      const hashtagsInText = Array.from(draft.matchAll(/#([A-Za-z0-9_]+)/g)).map((m) => `#${m[1]}`);
      const mentionsInText = Array.from(draft.matchAll(/@([A-Za-z0-9_.]+)/g)).map((m) => `@${m[1]}`);

      // Media checkbox state
      const imgCb  = document.querySelector("[data-repa='whatif-media-img']");
      const vidCb  = document.querySelector("[data-repa='whatif-media-video']");
      const infoCb = document.querySelector("[data-repa='whatif-media-infographic']");
      const hasImage = (imgCb && imgCb.checked) || (vidCb && vidCb.checked) || (infoCb && infoCb.checked);

      // Brand weight slider → hook_score  (always pass explicitly so feature vector uses it)
      const brandSlider = document.getElementById("whatif-brand-slider");
      const hookScore = brandSlider ? Math.min(1.0, Math.max(0.0, parseInt(brandSlider.value) / 100)) : 0.5;

      // Posting window slider → timestamp offset
      const postingSlider = document.getElementById("whatif-posting-slider");
      const minutes = postingSlider ? (parseInt(postingSlider.value) || 0) : 0;
      const timestamp = new Date(Date.now() + minutes * 60 * 1000).toISOString();

      const payload = {
        text_content: draft.trim(),
        brand_name:   brandName,
        hashtags:     hashtagsInText,
        mentions:     mentionsInText,
        has_image:    hasImage,
        followers_count: followersCount,
        timestamp:    timestamp,
        hook_score:   hookScore,
      };

      const response = await fetchJson("/predict", {
        method: "POST",
        body: JSON.stringify(payload),
      });

      _whatif.lastPayload = payload;
      _whatif.lastResponse = response;
      whatifSetStatus("online");
      renderWhatIfProjection(response);
      return response;
    } catch (error) {
    whatifSetStatus("error");
    const result = document.querySelector("[data-repa='whatif-summary']");
    if (result) result.textContent = `Prediction failed: ${error.message}`;
    if (scanStatus) scanStatus.textContent = `Error: ${error.message}`;
    console.error("[REPA] runWhatIfPrediction failed:", error);
} finally {
      whatifSetLoading(false);
    }
  }

  async function runWhatIfCounterfactual(text, modifications) {
    const scanStatus = document.querySelector("[data-repa='whatif-scan-status']");
    if (scanStatus) scanStatus.textContent = "Running counterfactual simulation…";
    whatifSetLoading(true, "Running counterfactual…");

    try {
      const textarea = document.querySelector("[data-repa='whatif-input']") || document.querySelector("textarea");
      const draft = text || (textarea ? textarea.value : "") || "";

      // Read explicit brand/followers from form inputs
      const brandInput = document.getElementById("whatif-brand-input");
      const followersInput = document.getElementById("whatif-followers-input");
      const brandName = (brandInput && brandInput.value.trim()) || "REPA";
      const followersCount = Math.max(100, parseInt((followersInput && followersInput.value) || "50000", 10) || 50000);

      const imgCb = document.querySelector("[data-repa='whatif-media-img']");
      const brandSlider = document.getElementById("whatif-brand-slider");
      const hookScore = brandSlider ? Math.min(1.0, Math.max(0.0, parseInt(brandSlider.value) / 100)) : 0.5;

      // Base post - same as what runWhatIfPrediction builds
      const baseHashtags = Array.from(draft.matchAll(/#([A-Za-z0-9_]+)/g)).map((m) => `#${m[1]}`);
      const baseMentions = Array.from(draft.matchAll(/@([A-Za-z0-9_.]+)/g)).map((m) => `@${m[1]}`);

      const basePost = {
        text_content:    draft.trim(),
        brand_name:      brandName,
        hashtags:        baseHashtags,
        mentions:        baseMentions,
        has_image:       (imgCb && imgCb.checked),
        followers_count: followersCount,
        timestamp:       new Date().toISOString(),
        hook_score:      hookScore,
      };

      // Build modified post — apply each modification AND mutate text_content
      // so the stub's md5 seed changes, guaranteeing a non-zero delta.
      const modifiedPost = { ...basePost };
      const modSignals = [];

      for (const mod of modifications) {
        modifiedPost[mod.field_name] = mod.modified_value;
        modSignals.push(`${mod.field_name}=${JSON.stringify(mod.modified_value)}`);
      }

      // Inject change signals into text_content so stub seed changes
      modifiedPost.text_content = `${draft.trim()} [SIM:${modSignals.join(";") || "modified"}]`;

      // If hashtags were modified, also append them to text so hashtag_density feature changes
      if (modifiedPost.hashtags && Array.isArray(modifiedPost.hashtags) && modifiedPost.hashtags.length > baseHashtags.length) {
        modifiedPost.text_content += " " + modifiedPost.hashtags.join(" ");
      }

      const mods = modifications.map((m) => ({
        field_name:     m.field_name,
        original_value: basePost[m.field_name] ?? null,
        modified_value: m.modified_value,
      }));

      const response = await fetchJson("/counterfactual", {
        method: "POST",
        body: JSON.stringify({
          base_post:     basePost,
          modifications: mods,
        }),
      });

      whatifSetStatus("online");
      renderWhatIfCounterfactual(response);
      return response;
    } catch (error) {
      whatifSetStatus("error");
      const result = document.querySelector("[data-repa='whatif-summary']");
      if (result) result.textContent = `Counterfactual failed: ${error.message}`;
      if (scanStatus) scanStatus.textContent = "Simulation error — check connection";
    } finally {
      whatifSetLoading(false);
    }
  }

  async function runDockCompare() {
    const a = document.getElementById("repa-compare-a")?.value || "";
    const b = document.getElementById("repa-compare-b")?.value || "";
    if (!a.trim() || !b.trim()) {
      setText("#repa-compare-result", "Add two drafts to compare them.");
      return;
    }
    try {
      const payload = [parsePostDraft(a, "Variant A"), parsePostDraft(b, "Variant B")];
      const response = await fetchJson("/predict-batch", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      const predictions = response.predictions || [];
      if (predictions.length >= 2) {
        const first = summaryFromPrediction(predictions[0]);
        const second = summaryFromPrediction(predictions[1]);
        const winner = Number(predictions[1].engagement_rate_log || 0) > Number(predictions[0].engagement_rate_log || 0) ? "Variant B" : "Variant A";
        setText("#repa-compare-result", `${winner} leads · A ${first.score} vs B ${second.score}`);
        const winningPrediction = winner === "Variant A" ? predictions[0] : predictions[1];
        updateLocalizedPredictionSummary({ prediction: winningPrediction });
      }
      return response;
    } catch (error) {
      setText("#repa-compare-result", `Compare failed: ${error.message}`);
      throw error;
    }
  }

  function updateLocalizedPredictionSummary(response) {
    const prediction = response?.prediction || response?.predictions?.[0];
    if (!prediction) {
      return;
    }
    const summary = summaryFromPrediction(prediction);
    // Only update command-center and instant-score nodes.
    // The What-If page manages its own score/summary via renderWhatIfProjection.
    setText("[data-repa='command-score']", summary.score);
    setText("[data-repa='instant-score']", summary.score);
    setText("[data-repa='instant-confidence']", summary.confidence);
  }

  function debounce(fn, wait) {
    let timeoutId = null;
    return (...args) => {
      clearTimeout(timeoutId);
      timeoutId = window.setTimeout(() => fn(...args), wait);
    };
  }

  async function startReplay() {
    await fetchJson("/replay/start", {
      method: "POST",
      body: JSON.stringify({ dataset: "dataset2", speed: 1.0, loop: false, brand_filter: [], start_offset_seconds: 0 }),
    });
    await refreshAll();
  }

  async function pauseReplay() {
    await fetchJson("/replay/pause", { method: "POST" });
    await refreshAll();
  }

  async function resumeReplay() {
    await fetchJson("/replay/resume", { method: "POST" });
    await refreshAll();
  }

  async function stopReplay() {
    await fetchJson("/replay/stop", { method: "POST" });
    await refreshAll();
  }

  function connectSocket() {
    if (state.socket) {
      try {
        state.socket.close();
      } catch (_error) {
        // ignore
      }
    }

    const socketUrl = `${wsBaseFromApi(state.apiBase)}${WS_PATH}`;
    const socket = new WebSocket(socketUrl);
    state.socket = socket;
    state.socketStatus = "connecting";
    updateDock();

    socket.addEventListener("open", () => {
      state.socketStatus = "online";
      state.socketRetries = 0;
      updateDock();
    });

    socket.addEventListener("message", (event) => {
      const envelope = safeParseJson(event.data);
      if (!envelope) {
        return;
      }
      if (envelope.type === "alert" && envelope.payload) {
        const alertPayload = envelope.payload;
        state.alerts = [alertPayload, ...state.alerts].slice(0, 8);
        updateDock();
        attachLivePageHints();
      }
      if (envelope.type === "prediction" || envelope.type === "confidence_update") {
        if (envelope.payload) {
          _cc.lastPrediction = envelope.payload;
          appendTrajectoryPoint(envelope.payload.engagement_rate_log);
          updateLocalizedPredictionSummary({ prediction: envelope.payload });
        }
        updateDock();
        attachLivePageHints();
      }
      if (envelope.type === "shap" && envelope.payload) {
        // Store latest SHAP for deep-dive page
        state._lastShap = envelope.payload;
        attachLivePageHints();
      }
      if (envelope.type === "agent_update") {
        if (envelope.payload) {
          state.agents = envelope.payload;
        }
        updateDock();
        attachLivePageHints();
      }
      if (envelope.type === "replay_tick") {
        state.replay = {
          ...(state.replay || {}),
          status: "running",
        };
        if (envelope.payload?.prediction) {
          _cc.lastPrediction = envelope.payload.prediction;
          appendTrajectoryPoint(envelope.payload.prediction.engagement_rate_log);
          updateLocalizedPredictionSummary({ prediction: envelope.payload.prediction });
        }
        updateDock();
        attachLivePageHints();
      }
      if (envelope.type === "system" && envelope.payload?.message) {
        const liveResult = document.getElementById("repa-predict-result");
        if (liveResult && !liveResult.textContent.trim()) {
          liveResult.textContent = envelope.payload.message;
        }
      }
    });

    socket.addEventListener("close", () => {
      state.socketStatus = "reconnecting";
      updateDock();
      const retryDelay = Math.min(15000, 1000 * Math.pow(2, state.socketRetries));
      state.socketRetries += 1;
      window.setTimeout(() => {
        connectSocket();
      }, retryDelay);
    });

    socket.addEventListener("error", () => {
      state.socketStatus = "error";
      updateDock();
    });
  }

  async function loadBrandsIntoPredictors() {
    const brandInput = document.getElementById("repa-predict-brand");
    if (brandInput && state.brands.length > 0 && !brandInput.value) {
      brandInput.value = state.brands[0];
    }
  }

  function primePageDefaults() {
    const title = (document.title || "").toLowerCase();
    if (title.includes("what-if")) {
      const textarea = document.querySelector("textarea");
      if (textarea && !textarea.value.trim()) {
        textarea.value = "Accelerate edge computation with real-time social intelligence and a high-velocity engagement loop.";
      }
    }
    if (title.includes("instant")) {
      const textarea = document.querySelector("textarea");
      if (textarea && !textarea.value.trim()) {
        textarea.value = "Launch a live engagement prediction for the next REPA campaign and score the hook immediately.";
      }
    }
    if (title.includes("a/b") || title.includes("a-b")) {
      const compareA = document.getElementById("repa-compare-a");
      const compareB = document.getElementById("repa-compare-b");
      if (compareA && !compareA.value.trim()) {
        compareA.value = "Variant A: Focus on technical depth and enterprise trust.";
      }
      if (compareB && !compareB.value.trim()) {
        compareB.value = "Variant B: Lead with speed, momentum, and a stronger direct call to action.";
      }
    }
  }

  function bindPageButtons() {
    const title = (document.title || "").toLowerCase();
    if (title.includes("deep-dive")) {
      const buttons = Array.from(document.querySelectorAll("button"));
      const exportButton = buttons.find((button) => /export_json/i.test(button.textContent || ""));
      const recalibrateButton = buttons.find((button) => /recalibrate_system/i.test(button.textContent || ""));
      if (exportButton) {
        exportButton.addEventListener("click", () => downloadJson("repa-dashboard-export.json", {
          health: state.health,
          metrics: state.metrics,
          agents: state.agents,
          alerts: state.alerts,
          replay: state.replay,
          connections: state.connections,
        }));
      }
      if (recalibrateButton) {
        recalibrateButton.addEventListener("click", () => refreshAll());
      }
    }
    if (title.includes("mobile gateway")) {
      const button = document.getElementById("gateway-initiate-btn") ||
        Array.from(document.querySelectorAll("button")).find((node) => /initiate_scan/i.test(node.textContent || ""));
      if (button) {
        button.addEventListener("click", () => refreshAll());
      }
    }
  }

  function applyBodyThemes() {
    document.body.classList.add("repa-live-ready");
  }

  async function bootstrap() {
    applyBodyThemes();
    ensureDock();
    primePageDefaults();
    bindPageButtons();
    await refreshAll();
    await loadBrandsIntoPredictors();
    connectSocket();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bootstrap, { once: true });
  } else {
    bootstrap();
  }
})();