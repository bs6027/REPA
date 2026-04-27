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
      followers_count: Math.max(10_000, wordCount * 1200),
      timestamp: new Date().toISOString(),
    };
  }

  function summaryFromPrediction(prediction) {
    const engagement = Number(prediction?.engagement_rate_log || 0);
    const confidence = Number(prediction?.confidence || 0);
    return {
      score: `${formatNumber(engagement, 3)}`,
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
      "right:16px",
      "bottom:16px",
      "z-index:99999",
      "width:min(420px,calc(100vw - 32px))",
      "font-family:Inter,system-ui,sans-serif",
      "color:#e5e2e3",
    ].join(";");

    dock.innerHTML = `
      <button id="repa-live-toggle" style="all:unset;cursor:pointer;display:inline-flex;align-items:center;gap:10px;background:rgba(0,209,255,.12);border:1px solid rgba(0,209,255,.35);backdrop-filter:blur(16px);color:#a4e6ff;border-radius:9999px;padding:10px 14px;font-size:12px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;box-shadow:0 0 24px rgba(0,209,255,.12)">
        <span style="display:inline-block;width:8px;height:8px;border-radius:9999px;background:#00d1ff;box-shadow:0 0 12px #00d1ff"></span>
        REPA Live
      </button>
      <div id="repa-live-panel" hidden style="margin-top:10px;max-height:min(74vh,820px);overflow:auto;background:rgba(10,10,11,.92);border:1px solid rgba(0,209,255,.2);backdrop-filter:blur(20px);border-radius:18px;box-shadow:0 24px 80px rgba(0,0,0,.45);padding:14px">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;margin-bottom:12px">
          <div>
            <div style="font-size:10px;letter-spacing:.18em;color:#00d1ff;text-transform:uppercase">Service Console</div>
            <div id="repa-api-base" style="font-size:12px;color:#bbc9cf;margin-top:4px">Connecting...</div>
          </div>
          <div id="repa-socket-pill" style="font-size:10px;padding:6px 10px;border-radius:9999px;background:rgba(91,255,161,.12);color:#5bffa1;border:1px solid rgba(91,255,161,.2)">offline</div>
        </div>

        <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-bottom:12px">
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
            <textarea id="repa-predict-text" rows="4" placeholder="Paste a post draft to score" style="width:100%;resize:vertical;background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.08);border-radius:12px;padding:10px;color:#e5e2e3;font-size:12px;line-height:1.4;outline:none"></textarea>
            <div style="display:grid;grid-template-columns:1fr 1fr auto;gap:8px;margin-top:8px">
              <input id="repa-predict-brand" placeholder="Brand" style="background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.08);border-radius:12px;padding:9px 10px;color:#e5e2e3;font-size:12px;outline:none" />
              <input id="repa-predict-followers" type="number" min="0" value="10000" placeholder="Followers" style="background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.08);border-radius:12px;padding:9px 10px;color:#e5e2e3;font-size:12px;outline:none" />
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
              <textarea id="repa-compare-a" rows="4" placeholder="Variant A" style="width:100%;resize:vertical;background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.08);border-radius:12px;padding:10px;color:#e5e2e3;font-size:12px;line-height:1.4;outline:none"></textarea>
              <textarea id="repa-compare-b" rows="4" placeholder="Variant B" style="width:100%;resize:vertical;background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.08);border-radius:12px;padding:10px;color:#e5e2e3;font-size:12px;line-height:1.4;outline:none"></textarea>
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
    } else if (title.includes("a/b") || title.includes("a-b")) {
      updateABPage();
    } else if (title.includes("instant")) {
      updateInstantScoringPage();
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
    // ── Metrics panel ────────────────────────────────────────────────────
    if (state.metrics) {
      const rmse      = Number(state.metrics.val_engagement_rate_rmse || 0);
      const curveAcc  = Number(state.metrics.curve_shape_accuracy || 0);
      const inference = Number(state.metrics.inference_time_ms || 0);
      const score     = Math.max(0, Math.min(99.9, 100 - rmse * 1000));

      const scoreNode = document.querySelector("[data-repa='command-score']");
      if (scoreNode) scoreNode.textContent = `${formatNumber(score, 1)}%`;

      const confNode = document.querySelector("[data-repa='command-confidence']");
      if (confNode) confNode.textContent = `±${formatNumber(Math.max(0.1, (1 - curveAcc) * 100), 1)}% CONFIDENCE`;

      // Animate gauge ring
      const ring = document.querySelector("circle.text-\\[\\#00D1FF\\][stroke-dasharray]");
      if (ring) {
        const circumference = 816;
        const offset = circumference - (circumference * score / 100);
        ring.setAttribute("stroke-dashoffset", String(Math.max(0, offset)));
      }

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

      // Primary score gauge
      const scoreVal = Math.min(99.9, Math.max(0, erLog * 30));
      const scoreNode = document.querySelector("[data-repa='command-score']");
      if (scoreNode) scoreNode.textContent = `${formatNumber(scoreVal, 1)}%`;

      const ring = document.querySelector("circle.text-\\[\\#00D1FF\\][stroke-dasharray]");
      if (ring) {
        const circumference = 816;
        ring.setAttribute("stroke-dashoffset", String(Math.max(0, circumference - (circumference * scoreVal / 100))));
      }

      setText("[data-repa='cmd-er-log']",    formatNumber(erLog, 4));
      setText("[data-repa='cmd-curve']",      pred.curve_shape || "UNKNOWN");
      setText("[data-repa='cmd-conf']",       formatPercent(Number(pred.confidence || 0), 1));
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
    }
    // Active devices from connections
    if (state.connections) {
      setText("#gw-devices", String(state.connections.count || 0).padStart(2, "0"));
    }
    // Live Ingest Feed from recent alerts
    const feedContainer = document.querySelector(".terminal-scroll .space-y-4");
    if (feedContainer && state.alerts && state.alerts.length > 0) {
      const liveItems = state.alerts.slice(0, 3).map((alert) => `
        <div class="flex items-center gap-6 p-4 bg-white/5 border border-white/5 rounded hover:bg-white/[0.08] transition-colors group">
          <div class="w-12 h-12 bg-zinc-800 flex items-center justify-center rounded border border-white/10 shrink-0">
            <span class="material-symbols-outlined text-primary">notifications_active</span>
          </div>
          <div class="flex-1 min-w-0">
            <div class="flex justify-between items-start mb-1">
              <h4 class="font-mono text-xs text-on-surface truncate">${escapeHtml((alert.alert_type || alert.type || "ALERT").toUpperCase())}_${escapeHtml(alert.brand_name || "REPA")}</h4>
              <span class="font-mono text-[10px] text-zinc-500">LIVE</span>
            </div>
            <div class="flex items-center gap-3">
              <span class="font-mono text-[10px] px-2 py-0.5 bg-secondary-fixed/10 text-secondary-fixed rounded">SYNCED</span>
              <span class="font-mono text-[10px] text-zinc-500">${escapeHtml(alert.message || alert.detail || "").substring(0, 48)}</span>
            </div>
          </div>
        </div>
      `).join("");
      // Prepend live items before the pulsing INGESTING item
      const ingestingItem = feedContainer.querySelector(".animate-pulse");
      if (ingestingItem) {
        ingestingItem.insertAdjacentHTML("beforebegin", liveItems);
      }
    }
  }

  function updateSignalIntelPage() {
    if (!state.agents) return;

    const agentMap = new Map((state.agents.agents || []).map((a) => [String(a.name || "").toLowerCase(), a]));
    const orderedKeys = ["pre_publish", "velocity", "platform", "style"];
    const cards = document.querySelectorAll("main .grid > div.relative");

    orderedKeys.forEach((key, i) => {
      const agent = agentMap.get(key);
      const card = cards[i];
      if (!agent || !card) return;

      // Health score (the big percentage number)
      const scoreNode = card.querySelector("span.text-display-lg, span.font-data-point");
      if (scoreNode) {
        scoreNode.textContent = `${formatNumber(Number(agent.weight || 0) * 100, 0)}%`;
      }

      // Status text (e.g. "Status: Scoring Phase")
      const statusLabel = card.querySelector("p.text-label-caps");
      if (statusLabel) {
        const statusText = agent.running ? "ACTIVE" : "IDLE";
        const signal = agent.last_signal ? ` — ${agent.last_signal}` : "";
        statusLabel.textContent = `Status: ${statusText}${signal}`;
      }
    });

    // Update Bayesian blending info in the AI Predictive Engine section
    const aiSection = document.querySelector("main .mt-12");
    if (aiSection) {
      const forecastNode = aiSection.querySelector("p.text-data-point");
      if (forecastNode && state.agents) {
        const timeSince = Number(state.agents.time_since_post_minutes || 0);
        forecastNode.textContent = timeSince > 0
          ? `T+${formatNumber(timeSince, 0)}min — β=${formatPercent(state.agents.beta, 0)} γ=${formatPercent(state.agents.gamma, 0)}`
          : "Pre-publish mode — α=100%";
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

  function updateWhatIfPage() {
    const textarea = document.querySelector("textarea");
    const buttons = Array.from(document.querySelectorAll("button"));
    if (textarea) {
      textarea.addEventListener("input", debounce(async () => {
        await runWhatIfPrediction(textarea.value);
      }, 450));
    }
    buttons.forEach((button) => {
      const label = (button.textContent || "").trim().toUpperCase();
      if (label === "RE-SYNC") {
        button.addEventListener("click", async () => runWhatIfPrediction(textarea ? textarea.value : ""));
      }
      if (label === "APPLY_PATCH") {
        button.addEventListener("click", async () => runWhatIfCounterfactual(textarea ? textarea.value : "", [{ field_name: "hook_score", modified_value: 0.85 }]));
      }
      if (label === "RESCHEDULE") {
        button.addEventListener("click", async () => runWhatIfCounterfactual(textarea ? textarea.value : "", [{ field_name: "timestamp", modified_value: new Date(Date.now() + 2 * 60 * 60 * 1000).toISOString() }]));
      }
      if (label === "APPEND_TAGS") {
        button.addEventListener("click", async () => runWhatIfCounterfactual(textarea ? textarea.value : "", [{ field_name: "hashtags", modified_value: ["#repa", "#growth", "#launch"] }]));
      }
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
    const result = document.querySelector("[data-repa='whatif-summary']");
    try {
      const response = await runDockPrediction(text || document.querySelector("textarea")?.value || "", { previewOnly: true });
      if (result && response?.prediction) {
        const summary = summaryFromPrediction(response.prediction);
        result.textContent = `Lift ${summary.score} · ${summary.curve} · ${summary.confidence}`;
      }
      return response;
    } catch (error) {
      if (result) {
        result.textContent = `Prediction failed: ${error.message}`;
      }
      throw error;
    }
  }

  async function runWhatIfCounterfactual(text, modifications) {
    const result = document.querySelector("[data-repa='whatif-summary']");
    try {
      const basePost = parsePostDraft(text || document.querySelector("textarea")?.value || "", "REPA");
      const response = await fetchJson("/counterfactual", {
        method: "POST",
        body: JSON.stringify({
          base_post: basePost,
          modifications,
        }),
      });
      if (result) {
        result.textContent = `Delta ${formatNumber(Number(response.delta_pct || 0), 1)}% · ${response.modified_curve_shape || "UNKNOWN"}`;
      }
      return response;
    } catch (error) {
      if (result) {
        result.textContent = `Counterfactual failed: ${error.message}`;
      }
      throw error;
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
    const targetSelectors = [
      "[data-repa='command-score']",
      "[data-repa='instant-score']",
      "[data-repa='whatif-score']",
    ];
    targetSelectors.forEach((selector) => setText(selector, summary.score));
    setText("[data-repa='instant-confidence']", summary.confidence);
    setText("[data-repa='whatif-summary']", `${summary.score} · ${summary.curve}`);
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