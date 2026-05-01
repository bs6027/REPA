"""
Replaces the <script>...</script> block in deep-dive.html
with corrected backend-connected JavaScript.
"""

import re, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
html_file = ROOT / "frontend" / "deep-dive.html"

content = html_file.read_text(encoding="utf-8")

new_script = """\
<script>
const API_BASE = 'http://localhost:8000';

let currentPrediction = null;
let modelMetrics = null;
let featureImportance = null;

// ── Fetch helper ──────────────────────────────────────────────────────────────
async function fetchAPI(endpoint, options) {
  options = options || {};
  const startTime = Date.now();
  try {
    const response = await fetch(API_BASE + endpoint, Object.assign({}, options, {
      headers: Object.assign({ 'Content-Type': 'application/json' }, options.headers || {}),
    }));
    if (!response.ok) {
      throw new Error('API ' + response.status + ': ' + response.statusText);
    }
    const data = await response.json();
    document.getElementById('latency-ms').textContent = Date.now() - startTime;
    return data;
  } catch (err) {
    console.error('fetchAPI error:', err);
    document.getElementById('system-status').textContent = 'CONNECTION_FAILED';
    document.getElementById('agent-health').textContent  = 'ERROR';
    throw err;
  }
}

// ── Init ──────────────────────────────────────────────────────────────────────
async function init() {
  try {
    // 1. Health
    const health = await fetchAPI('/health');
    document.getElementById('system-status').textContent =
      health.status === 'ok' ? 'SYSTEM_READY' : 'DEGRADED';
    document.getElementById('agent-health').textContent =
      health.model_loaded ? 'OPTIMAL' : 'WAITING';

    // 2. Side-load model info (optional)
    modelMetrics      = await fetchAPI('/model/metrics').catch(function() { return null; });
    featureImportance = await fetchAPI('/model/feature-importance').catch(function() { return null; });

    // 3. Run a real prediction
    //    API returns: { post, prediction, shap, inference_ms }
    const examplePost = {
      text_content: 'Just launched our new AI engagement prediction system! Machine learning unlocks social media patterns.',
      brand_name: 'Nike',
      hashtags: ['AI', 'MachineLearning', 'Innovation'],
      mentions: [],
      has_image: true,
      followers_count: 125000,
      timestamp: new Date().toISOString(),
    };

    const apiResponse = await fetchAPI('/predict', {
      method: 'POST',
      body: JSON.stringify(examplePost),
    });
    console.log('Deep-Dive /predict response:', apiResponse);

    // Destructure sub-objects
    const postOut    = apiResponse.post       || {};
    const prediction = apiResponse.prediction || {};
    const shap       = apiResponse.shap       || {};
    currentPrediction = { post: postOut, prediction: prediction, shap: shap };

    // 4. Update header
    const postId  = postOut.id ? '#' + String(postOut.id).padStart(4, '0') : '#DEMO-001';
    const confRaw = typeof prediction.confidence === 'number' ? prediction.confidence : null;
    const confPct = confRaw !== null ? (confRaw * 100).toFixed(1) : '--';

    const headerP = document.querySelector('p.font-mono');
    if (headerP) {
      headerP.innerHTML =
        'INSTANCE_ID: <span class="text-primary-container">' + postId + '</span>' +
        ' // MODEL_CONFIDENCE: <span class="text-secondary-fixed" data-repa="deep-confidence">' + confPct + '%</span>';
    }

    // 5. Populate SHAP panels
    //    shap.top_features: [{ rank, feature_name, contribution, direction,
    //                          contribution_pct, current_value, readable_label }]
    const topFeatures = shap.top_features || [];
    if (topFeatures.length > 0) {
      populateSHAPWaterfall(topFeatures, shap.base_value || 0.0, prediction);
      populateFeatureTable(topFeatures);
    } else {
      console.warn('No shap.top_features returned — static demo values retained.');
    }

  } catch (err) {
    console.error('Deep-Dive init failed:', err);
    showErrorState();
  }
}

// ── SHAP Waterfall ────────────────────────────────────────────────────────────
function populateSHAPWaterfall(topFeatures, baseValue, prediction) {
  const container = document.querySelector('.space-y-4.font-data-point');
  if (!container) return;

  const features  = topFeatures.slice(0, 6);
  const finalVal  = typeof prediction.engagement_rate_log === 'number'
    ? prediction.engagement_rate_log.toFixed(4) : 'N/A';
  const maxAbs = Math.max.apply(null, features.map(function(f) {
    return Math.abs(f.contribution || 0);
  }).concat([0.001]));

  let cursor = 25; // baseline x-position (%)

  // Base value row
  let html =
    '<div class="flex items-center gap-4">' +
      '<div class="w-32 text-right text-xs text-outline">BASE_VALUE</div>' +
      '<div class="flex-1 h-8 flex items-center">' +
        '<div class="w-1/4 h-1 bg-outline/20"></div>' +
        '<div class="px-2 py-1 bg-surface-container-highest border border-outline/30 text-[10px]">E[f(X)] = ' +
          parseFloat(baseValue).toFixed(4) +
        '</div>' +
      '</div>' +
    '</div>';

  // Feature rows
  features.forEach(function(feat) {
    const contrib   = feat.contribution || 0;
    const isPos     = feat.direction === 'positive' || contrib >= 0;
    const barPct    = Math.min((Math.abs(contrib) / maxAbs) * 38, 38);
    const label     = feat.readable_label || feat.feature_name || 'Unknown';
    const sign      = isPos ? '+' : '';
    const colorBar  = isPos
      ? 'bg-secondary-fixed/20 border-r border-secondary-fixed'
      : 'bg-error/20 border-l border-error';
    const colorText = isPos ? 'text-secondary-fixed' : 'text-error';
    const leftPct   = isPos ? cursor : (cursor - barPct);

    html +=
      '<div class="flex items-center gap-4">' +
        '<div class="w-32 text-right text-sm">' + label + '</div>' +
        '<div class="flex-1 h-8 flex items-center relative">' +
          '<div class="absolute h-full ' + colorBar + '" style="left:' +
            leftPct.toFixed(1) + '%;width:' + barPct.toFixed(1) + '%">' +
            '<div class="h-full w-full shimmer-bg opacity-50"></div>' +
          '</div>' +
          '<div class="absolute ' + colorText + ' text-sm" style="left:' +
            (leftPct + barPct + 1).toFixed(1) + '%">' +
            sign + contrib.toFixed(4) +
          '</div>' +
        '</div>' +
      '</div>';

    cursor = isPos ? (cursor + barPct) : (cursor - barPct);
  });

  // Total prediction row
  const finalBarPct = Math.min(Math.max(cursor, 10), 90);
  html +=
    '<div class="pt-4 mt-4 border-t border-primary-container/10 flex items-center gap-4">' +
      '<div class="w-32 text-right text-xs text-primary font-bold">TOTAL_PRED</div>' +
      '<div class="flex-1 h-12 flex items-center relative">' +
        '<div class="absolute left-0 h-2 bg-primary-container glow-cyan" style="width:' +
          finalBarPct.toFixed(1) + '%"></div>' +
        '<div class="absolute top-[-20px] font-bold text-primary-container text-lg" style="left:' +
          Math.max(finalBarPct - 14, 0).toFixed(1) + '%">' +
          'f(x) = ' + finalVal +
        '</div>' +
      '</div>' +
    '</div>';

  container.innerHTML = html;
}

// ── Feature Table ─────────────────────────────────────────────────────────────
function populateFeatureTable(topFeatures) {
  const tbody = document.querySelector('table tbody');
  if (!tbody) return;
  const features = topFeatures.slice(0, 6);
  if (features.length === 0) return;

  // Update column headers to match real data
  const theadRow = document.querySelector('table thead tr');
  if (theadRow) {
    theadRow.innerHTML =
      '<th class="px-6 py-4">Feature Name</th>' +
      '<th class="px-6 py-4">Current Value</th>' +
      '<th class="px-6 py-4">SHAP Contribution</th>' +
      '<th class="px-6 py-4">Impact %</th>' +
      '<th class="px-6 py-4">Status</th>';
  }

  tbody.innerHTML = '';
  features.forEach(function(feat) {
    const val      = typeof feat.current_value === 'number' ? feat.current_value.toFixed(4) : '--';
    const contrib  = feat.contribution || 0;
    const isPos    = feat.direction === 'positive' || contrib >= 0;
    const isActive = Math.abs(contrib) > 0.0005;
    const pct      = feat.contribution_pct != null ? feat.contribution_pct.toFixed(1) + '%' : '--';
    const contribCls = isPos ? 'text-secondary-fixed' : 'text-error';
    const statusCls  = isActive
      ? 'bg-secondary-container/10 text-secondary-container'
      : 'bg-outline/10 text-outline';
    const sign = isPos ? '+' : '';

    const row = document.createElement('tr');
    row.className = 'hover:bg-primary-container/5 transition-colors';
    row.innerHTML =
      '<td class="px-6 py-4 text-on-surface font-medium">' + (feat.feature_name || '--') + '</td>' +
      '<td class="px-6 py-4 text-slate-400">' + val + '</td>' +
      '<td class="px-6 py-4 ' + contribCls + '">' + sign + contrib.toFixed(4) + '</td>' +
      '<td class="px-6 py-4 text-slate-400">' + pct + '</td>' +
      '<td class="px-6 py-4"><span class="px-2 py-0.5 rounded-full ' + statusCls + ' text-[10px]">' +
        (isActive ? 'ACTIVE' : 'PRUNED') + '</span></td>';
    tbody.appendChild(row);
  });
}

// ── Error Banner ──────────────────────────────────────────────────────────────
function showErrorState() {
  document.getElementById('system-status').textContent = 'CONNECTION_FAILED';
  document.getElementById('agent-health').textContent  = 'ERROR';
  const main = document.querySelector('main');
  if (main) {
    const banner = document.createElement('div');
    banner.className = 'bg-error/10 border border-error text-error p-4 rounded-lg m-6';
    banner.innerHTML =
      '<strong>Connection Failed:</strong> Cannot reach ' + API_BASE + '/health<br>' +
      'Ensure the backend is running: <code>python api/main.py</code>';
    main.insertBefore(banner, main.firstChild);
  }
}

document.addEventListener('DOMContentLoaded', init);
</script>"""

# Replace the last <script>...</script> block (before </body>)
new_content = re.sub(
    r'<script>[\s\S]*?</script>(?=\s*</body>)',
    new_script,
    content,
    flags=re.DOTALL,
)

if new_content == content:
    print("ERROR: pattern not found — no replacement made", file=sys.stderr)
    sys.exit(1)

html_file.write_text(new_content, encoding="utf-8")
print(f"Done. Wrote {len(new_content)} chars to {html_file}")
