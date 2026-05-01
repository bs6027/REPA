// topology_app.js — Dataset Topology Interactive Visualization
document.addEventListener('DOMContentLoaded', function() {

var GROUPS = {
  content:    {label:'Content',    color:'#00c8ff'},
  engagement: {label:'Engagement', color:'#f59e0b'},
  temporal:   {label:'Temporal',   color:'#a78bfa'},
  account:    {label:'Account',    color:'#4ade80'},
  quality:    {label:'Quality',    color:'#f87171'},
  target:     {label:'Target/ID',  color:'#fb923c'},
  other:      {label:'Other',      color:'#94a3b8'}
};

var API_BASE = window.location.origin;
var topoData = null;
var showStrength = false;

// --- Tabs ---
document.querySelectorAll('.tab').forEach(function(t) {
  t.onclick = function() {
    document.querySelectorAll('.tab').forEach(function(x){x.classList.remove('active')});
    document.querySelectorAll('.tab-content').forEach(function(x){x.classList.remove('active')});
    t.classList.add('active');
    document.getElementById('tab-' + t.dataset.tab).classList.add('active');
  };
});

// --- Legend ---
var legendEl = document.getElementById('legend');
Object.keys(GROUPS).forEach(function(k) {
  if (k === 'other') return;
  var g = GROUPS[k];
  var d = document.createElement('div'); d.className = 'legend-item';
  d.innerHTML = '<div class="ldot" style="background:'+g.color+'"></div><span>'+g.label+'</span>';
  legendEl.appendChild(d);
});

// --- Load data ---
fetch(API_BASE + '/dataset/topology?corr_threshold=0.12&sample_rows=80')
  .then(function(r){return r.json()})
  .then(function(data){
    topoData = data;
    buildStats(data);
    buildGraph(data);
    buildSchema(data);
    buildCorrelations(data);
    buildRows(data);
    buildFilters(data);
    document.getElementById('hsub').textContent =
      data.total_rows.toLocaleString() + ' rows × ' + data.total_columns + ' features — Real Correlation Graph (|r| ≥ 0.12)';
  })
  .catch(function(err){
    console.error('Topology fetch failed:', err);
    document.getElementById('hsub').textContent = 'Failed to load — using static topology';
    buildStaticFallback();
  });

function buildStats(data) {
  var sg = document.getElementById('stats-grid');
  sg.innerHTML = '';
  var items = [
    {v: data.total_columns, l:'Columns'},
    {v: data.brands.length, l:'Brands'},
    {v: fmt(data.total_rows), l:'Rows'},
    {v: data.correlations.length, l:'Edges'}
  ];
  items.forEach(function(it) {
    var d = document.createElement('div'); d.className = 'sbox fade-in';
    d.innerHTML = '<div class="sval">'+it.v+'</div><div class="slbl">'+it.l+'</div>';
    sg.appendChild(d);
  });
}

function buildSchema(data) {
  var el = document.getElementById('tab-schema');
  el.innerHTML = '';
  var byGroup = {};
  data.columns.forEach(function(c) {
    var g = c.group || 'other';
    if (!byGroup[g]) byGroup[g] = [];
    byGroup[g].push(c);
  });
  Object.keys(GROUPS).forEach(function(gk) {
    var cols = byGroup[gk];
    if (!cols || !cols.length) return;
    var gv = GROUPS[gk];
    var card = document.createElement('div'); card.className = 'fc-card fade-in';
    var html = '<div class="fc-title" style="color:'+gv.color+'">'+gv.label+' ('+cols.length+')</div>';
    cols.forEach(function(c) {
      var st = data.stats[c.name] || {};
      var detail = '';
      if (st.mean !== undefined) detail = 'μ='+fmtN(st.mean)+' σ='+fmtN(st.std);
      else detail = st.unique + ' unique';
      html += '<div class="fc-row"><span class="fc-name">'+c.name+'</span><span class="fc-val" style="color:'+gv.color+'55">'+c.dtype+' <span style="color:#64748b;font-weight:400;font-size:8px">'+detail+'</span></span></div>';
    });
    card.innerHTML = html;
    el.appendChild(card);
  });
}

function buildCorrelations(data) {
  var el = document.getElementById('tab-corr');
  el.innerHTML = '<div class="ptitle" style="margin-bottom:8px">Top Feature Correlations</div>';
  var top = data.correlations.slice(0, 40);
  top.forEach(function(c) {
    var card = document.createElement('div'); card.className = 'fc-card fade-in';
    card.style.padding = '7px 10px';
    var pct = Math.round(c.abs_correlation * 100);
    var clr = c.direction === 'positive' ? '#4ade80' : '#f87171';
    var barW = Math.round(c.abs_correlation * 100);
    card.innerHTML =
      '<div style="display:flex;justify-content:space-between;align-items:center">'
      +'<span class="fc-name" style="flex:1">'+c.source+' → '+c.target+'</span>'
      +'<span style="font-size:10px;font-weight:700;color:'+clr+'">'+c.correlation+'</span>'
      +'</div>'
      +'<div style="margin-top:4px;height:3px;background:rgba(255,255,255,.05);border-radius:2px">'
      +'<div style="width:'+barW+'%;height:100%;background:'+clr+';border-radius:2px;transition:width .5s"></div>'
      +'</div>';
    el.appendChild(card);
  });
}

function buildRows(data) {
  var el = document.getElementById('tab-rows');
  el.innerHTML = '<div class="ptitle" style="margin-bottom:8px">Sample Rows ('+data.sample.length+')</div>';
  data.sample.forEach(function(row, idx) {
    var card = document.createElement('div'); card.className = 'row-card fade-in';
    var eng = row.engagement || 0;
    var er = row.engagement_rate || 0;
    card.innerHTML =
      '<div class="row-brand">'+(row.brand||'—')+' <span style="font-weight:400;color:#64748b;font-size:9px">#'+idx+'</span></div>'
      +'<div class="row-meta">Eng: '+fmt(eng)+' | Rate: '+(er*100).toFixed(4)+'% | Likes: '+fmt(row.likes||0)+' | Views: '+fmt(row.views||0)+'</div>';
    card.onclick = function() {
      document.querySelectorAll('.row-card').forEach(function(c){c.classList.remove('selected')});
      card.classList.add('selected');
      highlightRow(row);
    };
    el.appendChild(card);
  });
}

function highlightRow(row) {
  var ip = document.getElementById('info-panel');
  var html = '<div style="font-size:11px;font-weight:700;color:#00c8ff;margin-bottom:6px">Row: '+(row.brand||'—')+'</div>';
  var numericKeys = Object.keys(row).filter(function(k) {
    return typeof row[k] === 'number' && k !== 'web_scraper_order';
  });
  numericKeys.slice(0, 12).forEach(function(k) {
    var v = row[k];
    html += '<div style="display:flex;justify-content:space-between;font-size:9px;padding:2px 0;border-bottom:1px solid rgba(255,255,255,.03)">'
      +'<span style="color:#94a3b8">'+k+'</span>'
      +'<span style="color:#e2e8f0;font-weight:600">'+fmtN(v)+'</span></div>';
  });
  ip.innerHTML = html;
}

function buildFilters(data) {
  var el = document.getElementById('fbtns');
  el.innerHTML = '';
  var keys = ['all'].concat(Object.keys(GROUPS).filter(function(k){return k!=='other'}));
  keys.forEach(function(key) {
    var lbl = key === 'all' ? 'Show All' : GROUPS[key].label;
    var btn = document.createElement('button');
    btn.className = 'fbtn' + (key === 'all' ? ' active' : '');
    btn.textContent = lbl;
    btn.onclick = function() {
      document.querySelectorAll('.fbtn').forEach(function(b){b.classList.remove('active')});
      btn.classList.add('active');
      applyFilter(key);
    };
    el.appendChild(btn);
  });
}

// --- D3 Graph ---
var sim, nodeSel, linkSel, labelSel, allNodes, allLinks;

function buildGraph(data) {
  allNodes = data.columns.map(function(c) {
    var st = data.stats[c.name] || {};
    var connCount = data.correlations.filter(function(e){return e.source===c.name||e.target===c.name}).length;
    return {id:c.name, grp:c.group||'other', dtype:c.dtype, kind:'col',
            connCount:connCount, stats:st, desc: st.dtype==='numeric' ? 'μ='+fmtN(st.mean||0) : st.unique+' unique'};
  });

  allLinks = data.correlations.map(function(c) {
    return {source:c.source, target:c.target, corr:c.correlation, abs:c.abs_correlation, dir:c.direction};
  });

  var idSet = {};
  allNodes.forEach(function(n){idSet[n.id]=true});
  allLinks = allLinks.filter(function(l){return idSet[l.source] && idSet[l.target]});

  var centerEl = document.getElementById('center');
  var W = centerEl.clientWidth, H = centerEl.clientHeight;

  var svg = d3.select('#canvas').attr('width',W).attr('height',H);
  svg.selectAll('*').remove();

  var g = svg.append('g');
  svg.call(d3.zoom().scaleExtent([0.1,5]).on('zoom',function(e){g.attr('transform',e.transform)}));

  var defs = svg.append('defs');
  var filt = defs.append('filter').attr('id','glow').attr('x','-50%').attr('y','-50%').attr('width','200%').attr('height','200%');
  filt.append('feGaussianBlur').attr('in','SourceGraphic').attr('stdDeviation','5').attr('result','blur');
  var mer = filt.append('feMerge');
  mer.append('feMergeNode').attr('in','blur');
  mer.append('feMergeNode').attr('in','SourceGraphic');

  linkSel = g.append('g').selectAll('line').data(allLinks).join('line')
    .attr('stroke', function(d){return d.dir==='positive'?'rgba(74,222,128,0.25)':'rgba(248,113,113,0.25)'})
    .attr('stroke-width', function(d){return 0.5 + d.abs * 3})
    .attr('opacity', 0.6);

  nodeSel = g.append('g').selectAll('circle').data(allNodes).join('circle')
    .attr('r', nodeR)
    .attr('fill', function(d){return nColor(d)+(d.connCount>4?'cc':'55')})
    .attr('stroke', function(d){return nColor(d)})
    .attr('stroke-width', function(d){return d.connCount>4?2.5:1.2})
    .attr('filter', function(d){return d.connCount>5?'url(#glow)':'none'})
    .style('cursor','pointer');

  labelSel = g.append('g').selectAll('text').data(allNodes).join('text')
    .attr('text-anchor','middle')
    .attr('fill', function(d){return nColor(d)})
    .attr('font-size', function(d){return d.connCount>4?9:7})
    .attr('font-family','Inter,sans-serif')
    .attr('font-weight', function(d){return d.connCount>4?700:400})
    .attr('pointer-events','none')
    .text(function(d){return d.id.length>15?d.id.slice(0,13)+'…':d.id});

  sim = d3.forceSimulation(allNodes)
    .force('link', d3.forceLink(allLinks).id(function(d){return d.id}).distance(function(d){return 120-d.abs*60}).strength(function(d){return 0.1+d.abs*0.4}))
    .force('charge', d3.forceManyBody().strength(-180))
    .force('center', d3.forceCenter(W/2, H/2))
    .force('collide', d3.forceCollide(function(d){return nodeR(d)+12}))
    .on('tick', function() {
      linkSel.attr('x1',function(d){return d.source.x}).attr('y1',function(d){return d.source.y})
             .attr('x2',function(d){return d.target.x}).attr('y2',function(d){return d.target.y});
      nodeSel.attr('cx',function(d){return d.x}).attr('cy',function(d){return d.y});
      labelSel.attr('x',function(d){return d.x}).attr('y',function(d){return d.y+nodeR(d)+11});
    });

  nodeSel.call(d3.drag()
    .on('start',function(e,d){if(!e.active)sim.alphaTarget(.3).restart();d.fx=d.x;d.fy=d.y})
    .on('drag',function(e,d){d.fx=e.x;d.fy=e.y})
    .on('end',function(e,d){if(!e.active)sim.alphaTarget(0);d.fx=null;d.fy=null})
  );

  // Hover
  var tt = document.getElementById('tt');
  nodeSel.on('mouseover', function(event, d) {
    var conn = new Set([d.id]);
    allLinks.forEach(function(l){
      var si=l.source.id||l.source, ti=l.target.id||l.target;
      if(si===d.id)conn.add(ti);
      if(ti===d.id)conn.add(si);
    });
    nodeSel.attr('opacity',function(n){return conn.has(n.id)?1:0.08});
    linkSel.attr('opacity',function(l){
      var si=l.source.id||l.source, ti=l.target.id||l.target;
      return (si===d.id||ti===d.id)?1:0.03;
    }).attr('stroke-width',function(l){
      var si=l.source.id||l.source, ti=l.target.id||l.target;
      return (si===d.id||ti===d.id)?(1+l.abs*5):(0.5+l.abs*3);
    });

    var connEdges = allLinks.filter(function(l){return(l.source.id||l.source)===d.id||(l.target.id||l.target)===d.id});
    var gr = GROUPS[d.grp]||{label:d.grp,color:'#888'};
    var st = d.stats||{};
    var statsHtml = '';
    if(st.mean!==undefined) statsHtml =
      '<div class="ttr"><span>Mean</span><span>'+fmtN(st.mean)+'</span></div>'
      +'<div class="ttr"><span>Std</span><span>'+fmtN(st.std)+'</span></div>'
      +'<div class="ttr"><span>Range</span><span>'+fmtN(st.min)+' – '+fmtN(st.max)+'</span></div>';
    else statsHtml = '<div class="ttr"><span>Unique</span><span>'+st.unique+'</span></div>';

    tt.innerHTML = '<div class="ttn">'+d.id+'</div><div class="ttg">'+gr.label+' • '+d.dtype+'</div>'
      +statsHtml
      +'<div class="ttr"><span>Connections</span><span>'+connEdges.length+'</span></div>';
    if(connEdges.length>0) {
      tt.innerHTML += '<div style="margin-top:6px;font-size:8px;color:#64748b">Top correlations:</div>';
      connEdges.sort(function(a,b){return b.abs-a.abs}).slice(0,5).forEach(function(e){
        var other = (e.source.id||e.source)===d.id?(e.target.id||e.target):(e.source.id||e.source);
        var clr = e.dir==='positive'?'#4ade80':'#f87171';
        tt.innerHTML += '<div style="font-size:9px;color:'+clr+';margin:1px 0">'+other+': '+e.corr+'</div>';
      });
    }
    tt.style.opacity = 1;
    var rect = document.getElementById('center').getBoundingClientRect();
    tt.style.left = Math.min(event.clientX-rect.left+14, rect.width-270)+'px';
    tt.style.top = (event.clientY-rect.top-14)+'px';

    // Info panel
    var ip = document.getElementById('info-panel');
    ip.innerHTML = '<div style="font-size:12px;font-weight:700;color:'+gr.color+';margin-bottom:4px">'+d.id+'</div>'
      +'<div style="font-size:9px;color:#64748b;margin-bottom:6px">'+gr.label+' • '+d.dtype+'</div>'
      +statsHtml.replace(/class="ttr"/g, 'style="display:flex;justify-content:space-between;font-size:10px;color:#94a3b8;padding:2px 0"')
      +'<div style="font-size:9px;color:#475569;margin-top:6px">'+connEdges.length+' correlation edges</div>';
  });

  nodeSel.on('mouseout', function() {
    nodeSel.attr('opacity',1);
    linkSel.attr('opacity',0.6).attr('stroke-width',function(d){return 0.5+d.abs*3});
    tt.style.opacity = 0;
  });

  // Controls
  var pulseInt = null;
  document.getElementById('btnReset').onclick = function() {
    allNodes.forEach(function(d){d.fx=null;d.fy=null});
    sim.alpha(.6).restart();
  };
  document.getElementById('btnPulse').onclick = function() {
    var on = this.classList.toggle('on');
    if(on){
      var t=0;
      pulseInt=setInterval(function(){
        t+=0.04;
        nodeSel.attr('r',function(d){return nodeR(d)*(1+0.15*Math.sin(t+allNodes.indexOf(d)*0.3))});
      },40);
    } else {
      clearInterval(pulseInt);
      nodeSel.attr('r',nodeR);
    }
  };
  var clustered = false;
  document.getElementById('btnCluster').onclick = function() {
    clustered=!clustered;
    this.classList.toggle('on',clustered);
    var gkeys=Object.keys(GROUPS);
    var ang=(2*Math.PI)/gkeys.length;
    var R=Math.min(W,H)*0.28;
    if(clustered){
      allNodes.forEach(function(d){
        var gi=gkeys.indexOf(d.grp); if(gi<0)gi=0;
        d.fx=W/2+R*Math.cos(ang*gi)+(Math.random()-.5)*60;
        d.fy=H/2+R*Math.sin(ang*gi)+(Math.random()-.5)*60;
      });
    } else {
      allNodes.forEach(function(d){d.fx=null;d.fy=null});
    }
    sim.alpha(.5).restart();
  };
  document.getElementById('btnStrength').onclick = function() {
    showStrength=!showStrength;
    this.classList.toggle('on',showStrength);
    if(showStrength){
      linkSel.attr('stroke',function(d){
        var h = d.dir==='positive'?142:0;
        var l = 40+d.abs*30;
        return 'hsl('+h+',70%,'+l+'%)';
      }).attr('stroke-width',function(d){return 1+d.abs*6}).attr('opacity',function(d){return 0.3+d.abs*0.7});
    } else {
      linkSel.attr('stroke',function(d){return d.dir==='positive'?'rgba(74,222,128,0.25)':'rgba(248,113,113,0.25)'})
        .attr('stroke-width',function(d){return 0.5+d.abs*3}).attr('opacity',0.6);
    }
  };
}

function applyFilter(key) {
  if(!nodeSel) return;
  if(key==='all'){
    nodeSel.attr('opacity',1);
    linkSel.attr('opacity',0.6);
    labelSel.attr('opacity',1);
  } else {
    nodeSel.attr('opacity',function(d){return d.grp===key?1:0.06});
    labelSel.attr('opacity',function(d){return d.grp===key?1:0.06});
    linkSel.attr('opacity',function(l){
      var sn=allNodes.find(function(n){return n.id===(l.source.id||l.source)});
      var tn=allNodes.find(function(n){return n.id===(l.target.id||l.target)});
      return (sn&&sn.grp===key)||(tn&&tn.grp===key)?0.8:0.02;
    });
  }
}

function nodeR(d){return 6+Math.min(d.connCount||0,12)*1.5}
function nColor(d){return(GROUPS[d.grp]||GROUPS.other).color}
function fmt(n){return n>=1e6?(n/1e6).toFixed(1)+'M':n>=1e3?(n/1e3).toFixed(1)+'K':''+n}
function fmtN(n){if(n===null||n===undefined)return'—';if(Math.abs(n)>=1e6)return(n/1e6).toFixed(1)+'M';if(Math.abs(n)>=1e3)return(n/1e3).toFixed(1)+'K';return Number(n).toFixed(2)}

// --- Static fallback (if API unavailable) ---
function buildStaticFallback() {
  var COLS=[
    {id:'caption',grp:'content',dt:'str'},{id:'has_image',grp:'content',dt:'bool'},
    {id:'caption_len',grp:'content',dt:'int'},{id:'caption_words',grp:'content',dt:'int'},
    {id:'mentions',grp:'content',dt:'str'},{id:'likes',grp:'engagement',dt:'int'},
    {id:'comments',grp:'engagement',dt:'int'},{id:'repost',grp:'engagement',dt:'int'},
    {id:'views',grp:'engagement',dt:'int'},{id:'engagement',grp:'engagement',dt:'int'},
    {id:'engagement_rate',grp:'engagement',dt:'float'},{id:'date',grp:'temporal',dt:'str'},
    {id:'year',grp:'temporal',dt:'int'},{id:'month',grp:'temporal',dt:'int'},
    {id:'repost_account_name',grp:'account',dt:'str'},{id:'brand',grp:'account',dt:'str'},
    {id:'followers',grp:'account',dt:'int'},{id:'following',grp:'account',dt:'int'},
    {id:'joined_date',grp:'account',dt:'int'},{id:'likes_missing',grp:'quality',dt:'bool'},
    {id:'comments_missing',grp:'quality',dt:'bool'},{id:'repost_missing',grp:'quality',dt:'bool'},
    {id:'engagement_completeness',grp:'quality',dt:'int'},{id:'low_quality_post',grp:'quality',dt:'bool'},
    {id:'engagement_completeness_check',grp:'quality',dt:'bool'},
    {id:'engagement_check',grp:'quality',dt:'bool'},{id:'low_quality_check',grp:'quality',dt:'bool'},
    {id:'web_scraper_order',grp:'target',dt:'str'},{id:'web_scraper_start_url',grp:'target',dt:'str'}
  ];
  var EDGES=[
    {source:'likes',target:'engagement',corr:0.85},{source:'comments',target:'engagement',corr:0.72},
    {source:'repost',target:'engagement',corr:0.68},{source:'views',target:'engagement',corr:0.55},
    {source:'engagement',target:'engagement_rate',corr:0.48},{source:'followers',target:'views',corr:0.42},
    {source:'caption_len',target:'caption_words',corr:0.95},{source:'likes',target:'comments',corr:0.61},
    {source:'likes',target:'views',corr:0.52},{source:'comments',target:'repost',corr:0.45},
    {source:'likes_missing',target:'engagement_completeness',corr:-0.65},
    {source:'comments_missing',target:'engagement_completeness',corr:-0.58},
    {source:'repost_missing',target:'engagement_completeness',corr:-0.51},
    {source:'engagement_completeness',target:'low_quality_post',corr:-0.72}
  ];
  var fakeData = {
    total_rows:13115, total_columns:29, brands:[],
    columns:COLS.map(function(c){return{name:c.id,group:c.grp,dtype:c.dt}}),
    correlations:EDGES.map(function(e){return{source:e.source,target:e.target,correlation:e.corr,abs_correlation:Math.abs(e.corr),direction:e.corr>0?'positive':'negative'}}),
    stats:{}, distributions:{}, sample:[]
  };
  COLS.forEach(function(c){fakeData.stats[c.id]={name:c.id,group:c.grp,dtype:c.dt,unique:100}});
  buildStats(fakeData);
  buildGraph(fakeData);
  buildSchema(fakeData);
  buildCorrelations(fakeData);
  buildFilters(fakeData);
  document.getElementById('tab-rows').innerHTML='<div style="color:#475569;font-size:11px;text-align:center;padding:20px">API unavailable — no row data</div>';
}

}); // end DOMContentLoaded
