# 🚀 Quick Start Guide - Dataset Topology

## What Changed?
The "Instant Scoring" page now shows an **interactive network graph** of your social media dataset instead of scoring metrics.

## 🎯 Key Features

### View the Graph
1. Open: `frontend/instant_scoring.html`
2. Graph auto-loads with ~100 nodes from your CSV
3. See brands (cyan), accounts (light blue), mentions (gray)

### Check Node Connections (Hover)
```
🖱️ Hover over any node:
├─ Connected nodes highlight
├─ Other nodes fade out
└─ Info panel shows:
   ├─ Node type (BRAND/ACCOUNT/MENTION)
   ├─ Node name/ID
   ├─ Connection count
   ├─ Engagement metrics
   └─ Follower count
```

### Revolve Nodes (Animation)
```
🔄 Click "REVOLVE NODES":
├─ Brand nodes stay fixed
├─ Account/Mention nodes orbit
├─ Smooth circular motion
└─ Click again to stop
```

### Interact
```
🎮 User Interactions:
├─ 🖱️ Drag = Move node
├─ 🖱️ Scroll = Zoom in/out
├─ 🖱️ Drag canvas = Pan
└─ 🖱️ Hover = Show connections
```

---

## 📊 Node Types

| Node | Color | Size | Meaning |
|------|-------|------|---------|
| Brand | Cyan 🔵 | Large | Primary entity |
| Account | Lt. Cyan 🔵 | Medium | Reposting account |
| Mention | Gray ⚪ | Small | @mentions |

---

## 🔗 Connection Types

| Link | Type | Meaning |
|------|------|---------|
| Thick Cyan | Brand→Account | Strong relationship |
| Thin White | Account→Mention | Mention relationship |

---

## 📁 Files Modified

```
frontend/
├─ instant_scoring.html          ✏️ MODIFIED (main visualization)
├─ DATASET_TOPOLOGY_GUIDE.md      ✨ NEW (user guide)
└─ TECHNICAL_REFERENCE.md         ✨ NEW (technical docs)

root/
└─ DATASET_TOPOLOGY_IMPLEMENTATION.md  ✨ NEW (summary)
```

---

## ⚡ Quick Customization

### Load Different CSV:
```javascript
// Line in loadCSVData():
fetch('../data/raw/cleaned_social_media_dataset1.csv')
        ↓
fetch('../path/to/your/file.csv')
```

### Process More Rows:
```javascript
// Line in buildNetworkGraph():
results.data.slice(0, 100)    // First 100 rows
results.data.slice(0, 500)    // First 500 rows (slower)
```

### Change Colors:
```javascript
// In renderGraph():
if (d.type === 'brand') return '#00d1ff';      // Cyan
if (d.type === 'account') return '#a4e6ff';    // Light cyan
return '#bbc9cf';                              // Gray for mentions
```

---

## 🔍 Understanding the Graph

### High-Influence Nodes
- Look for **large cyan nodes** (brands with many followers)
- Many connections = central to the network

### Account Clusters
- Light blue nodes grouped together = related accounts
- Hover to see what brand they're linked to

### Mention Patterns
- Gray nodes = @mentions
- Connected to accounts = mentioned in posts
- Count connections to find most mentioned accounts

### Engagement Flows
- Node size ≈ engagement level
- Hover to see exact metrics
- Large nodes = high engagement

---

## 🎥 Demo Flow

1. **Open Page** → Graph loads automatically
2. **Hover Nodes** → See connections highlight
3. **Click Revolve** → Watch orbital animation
4. **Drag Nodes** → Rearrange manually
5. **Explore** → Zoom and pan around
6. **Click Revolve** → Stop animation
7. **Analyze** → Identify key influencers

---

## 📚 Documentation

| Document | Purpose |
|----------|---------|
| `DATASET_TOPOLOGY_GUIDE.md` | Features, usage, tips |
| `TECHNICAL_REFERENCE.md` | Function reference, algorithms |
| `DATASET_TOPOLOGY_IMPLEMENTATION.md` | Implementation summary |

---

## ✅ What Works

- ✅ CSV loads from local file
- ✅ Graph renders 100+ nodes
- ✅ Node hover highlights connections
- ✅ Revolve animates orbital motion
- ✅ Drag/drop repositioning
- ✅ Zoom/pan navigation
- ✅ Shows engagement metrics
- ✅ Displays follower counts
- ✅ Connection counting
- ✅ Smooth 60 FPS animation

---

## 🆘 If Something Breaks

1. **Check Console**: F12 → Console tab → Look for red errors
2. **Verify CSV Path**: `../data/raw/cleaned_social_media_dataset1.csv`
3. **Clear Cache**: Ctrl+Shift+Del → Clear cached data
4. **Reload**: Ctrl+Shift+R (hard refresh)
5. **Try Different Browser**: Chrome, Firefox, Edge

---

## 💡 Pro Tips

1. **Hover over big cyan nodes first** - They're the main brands
2. **Use revolve to spot isolated clusters** - Gaps show disconnected groups
3. **Drag nodes to create your own layout** - Better for analysis
4. **Zoom in on dense areas** - See small nodes clearly
5. **Check follower count in hover panel** - Indicates influence

---

## 🎯 Next Steps

1. ✅ Explore the graph (hover, revolve, drag)
2. ✅ Identify key influencers and trends
3. 📊 Consider what stories the network tells
4. 🔧 Customize for your use case
5. 🚀 Share insights with team

---

**Version**: 2.0 - Dataset Topology Visualization
**Status**: ✅ Ready to Use
**Last Updated**: April 29, 2026
