# Dataset Topology - Technical Functions Reference

## Core Functions

### 1. Data Loading & Processing

#### `loadCSVData(csvPath)`
```javascript
// Loads CSV file using Papa Parse
// Parameters: csvPath (string) - relative path to CSV file
// Returns: Calls buildNetworkGraph() on success
```
**Purpose**: Fetches and parses the CSV file asynchronously

**Features**:
- Handles HTTP fetch with proper error handling
- Uses Papa Parse library for CSV parsing
- Supports headers and dynamic typing
- Fallback to demo mode if CSV load fails

---

#### `buildNetworkGraph(csvData)`
```javascript
// Creates nodes and links from CSV data
// Parameters: csvData (array) - parsed CSV rows
// Returns: Populates globalGraphState with nodes and links
```
**Purpose**: Transforms raw CSV data into graph structure

**Process**:
1. Iterates through CSV rows (max 100 rows)
2. Creates **brand nodes** from `brand` column
3. Creates **account nodes** from `repost_account_name` column
4. Extracts and creates **mention nodes** from `mentions` column
5. Builds **links** between nodes showing relationships
6. Calculates node sizes based on engagement and followers

**Node Types Created**:
- `type: 'brand'` - Primary entity, larger radius (8-15px)
- `type: 'account'` - Secondary entity, medium radius (5-12px)
- `type: 'mention'` - Tertiary entity, small radius (6px)

---

### 2. Graph Rendering

#### `initializeSimulation()`
```javascript
// Sets up D3 force simulation
// Parameters: None
// Returns: Initializes globalGraphState.simulation
```
**Purpose**: Creates physics engine for layout

**Forces Applied**:
- **Link Force**: Maintains connection distances
- **Charge Force**: Node repulsion (strength: -200)
- **Center Force**: Gravity to viewport center
- **Collision Force**: Prevents node overlap

---

#### `renderGraph()`
```javascript
// Draws SVG elements for graph
// Parameters: None
// Returns: Renders links, nodes, and labels
```
**Purpose**: Creates visual representation

**Elements Created**:
- **Links**: SVG `<line>` elements connecting nodes
- **Nodes**: SVG `<circle>` elements
- **Labels**: SVG `<text>` elements for major nodes

**Color Scheme**:
- Brands: `#00d1ff` (cyan)
- Accounts: `#a4e6ff` (light cyan)
- Mentions: `#bbc9cf` (gray)

---

### 3. Node Connection & Interaction

#### `onNodeHover(node, event)`
```javascript
// Handles node hover interaction
// Parameters: node (object), event (MouseEvent)
// Returns: Updates visual highlighting
```
**Purpose**: Displays connections and information for selected node

**Functionality**:
1. **Identifies connected nodes**: Finds all nodes linked to selected node
2. **Highlights connections**:
   - Connected nodes: Full opacity (1.0)
   - Non-connected nodes: Reduced opacity (0.15)
   - Connected links: Full opacity (0.8)
   - Non-connected links: Reduced opacity (0.1)
3. **Shows info panel** with:
   - Node type (BRAND/ACCOUNT/MENTION)
   - Node ID or display name
   - Connection count
   - Engagement metrics
   - Follower information

**Algorithm for Finding Connections**:
```
For each link in the graph:
  If link.source.nodeId === selected.nodeId OR 
     link.sourceNode.nodeId === selected.nodeId
    Then add link.target/targetNode to connectedNodeIds
  
  If link.target.nodeId === selected.nodeId OR 
     link.targetNode.nodeId === selected.nodeId
    Then add link.source/sourceNode to connectedNodeIds
```

---

#### `onNodeOut()`
```javascript
// Handles mouse leaving node
// Parameters: None
// Returns: Resets highlighting
```
**Purpose**: Clears visual emphasis when mouse leaves

**Resets**:
- Node opacity to 1.0 (fully visible)
- Link opacity to 0.3 (default)
- Label opacity to 1.0
- Hides info panel

---

### 4. Node Revolve (Orbital Animation)

#### `toggleRevolve()`
```javascript
// Toggles revolve mode on/off
// Parameters: None
// Returns: Starts/stops animation loop
```
**Purpose**: Activates orbital animation mode

**Behavior**:
- Toggles `isRevolving` state
- Updates button text and styling
- Starts `requestAnimationFrame` loop if enabled

---

#### `revolveFrame(timestamp)`
```javascript
// Animation frame for revolving nodes
// Parameters: timestamp (DOMHighResTimeStamp) - auto-provided by requestAnimationFrame
// Returns: Calls itself recursively during animation
```
**Purpose**: Animates nodes in orbit around center

**Physics**:
```javascript
For each non-brand node:
  Calculate vector from node to center (dx, dy)
  Calculate distance = sqrt(dx² + dy²)
  
  // Apply tangential velocity for smooth orbit
  vx = (-dy / distance) * speed
  vy = (dx / distance) * speed
  
  // Tangential velocity creates circular motion
```

**Speed Adjustment**:
- Account nodes: speed = 2
- Mention nodes: speed = 1
- Brand nodes: no orbit (anchors remain fixed)

---

### 5. Drag Interaction

#### `drag(simulation)`
```javascript
// Returns D3 drag behavior
// Parameters: simulation (d3.Simulation object)
// Returns: d3.drag() instance with event handlers
```
**Purpose**: Enables manual node repositioning

**Phases**:
1. **dragstarted**: Fixes node position, increases simulation alpha
2. **dragged**: Updates node position to mouse position
3. **dragended**: Releases node, reduces simulation alpha

---

### 6. Error Handling

#### `fallbackDemo()`
```javascript
// Displays error message if CSV fails to load
// Parameters: None
// Returns: Updates container with error UI
```
**Purpose**: Graceful degradation if data source unavailable

**Shows**:
- Error indicator
- File path that failed to load
- Troubleshooting suggestions
- Browser console link

---

## Global State Object

```javascript
globalGraphState = {
    nodes: [],              // Array of node objects
    links: [],              // Array of link objects
    nodeMap: new Map(),     // Map for quick node lookup
    isRevolving: false,     // Animation state flag
    simulation: null,       // D3 simulation instance
    svg: null,             // D3 SVG selection
    g: null,               // D3 group element
    node: null,            // D3 node selection
    link: null,            // D3 link selection
    labels: null,          // D3 label selection
    width: 0,              // Canvas width
    height: 0              // Canvas height
}
```

---

## Node Object Structure

```javascript
{
  id: "brand_name",           // Unique identifier
  nodeId: 0,                  // Numeric ID for references
  type: "brand|account|mention", // Node classification
  displayName: "Display Text", // For accounts
  radius: 10,                 // Visual size (pixels)
  engagement: 150,            // Engagement metric
  followers: 5000,            // Follower count
  likes: 100,                 // Likes count
  views: 1000,                // View count
  group: 0,                   // Group classification
  x: 100,                     // Current X position (D3 simulated)
  y: 100,                     // Current Y position (D3 simulated)
  vx: 0,                      // Velocity X
  vy: 0,                      // Velocity Y
  fx: null,                   // Fixed X (when dragging)
  fy: null                    // Fixed Y (when dragging)
}
```

---

## Link Object Structure

```javascript
{
  source: 0,                           // Source node ID
  target: 1,                           // Target node ID
  sourceNode: {...},                  // Reference to source node
  targetNode: {...},                  // Reference to target node
  value: 2,                            // Link strength
  type: "brand-account|mention"       // Link classification
}
```

---

## Connection Resolution Algorithm

**Complexity**: O(n) where n = number of links

```
1. Start with selected node
2. Create set: connectedNodeIds = {selected.nodeId}
3. For each link in links array:
     a. Get link source ID (from either source or sourceNode)
     b. Get link target ID (from either target or targetNode)
     c. If source === selected.nodeId: add target to connectedNodeIds
     d. If target === selected.nodeId: add source to connectedNodeIds
4. Return all nodes where nodeId is in connectedNodeIds
5. Highlight these nodes with opacity = 1.0
6. Dim all other nodes with opacity = 0.15
```

---

## Performance Considerations

| Metric | Value |
|--------|-------|
| Max rows processed | 100 |
| Force simulation alpha | 0.3 |
| Revolve animation framerate | 60 FPS (requestAnimationFrame) |
| Node hover connection calc | O(n) |
| Graph render update | ~16ms (60 FPS) |

---

## Data Flow Diagram

```
CSV File
    ↓
Papa Parse
    ↓
buildNetworkGraph()
    ↓
Create nodes: brand, account, mention
Create links: brand-account, account-mention
    ↓
initializeSimulation()
    ↓
D3 Force Simulation
    ↓
renderGraph()
    ↓
Draw SVG elements
    ↓
setupInteractions()
    ↓
Attach event listeners (hover, drag, revolve)
    ↓
User Interaction
    ├─ Hover → onNodeHover() → Show connections
    ├─ Drag → drag() → Reposition node
    ├─ Revolve → toggleRevolve() → Orbital animation
    └─ Pan/Zoom → D3 zoom behavior
```

---

## Key Enhancements Made

1. **CSV Direct Loading**: Instead of API dependency, loads CSV from local filesystem
2. **Smart Node Sizing**: Scales based on engagement and followers
3. **Three-Layer Network**: Brand → Account → Mention hierarchy
4. **Connection Highlighting**: Instant visual feedback on hover
5. **Orbital Animation**: Revolve function shows network dynamics
6. **Robust Error Handling**: Graceful fallback if data unavailable
7. **Global State Management**: Centralized state for easier debugging

---

## Future Enhancement Opportunities

1. **Real-time Updates**: Connect to WebSocket for live data
2. **Filtering**: Add controls to show/hide node types
3. **Time-based Animation**: Show engagement over time
4. **Export**: Save graph as PNG/SVG
5. **Search**: Highlight specific brands or accounts
6. **Statistics**: Calculate network metrics (centrality, clusters)
7. **3D Visualization**: Use Three.js for 3D graph
8. **Clustering**: Identify and highlight communities

---

**Last Updated**: April 29, 2026
**Version**: 2.0 - Dataset Topology Technical Reference
