# Dataset Topology Visualization Guide

## Overview
The **Instant Scoring** page has been transformed into an interactive **Dataset Topology** visualization that displays your social media engagement data as a dynamic network graph.

## Features

### 1. **Network Graph Visualization**
The visualization loads data from `cleaned_social_media_dataset1.csv` and creates a dynamic network with three types of nodes:

- **Brand Nodes** (Cyan/Large): Represent brands in your dataset
  - Size scales with follower count
  - Connected to all related accounts and mentions
  
- **Account Nodes** (Light Blue/Medium): Represent individual social media accounts
  - Size scales with engagement metrics
  - Show the relationship between accounts and brands
  
- **Mention Nodes** (Gray/Small): Represent @mentions from the dataset
  - Show which accounts are being mentioned
  - Display the reach and influence of mentions

### 2. **Interactive Features**

#### Hover Over Nodes
When you hover over any node in the graph:
- **Connected nodes highlight** - Shows relationships with a lighter opacity
- **Direct connections brighten** - Shows all edges connected to that node
- **Info Panel appears** - Displays details about the selected node:
  - Node type (BRAND, ACCOUNT, MENTION)
  - Node ID/Display name
  - Number of connections
  - Engagement metrics
  - Follower count

#### Drag Nodes
- Click and drag any node to reposition it manually
- The graph will continue to simulate physics around your dragged node
- Release to let the node settle with other forces

#### Zoom and Pan
- **Mouse Wheel**: Zoom in/out
- **Click and Drag**: Pan around the canvas
- **Double Click**: Reset zoom

### 3. **Revolve Nodes Button**

Click **REVOLVE NODES** to activate an orbital animation where:
- Non-brand nodes orbit around the central point
- Brands stay relatively fixed as anchors
- Creates a dynamic "solar system" effect
- Perfect for visualizing the relationships and interconnections
- Click **STOP REVOLVE** to disable the animation

### 4. **Connection Resolution**

The visualization automatically resolves and displays:
- **Direct connections**: Brands to their associated accounts
- **Mention connections**: Accounts to their @mentions
- **Multi-hop relationships**: Through the visual network structure
- **Engagement flow**: Larger nodes indicate higher engagement

## Data Structure

The graph processes the CSV file with the following key columns:

- `brand`: Primary brand name (creates brand nodes)
- `repost_account_name`: Account names (creates account nodes)
- `mentions`: @mentions in posts (creates mention nodes)
- `engagement`: Used for node sizing and importance
- `followers`: Affects node radius/visibility
- `likes`, `views`: Engagement metrics displayed in hover info

## Technical Details

### Color Scheme
- **Cyan (#00d1ff)**: Brand nodes - primary entities
- **Light Cyan (#a4e6ff)**: Account nodes - secondary entities
- **Gray (#bbc9cf)**: Mention nodes - tertiary relationships

### Link Types
- **Brand ↔ Account** (Cyan links, thicker): Core relationships
- **Account ↔ Mention** (White links, thinner): Mention relationships

### Forces Applied
- **Link Force**: Maintains connections with optimal distance
- **Charge Force**: Repels nodes to prevent overlap
- **Center Force**: Keeps graph centered in viewport
- **Collision Force**: Prevents node overlap

## Usage Tips

1. **Explore the Network**: Hover over nodes to understand relationships
2. **Investigate Brands**: Large cyan nodes are major brands with many connections
3. **Track Engagement**: Node size indicates engagement levels
4. **Use Revolve**: Activate to visualize the full network structure dynamically
5. **Zoom In**: Focus on specific clusters or communities
6. **Drag Nodes**: Manually arrange nodes for better understanding

## Data Source

- **File**: `data/raw/cleaned_social_media_dataset1.csv`
- **Rows Processed**: First 100 rows (configurable in script)
- **Update**: Restart the page to reload the latest CSV data

## Customization

To modify the visualization:

1. **Change CSV File**: Update the path in `loadCSVData()` function
2. **Adjust Rows**: Modify `slice(0, 100)` to load different data volumes
3. **Tweak Forces**: Adjust force parameters in `initializeSimulation()`
4. **Color Scheme**: Edit color values in `renderGraph()` function
5. **Node Sizing**: Modify the radius calculation in `buildNetworkGraph()`

## Performance Considerations

- Large datasets (1000+ rows) may impact performance
- Use the row limit to manage performance
- Modern browsers recommended (Chrome, Firefox, Edge)
- WebGL rendering available for better performance with large graphs

## Integration with API

To connect to a live data source:

1. Replace `loadCSVData()` with an API call
2. Convert API response to the same data structure
3. Call `buildNetworkGraph()` with the processed data

Example:
```javascript
fetch('/api/social-media-data')
  .then(r => r.json())
  .then(data => buildNetworkGraph(data));
```

## Troubleshooting

### Graph Not Loading
- Check browser console for errors (F12)
- Verify CSV file path is correct relative to HTML
- Ensure Papa Parse library loads from CDN

### Nodes Not Showing
- Check that CSV has data in `brand`, `repost_account_name`, and `mentions` columns
- Verify engagement values are numeric

### Revolve Not Working
- Ensure D3.js is properly loaded
- Check browser console for JavaScript errors
- Try clicking the button again

## Future Enhancements

Potential improvements:
- Filter nodes by engagement level
- Export graph as image/SVG
- Time-based animation showing engagement growth
- 3D graph visualization
- Custom search and highlight functionality
- Real-time data stream updates

---

**Last Updated**: April 29, 2026
**Version**: 2.0 - Dataset Topology Visualization
