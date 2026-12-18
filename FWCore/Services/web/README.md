# Module Dependency Viewer

`dependencyGraph.html` displays a module dependency graph using vis-network.

Generate `vis_graph.json` using the [DumpDependencyGraph conversion instructions](../scripts/README.md#using-edmdumpdependencygraphtovisjspy). That section also describes the node and edge meanings.

Open `FWCore/Services/web/dependencyGraph.html` in a web browser and select
`vis_graph.json` using the file chooser. No web server is required. The JSON
is read locally and is not uploaded. The page loads vis-network from a CDN,
so an internet connection is required.

Arrow-ended edges point from producers to consumers. Solid edges represent
event dependencies; dashed edges represent dependencies reported only for
non-event transitions. Purple circle-ended edges connect consecutive modules
on a path; orange circle-ended edges connect consecutive modules on an endpath.
Each path and endpath begins with a `start_<name>` node connected to its first
module. If a module has the path or endpath's name, it is connected as the
last module, including for an otherwise empty path. An empty path without a
matching module has an unconnected start node. These edges point from
earlier to later and represent schedule order, not product
dependencies. Purple edges also connect each path status inserter to
`TriggerResults`; endpath status inserters are not connected to it. 
EDFilter modules use purple box-shaped nodes; other modules use the default style.
The service does not include EventSetup dependencies. Unresolved
labels are retained in the JSON but are not drawn as edges.

Select a node or edge to inspect its JSON data in the Selection Details panel
below the graph. Click an empty area to clear the selection.

Use the Consumes and Scheduling checkboxes to independently show or hide event
and non-event edges, or path, endpath, and TriggerResults edges. The layout
remains fixed when changing visibility. Edges already hidden in the input stay
hidden.
