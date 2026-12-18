# Module Dependency Viewer

`dependencyGraph.html` displays a module dependency graph using vis-network.

Generate `vis_graph.json` using the [DumpDependencyGraph conversion instructions](../scripts/README.md#using-edmdumpdependencygraphtovisjspy). That section also describes the node and edge meanings.

Open `FWCore/Services/web/dependencyGraph.html` in a web browser and select
`vis_graph.json` using the file chooser. No web server is required. The JSON
is read locally and is not uploaded. The page loads vis-network from a CDN,
so an internet connection is required.

Gray arrow-ended edges point from producers to consumers. Solid edges represent
event dependencies; dashed edges represent dependencies reported only for
non-event transitions. Purple circle-ended edges represent path gating, and
orange edges represent endpath gating. Each path or endpath has a `start_<name>`
node connected to its modules up to and including the first EDFilter. Each
subsequent module connects to the preceding EDFilter, so the filters form a
chain and non-filter modules do not acquire dependencies on each other. A
matching path-status module connects to the final filter, or to the start node
if there is no filter. An empty path without a matching module has an
unconnected start node. Purple edges also connect each path status inserter to
`TriggerResults`; endpath status inserters are not connected to it.

These path edges approximate gating from module types and path order. The input
does not indicate ignored or inverted filters or explicit concurrency settings;
endpath filters are often ignored. Path status modules can also run after a
filter rejects, and modules shared with other paths or tasks can run there.
Do not interpret the edges as unconditional global execution prerequisites.
EDFilter modules use purple box-shaped nodes; other modules use the default style.
The service does not include EventSetup dependencies. Unresolved
labels are retained in the JSON but are not drawn as edges.

Select a node or edge to inspect its JSON data in the Selection Details panel
below the graph. Click an empty area to clear the selection.

Use the Consumes and Scheduling checkboxes to independently show or hide event
and non-event edges, or path, endpath, and TriggerResults edges. The layout
remains fixed when changing visibility. Edges already hidden in the input stay
hidden.
