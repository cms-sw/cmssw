# Module Dependency Viewer

`dependencyGraph.html` displays a module dependency graph using vis-network.

Generate a json file using the [DumpDependencyGraph conversion instructions](../scripts/README.md#using-edmdumpdependencygraphtovisjspy). That section also describes the node and edge meanings.

Open `FWCore/Services/web/dependencyGraph.html` in a web browser and select
the written json file  using the file chooser. No web server is required. The JSON
is read locally and is not uploaded. The page loads vis-network javascript library from the web,
so an internet connection is required.

Consumes dependencies between modules are represented by gray arrows pointing
from producers to consumers. Solid lines represent
event dependencies; dashed lines represent dependencies reported only for
non-event transitions. 

Purple lines ending in a circle represent module path relations, and
orange lines represent endpath relations. Each path or endpath has a `start_<name>`
node connected to its modules up to and including the first EDFilter. Each
subsequent module connects to the preceding EDFilter, so the EDFilters form a
chain and non-EDFilter modules do not acquire dependencies on each other 
(other than consumes dependencies which are shown via gray arrows). This properly 
represents how module on a path will be scheduled where all modules between two 
EDFilters are scheduled to be run once their consumes have been fullfilled.
A matching path-status inserter module connects to the final EDFilter of a path, or to the start node
if there is no EDFilter. An empty path without a matching module has an
unconnected start node. Purple lines also connect each path-status inserter to the module that 
generates the `TriggerResults`; endpath status inserters are not connected to it.

EDFilter modules use purple box-shaped nodes; other modules use a light blue ellipse.

The service does not include EventSetup dependencies. Unresolved
labels are retained in the JSON but are not drawn.

Select a node or edge to inspect its JSON data in the Selection Details panel
below the graph. Click an empty area to clear the selection.

Use the Consumes and Scheduling checkboxes to independently show or hide event
and non-event edges, or path, endpath, and TriggerResults edges. The layout
remains fixed when changing visibility. Edges already hidden in the input stay
hidden.
