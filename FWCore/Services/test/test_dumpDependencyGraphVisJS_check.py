#!/usr/bin/env python3

from collections import Counter
import json
import sys


with open(sys.argv[1], encoding="utf-8") as source:
    graph = json.load(source)
with open(sys.argv[2], encoding="utf-8") as source:
    vis = json.load(source)

nodes = {node["id"]: node for node in vis["nodes"]}
edges = {(edge["from"], edge["to"], edge["kind"], edge["arrows"], edge["dashes"])
         for edge in vis["edges"] if edge["kind"] in ("event", "nonEvent")}
expected_edges = {(producer, label, kind, "to", kind == "nonEvent")
                  for label, module in graph["modules"].items()
                  for field, kind in (("consumes", "event"), ("consumesNonEvent", "nonEvent"))
                  for producer in module[field]}

module_nodes = {node["id"] for node in vis["nodes"] if node.get("kind") != "start"}
starts = {(node["pathKind"], node["path"]): node for node in vis["nodes"] if node.get("kind") == "start"}
expected_starts = {(kind, name) for field, kind in (("paths", "path"), ("endpaths", "endpath"))
                   for name in graph[field]}
assert len(nodes) == len(vis["nodes"]), "vis node IDs should be unique"
assert module_nodes == set(graph["modules"]), "vis nodes should match all modules"
assert nodes["gate"].get("shape") == "box", "EDFilter should use a box shape"
assert nodes["gate"].get("color") == {"border": "#8b3fb2", "background": "#f1e3f8"}, \
    "EDFilter should use the path-colored style"
assert "shape" not in nodes["first"], "EDProducer should keep the default shape"
assert "color" not in nodes["first"], "EDProducer should keep the default color"
assert set(starts) == expected_starts, "each path and endpath should have a start node"
assert all(node["label"] == "start_" + name for (kind, name), node in starts.items()), \
    "start nodes should be labeled with the path name"
assert edges == expected_edges, "vis edges should match the resolved dependencies"
assert all(edge.get("color") == "#666666" for edge in vis["edges"] if edge["kind"] in ("event", "nonEvent")), \
    "consumes edges should use a neutral color rather than inheriting a node color"
assert ("second", "viaAlias", "event", "to", False) in edges, "alias should resolve to second"
assert ("source", "fromSource", "event", "to", False) in edges, "source dependency is missing"
assert ("runProducer", "runConsumer", "nonEvent", "to", True) in edges, "non-event edge is missing"
assert nodes["unknownLabel"]["consumesUnresolved"] == ["noSuchModule"], "unresolved label is missing"
scheduled = [edge for edge in vis["edges"] if edge["kind"] in ("path", "endpath")]
actual_order = Counter((edge["from"], edge["to"], edge["kind"], edge["path"]) for edge in scheduled)
expected_order = Counter()
for field, kind in (("paths", "path"), ("endpaths", "endpath")):
    for name, labels in graph[field].items():
        gate = starts[(kind, name)]["id"]
        ordered = labels + ([name] if name in graph["modules"] and (not labels or labels[-1] != name) else [])
        for current in ordered:
            if gate != current:
                expected_order[(gate, current, kind, name)] += 1
            if graph["modules"][current]["type"] == "EDFilter":
                gate = current
assert actual_order == expected_order, "vis scheduling edges should match filter-gated paths and endpaths"
assert all(edge["arrows"] == {"to": {"enabled": True, "type": "circle"}} for edge in scheduled), \
    "scheduling edges should use circle endpoints"
assert all(edge["color"] == ("#8b3fb2" if edge["kind"] == "path" else "#c15a1b")
           for edge in scheduled), "path and endpath edges should have distinct colors"
trigger_edges = [edge for edge in vis["edges"] if edge["kind"] == "triggerResults"]
expected_trigger = {name for name in graph["paths"]
                    if graph["modules"].get(name, {}).get("class") == "PathStatusInserter"
                    and graph["modules"].get("TriggerResults", {}).get("class") == "TriggerResultInserter"}
assert Counter((edge["from"], edge["to"], edge["path"]) for edge in trigger_edges) == \
    Counter((name, "TriggerResults", name) for name in expected_trigger), \
    "TriggerResults should depend on path status inserters only"
assert all(edge["arrows"] == {"to": {"enabled": True, "type": "circle"}} and
           edge["color"] == "#8b3fb2" for edge in trigger_edges), "invalid TriggerResults edge style"
for key in ("process", "paths", "endpaths"):
    assert vis[key] == graph[key], f"vis JSON should preserve {key}"
