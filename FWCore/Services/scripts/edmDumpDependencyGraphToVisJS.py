#!/usr/bin/env python3
"""Convert DumpDependencyGraph JSON to vis-network data."""

import argparse
import json
import sys


def convert(graph):
    if not isinstance(graph, dict):
        raise ValueError("input must be a DumpDependencyGraph JSON object")
    for key, expected in (("process", str), ("modules", dict), ("paths", dict), ("endpaths", dict)):
        if not isinstance(graph.get(key), expected):
            raise ValueError(f"input field '{key}' must be a {expected.__name__}")

    modules = graph["modules"]
    nodes = []
    edges = []
    for label, module in modules.items():
        if not isinstance(module, dict):
            raise ValueError(f"module '{label}' must be an object")
        for key, expected in (("class", str), ("type", str), ("consumes", list),
                              ("consumesNonEvent", list), ("consumesUnresolved", list),
                              ("consumesProducts", list)):
            if not isinstance(module.get(key), expected):
                raise ValueError(f"module '{label}' field '{key}' must be a {expected.__name__}")

        node = {"id": label, "label": label, "class": module["class"], "type": module["type"],
                "consumesUnresolved": module["consumesUnresolved"],
                "consumesProducts": module["consumesProducts"]}
        if module["type"] == "EDFilter":
            node["shape"] = "box"
            node["color"] = {"border": "#8b3fb2", "background": "#f1e3f8"}
        nodes.append(node)
        for field, kind in (("consumes", "event"), ("consumesNonEvent", "nonEvent")):
            for producer in module[field]:
                if not isinstance(producer, str) or producer not in modules:
                    raise ValueError(f"module '{label}' has unknown producer {producer!r} in '{field}'")
                edges.append({"from": producer, "to": label, "arrows": "to",
                              "kind": kind, "dashes": kind == "nonEvent", "color": "#666666"})

    used_ids = set(modules)
    for field in ("paths", "endpaths"):
        for name, labels in graph[field].items():
            if not isinstance(labels, list):
                raise ValueError(f"{field} '{name}' must be a list")
            for label in labels:
                if not isinstance(label, str) or label not in modules:
                    raise ValueError(f"{field} '{name}' contains unknown module {label!r}")
            start_label = "start_" + name
            start_id = start_label
            suffix = 1
            while start_id in used_ids:
                start_id = f"{start_label}~{suffix}"
                suffix += 1
            used_ids.add(start_id)
            nodes.append({"id": start_id, "label": start_label, "kind": "start",
                          "path": name, "pathKind": "path" if field == "paths" else "endpath"})
            ordered = labels + ([name] if name in modules and (not labels or labels[-1] != name) else [])
            gate = start_id
            for current in ordered:
                if gate != current:
                    edges.append({"from": gate, "to": current,
                                  "arrows": {"to": {"enabled": True, "type": "circle"}},
                                  "kind": "path" if field == "paths" else "endpath", "path": name,
                                  "color": "#8b3fb2" if field == "paths" else "#c15a1b",
                                  "dashes": False, "smooth": {"type": "curvedCW", "roundness": 0.25}})
                if modules[current]["type"] == "EDFilter":
                    gate = current
            if (field == "paths" and name in modules and modules[name]["class"] == "PathStatusInserter"
                    and modules.get("TriggerResults", {}).get("class") == "TriggerResultInserter"):
                edges.append({"from": name, "to": "TriggerResults",
                              "arrows": {"to": {"enabled": True, "type": "circle"}},
                              "kind": "triggerResults", "path": name, "color": "#8b3fb2",
                              "dashes": False, "smooth": {"type": "curvedCW", "roundness": 0.25}})

    return {"nodes": nodes, "edges": edges, "process": graph["process"],
            "paths": graph["paths"], "endpaths": graph["endpaths"]}


def run_tests():
    import os
    from pathlib import Path
    import subprocess
    import tempfile
    import unittest

    script = Path(__file__).resolve()

    def module(module_class="IntProducer", module_type="EDProducer", **kwargs):
        result = {"class": module_class, "type": module_type, "consumes": [], "consumesNonEvent": [],
                  "consumesUnresolved": [], "consumesProducts": []}
        result.update(kwargs)
        return result

    def example():
        return {
            "process": "TEST",
            "modules": {
                "source": module("IntSource", "Source"),
                "a": module(consumes=["source"]),
                "b": module(consumes=["a"], consumesNonEvent=["source"],
                            consumesUnresolved=["a", "missing"],
                            consumesProducts=[{"label": "a", "instance": "", "process": "OLD",
                                               "type": "edmtestIntProduct", "elementType": False}]),
                "unscheduled": module(),
                "gate": module("ModuloEventIDFilter", "EDFilter"),
            },
            "paths": {"p": ["a", "b", "a"], "other": ["a", "b"], "empty": []},
            "endpaths": {"e": ["b", "a"], "single": ["b"], "empty": []},
        }

    class ConverterTest(unittest.TestCase):
        def test_graph(self):
            graph = example()
            result = convert(graph)
            for key in ("process", "paths", "endpaths"):
                self.assertEqual(result[key], graph[key])
            nodes = {node["id"]: node for node in result["nodes"]}
            starts = [node for node in result["nodes"] if node.get("kind") == "start"]
            self.assertEqual({node["id"] for node in result["nodes"] if node.get("kind") != "start"},
                             set(graph["modules"]))
            self.assertEqual(len(starts), 6)
            self.assertEqual(len(nodes), len(result["nodes"]))
            self.assertEqual({(node["pathKind"], node["path"]) for node in starts},
                             {(kind, name) for field, kind in (("paths", "path"), ("endpaths", "endpath"))
                              for name in graph[field]})
            self.assertEqual(nodes["source"]["type"], "Source")
            self.assertEqual(nodes["gate"]["shape"], "box")
            self.assertEqual(nodes["gate"]["color"], {"border": "#8b3fb2", "background": "#f1e3f8"})
            self.assertNotIn("shape", nodes["a"])
            self.assertNotIn("color", nodes["a"])
            self.assertTrue(all("shape" not in node for node in starts))
            self.assertEqual(nodes["b"]["consumesUnresolved"], ["a", "missing"])
            self.assertEqual(nodes["b"]["consumesProducts"], graph["modules"]["b"]["consumesProducts"])
            self.assertCountEqual([edge for edge in result["edges"] if edge["kind"] in ("event", "nonEvent")], [
                {"from": "source", "to": "a", "arrows": "to", "kind": "event", "dashes": False, "color": "#666666"},
                {"from": "a", "to": "b", "arrows": "to", "kind": "event", "dashes": False, "color": "#666666"},
                {"from": "source", "to": "b", "arrows": "to", "kind": "nonEvent", "dashes": True, "color": "#666666"},
            ])
            scheduled = [edge for edge in result["edges"] if edge["kind"] in ("path", "endpath")]
            self.assertCountEqual([(edge["from"], edge["to"], edge["kind"], edge["path"]) for edge in scheduled], [
                ("start_p", "a", "path", "p"), ("start_p", "b", "path", "p"), ("start_p", "a", "path", "p"),
                ("start_other", "a", "path", "other"), ("start_other", "b", "path", "other"),
                ("start_e", "b", "endpath", "e"), ("start_e", "a", "endpath", "e"),
                ("start_single", "b", "endpath", "single"),
            ])
            for edge in scheduled:
                self.assertEqual(edge["arrows"], {"to": {"enabled": True, "type": "circle"}})
                self.assertEqual(edge["color"], "#8b3fb2" if edge["kind"] == "path" else "#c15a1b")
                self.assertEqual(edge["smooth"], {"type": "curvedCW", "roundness": 0.25})

        def test_repeated_path_edges(self):
            graph = example()
            graph["paths"] = {"p": ["a", "b", "a", "b"]}
            graph["endpaths"] = {}
            scheduled = [edge for edge in convert(graph)["edges"] if edge["kind"] == "path"]
            self.assertEqual([(edge["from"], edge["to"]) for edge in scheduled],
                             [("start_p", "a"), ("start_p", "b"), ("start_p", "a"), ("start_p", "b")])

        def test_filter_gates(self):
            graph = example()
            graph["modules"].update({"gate2": module("OtherFilter", "EDFilter"),
                                     "p": module("PathStatusInserter"),
                                     "e": module("EndPathStatusInserter")})
            graph["paths"] = {"p": ["a", "b", "gate", "a", "b", "gate2", "unscheduled"]}
            graph["endpaths"] = {"e": ["b", "gate2", "a", "gate", "unscheduled"]}
            result = convert(graph)
            scheduled = [(edge["from"], edge["to"], edge["kind"], edge["path"])
                         for edge in result["edges"] if edge["kind"] in ("path", "endpath")]
            self.assertCountEqual(scheduled, [
                ("start_p", "a", "path", "p"), ("start_p", "b", "path", "p"),
                ("start_p", "gate", "path", "p"), ("gate", "a", "path", "p"),
                ("gate", "b", "path", "p"), ("gate", "gate2", "path", "p"),
                ("gate2", "unscheduled", "path", "p"), ("gate2", "p", "path", "p"),
                ("start_e", "b", "endpath", "e"), ("start_e", "gate2", "endpath", "e"),
                ("gate2", "a", "endpath", "e"), ("gate2", "gate", "endpath", "e"),
                ("gate", "unscheduled", "endpath", "e"), ("gate", "e", "endpath", "e"),
            ])
            self.assertIn({"from": "a", "to": "b", "arrows": "to", "kind": "event", "dashes": False,
                           "color": "#666666"},
                          result["edges"])

        def test_filter_consumes_edge_color(self):
            graph = example()
            graph["modules"]["b"]["consumes"] = ["gate"]
            graph["modules"]["b"]["consumesNonEvent"] = ["gate"]
            consumes = [edge for edge in convert(graph)["edges"]
                        if edge["from"] == "gate" and edge["to"] == "b"
                        and edge["kind"] in ("event", "nonEvent")]
            self.assertEqual({edge["kind"] for edge in consumes}, {"event", "nonEvent"})
            self.assertTrue(all(edge["color"] == "#666666" for edge in consumes))

        def test_repeated_filter_has_no_self_edge(self):
            graph = example()
            graph["paths"] = {"p": ["gate", "gate", "a"]}
            graph["endpaths"] = {}
            scheduled = [edge for edge in convert(graph)["edges"] if edge["kind"] == "path"]
            self.assertEqual([(edge["from"], edge["to"]) for edge in scheduled],
                             [("start_p", "gate"), ("gate", "a")])

        def test_start_id_collisions(self):
            graph = example()
            graph["modules"]["start_p"] = module()
            graph["modules"]["start_p~1"] = module()
            graph["paths"] = {"p": ["start_p"]}
            graph["endpaths"] = {"p": ["a"]}
            result = convert(graph)
            starts = [node for node in result["nodes"] if node.get("kind") == "start"]
            self.assertEqual([(node["id"], node["label"]) for node in starts],
                             [("start_p~2", "start_p"), ("start_p~3", "start_p")])
            edges = [edge for edge in result["edges"] if edge["kind"] in ("path", "endpath")]
            self.assertEqual([(edge["from"], edge["to"]) for edge in edges],
                             [("start_p~2", "start_p"), ("start_p~3", "a")])

        def test_path_status_modules(self):
            graph = example()
            graph["modules"].update({"p": module("PathStatusInserter"),
                                     "empty": module("PathStatusInserter"),
                                     "e": module("EndPathStatusInserter")})
            graph["paths"] = {"p": ["a", "b"], "empty": [], "already": ["a"]}
            graph["endpaths"] = {"e": ["b"], "single": ["a"]}
            result = convert(graph)
            scheduled = [(edge["from"], edge["to"], edge["kind"], edge["path"])
                         for edge in result["edges"] if edge["kind"] in ("path", "endpath")]
            self.assertCountEqual(scheduled, [
                ("start_p", "a", "path", "p"), ("start_p", "b", "path", "p"), ("start_p", "p", "path", "p"),
                ("start_empty", "empty", "path", "empty"), ("start_already", "a", "path", "already"),
                ("start_e", "b", "endpath", "e"), ("start_e", "e", "endpath", "e"),
                ("start_single", "a", "endpath", "single"),
            ])
            self.assertEqual(result["paths"], graph["paths"])
            graph["paths"]["p"] = ["a", "p"]
            edges = [edge for edge in convert(graph)["edges"] if edge.get("path") == "p"]
            self.assertEqual([(edge["from"], edge["to"]) for edge in edges],
                             [("start_p", "a"), ("start_p", "p")])

        def test_trigger_results_dependencies(self):
            graph = example()
            graph["modules"].update({"p": module("PathStatusInserter"),
                                     "empty": module("PathStatusInserter"),
                                     "e": module("EndPathStatusInserter"),
                                     "other": module("IntProducer"),
                                     "TriggerResults": module("TriggerResultInserter")})
            graph["endpaths"] = {"e": ["b"]}
            trigger_edges = [edge for edge in convert(graph)["edges"] if edge["kind"] == "triggerResults"]
            self.assertCountEqual([(edge["from"], edge["to"], edge["path"]) for edge in trigger_edges],
                                  [("p", "TriggerResults", "p"), ("empty", "TriggerResults", "empty")])
            for edge in trigger_edges:
                self.assertEqual(edge["arrows"], {"to": {"enabled": True, "type": "circle"}})
                self.assertEqual(edge["color"], "#8b3fb2")
            del graph["modules"]["TriggerResults"]
            self.assertFalse(any(edge["kind"] == "triggerResults" for edge in convert(graph)["edges"]))
            graph["modules"]["TriggerResults"] = module("IntProducer")
            self.assertFalse(any(edge["kind"] == "triggerResults" for edge in convert(graph)["edges"]))

        def test_invalid_input(self):
            for field in ("consumes", "consumesNonEvent"):
                graph = example()
                graph["modules"]["a"][field] = ["absent"]
                with self.assertRaisesRegex(ValueError, "unknown producer"):
                    convert(graph)
            graph = example()
            graph["paths"]["p"] = ["absent"]
            with self.assertRaisesRegex(ValueError, "unknown module"):
                convert(graph)
            graph = example()
            graph["endpaths"]["e"] = ["absent"]
            with self.assertRaisesRegex(ValueError, "unknown module"):
                convert(graph)
            with self.assertRaisesRegex(ValueError, "process"):
                convert({})

        def test_cli(self):
            graph = example()
            result = subprocess.run([sys.executable, str(script), "-"], input=json.dumps(graph),
                                    text=True, capture_output=True, check=True)
            self.assertEqual(json.loads(result.stdout), convert(graph))
            with tempfile.TemporaryDirectory() as directory:
                input_path = Path(directory) / "input.json"
                output_path = Path(directory) / "output.json"
                input_path.write_text(json.dumps(graph), encoding="utf-8")
                subprocess.run([sys.executable, str(script), str(input_path), "-o", str(output_path)], check=True)
                self.assertEqual(json.loads(output_path.read_text(encoding="utf-8")), convert(graph))
            result = subprocess.run([sys.executable, str(script), "-"], input="not json",
                                    text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Expecting value", result.stderr)
            self.assertNotIn("Traceback", result.stderr)

        def test_integration_checker(self):
            graph = {
                "process": "TEST",
                "modules": {
                    "source": module("IntSource", "Source"), "first": module(),
                    "second": module(consumes=["first"]), "viaAlias": module(consumes=["second"]),
                    "fromSource": module(consumes=["source"]), "runProducer": module(),
                    "runConsumer": module(consumesNonEvent=["runProducer"]),
                    "unknownLabel": module(consumesUnresolved=["noSuchModule"]),
                    "gate": module("ModuloEventIDFilter", "EDFilter"),
                    "p": module("PathStatusInserter"), "e": module("EndPathStatusInserter"),
                    "TriggerResults": module("TriggerResultInserter"),
                },
                "paths": {"p": ["first", "second", "gate", "viaAlias"]},
                "endpaths": {"e": ["fromSource", "runConsumer"]},
            }
            test_dir = Path(os.environ["SCRAM_TEST_PATH"]) if os.environ.get("SCRAM_TEST_PATH") else script.parent.parent / "test"
            checker = test_dir / "test_dumpDependencyGraphVisJS_check.py"
            if not checker.is_file():
                self.skipTest("integration checker is not available")
            with tempfile.TemporaryDirectory() as directory:
                input_path = Path(directory) / "input.json"
                output_path = Path(directory) / "output.json"
                input_path.write_text(json.dumps(graph), encoding="utf-8")
                vis = convert(graph)
                output_path.write_text(json.dumps(vis), encoding="utf-8")
                subprocess.run([sys.executable, str(checker), str(input_path), str(output_path)], check=True)
                trigger_missing = dict(vis, edges=[edge for edge in vis["edges"] if edge["kind"] != "triggerResults"])
                output_path.write_text(json.dumps(trigger_missing), encoding="utf-8")
                result = subprocess.run([sys.executable, str(checker), str(input_path), str(output_path)],
                                        text=True, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("path status inserters only", result.stderr)
                vis["edges"] = [edge for edge in vis["edges"] if edge["kind"] != "endpath"]
                output_path.write_text(json.dumps(vis), encoding="utf-8")
                result = subprocess.run([sys.executable, str(checker), str(input_path), str(output_path)],
                                        text=True, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("scheduling edges", result.stderr)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ConverterTest)
    return unittest.TextTestRunner().run(suite).wasSuccessful()


def main():
    parser = argparse.ArgumentParser(
        description="Convert DumpDependencyGraph JSON to vis-network JSON; "
                    "consumes edges point from producer to consumer, and scheduling edges "
                    "point from path starts or preceding filters to scheduled modules."
    )
    parser.add_argument("input", nargs="?", help="DumpDependencyGraph JSON file, or - for stdin")
    parser.add_argument("-o", "--output", help="output JSON file (default: stdout)")
    parser.add_argument("--test", action="store_true", help="run the converter's self-tests")
    args = parser.parse_args()
    if args.test:
        if args.input is not None or args.output is not None:
            parser.error("--test cannot be combined with input or output")
        sys.exit(0 if run_tests() else 1)
    if args.input is None:
        parser.error("the following arguments are required: input")
    try:
        if args.input == "-":
            graph = convert(json.load(sys.stdin))
        else:
            with open(args.input, encoding="utf-8") as source:
                graph = convert(json.load(source))
        if args.output in (None, "-"):
            json.dump(graph, sys.stdout, indent=2)
            sys.stdout.write("\n")
        else:
            with open(args.output, "w", encoding="utf-8") as output:
                json.dump(graph, output, indent=2)
                output.write("\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
