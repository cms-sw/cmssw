#! /usr/bin/env python3
"""Check that DST_HeterogeneousReco lists the heterogeneous content of the menu.

The hand written DST_HeterogeneousReco path has to hold the heterogeneous modules
that the Phase-2 timing menu runs, together with everything needed to feed them.
Both sides of that statement are computed here from the menu itself, so that the
path cannot fall behind a change to the menu without the difference being reported.

The menu is loaded on its own, with no era and no process modifiers, and only the
heterogeneous modules that its Schedule runs are checked.  Modules that only a
process modifier turns on are not part of the reference.

Some heterogeneous modules the menu runs are left out of the path on purpose,
because the modules that feed them would bring a large non-heterogeneous chain
into the path.  They are listed in EXCLUDED, each with the reason and with a
module of the path that does the same work on other inputs.  The test accepts an
exclusion only if the menu still runs the module, and if the module of the path
has the same C++ type and the same parameters apart from the input tags, with the
defaults of the plugin filled in.  So the path runs every heterogeneous algorithm,
with every configuration, that the menu runs.
"""

import collections
import glob
import importlib
import os
import unittest

import FWCore.ParameterSet.Config as cms

from HLTrigger.Configuration.moduleClosure import (HLT_MENU,
                                                   buildFrameworkGraphFromProcess,
                                                   ModuleGraph,
                                                   parseTracerLog,
                                                   hltStructure,
                                                   moduleNamesOf)

MENU = "HLTrigger.Configuration.HLT_75e33_timing_cff"
HAND_WRITTEN_PATH = "DST_HeterogeneousReco"
HAND_WRITTEN_CFI = "%s.paths.%s_cfi" % (HLT_MENU, HAND_WRITTEN_PATH)

# The heterogeneous modules of the full-detector HGCAL reconstruction in the path.
_HGCAL_FULL_DETECTOR = [
    "hltHgcalSoARecHitsProducer",
    "hltHgcalSoARecHitsProducerHSi",
    "hltHgcalSoARecHitsProducerHSci",
    "hltHgcalSoARecHitsLayerClustersProducer",
    "hltHgcalSoARecHitsLayerClustersProducerHSi",
    "hltHgcalSoARecHitsLayerClustersProducerHSci",
    "hltHgcalSoALayerClustersProducer",
    "hltHgcalSoALayerClustersProducerHSi",
    "hltHgcalSoALayerClustersProducerHSci",
]

# The L1-seeded HGCAL reconstruction runs the same modules as the full-detector one,
# only on the regions around the L1 e/gamma candidates.
_L1_SEEDED = "it runs the same modules as the full-detector HGCAL reconstruction, on regions only"

# The regions of the muon-seeded HGCAL reconstruction come from the L3 muons, so
# these modules need the whole muon reconstruction, which is not heterogeneous.
_MUON_SEEDED = "its regions come from the L3 muons, which need the whole muon reconstruction"

# {label: (module of the path that does the same work, reason)} for the heterogeneous
# modules the menu runs and the path leaves out.
EXCLUDED = {}
for _suffix, _reason in (("L1Seeded", _L1_SEEDED), ("MuonSeeded", _MUON_SEEDED)):
    EXCLUDED.update((label + _suffix, (label, _reason)) for label in _HGCAL_FULL_DETECTOR)


def menuProcess():
    """The menu on its own, with no era and no process modifiers."""
    process = cms.Process("HLT")
    process.load(MENU)
    return process


def heterogeneousContent(process):
    """{label: why it belongs} for the heterogeneous content of a menu.

    Determined the way the dumper determines it, from the tagged modules the
    menu's Schedule runs, their upstream closure and the fixed HLT structure they
    are wrapped in.  The modules in EXCLUDED are not seeds of the closure, so
    the modules that only they need are not part of the content either.

    Returns (content, provenance, graph, seeds) so that the report can group
    missing modules by the heterogeneous module that requires them and order
    them by data-flow dependency.
    """
    prologue, epilogue, _ = hltStructure(process)
    wrapper = set()
    for item in prologue + epilogue:
        wrapper |= moduleNamesOf(item)
    framework = parseTracerLog(buildFrameworkGraphFromProcess(process))
    graph = ModuleGraph(process, framework)
    seeds = [label for label in graph.seeds() if label not in EXCLUDED]
    provenance, _, _ = graph.closure(seeds + sorted(wrapper - set(seeds)))

    content = dict((label, "part of the HLT structure") for label in wrapper)
    content.update((label, "heterogeneous module") for label in seeds)
    for label, origin in provenance.items():
        if origin is not None and label not in content:
            content[label] = "needed by %s" % origin[0]
    return content, provenance, graph, seeds


def handWrittenModules():
    """The modules of the hand written heterogeneous Path."""
    process = cms.Process("REF")
    process.load(HAND_WRITTEN_CFI)
    return set(getattr(process, HAND_WRITTEN_PATH).moduleNames())


def _traceToSeed(label, provenance, seeds):
    """Trace a label back through provenance to the seed that needs it.

    Returns the seed label, or the label itself if it is a seed or a wrapper
    module (provenance None) or if the chain cannot be followed.
    """
    seen = set()
    current = label
    while current not in seen:
        seen.add(current)
        origin = provenance.get(current)
        if origin is None:
            return current
        parent = origin[0]
        if parent in seeds:
            return parent
        current = parent
    return label


def report(missing, extra, content, provenance, graph, seeds):
    """A compact account of the difference, and of what to do about it."""
    lines = ["",
             "%s does not match the heterogeneous content of" % HAND_WRITTEN_PATH,
             "%s." % MENU,
             ""]
    if missing:
        # Group missing modules by the heterogeneous module that
        # requires them, and order each group by data-flow dependency.
        groups = collections.OrderedDict()
        for label in missing:
            root = _traceToSeed(label, provenance, seeds)
            groups.setdefault(root, []).append(label)
        ordered = graph.topologicalOrder(missing)
        rank = {label: i for i, label in enumerate(ordered)}
        lines.append("  missing from %s (%d):" % (HAND_WRITTEN_PATH, len(missing)))
        for root in sorted(groups):
            group = sorted(groups[root], key=lambda l: rank.get(l, 0))
            lines.append("    Modules needed by heterogeneous module %s:" % root)
            for label in group:
                lines.append("      %s  # %s" % (label, content[label]))
        lines.append("")
    if extra:
        lines.append("  in %s but not needed by the heterogeneous modules the menu runs (%d):"
                     % (HAND_WRITTEN_PATH, len(extra)))
        lines += ["    %s" % label for label in extra]
        lines.append("")
    lines += ["  To fix, add or remove those modules in",
              "    %s" % importlib.import_module(HAND_WRITTEN_CFI).__file__,
              "  If a heterogeneous module needs a large non-heterogeneous chain,",
              "  add it to EXCLUDED, with the module of the path that does the same",
              "  work and the reason, in",
              "    %s" % __file__,
              "",
              "  To see the whole configuration the dumper produces, including the",
              "  EventSetup and the L1 emulation left out of this comparison, dump",
              "  a cmsDriver configuration built on this menu:",
              "    hltDumpTaggedModules --manifest manifest.json -o het.py <config>.py",
              "  The manifest records which dependency was pulled in by what.",
              ""]
    return "\n".join(lines)


def pluginDefaults(moduleType):
    """The module that the generated python of a plugin gives, with every default set."""
    name = moduleType.replace("@alpaka", "_alpaka")
    for base in (os.environ["CMSSW_BASE"], os.environ.get("CMSSW_RELEASE_BASE", "")):
        found = glob.glob(os.path.join(base, "cfipython", os.environ["SCRAM_ARCH"], "*", "*", name + ".py"))
        if found:
            package = ".".join(found[0].split(os.sep)[-3:-1])
            return getattr(importlib.import_module("%s.%s" % (package, name)), name)()
    raise RuntimeError("no generated python for the plugin %s" % moduleType)


def _flatten(pset, prefix, out):
    """Add {parameter path: value} for every parameter under pset, except the input tags."""
    for name in pset.parameterNames_():
        value = getattr(pset, name)
        if isinstance(value, cms.PSet):
            _flatten(value, prefix + name + ".", out)
            continue
        if isinstance(value, (cms.InputTag, cms.VInputTag)):
            continue
        dump = value.dumpPython()
        # a required or optional parameter the plugin gives no value for
        if dump.startswith("cms.required") or dump.startswith("cms.optional"):
            continue
        out[prefix + name] = dump


def effectiveParameters(module):
    """{parameter path: value} of a module with the plugin defaults filled in, without input tags."""
    parameters = {}
    _flatten(pluginDefaults(module.type_()), "", parameters)
    _flatten(module, "", parameters)
    return parameters


def exclusionProblems(graph, found):
    """The entries of EXCLUDED the test cannot accept, with the reason."""
    run = set(graph.seeds())
    problems = []
    for label in sorted(EXCLUDED):
        counterpart = EXCLUDED[label][0]
        if label not in run:
            problems.append("%s is not a heterogeneous module that the menu runs:"
                            " remove it from EXCLUDED" % label)
        elif label in found:
            problems.append("%s is in EXCLUDED and in %s" % (label, HAND_WRITTEN_PATH))
        elif counterpart not in found:
            problems.append("%s is in EXCLUDED, but %s is not in %s"
                            % (label, counterpart, HAND_WRITTEN_PATH))
        elif graph.modules[label].type_() != graph.modules[counterpart].type_():
            problems.append("%s is a %s, but %s is a %s"
                            % (label, graph.modules[label].type_(),
                               counterpart, graph.modules[counterpart].type_()))
        else:
            excluded = effectiveParameters(graph.modules[label])
            kept = effectiveParameters(graph.modules[counterpart])
            for name in sorted(set(excluded) | set(kept)):
                if excluded.get(name) != kept.get(name):
                    problems.append("%s.%s = %s, but %s.%s = %s"
                                    % (label, name, excluded.get(name),
                                       counterpart, name, kept.get(name)))
    return problems


class TestHeterogeneousMenu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.content, cls.provenance, cls.graph, cls.seeds = heterogeneousContent(menuProcess())
        cls.found = handWrittenModules()

    def testHandWrittenPathMatchesTheMenu(self):
        missing = sorted(set(self.content) - self.found)
        extra = sorted(self.found - set(self.content))
        if missing or extra:
            self.fail(report(missing, extra, self.content, self.provenance,
                             self.graph, self.seeds))

    def testExclusionsAreValid(self):
        problems = exclusionProblems(self.graph, self.found)
        if problems:
            self.fail("\n".join([""] + problems + ["  in %s" % __file__]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
