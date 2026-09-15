import copy
import hashlib
import itertools
import json
import os
import subprocess
from collections import defaultdict

import FWCore.ParameterSet.Config as cms

from HeterogeneousCore.MPICore.modules import DumpProductNames


class DumpJob:
    """
    A short cmsRun job that asks the framework about the configuration, and
    gets the answer as json. Subclasses add the components that write the json
    files, in configure(), and read the files back, in parse().
    """

    directory = ".edmMpiSplitConfig"
    name = None
    json_names = ()

    def __init__(self, process, reuse=False):
        """
        With `reuse`, read the json files of an earlier run instead of running
        cmsRun again.
        """
        os.makedirs(self.directory, exist_ok=True)
        self.cfg_path = os.path.join(self.directory, f"{self.name}_cfg.py")
        self.log_path = os.path.join(self.directory, f"{self.name}.log")
        self.hash_path = os.path.join(self.directory, f"{self.name}.sha256")

        # to check that reused dumps come from the same configuration
        self.input_hash = hashlib.sha256(process.dumpPython().encode()).hexdigest()

        self.reuse = reuse
        self.process = None if reuse else self.job_process(process)

        if reuse:
            for json_name in self.json_names:
                if not os.path.exists(self.json_path(json_name)):
                    raise RuntimeError(f"asked to reuse '{self.json_path(json_name)}', but that file does not exist")
            if not os.path.exists(self.hash_path):
                raise RuntimeError(
                    f"asked to reuse the dumps in '{self.directory}', but '{self.hash_path}' does not exist, so they "
                    "cannot be checked against the input configuration; run without -c/--reuse-dumps"
                )
            with open(self.hash_path) as f:
                if f.read().strip() != self.input_hash:
                    raise RuntimeError(
                        f"the input configuration changed since the dumps in '{self.directory}' were made; run "
                        "without -c/--reuse-dumps"
                    )

    def job_process(self, process):
        """
        The process that the job runs. A copy of the configuration to split, so
        that the original stays unchanged.
        """
        return copy.deepcopy(process)

    def json_path(self, json_name):
        """The path of one of the json files of the job."""
        return os.path.join(self.directory, f"{json_name}.json")

    def run(self):
        """Prepare and run the job. Return the parsed result."""
        if not self.reuse:
            self.configure(self.process)
            self.process.maxEvents.input = 0
            self.process.options.numberOfThreads = 1
            self.process.options.numberOfStreams = 1
            self.process.options.numberOfConcurrentLuminosityBlocks = 1

            with open(self.cfg_path, "w") as cfg:
                cfg.write(self.process.dumpPython())

            # Delete pre-existing old json files and hash, if any
            for path in [self.json_path(json_name) for json_name in self.json_names] + [self.hash_path]:
                if os.path.exists(path):
                    os.remove(path)

            with open(self.log_path, "w") as log:
                # Not check=True: a missing or empty JSON gives a much clearer message.
                subprocess.run(["cmsRun", self.cfg_path], stdout=log, stderr=subprocess.STDOUT, check=False)

        result = self.parse()

        # written only after the dumps were read successfully
        if not self.reuse:
            with open(self.hash_path, "w") as f:
                f.write(self.input_hash + "\n")

        return result

    def load(self, json_name):
        """Read a json file, return its contents"""
        path = self.json_path(json_name)
        if not os.path.exists(path):
            raise RuntimeError(f"'{path}' was not produced; check the log at {self.log_path}")

        with open(path) as f:
            data = json.load(f)
        if not data:
            raise RuntimeError(f"'{path}' is empty; check the log at {self.log_path}")

        return data


class ProcessDump(DumpJob):
    """
    The job that runs the DumpDependencyGraph service and the DumpProductNames
    analyzer, to get the module dependency graph and the data products of the
    process.
    """

    name = "process_dump"
    json_names = ("product_names", "dependency_graph")

    def configure(self, process):
        """
        Add the `DumpDependencyGraph` service and a `DumpProductNames`
        analyzer on a new EndPath, `PrintNamesPath`.
        """
        process.DumpDependencyGraph = cms.Service(
            "DumpDependencyGraph",
            fileName=cms.untracked.string(self.json_path("dependency_graph")),
        )

        process.PrintNames = DumpProductNames(outputFile=self.json_path("product_names"))
        process.PrintNamesPath = cms.EndPath(process.PrintNames)

        if getattr(process, "schedule", None) is not None:
            process.schedule.append(process.PrintNamesPath)

    def parse(self):
        """
        Return the pair (products, graph). `products` groups the entries of
        `product_names.json` by module label. `graph` is the content of
        `dependency_graph.json`.
        """
        products = defaultdict(list)
        for entry in self.load("product_names"):
            products[entry["module"]].append(entry)

        return products, self.load("dependency_graph")


class SerialiserTypeGetter(DumpJob):
    """
    The job that lists the Alpaka serialisers, which MPISenderPortable and
    MPIReceiverPortable use to move Alpaka products.

    run() returns a dictionary from each C++ type that a serialiser handles,
    written without whitespace, to the name of the type in a configuration.
    For example, it maps
    "PortableHostCollection<portabletest::TestSoALayout<128,false>>" to
    "ALPAKA_ACCELERATOR_NAMESPACE::portabletest::TestDeviceCollection". The
    portable MPI modules replace ALPAKA_ACCELERATOR_NAMESPACE with the
    namespace of their backend, so the same name works on every backend.

    The job runs the DumpSerialiserTypes analyzer twice, and each run writes
    one JSON file. The run on serial_sync gives the device type of each
    serialiser as a configuration writes it (for example
    "alpaka_serial_sync::portabletest::TestDeviceCollection"), because only
    the CPU backends register a serialiser under such a name. The run on the
    default backend gives the C++ types of the products on the current
    machine, which are the edm::DeviceProduct types when the machine has a GPU.
    Every backend registers each serialiser also under the mangled host type,
    so the mangled host type links the entries of the same serialiser in the
    two JSON files.
    """

    name = "serialiser_types"
    json_names = ("serialiser_types", "serialiser_types_serial_sync")

    placeholder_namespace = "ALPAKA_ACCELERATOR_NAMESPACE::"
    serial_sync_namespace = "alpaka_serial_sync::"

    def job_process(self, process):
        """A minimal process. Does not need to be complicated because the list
        of serialisers does not depend on the configuration."""
        job = cms.Process("DUMPSERIALISERTYPES")
        job.source = cms.Source("EmptySource")
        job.load("Configuration.StandardSequences.Accelerators_cff")
        return job

    def configure(self, process):
        """Add the two DumpSerialiserTypes analyzers on a new EndPath."""
        process.dumpSerialiserTypes = cms.EDAnalyzer(
            "DumpSerialiserTypes@alpaka",
            outputFile=cms.string(self.json_path("serialiser_types")),
        )
        process.dumpSerialiserTypesSerialSync = cms.EDAnalyzer(
            "DumpSerialiserTypes@alpaka",
            alpaka=cms.untracked.PSet(backend=cms.untracked.string("serial_sync")),
            outputFile=cms.string(self.json_path("serialiser_types_serial_sync")),
        )
        process.dumpSerialiserTypesPath = cms.EndPath(
            process.dumpSerialiserTypes + process.dumpSerialiserTypesSerialSync
        )

    def parse(self):
        """Return {C++ type without whitespace: name to write in a configuration}."""
        serial_sync = self.load("serialiser_types_serial_sync")
        default_backend = self.load("serialiser_types")

        # map every name of a serialiser to its device type
        device_type_by_name = {}
        for names in serial_sync.values():
            device_types = [n.removeprefix(self.serial_sync_namespace) for n in names
                            if n.startswith(self.serial_sync_namespace)]
            if device_types:
                device_type_by_name.update(dict.fromkeys(names, device_types[0]))

        portable_types = {}
        for product_type, names in itertools.chain(serial_sync.items(), default_backend.items()):
            device_type = next((device_type_by_name[n] for n in names if n in device_type_by_name), None)
            if device_type is not None:
                portable_types[without_whitespace(product_type)] = self.placeholder_namespace + device_type

        return portable_types


def without_whitespace(cpp_type):
    """A C++ type name without whitespace, so that "A<B<C> >" and "A<B<C>>" compare equal."""
    return "".join(cpp_type.split())


def is_device_product(product):
    """Whether a product dump entry is an Alpaka device product (edm::DeviceProduct<T>)."""
    return product["type"].startswith("edm::DeviceProduct")


def annotate_portable_types(products_by_module, portable_types, process):
    """
    Add a "portable_type" key to each Alpaka product, with the type name that
    MPISenderPortable/MPIReceiverPortable must use. `portable_types` is the
    result of SerialiserTypeGetter.

    On a GPU, an Alpaka module registers a device product and its host copy,
    so the product dump lists both, although the framework creates the host
    copy only when a module consumes it. On a CPU, the module registers only a
    host product. The portable type names keep the generated configurations
    the same on both kinds of machine.

    A product gets the key if a serialiser exists for its type, and if it
    comes from an Alpaka module that may run on a GPU. A module that puts a
    device product counts as such a module, also when its type names the
    backend explicitly (e.g. "alpaka_cuda_async::..."), so that its host
    copies get the key too.

    A dump on a CPU cannot tell a host copy from a host product that an Alpaka
    module puts directly, so the second kind gets the key too. On a GPU, the
    portable MPI modules then move the device product that the framework copies
    implicitly from the host product. The copy exists only if the host type has
    a CopyToDevice specialisation, as PortableHostCollection and
    PortableHostObject do. Neither dump shows whether the specialisation
    exists, so a host type without one gets the key as well, and on a GPU the
    sender then finds no device product to move.
    """
    for module, products in products_by_module.items():
        alpaka_module = _may_run_on_gpu(process, module) or any(is_device_product(p) for p in products)
        for product in products:
            portable_type = portable_types.get(without_whitespace(product["type"]))
            if portable_type is not None and alpaka_module:
                product["portable_type"] = portable_type


def _may_run_on_gpu(process, module):
    """
    Whether `module` is an Alpaka module ("...@alpaka") that is not forced to
    run on serial_sync
    """
    definition = getattr(process, module, None)
    if not hasattr(definition, "type_") or not definition.type_().endswith("@alpaka"):
        return False

    backend = getattr(getattr(definition, "alpaka", None), "backend", None)
    return backend is None or backend.value() != "serial_sync"
