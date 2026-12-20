# Extend CMSSW to a fully distributed application

Let multiple CMSSW processes on the same or different machines coordinate event processing and transfer data products
over MPI.

The implementation is based on the following CMSSW modules.
Two are responsible for setting up the communication channels and coordinate the event processing:
  - the `MPIController`
  - the `MPISource`

and the others are responsible for the transfer of data products:
  - the `MPISender` and the `MPIReceiver`, for host data products;
  - the `MPISenderPortable` and the `MPIReceiverPortable`, which also move Alpaka device products.

The `MPIService` sets up MPI, and the `MPIConsistencyChecker` service checks the configurations of the processes when
the jobs start.

## `MPIController` class

The `MPIController` is an `EDProducer` running in a regular CMSSW process. After setting up the communication with an
`MPISource`, it transmits to it all EDM run, lumi and event transitions, and instructs the `MPISource` to replicate them
in the second process.


## `MPISource` class

The `MPISource` is a `Source` controlling the execution of a second CMSSW process. After setting up the communication
with an `MPIController`, it listens for EDM run, lumi and event transitions, and replicates them in its own process.


## `MPISender` class

The `MPISender` is an `EDProducer` that can read any number of collections of arbitrary types from the `Event`.
For each event, it first sends a metadata message describing the products to be transferred, including their number and
basic characteristics.

If a trivial serialiser is registered for the type of a product (with `DEFINE_TRIVIAL_SERIALISER_PLUGIN`), the data
are transferred directly from the product's memory regions. Otherwise, the product is serialised into a single buffer
using its ROOT dictionary. The regions and the buffer are sent to another process over the MPI communication channel.
Each non-empty region is sent as a separate message, and the empty regions are skipped, because the receiver computes the
same region sizes from the metadata. The untracked parameter `enableTrivialSerialisation = False` forces the ROOT
serialisation for all types, for benchmarking.

If the `activity` parameter names an `edm::PathStateToken` and the token is missing in the event (for example because
the path was stopped upstream), the sender marks the metadata with a negative product count, so that the receiver can
skip the transfers for that event.

The collections to be read from the `Event` are listed in the `products` parameter, one `PSet` per collection, with the
C++ `type` and the input tag (`name`) of the collection.


## `MPIReceiver` class

The `MPIReceiver` is an `EDProducer` that can receive any number of collections of arbitrary types over the MPI
communication channel. It first receives metadata, which is later used to initialise trivially copyable products and
allocate buffers for serialised products.

For trivially copyable products, the receiver initialises the target objects using the metadata and performs an
`MPI_Recv` for each non-empty memory region. For non-trivially copyable products, it receives the serialised buffer and
deserialises it using the corresponding ROOT dictionary.

All received products are put into the `Event`. The number, type and label of the collections to be produced is
determined by the module configuration.

For each collection, the `type` indicates the C++ type as understood by the ROOT dictionary, and the `label` indicates
the product instance label to be used for producing that collection into the `Event`.


## `MPISenderPortable` and `MPIReceiverPortable` classes

The `MPISenderPortable` and the `MPIReceiverPortable` are Alpaka modules with the same `upstream`, `instance`,
`activity` and `products` parameters as the `MPISender` and the `MPIReceiver`. They also move Alpaka device products,
if an Alpaka serialiser is registered for their type (with `DEFINE_TRIVIAL_SERIALISER_PORTABLE_PLUGIN`). The device
memory regions are passed directly to MPI, so the data are transferred from and to the GPU memory without a copy
through the host.

A device product is configured with the type `ALPAKA_ACCELERATOR_NAMESPACE::<device type>`. The modules replace
`ALPAKA_ACCELERATOR_NAMESPACE` with the namespace of their backend, so the same configuration runs on every backend.
When the device type has a copy to the host, the `MPIReceiverPortable` also produces the host copy of the received
product.


## `MPISender` and `MPIReceiver` instances

Both `MPISender` and `MPIReceiver` are configured with an instance value that is used to match one `MPISender` in one
process to one `MPIReceiver` in another process. Using different instance values allows the use of multiple pairs of
`MPISender`/`MPIReceiver` modules in a process.


## MPI communication channel

The `MPIController` and `MPISource` produce an `MPIToken`, a special data product that encapsulates the information
about the MPI communication channel.

Both `MPISender` and `MPIReceiver` obtain the MPI communication channel reading an `MPIToken` from the event, identified
by the `upstream` parameter.
They also produce a copy of the `MPIToken`, so other modules can consume it to declare a dependency on those modules.


## Testing

The `test/` directory contains the unit tests, listed in `test/BuildFile.xml`. They cover:
  - the transfer of the event transitions, with one or more followers and in round-robin mode;
  - the transfer of simple, complex, SoA and Alpaka device products, and of a filter decision through an
    `edm::PathStateToken`;
  - the error for a product without any serialisation mechanism, and streams that see no events;
  - the automatic configuration splitter.

## Automatic configuration splitter

In order to use MPI functionality in CMSSW, you need to create special configurations with MPI modules performing the
communication. Therefore we provide the ```edmMpiSplitConfig``` script, which splits any given python process
configuration into a *local* process and one or more *remote* processes. The options of each remote process are
separated by `:`.

The tool takes the modules to offload as a command line parameter and analyzes the data dependencies between the CMSSW
modules. It generates one configuration file for the local process and one for each remote process.

Modules specified for offloading will be moved to the remote process.
The data products that the modules of each process consume are automatically identified and forwarded between the
processes. The modules given with `--duplicate-modules` run in both processes, so their products are not forwarded.

The example command to offload GPU component of ECAL, HCAL and Pixels would be following:

```
edmMpiSplitConfig hlt.py --remote-modules hltEcalDigisSoA hltEcalUncalibRecHitSoA \
        hltHcalDigisSoA hltHbheRecoSoA hltParticleFlowRecHitHBHESoA hltParticleFlowClusterHBHESoA \
        hltSiPixelClustersSoA hltSiPixelRecHitsSoA hltPixelTracksSoA hltPixelVerticesSoA \
        --duplicate-modules hltHcalDigis hltOnlineBeamSpot   hltOnlineBeamSpotDevice \
        --output-local local_pixels.py \
        --output-remote remote_pixels.py
```

For more information about input parameters of the script you could run ```edmMpiSplitConfig -h```.

By default, `MPISender`/`MPIReceiver` move the data products. These modules cannot move Alpaka device products, so
only the host copies are moved. With `--use-portable-mpi-modules`, the splitter uses `MPISenderPortable` and
`MPIReceiverPortable` instead. These modules also move device products, if their type has an Alpaka serialiser. The
generated configurations write these types as `ALPAKA_ACCELERATOR_NAMESPACE::<device type>`. Therefore, the
configurations run on every backend, and do not depend on the presence of a GPU on the machine that runs the
splitter. To learn these names, the splitter runs a second short cmsRun job. The job writes the
`serialiser_types*.json` files into the `.edmMpiSplitConfig` directory. Each receiver takes a label of its own, and the
labels that the offloaded modules read become `EDAlias`es of the receivers.


## Current limitations

  - `MPIController` is a "one" module that supports only a single luminosity block at a time;
  - when the jobs start, the `MPIConsistencyChecker` checks that the number, types and order of the collections in the
    configuration of each `MPISender` match those of its `MPIReceiver`. The metadata message of each event is not
    checked against the configuration of the `MPIReceiver`.

The automatic configuration splitter has the following limitations:

  - the decision of an offloaded `EDFilter` is not sent back to the local process. The splitter stops with an error
    for an `EDFilter` in `--remote-modules`. An `EDFilter` in `--duplicate-modules` keeps its decision in the local
    process, and its remote copy is wrapped in `cms.ignore`;
  - each group of offloaded modules needs at least one module on a `Path` or `EndPath`. A module that is only in a
    `Task` can be offloaded together with a scheduled module that consumes it; offloaded alone, the splitter stops
    with an error;
  - a local module on no `Path` or `EndPath` (e.g. only in a `Task`) whose products an offloaded module reads runs on
    every event, because the `MPISender` prefetches its products before checking whether the offloaded modules run;
  - run, luminosity block and process block products are not forwarded. The splitter prints a warning;
  - with `--use-portable-mpi-modules`, a device product without an Alpaka serialiser cannot be moved to the other
    process. On a machine with a GPU, the splitter stops with an error. On a machine without a GPU, the splitter cannot
    detect the case, and the `MPIConsistencyChecker` stops the MPI job when it starts on a GPU;
  - with `--use-portable-mpi-modules`, a host product that an Alpaka module puts directly is moved as a device product
    if its type has an Alpaka serialiser. On a GPU, the framework copies such a product to the device only if its type
    has a `CopyToDevice` specialisation. Without one, no device product exists, and the `MPISenderPortable` does not
    send the data product;
  - with `--use-portable-mpi-modules`, the splitter recreates in the remote process each `EDAlias` through which
    offloaded modules read Alpaka products. The entry for an Alpaka product has the type `"*"`, so it covers every
    product that the module puts under the same product instance. If two modules of the same `EDAlias` put a product
    of the same type under the product instances of their entries, and the entries have the same
    `toProductInstance`, the remote process stops with an "EDAlias conflict", even if the original `EDAlias` takes
    that type from only one of the modules.


## Notes for future developments

  - check, for each event, that the collections sent by the `MPISender` match those expected by the `MPIReceiver`;
  - integrate filter decisions and GPU backend into the metadata message
  - let the configuration splitter send the decision of an offloaded `EDFilter` back to the local process;
  - let the configuration splitter offload groups made only of modules that are on no `Path` or `EndPath`;
  - improve the `MPIController` to be a `global` module rather than a `one` module;
  - let an `MPISource` accept connections and events from multiple `MPIController` modules in different jobs;
  - support multiple concurrent runs and luminosity blocks, up to a given maximum;
  - when a run, luminosity block or event is received, check that they belong to the same `ProcessingHistory` as the
    ongoing run?
