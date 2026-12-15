#ifndef CondFormats_MTDObjects_interface_MTDNavigationSoA_h
#define CondFormats_MTDObjects_interface_MTDNavigationSoA_h

// The MTD layers as the MTD reconstruction navigation sees them, for the portable MTD track extension
// (TrackExtenderWithMTDPortable). Built from MTDDetLayerGeometry by MTDNavigationESProducer.
//   btlLayer:          one row, the BTL layer cylinder and the bin finder of its rods in phi (MTDTrayBarrelLayer)
//   rods:              rows of BTL modules along z (MTDDetTray), in the order of the layer (sorted in phi)
//   btlModules:        the BTL modules of all rods, rod after rod, each rod in z order
//   etlDiscs:          one row per ETL disc (-z disc 1, -z disc 2, +z disc 1, +z disc 2), as the compatibility test of
//                      MTDSectorForwardDoubleLayer sees it: z of the front face, inner and outer radius, half-thickness
//   etlFaces:          two rows per disc (front, back face: MTDSectorForwardLayer): z, inner and outer radius,
//                      half-thickness, and its sectors (first row in etlSectors, number)
//   etlSectors:        the sectors of all faces, in the order of each face (MTDDetSector): plane (position, local
//                      axes), DiskSectorBounds (inner and outer radius, half phi extension, offset, half-thickness), and
//                      its modules (first row in etlSectorModules, number)
//   etlSectorModules:  the modules of all sectors, in the order of each sector: module index (below), ETL module row,
//                      and the neighbours of MTDTopology::hshiftETL / vshiftETL as indices within the sector (-1 none);
//                      also the modules of the sector sorted by the local y of their centre
//   etlModules:        the plane of every ETL module (row = ETL module index)
//   lookup:            module DetId -> module index, sorted by DetId (for a binary search)
// Module index: BTL module i -> i, ETL module j -> number of BTL modules + j (the cell of its hits in the event).
// Lengths in cm, angles in rad.

#include <cstdint>

#include "DataFormats/SoATemplate/interface/SoABlocks.h"
#include "DataFormats/SoATemplate/interface/SoALayout.h"

GENERATE_SOA_LAYOUT(MTDNavigationBtlLayerLayout,
                    SOA_COLUMN(float, radius),  // cylinder radius, half-length and half-thickness
                    SOA_COLUMN(float, halfLength),
                    SOA_COLUMN(float, halfThickness),
                    SOA_COLUMN(float, rodPhiOffset),  // PeriodicBinFinderInPhi: phi of the lower edge of rod 0
                    SOA_COLUMN(float, rodPhiStep),    // and the phi step between rods
                    SOA_COLUMN(bool, rodsOverlap),    // PhiBorderFinder::isPhiOverlapping
                    SOA_COLUMN(bool, rodsPeriodic))   // PhiBorderFinder::isPhiPeriodic

GENERATE_SOA_LAYOUT(MTDNavigationEtlDiscLayout,
                    SOA_COLUMN(float, frontZ),
                    SOA_COLUMN(float, rMin),
                    SOA_COLUMN(float, rMax),
                    SOA_COLUMN(float, halfThickness))

GENERATE_SOA_LAYOUT(MTDNavigationEtlFaceLayout,
                    SOA_COLUMN(float, z),
                    SOA_COLUMN(float, rMin),
                    SOA_COLUMN(float, rMax),
                    SOA_COLUMN(float, halfThickness),
                    SOA_COLUMN(int32_t, firstSector),
                    SOA_COLUMN(int32_t, numSectors))

GENERATE_SOA_LAYOUT(MTDNavigationEtlSectorLayout,
                    SOA_COLUMN(float, px),
                    SOA_COLUMN(float, py),
                    SOA_COLUMN(float, pz),
                    SOA_COLUMN(float, axX),
                    SOA_COLUMN(float, axY),
                    SOA_COLUMN(float, axZ),
                    SOA_COLUMN(float, ayX),
                    SOA_COLUMN(float, ayY),
                    SOA_COLUMN(float, ayZ),
                    SOA_COLUMN(float, rMin),
                    SOA_COLUMN(float, rMax),
                    SOA_COLUMN(float, phiHalfExtension),
                    SOA_COLUMN(float, offset),
                    SOA_COLUMN(float, halfThickness),
                    SOA_COLUMN(int32_t, firstModule),
                    SOA_COLUMN(int32_t, numModules))

GENERATE_SOA_LAYOUT(MTDNavigationEtlSectorModuleLayout,
                    SOA_COLUMN(int32_t, cell),       // module index (cell of its hits in the event)
                    SOA_COLUMN(int32_t, etlModule),  // row in etlModules
                    SOA_COLUMN(int32_t, left),       // hshiftETL(-1)
                    SOA_COLUMN(int32_t, right),      // hshiftETL(+1)
                    SOA_COLUMN(int32_t, down),       // vshiftETL(-1)
                    SOA_COLUMN(int32_t, downClosest),
                    SOA_COLUMN(int32_t, up),  // vshiftETL(+1)
                    SOA_COLUMN(int32_t, upClosest),
                    // the modules of the sector sorted by the local y of their centre in the sector plane, for the
                    // search of the closest module: row k of a sector holds the k-th module in that order (index
                    // within the sector) and its local y
                    SOA_COLUMN(int32_t, sortedByY),
                    SOA_COLUMN(float, sortedY))

// a module or rod plane: position, local axes, half-width, half-length and half-thickness
GENERATE_SOA_LAYOUT(MTDNavigationPlaneLayout,
                    SOA_COLUMN(float, px),
                    SOA_COLUMN(float, py),
                    SOA_COLUMN(float, pz),
                    SOA_COLUMN(float, axX),
                    SOA_COLUMN(float, axY),
                    SOA_COLUMN(float, axZ),
                    SOA_COLUMN(float, ayX),
                    SOA_COLUMN(float, ayY),
                    SOA_COLUMN(float, ayZ),
                    SOA_COLUMN(float, nX),
                    SOA_COLUMN(float, nY),
                    SOA_COLUMN(float, nZ),
                    SOA_COLUMN(float, halfX),
                    SOA_COLUMN(float, halfY),
                    SOA_COLUMN(int32_t, first),  // rods: first module; modules: rod
                    SOA_COLUMN(int32_t, count),  // rods: number of modules; modules: 0
                    SOA_COLUMN(float, border))   // rods: lower phi border (PhiBorderFinder); modules: 0

GENERATE_SOA_LAYOUT(MTDNavigationLookupLayout, SOA_COLUMN(uint32_t, detId), SOA_COLUMN(int32_t, module))

GENERATE_SOA_BLOCKS(MTDNavigationLayout,
                    SOA_BLOCK(btlLayer, MTDNavigationBtlLayerLayout),
                    SOA_BLOCK(rods, MTDNavigationPlaneLayout),
                    SOA_BLOCK(btlModules, MTDNavigationPlaneLayout),
                    SOA_BLOCK(etlDiscs, MTDNavigationEtlDiscLayout),
                    SOA_BLOCK(etlFaces, MTDNavigationEtlFaceLayout),
                    SOA_BLOCK(etlSectors, MTDNavigationEtlSectorLayout),
                    SOA_BLOCK(etlSectorModules, MTDNavigationEtlSectorModuleLayout),
                    SOA_BLOCK(etlModules, MTDNavigationPlaneLayout),
                    SOA_BLOCK(lookup, MTDNavigationLookupLayout))

using MTDNavigationPlaneSoA = MTDNavigationPlaneLayout<>;
using MTDNavigationEtlFaceSoA = MTDNavigationEtlFaceLayout<>;
using MTDNavigationEtlSectorSoA = MTDNavigationEtlSectorLayout<>;
using MTDNavigationEtlSectorModuleSoA = MTDNavigationEtlSectorModuleLayout<>;
using MTDNavigationSoA = MTDNavigationLayout<>;

#endif
