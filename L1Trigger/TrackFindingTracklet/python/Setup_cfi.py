# configuration for TrackTriggerSetup

import FWCore.ParameterSet.Config as cms

TrackFindingTracklet_params = cms.PSet (

  EnableTruncation = cms.bool( True ),

  # Parameter specifying simuation
  Sim = cms.PSet (
    NPar = cms.int32 ( 4 ), # use either 4 or 5 parameter fit in simulation
    DontFit = cms.bool( False ), # produces found tracks w recalculated paramater + cov matrix + chi2s + mva after DR
    KFStartsFromSeed = cms.bool( False ), # KF only tests projective combinatorics, no fake seed stub removal -- If True, currently has additional effect that doublet seeded tracks always fitted with 4-param KF fit.
    Chi2sWithTrackUncertainty = cms.bool( False ), # take track uncertainties into account when calculating chi2s
    SortByChi2 = cms.bool( False ), # sorts found tracks by chi2 over ndof before DR which keeps first unique track
    SeedTypeOrder = cms.vint32( 0, 2, 5, 4, 1, 7, 3, 6 ), # sort found tracks by seed type before DR which keeps first unique track
  ),

  # Parameter specifying outer tracker
  OT = cms.PSet (
    LimitPSBarrel = cms.double ( 125.0 ),                              # barrel layer limit r value to partition into PS and 2S region
    LimitsTiltedR = cms.vdouble(  30.0,  45.0,  60.0 ),                # barrel layer limit r value to partition into tilted and untilted region
    LimitsTiltedZ = cms.vdouble(  15.5,  25.0,  34.3 ),                # barrel layer limit |z| value to partition into tilted and untilted region
    LimitsPSDiksZ = cms.vdouble( 125.0, 150.0, 175.0, 200.0, 250.0 ),  # endcap disk limit |z| value to partition into PS and 2S region
    LimitsPSDiskR = cms.vdouble(  66.4,  66.4,  64.55, 64.55, 64.55 ), # endcap disk limit r value to partition into PS and 2S region
  ),

  # Parameter specifying Input Router
  IR = cms.PSet (
    ChannelsIn = cms.vint32( range(0, 48) ) # vector of DTC id indexed by connected IR module id
  ),

  # Parameter specifying Track Builder
  TB = cms.PSet (
    Freq = cms.double( 240.0 ), # f/w frequency in MHz
    MinZ = cms.double( 124.0 ), # smallest disk stub z position after TrackBuilder in cm
    MaxR = cms.double( 124.0 ), # biggest disk stub r position after TrackBuilder in cm
    InnerRadius = cms.double( 19.6 ), # smallest stub radius after TrackBuilder in cm
    NumChannel = cms.int32( 2 ), # number of output channel
    NumLayers = cms.int32( 11 ), # number of layers
    TiltedLayerLimitsZ = cms.vdouble( 15.5, 24.9, 34.3 ), # barrel layer limit z value in cm to partition into tilted and untilted region
    NumSeedTypes = cms.int32( 8 ), # number of seed Types
    NumSeedingLayers = cms.int32( 2 ), # number of layers used to form a seed
    SeedTypes = cms.vstring( "L1L2", "L2L3", "L3L4", "L5L6", "D1D2", "D3D4", "L1D1", "L2D1" ), # seed types used in tracklet algorithm (position gives int value)
    SeedTypesSeedLayers = cms.PSet ( # seeding layers of seed types using default layer id [barrel: 1-6, discs: 11-15]
      L1L2 = cms.vint32(  1,  2 ),
      L2L3 = cms.vint32(  2,  3 ),
      L3L4 = cms.vint32(  3,  4 ),
      L5L6 = cms.vint32(  5,  6 ),
      D1D2 = cms.vint32( 11, 12 ),
      D3D4 = cms.vint32( 13, 14 ),
      L1D1 = cms.vint32(  1, 11 ),
      L2D1 = cms.vint32(  2, 11 )
    ),
    SeedTypesProjectionLayers = cms.PSet ( # layers a seed types can project to using default layer id [barrel: 1-6, discs: 11-15]
      L1L2 = cms.vint32(  3,  4,  5,  6, 11, 12, 13, 14 ),
      L2L3 = cms.vint32(  1,  4,  5,  6, 11, 12, 13, 14 ),
      L3L4 = cms.vint32(  1,  2,  5,  6, 11, 12 ),
      L5L6 = cms.vint32(  1,  2,  3,  4 ),
      D1D2 = cms.vint32(  1,  2, 13, 14, 15 ),
      D3D4 = cms.vint32(  1, 11, 12, 15 ),
      L1D1 = cms.vint32( 12, 13, 14, 15 ),
      L2D1 = cms.vint32(  1, 12, 13, 14 )
    ),
    WidthsR       = cms.vint32(  7,  7, 12, 12 ), # number of bits used for stub r w.r.t layer/disk centre for module types (barrelPS, barrel2S, diskPS, disk2S) at TB output
    WidthsPhi     = cms.vint32( 12, 12, 12, 12 ), # number of bits used for stub phi residual for module types (barrelPS, barrel2S, diskPS, disk2S) at TB output
    WidthsRZ      = cms.vint32(  9,  9,  8,  8 ), # number of bits used for stub r (disk) or z (barrel) residual for module types (barrelPS, barrel2S, diskPS, disk2S) at TB output
    BaseShiftsR   = cms.vint32(  1,  1,  0,  0 ), #
    BaseShiftsPhi = cms.vint32(  3,  0,  3,  3 ), #
    BaseShiftsRZ  = cms.vint32(  0,  4,  0,  0 ), #
    WidthStubId   = cms.int32( 10 ), # number of Bits used to represent stubId
    WidthInv2R    = cms.int32( 14 ), # number of Bits used to represent inv2R
    WidthPhi0     = cms.int32( 18 ), # number of Bits used to represent phi0
    WidthZ0       = cms.int32( 11 ), # number of Bits used to represent z0
    WidthCot      = cms.int32( 15 ), # number of Bits used to represent cot
  ),

  # Parameter specifying All Stub processing
  ASP = cms.PSet (
    NumInput           = cms.int32( 48 ), #
    WidthStubId        = cms.int32(  7 ), # number of Bits used to represent stubId
    NumLayers          = cms.int32( 12 ), #
    NumChannelPerLayer = cms.int32(  4 ), #
    WidthsR     = cms.vint32 (  7,  7, 12,  7 ), # number of bits used for stub r w.r.t layer/disk centre for module types (barrelPS, barrel2S, diskPS, disk2S)
    WidthsZ     = cms.vint32 ( 12,  8,  7,  7 ), # number of bits used for stub z w.r.t layer/disk centre for module types (barrelPS, barrel2S, diskPS, disk2S)
    WidthsPhi   = cms.vint32 ( 14, 17, 14, 14 ), # number of bits used for stub phi w.r.t. region centre for module types (barrelPS, barrel2S, diskPS, disk2S)
    WidthsAlpha = cms.vint32 (  0,  0,  0,  4 ), # number of bits used for stub row number for module types (barrelPS, barrel2S, diskPS, disk2S)
    WidthsBend  = cms.vint32 (  3,  4,  3,  4 ), # number of bits used for stub bend number for module types (barrelPS, barrel2S, diskPS, disk2S)
    Mux = cms.VPSet (
      cms.PSet( Chan = cms.vint32(  0,  1) ),
      cms.PSet( Chan = cms.vint32(      2) ),
      cms.PSet( Chan = cms.vint32(      3) ), # L1A
      cms.PSet( Chan = cms.vint32(      4) ),
      cms.PSet( Chan = cms.vint32(      5) ),
      cms.PSet( Chan = cms.vint32(  6,  7) ), # L1B
      cms.PSet( Chan = cms.vint32(  8, 11) ),
      cms.PSet( Chan = cms.vint32(      9) ),
      cms.PSet( Chan = cms.vint32(     10) ), # L2
      cms.PSet( Chan = cms.vint32( 12, 15) ),
      cms.PSet( Chan = cms.vint32(     13) ),
      cms.PSet( Chan = cms.vint32(     14) ), # L3
      cms.PSet( Chan = cms.vint32( 16, 19) ),
      cms.PSet( Chan = cms.vint32(     17) ),
      cms.PSet( Chan = cms.vint32(     18) ), # L4
      cms.PSet( Chan = cms.vint32( 20, 23) ),
      cms.PSet( Chan = cms.vint32(     21) ),
      cms.PSet( Chan = cms.vint32(     22) ), # L5
      cms.PSet( Chan = cms.vint32( 24, 26) ),
      cms.PSet( Chan = cms.vint32( 25, 27) ), # L6
      cms.PSet( Chan = cms.vint32( 28, 30) ),
      cms.PSet( Chan = cms.vint32( 29, 31) ), # D1
      cms.PSet( Chan = cms.vint32( 32, 35) ),
      cms.PSet( Chan = cms.vint32(     33) ),
      cms.PSet( Chan = cms.vint32(     34) ), # D2
      cms.PSet( Chan = cms.vint32( 36, 38) ),
      cms.PSet( Chan = cms.vint32( 37, 39) ), # D3
      cms.PSet( Chan = cms.vint32( 40, 42) ),
      cms.PSet( Chan = cms.vint32( 41, 43) ), # D4
      cms.PSet( Chan = cms.vint32( 44, 46) ),
      cms.PSet( Chan = cms.vint32( 45, 47) )  # D5
    ),
  ),

  # Parameter specifying Track Multiplexer
  TM = cms.PSet (
    # The order here approximately dictates the order in which tracks enter the DR,
    # with DR keeping 1st track to arrive, in case two tracks are duplicate.
    MuxOrder = cms.vint32( 0, 1 ), # channel priority during merge
  ),

  # Parameter specifying Duplicate Removal
  DR = cms.PSet (
    # Next two options enable cheats that replace the tracklet digi output.
    UseASStubs           = cms.bool  ( False  ), # recalculates track parameter and stub residuals from AS stubs
    UseTTStubs           = cms.bool  ( False  ), # recalculates track parameter and stub residuals from TT stubs
    NumComparisonModules = cms.int32 (    32  ), # number of comparison modules used in each DR node
    MinIdenticalStubs    = cms.int32 (     3  ), # min number of shared stubs to identify duplicates
    WidthDPhi            = cms.int32 (     8  ), # number of Bits used to represent stub phi uncertainty in rad
    WidthDZ              = cms.int32 (    10  ), # number of Bits used to represent stub z uncertainty in cm
    BaseShiftDPhi        = cms.int32 (     1  ), # precision difference in powers of 2 between dPhi and phi
    BaseShiftDZ          = cms.int32 (     0  ), # precision difference in powers of 2 between dZ and z
    HalfLengthBarrel     = cms.double(   120. )  # half lengt of outer tracker barrel
  ),

  # Parmeter specifying KalmanFilter
  KF = cms.PSet (
    UseSimulation = cms.bool ( False ), # simulate KF instead of emulate
    MaxTracks     = cms.int32(    64 ), # max number of tracks a kf worker can process
    NumSeed       = cms.int32(     2 ), # number of layers to form a tracklet
    NumProj       = cms.int32(     5 ), # number of layers a found tracklet may cross
    MinLayers     = cms.int32(     4 ), # required number of layers to form a track
  ),

  # Parameter specifying Track Quality
  TQ = cms.PSet (
    Enable         = cms.bool ( True ), # enables MVA
    NumChannel     = cms.int32(    2 ), # number of output channel
    WidthChi21     = cms.int32(    8 ), # Number of bits used to represent chi2rphi
    WidthChi20     = cms.int32(    8 ), # Number of bits used to represent chi2rz
    BaseShiftChi21 = cms.int32(   -3 ), # Base of chi2rphi gets shifted by that power of 2 w.r.t 1
    BaseShiftChi20 = cms.int32(   -3 ), # Base of chi2rz gets shifted by that power of 2 w.r.t 1
    WidthInvV0     = cms.int32(   16 ), # Number of bits used for looked up inverse phi uncertainty squared
    WidthInvV1     = cms.int32(   16 ), # Number of bits used for looked up inverse z uncertainty squared
    WidthMVA       = cms.int32(    3 ), # number of bits used for mva
    BinEdges       = cms.vint32( -14142, -1990, -1126, -523, 0, 523, 1126, 1990, 14142 ) # f/w bin edge integer values to bin mva
  ),

  # Parmeter specifying Track Finding Processor 
  TFP = cms.PSet (
    WidthPhi0  = cms.int32( 12 ), # number of bist used for phi0
    WidthInvR  = cms.int32( 15 ), # number of bist used for invR
    WidthCot   = cms.int32( 16 ), # number of bist used for cot(theta)
    WidthZ0    = cms.int32( 12 ), # number of bist used for z0
    NumChannel = cms.int32(  2 ) # number of output links
  ),

)
