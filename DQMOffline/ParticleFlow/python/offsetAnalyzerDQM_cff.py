import FWCore.ParameterSet.Config as cms
import Validation.RecoParticleFlow.defaults_cfi as default
from DQMServices.Core.DQMEDAnalyzer import DQMEDAnalyzer
from DQMServices.Core.DQMEDHarvester import DQMEDHarvester

def plotPSet(name, title, dir, nx, x0, x1, ny=0, y0=0, y1=0, vx=[0], vy=[0]):
    return cms.PSet(
        name = cms.string(name),
        title = cms.string(title),
        dir = cms.string(dir),
        nx = cms.uint32(nx),
        x0 = cms.double(x0),
        x1 = cms.double(x1),
        ny = cms.uint32(ny),
        y0 = cms.double(y0),
        y1 = cms.double(y1),
        vx = cms.vdouble(vx),
        vy = cms.vdouble(vy)
    )

def createOffsetVPSet():
    plots = []
    murange = range( default.muLowOffset, default.muHighOffset )
    npvrange = range( default.npvLowOffset, default.npvHighOffset )

    for pftype in default.candidateType :
        for mu in murange :
            name = default.offset_name( "mu", mu, pftype )
            plots += [ plotPSet(
                name,
                name+";#eta;<Offset Energy_{T}> [GeV]",
                "muPlots/mu{0}".format(mu),
                #variable xbinning
                0, 0, 0, default.eBinsOffset, default.eLowOffset, default.eHighOffset,
                default.etaBinsOffset
            )]

        for npv in npvrange :
            name = default.offset_name( "npv", npv, pftype )
            plots += [ plotPSet(
                name,
                name+";#eta;<Offset Energy_{T}> [GeV]",
                "npvPlots/npv{0}".format(npv),
                #variable xbinning
                0, 0, 0, default.eBinsOffset, default.eLowOffset, default.eHighOffset,
                default.etaBinsOffset
            )]
    return plots

def createTH1DVPSet(muHigh=default.muHighOffset, npvHigh=default.npvHighOffset):
    plots = []
    #hname, title, xmax
    toplot = ( ("mu", "#mu", 0, muHigh), ("npv", "N_{PV}", 0, npvHigh),
            ("pv_z", "z_{PV}", -default.pvzHighOffset, default.pvzHighOffset))

    for hname, title, xmin, xmax in toplot :
        plots += [ plotPSet(
                hname,
                hname + ";" + title,
                "",
                xmax-xmin, xmin, xmax
            )]
    return plots

offsetAnalyzerDQM = DQMEDAnalyzer("OffsetAnalyzerDQM",
    dqmDir = cms.string("ParticleFlow/Offset/"),
    pvTag = cms.InputTag('offlinePrimaryVertices'),
    muTag = cms.InputTag('addPileupInfo'),
    pfTag = cms.InputTag('particleFlow'),

    pdgKeys = cms.vuint32( default.candidateDict.keys() ),
    pdgStrs = cms.vstring( default.candidateDict.values() ),

    offsetPlotBaseName = cms.string(default.offsetPlotBaseName),
    offsetPlots = cms.VPSet( createOffsetVPSet() ),
    th1dPlots = cms.VPSet( createTH1DVPSet() ),

    pftypes = cms.vstring( default.candidateType ),
    etabins = cms.vdouble( default.etaBinsOffset ),
    muHigh = cms.untracked.int32( default.muHighOffset ),
    npvHigh = cms.untracked.int32( default.npvHighOffset )
)

offsetAnalyzerMiniAODDQM = offsetAnalyzerDQM.clone(
    dqmDir = "ParticleFlow/MiniAOD/Offset/",
    pvTag = 'offlineSlimmedPrimaryVertices',
    muTag = 'slimmedAddPileupInfo',
    pfTag = 'packedPFCandidates',
)

offsetDQMPostProcessor = DQMEDHarvester("OffsetDQMPostProcessor",
    offsetPlotBaseName = cms.string( default.offsetPlotBaseName ),
    offsetDir = cms.string( "ParticleFlow/Offset/" ),
    offsetVariableTypes = cms.vstring( default.offsetVariableType ),
    offsetR = cms.untracked.double( default.offsetR ),
    pftypes = cms.vstring( default.candidateType ),                                        
    muHigh = cms.untracked.int32( default.muHighOffset ),
    npvHigh = cms.untracked.int32( default.npvHighOffset )
)

offsetDQMPostProcessorMiniAOD = offsetDQMPostProcessor.clone(
    offsetDir = "ParticleFlow/MiniAOD/Offset/"
)
