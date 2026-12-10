#!/bin/bash -e

# Configuration-level test of the HLT-based pixel alignment PCL in Phase-2:
# build the ALCA and ALCAHARVEST configurations (no input needed) and check the
# Phase-2 specific choices. The Run-3 ALCA configuration is checked as well, to
# make sure it is not affected.

function die { echo "FAILURE: $1"; exit 1; }

PH2_OPTS="--mc --conditions auto:phase2_realistic_T35 --era Phase2C26I13M9 --geometry ExtendedRun4D128 -n 10"

echo "=== Phase-2 ALCA step, ALCARECO and PromptCalibProd in the same process"
cmsDriver.py stepAlCaPh2 -s ALCA:TkAlHLTTracks+TkAlHLTTracksZMuMu+PromptCalibProdSiPixelAliHLTHGC \
    ${PH2_OPTS} --datatier ALCARECO --eventcontent ALCARECO --filein file:step2.root \
    --customise Alignment/CommonAlignmentProducer/customizeLSNumberFilterForRelVals.doNotFilterLS,Alignment/CommonAlignmentProducer/customizeSiPixelAliHLTForSameProcess.selectOnALCARECOPathsOfThisProcess \
    --python_filename alcaPh2_cfg.py --no_exec || die "cmsDriver Phase-2 ALCA"

python3 - <<'EOF' || die "Phase-2 ALCA checks"
exec(open('alcaPh2_cfg.py').read())
def check(cond, what):
    if not cond: raise SystemExit('check failed: ' + what)
p = process
# HLT inputs
check(p.ALCARECOTkAlHLTTracks.src.value() == 'hltGeneralTracks', 'TkAlHLTTracks input')
check(p.ALCARECOTkAlHLTTracksZMuMu.src.value() == 'hltGeneralTracks', 'TkAlHLTTracksZMuMu input')
check(p.ALCARECOTkAlHLTTracksZMuMuGoodMuons.src.value() == 'hltPhase2L3Muons', 'muon input')
for m in ('ALCARECOTkAlHLTTracks', 'ALCARECOTkAlHLTTracksZMuMu'):
    check(getattr(p, m).etaMin.value() == -4.0 and getattr(p, m).etaMax.value() == 4.0, m + ' |eta| < 4 acceptance')
# Phase-2 HLT pixel / vertex inputs of the ZMuMu ALCARECO and DQM
check(p.ALCARECOTkAlHLTPixelZMuMuVertexTracks.src.value() == 'hltPhase2PixelTracks', 'ZMuMu vertex tracks input')
check(p.ALCARECOTkAlHLTPixelZMuMuVertexTracks.vertices.value() == 'hltPhase2PixelVertices', 'ZMuMu vertices input')
check(p.ALCARECOTkAlHLTTracksZMuMuTkAlDQM.ReferenceTrackProducer.value() == 'hltGeneralTracks', 'ZMuMu DQM reference tracks')
check(p.ALCARECOTkAlHLTTracksZMuMuVtxDQM.vertices.value() == 'hltPhase2PixelVertices', 'ZMuMu DQM vertices')
check(p.ALCARECOTkAlHLTTracksZMuMuMassBiasDQM.vertices.value() == 'hltPhase2PixelVertices', 'ZMuMu mass-bias DQM vertices')
# no pixel template-quality cut with the Generic CPE of the HLT
for f in ('SiPixelAliTrackerTrackHitFilterHLTHG', 'SiPixelAliTrackerTrackHitFilterHLTHGDimuon'):
    check(not getattr(p, f).usePixelQualityFlag.value(), f + ' usePixelQualityFlag')
    check(getattr(p, f).removeDuplicateHits.value(), f + ' removeDuplicateHits')
    check(getattr(p, f).isPhase2.value(), f + ' isPhase2')
# no DCS filter in the Phase-2 sequences
check('ALCARECOTkAlHLTTracksDCSFilter' not in p.seqALCARECOTkAlHLTTracks.dumpPython(), 'DCS filter in TkAlHLTTracks')
check('ALCARECOTkAlHLTTracksZMuMuDCSFilter' not in p.seqALCARECOTkAlHLTTracksZMuMu.dumpPython(), 'DCS filter in TkAlHLTTracksZMuMu')
# event selection on the ALCARECO paths of the same process (selectOnALCARECOPathsOfThisProcess)
for f in ('ALCARECOTkAlMinBiasFilterForSiPixelAliHLTHG', 'ALCARECOTkAlZMuMuFilterForSiPixelAliHLT'):
    check(getattr(p, f).type_() == 'PathStatusFilter', f + ' type')
# refit ESProducers from the 75e33 menu, under the Run-3 labels
ttrhb = p.hltESPTTRHBWithTrackAngle
check(ttrhb.ComponentName.value() == 'hltESPTTRHBWithTrackAngle', 'TTRH builder name')
check(ttrhb.Phase2StripCPE.value() == 'Phase2StripCPEHLT', 'TTRH builder OT CPE')
check(ttrhb.StripCPE.value() == 'Fake' and ttrhb.Matcher.value() == 'Fake', 'TTRH builder strip CPE / matcher')
check(p.hltESPStripCPEfromTrackAngle.type_() == 'Phase2StripCPEESProducer', 'OT CPE producer')
check(p.hltESPStripCPEfromTrackAngle.ComponentType.value() + p.hltESPStripCPEfromTrackAngle.appendToDataLabel.value() == 'Phase2StripCPEHLT', 'OT CPE label')
check(p.hltESPPixelCPEGeneric.isPhase2.value(), 'pixel CPE isPhase2')
# Phase-2 HG alignables, the same for both Mille producers
for m in ('SiPixelAliMilleAlignmentProducerHLTHG', 'SiPixelAliMilleAlignmentProducerHLTHGDimuon'):
    check(list(getattr(p, m).ParameterBuilder.Selector.alignParams) == ['TrackerP2PXBLadder,111111', 'TrackerP2PXECPanel,111111'], m + ' alignParams')
# HG track selection over the full Inner Tracker acceptance
for m in ('SiPixelAliLooseSelectorHLTHG', 'SiPixelAliTrackSelectorHLTHG',
          'SiPixelAliLooseSelectorHLTHGDimuon', 'SiPixelAliTrackSelectorHLTHGDimuon'):
    check(getattr(p, m).etaMin.value() == -4.0 and getattr(p, m).etaMax.value() == 4.0, m + ' |eta| < 4')
check(p.SiPixelAliLooseSelectorHLTHG.pMin.value() == 0.0, 'HG min-bias loose selection p cut')
check(p.SiPixelAliTrackSelectorHLTHG.pMin.value() == 0.0 and p.SiPixelAliTrackSelectorHLTHG.ptMin.value() == 2.0, 'HG min-bias selection p/pT cuts')
print('Phase-2 ALCA checks passed')
EOF

echo "=== Phase-2 ALCA step, PromptCalibProd on ALCARECO from a previous process"
cmsDriver.py stepAlCaPh2Sep -s ALCA:PromptCalibProdSiPixelAliHLTHGC \
    ${PH2_OPTS} --datatier ALCARECO --eventcontent ALCARECO --filein file:TkAlHLTTracks.root \
    --python_filename alcaPh2Sep_cfg.py --no_exec || die "cmsDriver Phase-2 ALCA (separate process)"

python3 - <<'EOF' || die "Phase-2 ALCA (separate process) checks"
exec(open('alcaPh2Sep_cfg.py').read())
def check(cond, what):
    if not cond: raise SystemExit('check failed: ' + what)
# the era alone does not change the job topology: the previous-process TriggerResults are used
for f in ('ALCARECOTkAlMinBiasFilterForSiPixelAliHLTHG', 'ALCARECOTkAlZMuMuFilterForSiPixelAliHLT'):
    check(getattr(process, f).type_() == 'HLTHighLevel', f + ' type')
print('Phase-2 ALCA (separate process) checks passed')
EOF

echo "=== Phase-2 ALCAHARVEST step"
cmsDriver.py stepHarvestPh2 -s ALCAHARVEST:SiPixelAliHLTHGCombined \
    ${PH2_OPTS} --scenario pp --filein file:PromptCalibProdSiPixelAliHLTHGC.root \
    --customise Alignment/CommonAlignmentProducer/customizeLSNumberFilterForRelVals.lowerHitsPerStructureHLT \
    --python_filename harvestPh2_cfg.py --no_exec || die "cmsDriver Phase-2 ALCAHARVEST"

python3 - <<'EOF' || die "Phase-2 ALCAHARVEST checks"
exec(open('harvestPh2_cfg.py').read())
def check(cond, what):
    if not cond: raise SystemExit('check failed: ' + what)
pede = process.SiPixelAliPedeAlignmentProducerHLTHGCombined
check(list(pede.ParameterBuilder.Selector.alignParams) == ['TrackerP2PXBLadder,111111', 'TrackerP2PXECPanel,111111'], 'pede alignParams')
check('entries 10' in list(pede.algoConfig.pedeSteerer.options), 'lowerHitsPerStructureHLT')
print('Phase-2 ALCAHARVEST checks passed')
EOF

echo "=== Phase-2 low-granularity ALCA step, ALCARECO and PromptCalibProd in the same process"
cmsDriver.py stepAlCaLGPh2 -s ALCA:TkAlHLTTracks+PromptCalibProdSiPixelAliHLT \
    ${PH2_OPTS} --datatier ALCARECO --eventcontent ALCARECO --filein file:step2.root \
    --customise Alignment/CommonAlignmentProducer/customizeLSNumberFilterForRelVals.doNotFilterLS,Alignment/CommonAlignmentProducer/customizeSiPixelAliHLTForSameProcess.selectOnALCARECOPathsOfThisProcess \
    --python_filename alcaLGPh2_cfg.py --no_exec || die "cmsDriver Phase-2 LG ALCA"

python3 - <<'EOF' || die "Phase-2 LG ALCA checks"
exec(open('alcaLGPh2_cfg.py').read())
def check(cond, what):
    if not cond: raise SystemExit('check failed: ' + what)
p = process
check(p.ALCARECOTkAlMinBiasFilterForSiPixelAliHLT.type_() == 'PathStatusFilter', 'LG filter type')
check(p.ALCARECOTkAlMinBiasFilterForSiPixelAliHLT.logicalExpression.value() == 'pathALCARECOTkAlHLTTracks', 'LG filter path')
# the di-muon path is not scheduled here: its filter is left untouched
check(p.ALCARECOTkAlZMuMuFilterForSiPixelAliHLT.type_() == 'HLTHighLevel', 'di-muon filter untouched')
check(hasattr(p, 'ALCARECOStreamPromptCalibProdSiPixelAliHLT'), 'LG ALCARECO output module')
check(p.options.numberOfConcurrentLuminosityBlocks.value() == 1, 'LG: one concurrent lumi for the Mille producer')
check(p.SiPixelAliTrackerTrackHitFilterHLT.removeDuplicateHits.value(), 'LG removeDuplicateHits')
# LG track selection over the full Inner Tracker acceptance
for m in ('SiPixelAliLooseSelectorHLT', 'SiPixelAliTrackSelectorHLT'):
    check(getattr(p, m).etaMin.value() == -4.0 and getattr(p, m).etaMax.value() == 4.0, m + ' |eta| < 4')
check(p.SiPixelAliLooseSelectorHLT.pMin.value() == 0.0, 'LG min-bias loose selection p cut')
check(p.SiPixelAliTrackSelectorHLT.pMin.value() == 0.0 and p.SiPixelAliTrackSelectorHLT.ptMin.value() == 2.0, 'LG min-bias selection p/pT cuts')
_src = p.SiPixelAliLooseSelectorHLT.src.getModuleLabel()
check(_src in p.pathALCARECOTkAlHLTTracks.moduleNames(), 'LG input tracks (' + _src + ') produced on the scheduled TkAlHLTTracks path')
print('Phase-2 LG ALCA checks passed')
EOF

echo "=== Phase-2 low-granularity ALCAHARVEST step"
cmsDriver.py stepHarvestLGPh2 -s ALCAHARVEST:SiPixelAliHLT \
    ${PH2_OPTS} --scenario pp --filein file:PromptCalibProdSiPixelAliHLT.root \
    --customise Alignment/CommonAlignmentProducer/customizeLSNumberFilterForRelVals.lowerHitsPerStructureHLT \
    --python_filename harvestLGPh2_cfg.py --no_exec || die "cmsDriver Phase-2 LG ALCAHARVEST"

python3 - <<'EOF' || die "Phase-2 LG ALCAHARVEST checks"
exec(open('harvestLGPh2_cfg.py').read())
def check(cond, what):
    if not cond: raise SystemExit('check failed: ' + what)
pede = process.SiPixelAliPedeAlignmentProducerHLT
check(pede.trackerAlignmentRcdName.value() == 'TrackerAlignmentHLTRcd', 'LG record name')
check(not pede.algoConfig.MillePedeFileReader.isHG.value(), 'LG reader mode')
check('entries 10' in list(pede.algoConfig.pedeSteerer.options), 'LG lowerHitsPerStructureHLT')
check('TrackerAlignmentHLTRcd' in [r.record.value() for r in process.pclMetadataWriter.recordsToMap], 'LG metadata record')
print('Phase-2 LG ALCAHARVEST checks passed')
EOF

echo "=== Run-3 ALCA step (unchanged)"
cmsDriver.py stepAlCaRun3 -s ALCA:PromptCalibProdSiPixelAliHLTHGC \
    --data --conditions auto:run3_data_express --era Run3_2024 --scenario pp -n 10 \
    --datatier ALCARECO --eventcontent ALCARECO --filein file:TkAlHLTTracks.root \
    --python_filename alcaRun3_cfg.py --no_exec || die "cmsDriver Run-3 ALCA"

python3 - <<'EOF' || die "Run-3 ALCA checks"
exec(open('alcaRun3_cfg.py').read())
def check(cond, what):
    if not cond: raise SystemExit('check failed: ' + what)
p = process
for f in ('ALCARECOTkAlMinBiasFilterForSiPixelAliHLTHG', 'ALCARECOTkAlZMuMuFilterForSiPixelAliHLT'):
    check(getattr(p, f).type_() == 'HLTHighLevel', f + ' type')
check(p.hltESPTTRHBWithTrackAngle.StripCPE.value() != 'Fake', 'Run-3 TTRH builder')
check(p.ALCARECOTkAlHLTPixelZMuMuVertexTracks.src.value() == 'hltPixelTracks', 'Run-3 ZMuMu vertex tracks input')
check(not p.SiPixelAliTrackerTrackHitFilterHLTHG.usePixelQualityFlag.value(), 'Run-3 usePixelQualityFlag')
check(p.SiPixelAliLooseSelectorHLTHG.etaMax.value() == 2.6 and p.SiPixelAliLooseSelectorHLTHG.pMin.value() == 4.0, 'Run-3 HG min-bias loose selection')
check(p.SiPixelAliTrackSelectorHLTHG.pMin.value() == 8.0 and p.SiPixelAliTrackSelectorHLTHG.ptMin.value() == 1.0, 'Run-3 HG min-bias selection')
check(not p.SiPixelAliTrackerTrackHitFilterHLTHG.removeDuplicateHits.value(), 'Run-3 removeDuplicateHits')
check(p.hltESPStripCPEfromTrackAngle.type_() == 'StripCPEESProducer', 'Run-3 strip CPE')
check(list(p.SiPixelAliMilleAlignmentProducerHLTHG.ParameterBuilder.Selector.alignParams) == ['TrackerP1PXBLadder,111111', 'TrackerP1PXECPanel,111111'], 'Run-3 alignParams')
print('Run-3 ALCA checks passed')
EOF

echo "All checks passed"
