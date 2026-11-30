#!/bin/bash
# Run the 2024 embedding workflow with separate cleaning and LHE steps
# author: Christian Winter (christian.winter@cern.ch)
# TODO: move the dataset to a more persistent and for cmssw accessible place than a private EOS user folder

# print the exit status before exiting
function die {
    echo $1: status $2
    exit $2
}

## This is a dataset from the CMSSW integration file catalog (IBEos) from the release validation tests (runTheMatrix.py)
dataset="root://cmsdcache-kit-disk.gridka.de:1094//store/data/Run2024C/Muon0/RAW/v1/000/380/115/00000/0d211983-8bc1-429d-a2e0-4955b69935aa.root"

echo "################ Selection ################"
cmsDriver.py \
    --step RAW2DIGI,L1Reco,RECO,PAT,FILTER:TauAnalysis/MCEmbeddingTools/Selection_FILTER_cff.makePatMuonsZmumuSelection \
    --processName SELECT \
    --data \
    --scenario pp \
    --conditions auto:run3_data \
    --era Run3_2024 \
    --eventcontent TauEmbeddingSelection \
    --datatier RAW-RECO \
    --filein $dataset \
    --fileout file:selection.root \
    -n 100 \
    --python_filename selection.py || die 'Failure during selecting step' $?

echo "################ Cleaning ################"
cmsDriver.py \
    --step RAW2DIGI,L1Reco,RECO \
    --processName CLEAN \
    --data \
    --scenario pp \
    --conditions auto:run3_data \
    --era Run3_2024 \
    --eventcontent TauEmbeddingCleaning \
    --datatier RAW-RECO \
    --procModifiers tau_embedding_cleaning \
    --filein file:selection.root \
    --fileout file:cleaned.root \
    -n -1 \
    --python_filename cleaning.py || die 'Failure during cleaning step' $?

echo "################ LHE production ################"
cmsDriver.py \
    --step USER:TauAnalysis/MCEmbeddingTools/LHE_USER_cff.embeddingLHEProducerTask \
    --processName LHEembedding \
    --data \
    --scenario pp \
    --conditions auto:run3_data \
    --era Run3_2024 \
    --eventcontent TauEmbeddingCleaning \
    --datatier RAW-RECO \
    --procModifiers tau_embedding_emu \
    --filein file:cleaned.root \
    --fileout file:lhe.root \
    -n -1 \
    --python_filename lheproduction.py || die 'Failure during LHE step' $?

# Simulation (MC & Detector)
echo "################ Simulation (MC & Detector) ################"
cmsDriver.py TauAnalysis/MCEmbeddingTools/python/Simulation_GEN_cfi.py \
    --step GEN,SIM,DIGI,L1,DIGI2RAW \
    --processName SIMembeddingpreHLT \
    --mc \
    --beamspot DBrealistic \
    --geometry DB:Extended \
    --era Run3_2024 \
    --conditions auto:phase1_2024_realistic \
    --eventcontent TauEmbeddingSimGen \
    --datatier GEN-SIM-RAW \
    --procModifiers tau_embedding_sim,tau_embedding_emu \
    --filein file:lhe.root \
    --fileout file:simulated_and_cleaned_prehlt.root \
    -n -1 \
    --python_filename generator_preHLT.py || die 'Failure during MC & Detector simulation step' $?

# Simulation (Trigger)
echo "################ Simulation (Trigger) ################"
cmsDriver.py \
    --step HLT:Fake2+TauAnalysis/MCEmbeddingTools/Simulation_HLT_customiser_cff.embeddingHLTCustomiser \
    --processName SIMembeddingHLT \
    --mc \
    --beamspot DBrealistic \
    --geometry DB:Extended \
    --era Run3_2024 \
    --conditions auto:phase1_2024_realistic \
    --eventcontent TauEmbeddingSimHLT \
    --datatier GEN-SIM-RAW \
    --filein file:simulated_and_cleaned_prehlt.root \
    --fileout file:simulated_and_cleaned_hlt.root \
    -n -1 \
    --python_filename generator_HLT.py || die 'Failure during Fake Trigger simulation step' $?

# Simulation (Reconstruction)
echo "################ Simulation (Reconstruction) ################"
cmsDriver.py \
    --step RAW2DIGI,L1Reco,RECO,RECOSIM \
    --processName SIMembedding \
    --mc \
    --beamspot DBrealistic \
    --geometry DB:Extended \
    --era Run3_2024 \
    --conditions auto:phase1_2024_realistic \
    --eventcontent TauEmbeddingSimReco \
    --datatier RAW-RECO-SIM \
    --procModifiers tau_embedding_sim \
    --filein file:simulated_and_cleaned_hlt.root \
    --fileout file:simulated_and_cleaned_posthlt.root \
    -n -1 \
    --python_filename generator_postHLT.py || die 'Failure during reconstruction simulation step' $?

# Merging
echo "################ Merging ################"
cmsDriver.py \
    --step USER:TauAnalysis/MCEmbeddingTools/Merging_USER_cff.merge_step,PAT \
    --processName MERGE \
    --data \
    --scenario pp \
    --conditions auto:run3_data \
    --era Run3_2024 \
    --eventcontent TauEmbeddingMergeMINIAOD \
    --datatier USER \
    --procModifiers tau_embedding_merging \
    --inputCommands 'keep *_*_*_*' \
    --filein file:simulated_and_cleaned_posthlt.root \
    --fileout file:merged.root \
    -n -1 \
    --python_filename merging.py || die 'Failure during the merging step' $?

# NanoAOD Production
echo "################ NanoAOD Production ################"
cmsDriver.py \
    --step NANO:@TauEmbedding \
    --scenario pp \
    --data \
    --conditions auto:run3_data \
    --era Run3_2024 \
    --eventcontent TauEmbeddingNANOAOD \
    --datatier NANOAODSIM \
    --procModifiers tau_embedding_merging \
    --filein file:merged.root \
    --fileout file:merged_nano.root \
    -n -1 \
    --python_filename embedding_nanoAOD.py || die 'Failure during the nanoAOD step' $?
