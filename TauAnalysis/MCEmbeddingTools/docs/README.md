# Tau embedding method

The Tau Embedding runs in four steps:

1. Selection events with two muons
2. Cleaning the events from the two muons
3. Simulating the Z -> tau tau events
4. Merging the Simulated and Cleaned event

The RECO sequence must be run through for all these steps.
The input of the first step must be RAW, and the inputs of the other samples are the outputs of the step before.

1. **Selection**

   The FILTER step adds the code to select events with two muons suited for tau embedding and produces a collection where those muons are stored (The selector stores copies of the two selected PAT muons in *selectedMuonsForEmbedding*).

   ```bash
   cmsDriver.py \
      --step RAW2DIGI,L1Reco,RECO,PAT,FILTER:TauAnalysis/MCEmbeddingTools/Selection_FILTER_cff.makePatMuonsZmumuSelection \
      --processName SELECT \
      --data \
      --scenario pp \
      --eventcontent TauEmbeddingSelection \
      --datatier RAWRECO \
      --conditions ... \
      --era ... \
      --filein ... \
      --fileout ...
   ```

2. **Cleaning**

   Cleaning removes the detector deposits associated with the selected muons. It modifies the RECO sequence to use the embedding cleaning producers. To achieve this the `tau_embedding_cleaning` process modifier has to be used.
   
   ```bash
   cmsDriver.py \
      --step RAW2DIGI,L1Reco,RECO \
      --processName CLEAN \
      --data \
      --scenario pp \
      --eventcontent TauEmbeddingCleaning \
      --datatier RAWRECO \
      --procModifiers tau_embedding_cleaning \
      --era ... \
      --conditions ... \
      --filein ... \
      --fileout ...
   ```

3. **LHE production**

   The LHEProducer is run to generate the LHE file for the Z -> tau tau events in the USER step.

   This step can be modified using the following `--procModifiers` options:
   - `tau_embedding_mu_to_mu`: Muons are simulated instead of a taus. That means this method is replacing a muon with a simulated muon. This is very useful for the validation of the method and for calculating some corrections.
   - `tau_embedding_mu_to_e`: Electrons are simulated instead of taus. This is used to calculate corrections.
   
   ```bash
   cmsDriver.py \
      --step USER:TauAnalysis/MCEmbeddingTools/LHE_USER_cff.embeddingLHEProducerTask \
      --processName LHEembedding \
      --data \
      --scenario pp \
      --eventcontent TauEmbeddingCleaning \
      --datatier RAWRECO \
      --procModifiers tau_embedding_mu_to_mu \
      --era ... \
      --conditions ... \
      --filein ... \
      --fileout ...
   ```

4. **Simulation**

   The generation of the Z -> tau tau events, the detector simulation, the trigger simulation (HLT) and the reconstruction of the simulated taus run together in one step.
   The beamspot needs to be set to the one measured in the data. For the generation, the HLT and the reconstruction also the vertex is set to the one measured in the data.

   The generation is done with the Pythia8Hadronizer. The input is the output of the LHE step.
   The `embeddingHLTCustomiser` adjusts the HLT to the embedding (beamspot and vertex taken from the data, detector state filters disabled) and makes sure that the HLT only runs on events which passed the generator filter.

   The HLT needs to be run with the same menu which was used to record the data. Therefore, this step needs to be run in a CMSSW version in which this HLT menu is still available, which may be an older version than the one used for the other steps.
   As the HLT runs in the same step as the generation, the detector simulation and the reconstruction, the whole simulation step runs in this CMSSW version.
   The example below and the tests in the `test` folder use the `Fake2` menu (`HLT:Fake2`) instead, which is available in all CMSSW versions. For the production, replace it with the menu which was used to record the data.

   This step needs to be modified using the following `--procModifiers` options to specify the final state of the taus:
   - `tau_embedding_emu`: One tau decays to an electron and the other to a muon.
   - `tau_embedding_etauh`: One tau decays to an electron and the other to a hadronic tau decay.
   - `tau_embedding_mutauh`: One tau decays to a muon and the other to a hadronic tau decay.
   - `tau_embedding_tauhtauh`: Both taus decay to hadronic tau decays.
   - `tau_embedding_mu_to_e`: Must also be specified in the LHE step. Simulates electrons instead of a taus.
   - `tau_embedding_mu_to_mu`: Must also be specified in the LHE step. Simulates muons instead of a taus.

   ```bash
   cmsDriver.py TauAnalysis/MCEmbeddingTools/python/Simulation_GEN_cfi.py \
      --step GEN,SIM,DIGI,L1,DIGI2RAW,HLT:Fake2+TauAnalysis/MCEmbeddingTools/Simulation_HLT_customiser_cff.embeddingHLTCustomiser,RAW2DIGI,L1Reco,RECO,RECOSIM \
      --processName SIMembedding \
      --mc \
      --beamspot DBrealistic \
      --geometry DB:Extended \
      --eventcontent TauEmbeddingSimReco \
      --datatier RAW-RECO-SIM \
      --procModifiers tau_embedding_sim,tau_embedding_mutauh \
      --era ... \
      --conditions ... \
      --filein ... \
      --fileout ...
   ```

5. **Merge**

   In the last step the simulated Z -> tau tau events are merged with the cleaned events from the second step. The output is a MINIAODSIM file.

   ```bash
   cmsDriver.py \
      --step USER:TauAnalysis/MCEmbeddingTools/Merging_USER_cff.merge_step,PAT \
      --processName MERGE \
      --data \
      --scenario pp \
      --eventcontent TauEmbeddingMergeMINIAOD \
      --datatier USER \
      --procModifiers tau_embedding_merging \
      --inputCommands 'keep *_*_*_*' \
      --conditions ... \
      --era ... \
      --filein ... \
      --fileout ...
   ```

6. **NanoAOD**

   If you want to create a NanoAOD file you can use the following command, so that a special table with information about the initial muons and event is included.
   The standard NanoAOD event content is used, as it already keeps all tables and the trigger results of all processes.

   - `--eventcontent NANOAODSIM` writes a flat NanoAOD file, which can be used directly in an analysis. This is used in the tests in the `test` folder.
   - `--eventcontent NANOEDMAODSIM` writes the NanoAOD in the EDM format. This is needed for the central production, where the EDM files are merged and converted to flat NanoAOD files in the merge step. This is used in the RelVal workflows.

   In both cases the `--datatier` has to be `NANOAODSIM`.

   ```bash
   cmsDriver.py \
      --step NANO:@TauEmbedding \
      --data \
      --scenario pp \
      --eventcontent NANOAODSIM \
      --datatier NANOAODSIM \
      --procModifiers tau_embedding_merging \
      --conditions ... \
      --era ... \
      --filein ... \
      --fileout ...
   ```

You can find some working examples for different eras and CMSSW versions in this folder and in the test folder.