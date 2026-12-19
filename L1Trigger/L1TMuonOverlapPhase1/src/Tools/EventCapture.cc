/*
 * EventCapture.cpp
 *
 *  Created on: Oct 23, 2019
 *      Author: kbunkow
 */

#include "L1Trigger/L1TMuonOverlapPhase1/interface/Tools/EventCapture.h"
#include "L1Trigger/L1TMuonOverlapPhase1/interface/Omtf/OmtfName.h"
#include "L1Trigger/L1TMuonOverlapPhase1/interface/Omtf/OMTFinputMaker.h"

#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"

#include "SimDataFormats/Track/interface/SimTrackContainer.h"

#include <memory>
#include <sstream>

EventCapture::EventCapture(const edm::ParameterSet& edmCfg,
                           const OMTFConfiguration* omtfConfig,
                           CandidateSimMuonMatcher* candidateSimMuonMatcher,
                           const MuonGeometryTokens& muonGeometryTokens,
                           const GoldenPatternVec<GoldenPattern>* gps)
    : omtfConfig(omtfConfig),
      goldenPatterns(gps),
      candidateSimMuonMatcher(candidateSimMuonMatcher),
      inputInProcs(omtfConfig->processorCnt()),
      algoMuonsInProcs(omtfConfig->processorCnt()),
      gbCandidatesInProcs(omtfConfig->processorCnt()) {
  if (edmCfg.exists("simTracksTag"))
    simTracksTag = edmCfg.getParameter<edm::InputTag>("simTracksTag");
  else
    edm::LogImportant("OMTFReconstruction")
        << "EventCapture::EventCapture: no InputTag simTracksTag found" << std::endl;

  //stubsSimHitsMatcher works only with the trackingParticle, because only them are stored in the pilup events
  //if (this->candidateSimMuonMatcher && edmCfg.exists("trackingParticleTag"))
  //  stubsSimHitsMatcher = std::make_unique<StubsSimHitsMatcher>(edmCfg, omtfConfig, muonGeometryTokens);
}

EventCapture::~EventCapture() {
  // TODO Auto-generated destructor stub
}

void EventCapture::beginRun(edm::EventSetup const& eventSetup) {
  if (stubsSimHitsMatcher)
    stubsSimHitsMatcher->beginRun(eventSetup);
}

void EventCapture::observeEventBegin(const edm::Event& event) {
  edm::LogImportant("l1tOmtfEventPrint") << "EventCapture::observeEventBegin event " << event.id() << " auxBx "
                                         << event.eventAuxiliary().bunchCrossing() << " auxBx " << event.bunchCrossing()
                                         << "*************************" << std::endl;
  simMuons.clear();

  if (!simTracksTag.label().empty()) {
    edm::Handle<edm::SimTrackContainer> simTraksHandle;
    event.getByLabel(simTracksTag, simTraksHandle);

    for (unsigned int iSimTrack = 0; iSimTrack != simTraksHandle->size(); iSimTrack++) {
      if (std::abs((*simTraksHandle.product())[iSimTrack].type()) == 13)
        simMuons.emplace_back(simTraksHandle, iSimTrack);
    }
  }

  for (auto& input : inputInProcs)
    input.reset();

  for (auto& algoMuonsInProc : algoMuonsInProcs)
    algoMuonsInProc.clear();

  for (auto& gbCandidatesInProc : gbCandidatesInProcs)
    gbCandidatesInProc.clear();
}

void EventCapture::observeProcesorEmulation(unsigned int iProcessor,
                                            l1t::tftype mtfType,
                                            const std::shared_ptr<OMTFinput>& input,
                                            const AlgoMuons& algoCandidates,
                                            const AlgoMuons& gbCandidates,
                                            const FinalMuons& finalMuons) {
  unsigned int procIndx = omtfConfig->getProcIndx(iProcessor, mtfType);
  edm::LogImportant("l1tOmtfEventPrint") << "EventCapture::observeProcesorEmulation : iProcessor" << iProcessor
                                         << " mtfType " << mtfType << " procIndx " << procIndx << " OmtfName(procIndx) "
                                         << OmtfName(procIndx, omtfConfig) << " OmtfName(iProcessor, mtfType) "
                                         << OmtfName(iProcessor, mtfType, omtfConfig) << std::endl;
  inputInProcs[procIndx] = input;

  algoMuonsInProcs[procIndx] = algoCandidates;
  gbCandidatesInProcs[procIndx] = gbCandidates;
}

void EventCapture::observeEventEnd(const edm::Event& iEvent, FinalMuons& finalMuons) {
  std::ostringstream ostr;
  //filtering

  bool dump = false;

  if (candidateSimMuonMatcher) {
    std::vector<MatchingResult> matchingResults = candidateSimMuonMatcher->getMatchingResults();
    LogTrace("l1tOmtfEventPrint") << "matchingResults.size() " << matchingResults.size() << std::endl;

    //candidateSimMuonMatcher should use the  trackingParticles, because the simTracks are not stored for the pile-up events
    for (auto& matchingResult : matchingResults) {
      //TODO choose a condition, to print the desired candidates
      if (matchingResult.muonCand) {
        dump = true;
        bool runStubsSimHitsMatcher = false;
        if (matchingResult.trackingParticle) {
          auto trackingParticle = matchingResult.trackingParticle;
          ostr << "trackingParticle: eventId " << trackingParticle->eventId().event() << " pdgId " << std::setw(3)
               << trackingParticle->pdgId() << " trackId " << trackingParticle->g4Tracks().at(0).trackId() << " pt "
               << std::setw(9) << trackingParticle->pt()  //<<" Beta "<<simMuon->momentum().Beta()
               << " eta " << std::setw(9) << trackingParticle->momentum().eta() << " phi " << std::setw(9)
               << trackingParticle->momentum().phi() << std::endl;
        } else if (matchingResult.simTrack) {
          runStubsSimHitsMatcher = true;
          ostr << "SimMuon: eventId " << matchingResult.simTrack->eventId().event() << " pdgId " << std::setw(3)
               << matchingResult.simTrack->type() << " pt " << std::setw(9)
               << matchingResult.simTrack->momentum().pt()  //<<" Beta "<<simMuon->momentum().Beta()
               << " eta " << std::setw(9) << matchingResult.simTrack->momentum().eta() << " phi " << std::setw(9)
               << matchingResult.simTrack->momentum().phi() << std::endl;
          //TODO choose a condition, to print the desired candidates
          if (matchingResult.simTrack->eventId().event() == 0 &&
              std::abs(matchingResult.simTrack->momentum().eta()) > 0.82 &&
              std::abs(matchingResult.simTrack->momentum().eta()) < 1.24) {
            //&& matchingResult.simTrack->momentum().pt() >= 22. &&
            //matchingResult.muonCand != nullptr && matchingResult.muonCand->hwPt() < 47) {
            dump = true;
          }
        } else {
          ostr << "no simMuon ";
          runStubsSimHitsMatcher = true;
        }
        ostr << "matched to: " << std::endl;
        auto finalCandidate = matchingResult.muonCand;
        ostr << " hwPt "
             << matchingResult.muonCand->getAlgoMuon()->getPtConstr()
             //<< " hwUPt " << matchingResult.muonCand->getAlgoMuon()->getPtUnconstr()
             << " hwUPt "
             << matchingResult.muonCand->getPtUnconstrGmt()
             //<< " hwSign " << matchingResult.muonCand->getAlgoMuon()->getChargeConstr()
             << " hwSign " << matchingResult.muonCand->getSign() << " hwQual " << matchingResult.muonCand->getQuality()
             << " hwEta "
             << std::setw(4)
             //<< matchingResult.muonCand->getAlgoMuon()->getEtaHw() << std::setw(4) << " hwPhi " << matchingResult.muonCand->getAlgoMuon()->getPhi()
             << matchingResult.muonCand->getEtaGmt() << std::setw(4) << " hwPhi "
             << matchingResult.muonCand->getPhiGmt() << "    eta " << std::setw(9)
             << matchingResult.muonCand->getEtaRad() << " phi "
             << std::endl;  // << matchingResult.muonCand->getPhiRad() << std::endl;

        if (stubsSimHitsMatcher && runStubsSimHitsMatcher)
          stubsSimHitsMatcher->match(iEvent, matchingResult.muonCand, ostr);
      }
    }
  } else if (!simTracksTag.label().empty()) {
    dump = false;
    bool wasSimMuInOmtfPos = false;
    bool wasSimMuInOmtfNeg = false;
    for (auto& simMuon : simMuons) {
      //TODO choose a condition, to print the desired events
      if (simMuon->eventId().event() == 0 && std::abs(simMuon->momentum().eta()) > 0.82)
      //&& std::abs(simMuon->momentum().eta()) < 1.24 && simMuon->momentum().pt() >= 22.)
      {
        ostr << "SimMuon: eventId " << simMuon->eventId().event() << " pdgId " << std::setw(3) << simMuon->type()
             << " pt " << std::setw(9) << simMuon->momentum().pt()  //<<" Beta "<<simMuon->momentum().Beta()
             << " eta " << std::setw(9) << simMuon->momentum().eta() << " phi " << std::setw(9)
             << simMuon->momentum().phi() << std::endl;

        if (simMuon->momentum().eta() > 0)
          wasSimMuInOmtfPos = true;
        else
          wasSimMuInOmtfNeg = true;
      }
    }

    bool wasCandInNeg = false;
    bool wasCandInPos = false;

    for (auto& finalMuon : finalMuons) {
      //TODO choose a condition, to print the desired candidates
      if (  //finalCandidate.trackFinderType() == l1t::tftype::omtf_neg && finalCandidate.hwQual() >= 12 &&
          finalMuon->getAlgoMuon()->getPtConstr() < 47)
        wasCandInNeg = true;

      if (  //finalCandidate.trackFinderType() == l1t::tftype::omtf_pos && finalCandidate.hwQual() >= 12 &&
          finalMuon->getAlgoMuon()->getPtConstr() < 47)
        wasCandInPos = true;
    }

    if ((wasSimMuInOmtfNeg && wasCandInNeg))  //TODO
      dump = true;

    if ((wasSimMuInOmtfPos && wasCandInPos))  //TODO
      dump = true;
  } else {
    //TODO choose a condition, to print the desired candidates
    // an example of a simple cut, only on the canidate pt
    /*
    for (auto& finalCandidate : *finalCandidates) {
      if (finalCandidate.hwPt() < 41) {  //  finalCandidate.hwQual() >= 1  41
        dump = true;
      }
    } */
    //!!!!!!!!!!!!!!!!!!!!!!!! TODO dumps all events!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    dump = true;  //<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
  }

  if (!dump)
    return;

  ///printing

  edm::LogVerbatim("l1tOmtfEventPrint") << "##################### EventCapture::observeEventEnd - dump of event "
                                        << iEvent.id() << " bx " << iEvent.bunchCrossing()
                                        << " #####################################################" << std::endl;

  edm::LogVerbatim("l1tOmtfEventPrint") << ostr.str() << std::endl;  //printing sim muons

  edm::LogVerbatim("l1tOmtfEventPrint") << "finalCandidates " << std::endl;
  //for (int bx = finalCandidates->getFirstBX(); bx <= finalCandidates->getLastBX(); bx++)
  {
    for (auto& finalMuon : finalMuons) {
      int layerHits = finalMuon->getAlgoMuon()->getFiredLayerBits();
      std::bitset<18> layerHitBits(layerHits);

      edm::LogVerbatim("l1tOmtfEventPrint")
          << " bx " << finalMuon->getBx() << " hwPt "
          << finalMuon->getAlgoMuon()->getPtConstr()
          //<< " hwUPt " << finalMuon->getAlgoMuon()->getPtUnconstr()
          << " hwUPt " << finalMuon->getPtUnconstrGmt() << " hwSign " << finalMuon->getAlgoMuon()->getChargeConstr()
          << " hwQual "
          << finalMuon->getQuality()
          //<< " hwEta " << std::setw(4) << finalMuon->getAlgoMuon()->getEtaHw()
          << " hwEta " << std::setw(4)
          << finalMuon->getEtaGmt()  //////////////////////////////////////////////
          //<< std::setw(4) << " hwPhi " << finalMuon->getAlgoMuon()->getPhi()
          << std::setw(4) << " hwPhi " << finalMuon->getPhiGmt()   /////////////////////////////////////////////
          << "    eta " << std::setw(9) << finalMuon->getEtaRad()  ///////////////////////////////////////////
          << " phi " << std::setw(9) << finalMuon->getPhiRad() << " " << layerHitBits << " processor "
          << OmtfName(finalMuon->getProcessor(), finalMuon->trackFinderType(), omtfConfig) << std::endl;
    }
  }
  edm::LogVerbatim("l1tOmtfEventPrint") << std::endl;

  for (unsigned int iProc = 0; iProc < inputInProcs.size(); iProc++) {
    OmtfName board(iProc, omtfConfig);

    std::ostringstream ostrInput;
    if (inputInProcs[iProc]) {
      auto& omtfInput = *inputInProcs[iProc];
      int layersWithStubs = 0;
      for (auto& layer : omtfInput.getMuonStubs()) {
        for (auto& stub : layer) {
          bool layerFired = false;
          if (stub && (stub->type != MuonStub::Type::EMPTY)) {
            layerFired = true;

            auto globalPhiRad = omtfConfig->procPhiOmtfToPhiRad(iProc, stub->phiHw);
            ostrInput << (*stub) << " globalPhiRad " << globalPhiRad << std::endl;
          }
          if (layerFired)
            layersWithStubs++;
        }
      }

      if (layersWithStubs != 0) {
        edm::LogVerbatim("l1tOmtfEventPrint") << "\niProcessor " << iProc << " " << board.name()
                                              << " **************************************************" << std::endl;
        edm::LogVerbatim("l1tOmtfEventPrint") << ostrInput.str() << std::endl;
      }

      if (layersWithStubs < 2)
        continue;

      edm::LogVerbatim("l1tOmtfEventPrint") << *inputInProcs[iProc] << std::endl;

      edm::LogVerbatim("l1tOmtfEventPrint") << "algoMuons " << std::endl;
      //unsigned int procIndx = omtfConfig->getProcIndx(iProcessor, mtfType);
      for (auto& algoMuon : algoMuonsInProcs[iProc]) {
        if (algoMuon->isValid()) {
          edm::LogVerbatim("l1tOmtfEventPrint")
              << board.name() << " " << *algoMuon << " RefHitNum " << algoMuon->getRefHitNumber() << std::endl;
          edm::LogVerbatim("l1tOmtfEventPrint") << algoMuon->getGpResultConstr();
          if (algoMuon->getGpResultUnconstr().isValid())
            edm::LogVerbatim("l1tOmtfEventPrint")
                << "GpResultUnconstr " << algoMuon->getGoldenPaternUnconstr()->key() << "\n"
                << algoMuon->getGpResultUnconstr() << std::endl;

          if (goldenPatterns)  //watch out with the golden patterns
            for (auto& gp : *goldenPatterns) {
              if (gp->key().thePt == 0)
                continue;

              //printing GoldenPatternResult, uncomment if needed
              auto& gpResult = gp->getResults()[iProc][algoMuon->getRefHitNumber()];
              std::ostringstream ostr;
              ostr << " " << gp->key()
                   << "  "
                   //<< "  refLayer: " << gpResult.getRefLayer() << "\t"
                   << " Sum over layers: " << std::setw(5) << gpResult.getPdfSum()
                   << " Number of hits: " << std::setw(2) << gpResult.getFiredLayerCnt();

              for (unsigned int iLogicLayer = 0; iLogicLayer < gpResult.getStubResults().size(); ++iLogicLayer) {
                ostr << " l: " << std::setw(2) << iLogicLayer << " p: ";
                if (gpResult.getStubResults()[iLogicLayer].getMuonStub()) {
                  ostr << std::setw(2) << gpResult.getStubResults()[iLogicLayer].getPdfVal();
                } else {
                  ostr << "  ";
                }
              }
              edm::LogVerbatim("l1tOmtfEventPrint") << ostr.str() << std::endl;
            }
          edm::LogVerbatim("l1tOmtfEventPrint") << std::endl << std::endl;
        }
      }

      edm::LogVerbatim("l1tOmtfEventPrint") << "gbCandidates " << std::endl;
      for (auto& gbCandidate : gbCandidatesInProcs[iProc])
        if (gbCandidate->isValid())
          edm::LogVerbatim("l1tOmtfEventPrint")
              << board.name() << " iProc " << iProc << " " << *gbCandidate << std::endl;

      {
        edm::LogVerbatim("l1tOmtfEventPrint") << std::endl << std::endl << "\ngb_test " << board.name() << std::endl;
        for (auto& algoMuon : algoMuonsInProcs[iProc]) {
          edm::LogVerbatim("l1tOmtfEventPrint")
              << "     (" << std::setw(5) << algoMuon->getHwPatternNumConstr() << "," << std::setw(5)
              << algoMuon->getHwPatternNumUnconstr() << ","

              << std::setw(5) << algoMuon->getGpResultConstr().getFiredLayerCnt() << "," << std::setw(5)
              << algoMuon->getGpResultUnconstr().getFiredLayerCnt()
              << ","

              //in the FW there is LSB added for some reason, therefore we multiply by 2 here
              << std::setw(6) << algoMuon->getGpResultConstr().getFiredLayerBits() * 2 << "," << std::setw(6)
              << algoMuon->getGpResultUnconstr().getFiredLayerBits() * 2 << ","

              << std::setw(5) << algoMuon->getGpResultConstr().getPdfSum() << "," << std::setw(5)
              << algoMuon->getGpResultUnconstr().getPdfSumUnconstr() << ","

              << std::setw(5) << algoMuon->getGpResultConstr().getPhi() << "," << std::setw(5)
              << algoMuon->getGpResultUnconstr().getPhi()
              << ","

              //<<std::setw(5)<<OMTFConfiguration::eta2Bits(std::abs(algoMuon->getEtaHw()))<<", "
              << std::setw(5) << algoMuon->getEtaHw()
              << ", "

              //<<std::setw(5)<<omtfConfig->getRefToLogicNumber()[algoMuon->getRefLayer()]<<""
              << std::setw(5) << algoMuon->getRefLayer() << ""

              << "), " << std::endl;
        }
        edm::LogVerbatim("l1tOmtfEventPrint") << "\ngbCandidates" << std::endl;
        for (auto& gbCandidate : gbCandidatesInProcs[iProc])
          edm::LogVerbatim("l1tOmtfEventPrint")
              << "     (" << std::setw(5) << gbCandidate->getPtConstr() << ","
              << std::setw(5)
              //<< ( (gbCandidate->getPtUnconstr() - 1) / 2 + 1 )<< "," //GMT scale
              << (gbCandidate->getPtUnconstr() == 0 ? 0 : ((gbCandidate->getPtUnconstr() - 1) / 2 + 1))
              << ","  //GMT scale

              << std::setw(5) << gbCandidate->getGpResultConstr().getFiredLayerCnt() << "," << std::setw(5)
              << gbCandidate->getGpResultUnconstr().getFiredLayerCnt()
              << ","

              //in the FW there is LSB added for some reason, therefore we multiply by 2 here
              << std::setw(6) << gbCandidate->getGpResultConstr().getFiredLayerBits() * 2 << "," << std::setw(6)
              << gbCandidate->getGpResultUnconstr().getFiredLayerBits() * 2 << ","

              << std::setw(5) << gbCandidate->getGpResultConstr().getPdfSum() << "," << std::setw(5)
              << gbCandidate->getGpResultUnconstr().getPdfSumUnconstr() << ","

              << std::setw(5) << gbCandidate->getGpResultConstr().getPhi() << "," << std::setw(5)
              << gbCandidate->getGpResultUnconstr().getPhi()
              << ","

              //<<std::setw(5)<<OMTFConfiguration::eta2Bits(std::abs(gbCandidate->getEtaHw()))<<", "
              << std::setw(5) << gbCandidate->getEtaHw()
              << ", "

              //<<std::setw(5)<<omtfConfig->getRefToLogicNumber()[gbCandidate->getRefLayer()]<<""
              << std::setw(5) << gbCandidate->getRefLayer() << ""

              << "), "
              << " -- getFiredLayerBits " << std::setw(5) << gbCandidate->getGpResultConstr().getFiredLayerBits()
              << std::endl;

        edm::LogVerbatim("l1tOmtfEventPrint") << "finalCandidates " << std::endl;

        std::ostringstream ostr;
        //if (finalCandidates->size(0) > 0)
        {
          int iMu = 1;
          for (auto& finalMuon : finalMuons) {
            auto omtfName = OmtfName(finalMuon->getProcessor(), finalMuon->trackFinderType(), omtfConfig);

            if (omtfName == board.name()) {
              int layerHits = finalMuon->getAlgoMuon()->getFiredLayerBits();
              std::bitset<18> layerHitBits(layerHits);

              unsigned int trackAddr = finalMuon->getAlgoMuon()->getFiredLayerBits();
              unsigned int uPt = finalMuon->getPtUnconstrGmt();
              //if(uPt == 0) uPt = 5; //TODO remove when fixed in the FW
              trackAddr = (uPt << 18) + trackAddr;

              ostr << "M" << iMu << ":" << std::setw(4) << finalMuon->getPtGmt() << "," << std::setw(4)
                   << finalMuon->getQuality() << "," << std::setw(4) << finalMuon->getPhiGmt() << "," << std::setw(4)
                   << std::abs(finalMuon->getEtaGmt())
                   << ","
                   //<<std::setw(10)<< finalCandidate.trackAddress().at(0)<<""
                   << std::setw(10) << trackAddr << "," << std::setw(4) << 0 << ","              //Halo
                   << std::setw(4) << finalMuon->getSign() << "," << std::setw(4) << 1 << "; ";  //ChValid
              //<< " -- uPt " << std::setw(10) << uPt << " firedLayers " << finalCandidate.trackAddress().at(0);

              //<<std::setw(5)<< finalCandidate.hwPtUnconstrained()<<","

              //<<std::setw(9)<< layerHitBits<<","
              //<<std::setw(6)<< layerHits<<","
              iMu++;
            }
          }
          for (; iMu <= 3; iMu++)
            ostr << "M" << iMu << ":   0,   0,   0,   0,         0,   0,   0,   0; ";
          edm::LogVerbatim("l1tOmtfEventPrint") << ostr.str() << std::endl;
        }
      }

      edm::LogVerbatim("l1tOmtfEventPrint") << std::endl;
    }
  }

  edm::LogVerbatim("l1tOmtfEventPrint") << std::endl;
}

void EventCapture::endJob() {
  if (stubsSimHitsMatcher)
    stubsSimHitsMatcher->endJob();
}
