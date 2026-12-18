// Author:  Rohit Kaundal
//          Created:  Wed, 05 Aug 2026 06:31:40 GMT
//
//

// user include files
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/Frameworkfwd.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/stream/EDProducer.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/Utilities/interface/EDPutToken.h"
#include "FWCore/Utilities/interface/ESGetToken.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "FWCore/Utilities/interface/StreamID.h"
// DetId
#include "DataFormats/ForwardDetId/interface/HGCalDetId.h"
// Digi information
#include "DataFormats/HGCalDigi/interface/HGCalDigiHost.h"
#include "DataFormats/HGCalDigi/interface/HGCalRawDataDefinitions.h"
// mapping information
#include "CondFormats/DataRecord/interface/HGCalDenseIndexInfoRcd.h"
#include "CondFormats/DataRecord/interface/HGCalElectronicsMappingRcd.h"
#include "CondFormats/DataRecord/interface/HGCalModuleConfigurationRcd.h"
#include "CondFormats/HGCalObjects/interface/HGCalCalibrationParameterHost.h"
#include "CondFormats/HGCalObjects/interface/HGCalConfiguration.h"
#include "CondFormats/HGCalObjects/interface/HGCalECONDZSParameterHost.h"
#include "CondFormats/HGCalObjects/interface/HGCalMappingCellIndexer.h"
#include "CondFormats/HGCalObjects/interface/HGCalMappingModuleIndexer.h"
#include "CondFormats/HGCalObjects/interface/HGCalMappingParameterHost.h"
#include "DataFormats/FEDRawData/interface/RawDataBuffer.h"
#include "DataFormats/FEDRawData/interface/SLinkRocketHeaders.h"
#include "DataFormats/HGCalDigi/interface/HGCalECONDPacketInfoHost.h"
#include "DataFormats/HGCalDigi/interface/HGCalECONDPacketInfoSoA.h"
#include "DataFormats/HGCalDigi/interface/HGCalFEDPacketInfoHost.h"
#include "DataFormats/HGCalDigi/interface/HGCalFEDPacketInfoSoA.h"
#include "Geometry/HGCalMapping/interface/HGCalMappingTools.h"
#include "SimCalorimetry/HGCalSimAlgos/interface/HGCalRawDataPackingTools.h"

// Data packing
#include <algorithm>
#include <boost/crc.hpp>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

uint16_t compressToT(uint16_t totraw) {
  if (totraw > 0x1ff)
    return (0x200 | (totraw >> 3));
  return (totraw & 0x1ff);
}

class HGCalFEDRawDataPacker : public edm::stream::EDProducer<> {
public:
  explicit HGCalFEDRawDataPacker(const edm::ParameterSet&);
  ~HGCalFEDRawDataPacker() override;

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

private:
  void beginStream(edm::StreamID) override;
  void produce(edm::Event&, const edm::EventSetup&) override;
  void endStream() override;

  // ----------member data ---------------------------
  edm::EDGetTokenT<hgcaldigi::HGCalDigiHost> digisToken_;
  edm::EDGetTokenT<hgcaldigi::HGCalECONDPacketInfoHost> econdInfoTkn_;
  edm::ESGetToken<hgcal::HGCalDenseIndexInfoHost, HGCalDenseIndexInfoRcd> denseIndexInfoTkn_;
  edm::ESGetToken<hgcal::HGCalMappingModuleParamHost, HGCalElectronicsMappingRcd> moduleTkn_;
  edm::ESGetToken<HGCalMappingModuleIndexer, HGCalElectronicsMappingRcd> moduleIndexTkn_;
  edm::ESGetToken<HGCalConfiguration, HGCalModuleConfigurationRcd> configToken_;
  edm::ESGetToken<hgcal::HGCalECONDZSParameterHost, HGCalModuleConfigurationRcd> zsParamToken_;
  edm::EDPutTokenT<RawDataBuffer> rawDataBufferPutToken_;
};

//
HGCalFEDRawDataPacker::HGCalFEDRawDataPacker(const edm::ParameterSet& iConfig)
    : digisToken_(consumes<hgcaldigi::HGCalDigiHost>(iConfig.getUntrackedParameter<edm::InputTag>("hgcalDigis"))),
      econdInfoTkn_(
          consumes<hgcaldigi::HGCalECONDPacketInfoHost>(iConfig.getUntrackedParameter<edm::InputTag>("econdInfo"))),
      denseIndexInfoTkn_(esConsumes<hgcal::HGCalDenseIndexInfoHost, HGCalDenseIndexInfoRcd>()),
      moduleTkn_(esConsumes()),
      moduleIndexTkn_(esConsumes<HGCalMappingModuleIndexer, HGCalElectronicsMappingRcd>()),
      configToken_(esConsumes<HGCalConfiguration, HGCalModuleConfigurationRcd>()),
      zsParamToken_(esConsumes<hgcal::HGCalECONDZSParameterHost, HGCalModuleConfigurationRcd>()),
      rawDataBufferPutToken_(produces())

{}

HGCalFEDRawDataPacker::~HGCalFEDRawDataPacker() {}

//
// member functions
//

// ------------ method called to produce the data  ------------
void HGCalFEDRawDataPacker::produce(edm::Event& iEvent, const edm::EventSetup& iSetup) {
  using namespace edm;
  using namespace std;

  std::vector<uint16_t> payloadLength(0), BX(0), L1A(0), fedBX(0), cm0(0), cm1(0);
  std::vector<uint8_t> Orbit(0);
  std::vector<uint32_t> cbBX(0), cbOrbit(0), cbL1a(0), fedObt(0);
  std::vector<uint64_t> fedL1A(0);

  const auto& digis = iEvent.getHandle(digisToken_);
  if (!digis.isValid()) {
    throw cms::Exception("ProductNotFound") << "HGCal digis collection is not available!";
  }
  auto const& digis_view = digis->const_view();
  auto const& zsParams = iSetup.getData(zsParamToken_);
  auto const& zsParams_view = zsParams.const_view();
  auto const nzs = zsParams_view.metadata().size();
  auto const& denseIndexInfo = iSetup.getData(denseIndexInfoTkn_);
  auto const& denseIndexInfo_view = denseIndexInfo.const_view();
  int32_t ndenseIndices = denseIndexInfo_view.metadata().size();

  auto const& econdInfo = iEvent.getHandle(econdInfoTkn_);
  if (!econdInfo.isValid()) {
    throw cms::Exception("ProductNotFound") << "ECOND information collection is not available!";
  }
  auto const& econdInfo_view = econdInfo->const_view();

  auto const& moduleInfo = iSetup.getData(moduleTkn_);
  auto const& moduleIndex = iSetup.getData(moduleIndexTkn_);
  auto const& moduleInfo_view = moduleInfo.const_view();

  int32_t ndigis = 0;
  if (digis.isValid()) {
    ndigis = digis->const_view().metadata().size();
    assert(ndigis == ndenseIndices);
  }

  if (ndigis != ndenseIndices || nzs != ndenseIndices) {
    throw cms::Exception("SizeMismatch") << "Mismatch between digis, dense indices and ZS parameters!";
  }

  uint32_t nmodules = moduleIndex.maxModulesCount();
  std::vector<uint32_t> cbIdx(0), ECONDidx(0), nErx(0), enableErx(0), SLinkIdx(0), fedID(0);
  std::vector<bool> econdPassThrough;
  const auto& config = iSetup.getData(configToken_);
  for (size_t i = 0; i < nmodules; i++) {
    cbIdx.push_back(moduleInfo_view[i].captureblock());
    ECONDidx.push_back(moduleInfo_view[i].econdidx());
    nErx.push_back(moduleIndex.getNumERxs(moduleInfo_view[i].fedid(),
                                          moduleInfo_view[i].econdidx()));  // Total number of eRx in given ECOND

    const auto& fedConfig = config.feds[moduleInfo_view[i].fedid()];
    enableErx.push_back(fedConfig.econds[moduleInfo_view[i].econdidx()].enabledErx);

    const auto& econdConfig = config.feds[moduleInfo_view[i].fedid()].econds[moduleInfo_view[i].econdidx()];

    econdPassThrough.push_back(econdConfig.passthrough);
    SLinkIdx.push_back(moduleInfo_view[i].slinkidx());
    fedID.push_back(moduleInfo_view[i].fedid());
  }

  int eRxNum = 0;
  int chIdx = 0;
  int TotalERx = std::accumulate(nErx.begin(), nErx.end(), uint32_t{0});

  std::vector<hgcal::econd::ERxData> allERxData(TotalERx);
  std::vector<hgcal::econd::ERxChannelEnable> enableMaps(
      TotalERx, hgcal::econd::ERxChannelEnable(HGCalMappingCellIndexer::maxChPerErx_, false));

  for (int32_t i = 0; i < ndenseIndices && digis.isValid(); i++) {
    uint16_t adc_Thr = zsParams_view.adcThreshold()[i];
    uint16_t adcm1_Thr = zsParams_view.adcm1Threshold()[i];

    uint32_t modInfoIdx(denseIndexInfo_view.modInfoIdx()[i]);

    const auto& econdConfig =
        config.feds[denseIndexInfo_view.fedId()[i]].econds[moduleInfo_view.econdidx()[modInfoIdx]];

    eRxNum = i / HGCalMappingCellIndexer::maxChPerErx_;
    chIdx = denseIndexInfo_view.chNumber()[i] % HGCalMappingCellIndexer::maxChPerErx_;

    if (digis_view.flags()[i] == hgcal::DIGI_FLAG::NotAvailable) {
      enableMaps.at(eRxNum).at(chIdx) = false;
      allERxData.at(eRxNum).tctp.push_back(uint8_t(0));
      allERxData.at(eRxNum).adc.push_back(uint16_t(0));
      allERxData.at(eRxNum).adcm.push_back(uint16_t(0));
      allERxData.at(eRxNum).toa.push_back(uint16_t(0));
      allERxData.at(eRxNum).tot.push_back(uint16_t(0));
      allERxData.at(eRxNum).passZS.push_back(false);
      allERxData.at(eRxNum).passZSm1.push_back(false);
    } else {
      allERxData.at(eRxNum).tctp.push_back(digis_view.tctp()[i]);
      allERxData.at(eRxNum).adc.push_back(digis_view.adc()[i]);
      allERxData.at(eRxNum).adcm.push_back(digis_view.adcm1()[i]);
      allERxData.at(eRxNum).toa.push_back(digis_view.toa()[i]);
      allERxData.at(eRxNum).tot.push_back(compressToT(digis_view.tot()[i]));
      allERxData.at(eRxNum).passZS.push_back((digis_view.adc()[i] > adc_Thr ? true : false));
      allERxData.at(eRxNum).passZSm1.push_back((digis_view.adcm1()[i] > adcm1_Thr ? true : false));

      if (econdConfig.passthrough == true) {
        enableMaps.at(eRxNum).at(chIdx) = true;
      } else if (digis_view.adc()[i] <= adc_Thr) {
        if (compressToT(digis_view.tot()[i]) == 0) {
          enableMaps.at(eRxNum).at(chIdx) = false;
        } else
          enableMaps.at(eRxNum).at(chIdx) = true;
      } else
        enableMaps.at(eRxNum).at(chIdx) = true;
    }
  }
  int32_t necons = 0;
  if (econdInfo.isValid()) {
    necons = econdInfo->const_view().metadata().size();

    for (int imod = 0; imod < necons; imod++) {
      const auto econd = econdInfo_view[imod];
      payloadLength.push_back(econd.payloadLength());
      BX.push_back(econd.BX());
      L1A.push_back(econd.L1A());
      Orbit.push_back(econd.Orbit());
      cbBX.push_back(econd.CBBX());
      cbOrbit.push_back(econd.CBOrbit());
      cbL1a.push_back(econd.CBL1A());
      for (size_t ierx = 0; ierx < nErx[imod]; ierx++) {
        cm0.push_back(econd.cm().coeff(ierx, 0));
        cm1.push_back(econd.cm().coeff(ierx, 1));
      }
    }
  }

  // OOOOOOOOOOOOOOO For getting the right sequence of
  // DIGIS//OOOOOOOOOOOOOOOOOOOO
  // OOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOO

  struct ECONDGroup {
    uint32_t econdID, cbID, slinkID, FedId, eRxNum, EnableErx, CBbx, CBL1A, CBOrbit;
    uint16_t pLoad, econdBX, econdL1A;
    uint8_t econdOrbit;
    bool pThrough;
    size_t startIndex;
    size_t chIndex;
  };

  std::vector<ECONDGroup> groups;

  size_t startIndex = 0;
  size_t chIndex = 0;

  for (size_t i = 0; i < nErx.size(); ++i) {
    ECONDGroup group;

    group.econdID = ECONDidx[i];
    group.cbID = cbIdx[i];
    group.slinkID = SLinkIdx[i];
    group.FedId = fedID[i];
    group.eRxNum = nErx[i];
    group.EnableErx = enableErx[i];
    group.pLoad = payloadLength[i];
    group.econdBX = BX[i];
    group.econdL1A = L1A[i];
    group.econdOrbit = Orbit[i];
    group.CBbx = cbBX[i];
    group.CBL1A = cbL1a[i];
    group.CBOrbit = cbOrbit[i];
    group.pThrough = econdPassThrough[i];
    group.startIndex = startIndex;
    group.chIndex = chIndex;

    groups.push_back(group);

    startIndex += nErx[i];

    chIndex += nErx[i] * HGCalMappingCellIndexer::maxChPerErx_;
  }

  std::sort(groups.begin(), groups.end(), [](const ECONDGroup& a, const ECONDGroup& b) {
    // Primary sorting: FED ID
    if (a.FedId != b.FedId) {
      return a.FedId < b.FedId;
    }

    // Secondary sorting: Capture Block ID
    if (a.cbID != b.cbID) {
      return a.cbID < b.cbID;
    }

    // Tertiary sorting: ECOND ID
    return a.econdID < b.econdID;
  });

  std::vector<hgcal::econd::ERxData> oldAllErxData = allERxData;
  std::vector<hgcal::econd::ERxChannelEnable> oldEnableChannel = enableMaps;
  std::vector<uint16_t> old_cMode0 = cm0;
  std::vector<uint16_t> old_cMode1 = cm1;

  std::vector<uint32_t> newERxNum;
  std::vector<uint32_t> newEnableErx;
  std::vector<uint32_t> newECONDid;
  std::vector<uint32_t> newCaptureBlockID;
  std::vector<uint32_t> newSLinkID;
  std::vector<uint32_t> newFedID;

  std::vector<hgcal::econd::ERxData> newAllErxData;
  std::vector<hgcal::econd::ERxChannelEnable> newEnableChMaps;
  std::vector<uint16_t> new_cMode0;
  std::vector<uint16_t> new_cMode1;
  std::vector<uint16_t> new_payloadLength;
  std::vector<uint16_t> new_econdBX;
  std::vector<uint16_t> new_econdL1A;
  std::vector<uint8_t> new_econdOrbit;
  std::vector<uint32_t> new_CBbx;
  std::vector<uint32_t> new_CBL1A;
  std::vector<uint32_t> new_CBOrbit;
  std::vector<bool> new_passThrough;

  newERxNum.reserve(nErx.size());
  newEnableErx.reserve(enableErx.size());
  newECONDid.reserve(ECONDidx.size());
  newCaptureBlockID.reserve(cbIdx.size());
  newSLinkID.reserve(SLinkIdx.size());
  newFedID.reserve(fedID.size());
  newAllErxData.reserve(allERxData.size());
  newEnableChMaps.reserve(enableMaps.size());
  new_cMode0.reserve(cm0.size());
  new_cMode1.reserve(cm1.size());
  new_payloadLength.reserve(payloadLength.size());
  new_econdBX.reserve(BX.size());
  new_econdL1A.reserve(L1A.size());
  new_econdOrbit.reserve(Orbit.size());
  new_CBbx.reserve(cbBX.size());
  new_CBL1A.reserve(cbL1a.size());
  new_CBOrbit.reserve(cbOrbit.size());
  new_passThrough.reserve(econdPassThrough.size());

  for (const auto& group : groups) {
    // Add group information
    newERxNum.push_back(group.eRxNum);
    newEnableErx.push_back(group.EnableErx);
    newECONDid.push_back(group.econdID);
    newCaptureBlockID.push_back(group.cbID);
    newSLinkID.push_back(group.slinkID);
    newFedID.push_back(group.FedId);
    new_payloadLength.push_back(group.pLoad);
    new_econdBX.push_back(group.econdBX);
    new_econdL1A.push_back(group.econdL1A);
    new_econdOrbit.push_back(group.econdOrbit);
    new_CBbx.push_back(group.CBbx);
    new_CBL1A.push_back(group.CBL1A);
    new_CBOrbit.push_back(group.CBOrbit);
    new_passThrough.push_back(group.pThrough);

    // Copy this group's eRx entries
    for (size_t j = 0; j < group.eRxNum; ++j) {
      newAllErxData.push_back(oldAllErxData[group.startIndex + j]);
      newEnableChMaps.push_back(oldEnableChannel[group.startIndex + j]);

      new_cMode0.push_back(old_cMode0[group.startIndex + j]);
      new_cMode1.push_back(old_cMode1[group.startIndex + j]);
    }
  }

  nErx = std::move(newERxNum);
  enableErx = std::move(newEnableErx);
  ECONDidx = std::move(newECONDid);
  cbIdx = std::move(newCaptureBlockID);
  SLinkIdx = std::move(newSLinkID);
  fedID = std::move(newFedID);
  allERxData = std::move(newAllErxData);
  enableMaps = std::move(newEnableChMaps);
  cm0 = std::move(new_cMode0);
  cm1 = std::move(new_cMode1);
  payloadLength = std::move(new_payloadLength);
  econdPassThrough = std::move(new_passThrough);
  BX = std::move(new_econdBX);
  L1A = std::move(new_econdL1A);
  Orbit = std::move(new_econdOrbit);
  cbBX = std::move(new_CBbx);
  cbL1a = std::move(new_CBL1A);
  cbOrbit = std::move(new_CBOrbit);
  // oOOOOOOOOOOOOOOOOOOOo==================oooOOOOOOOOOOOOOOOOOOOOO

  // OOOOOOOOOOOOO Creating a correct map of FED, CB and ECOND  OOOOOOOOOOOOO
  // OOOOOOOOOOOOO for correct sequence of packing into Raw data format OOOO

  struct ECONDInfo {
    uint32_t nErx, enableErx;
    uint16_t payloadLength, ECOND_BX, ECOND_L1A;
    uint8_t ECOND_Orbit;
    bool passThrough;

    size_t StartIndex;
    size_t rowIndex;
  };

  std::map<uint32_t, std::map<uint32_t, std::map<uint32_t, ECONDInfo>>> fedMap;

  size_t StartIndex = 0;

  for (size_t i = 0; i < nErx.size(); ++i) {
    ECONDInfo info;

    // info.slinkID      = SLinkIdx[i];
    info.nErx = nErx[i];
    info.enableErx = enableErx[i];
    info.payloadLength = payloadLength[i];
    info.passThrough = econdPassThrough[i];
    info.ECOND_BX = BX[i];
    info.ECOND_L1A = L1A[i];
    info.ECOND_Orbit = Orbit[i];

    info.StartIndex = StartIndex;
    info.rowIndex = i;

    fedMap[fedID[i]][cbIdx[i]].emplace(ECONDidx[i], info);

    StartIndex += nErx[i];
  }

  // OOOOOOOOOOOOOOOOOOOOOOOOOo========= Payload Calculation OOOOOOOOOOOOOOoooo
  // / =========OOOOOOOOOOOOOOoooooooooooooooo

  std::vector<uint32_t> payloadCalculationVec;
  payloadCalculationVec.clear();
  std::vector<uint32_t> eRxDataVec;
  for (const auto& fedPair : fedMap) {
    for (const auto& cbPair : fedPair.second) {
      for (const auto& econdPair : cbPair.second) {
        eRxDataVec.clear();
        uint32_t econd = econdPair.first;
        const auto& info = econdPair.second;

        for (size_t j = 0; j < info.nErx; ++j) {
          if ((info.enableErx >> j & 1) == 0) {
            LogDebug("[Packer]") << "Skipping eRx=" << j << " for ECON-D " << econd << " @ FED=" << fedPair.first;
            continue;
          }
          size_t eRxIndex = info.StartIndex + j;

          const auto& erxData = allERxData.at(eRxIndex);
          const auto& enabledChannels = enableMaps.at(eRxIndex);

          bool eRxPresent =
              std::any_of(enabledChannels.begin(), enabledChannels.end(), [](bool enabled) { return enabled; });
          bool bitE = true;
          if (!eRxPresent) {
            bitE = false;
            const auto eRxheader = hgcal::econd::eRxSubPacketHeader(hgcal::econd::HeaderDefaults::ERxStatus,
                                                                    hgcal::econd::HeaderDefaults::ERxHamming,
                                                                    bitE,
                                                                    cm0[eRxIndex],
                                                                    cm1[eRxIndex],
                                                                    enabledChannels);  // eRx Header for each eRX
            eRxDataVec.push_back(eRxheader[0]);
          } else {
            const auto eRxheader = hgcal::econd::eRxSubPacketHeader(hgcal::econd::HeaderDefaults::ERxStatus,
                                                                    hgcal::econd::HeaderDefaults::ERxHamming,
                                                                    bitE,
                                                                    cm0[eRxIndex],
                                                                    cm1[eRxIndex],
                                                                    enabledChannels);  // eRx Header for each eRX
            eRxDataVec.push_back(eRxheader[0]);
            eRxDataVec.push_back(eRxheader[1]);

            const auto erx_chan_data = hgcal::econd::produceERxData(enabledChannels,
                                                                    erxData,
                                                                    hgcal::econd::HeaderDefaults::CharacterizationMode,
                                                                    info.passThrough);  // eRx data for each eRX
            for (size_t ch = 0; ch < erx_chan_data.size(); ++ch) {
              eRxDataVec.push_back(erx_chan_data[ch]);
            }
          }
        }  // eRx loop ending

        payloadCalculationVec.push_back(eRxDataVec.size() + 1);
      }  // ECOND loop ending
    }  // CB loop ending

  }  // fed loop ending

  // ooooooooooOOOOOOOOOOOOOOOOOOOOOOooo Packing into Raw data format
  // ooooOOOOOOOOOO OOOOOOOOOOOOOOOoooooooooo
  // OOOOOOOOOOOOOOOooooooooooOOOOOOOOOOOOOOOoooooooooo

  std::vector<uint32_t> econdPacket(0), CRC_calc(0), crcvec(0);
  uint32_t cbIdxCounter = 0;
  uint32_t econdCounter = 0;

  std::vector<uint8_t> econd_status(12,
                                    hgcal::backend::ECONDPacketStatus::InactiveECOND);  // for CB (Actcive
                                                                                        // ECOND status)

  struct SLinkPacketInfo {
    uint32_t fedId;
    std::vector<unsigned char> packet;
  };
  std::vector<SLinkPacketInfo> allSLinkPackets;
  size_t totalBufferSize = 0;

  for (const auto& fedPair : fedMap) {
    econdPacket.clear();
    uint32_t fed = fedPair.first;

    for (const auto& cbPair : fedPair.second) {
      econd_status.assign(12, static_cast<uint8_t>(hgcal::backend::ECONDPacketStatus::InactiveECOND));

      for (size_t enableEcon = 0; enableEcon < cbPair.second.size(); enableEcon++) {
        econd_status[enableEcon] = static_cast<uint8_t>(hgcal::backend::ECONDPacketStatus::Normal);
      }

      auto cbHeader = hgcal::backend::buildCaptureBlockHeader(cbBX[cbIdxCounter],
                                                              cbL1a[cbIdxCounter],  // evt,
                                                              cbOrbit[cbIdxCounter],
                                                              econd_status);
      uint32_t CAPTUREBLOCK_RESERVED_POS = 25;
      uint32_t CAPTUREBLOCK_RESERVED_MASK = 0x7f;
      uint32_t value = 0x7f;
      cbHeader[0] &= ~(CAPTUREBLOCK_RESERVED_MASK << CAPTUREBLOCK_RESERVED_POS);
      cbHeader[0] |= ((value & CAPTUREBLOCK_RESERVED_MASK) << CAPTUREBLOCK_RESERVED_POS);
      econdPacket.push_back(cbHeader[0]);
      econdPacket.push_back(cbHeader[1]);
      cbIdxCounter += cbPair.second.size();

      for (const auto& econdPair : cbPair.second) {
        uint32_t econd = econdPair.first;

        const auto& info = econdPair.second;

        auto econdHeader = hgcal::econd::eventPacketHeader(hgcal::econd::HeaderDefaults::HeaderMarker,
                                                           payloadCalculationVec[econdCounter],  // info.payloadLength,
                                                           info.passThrough,
                                                           hgcal::econd::HeaderDefaults::BitE,
                                                           hgcal::econd::HeaderDefaults::HT,
                                                           hgcal::econd::HeaderDefaults::EBO,
                                                           hgcal::econd::HeaderDefaults::BitM,
                                                           hgcal::econd::HeaderDefaults::BitT,
                                                           hgcal::econd::HeaderDefaults::Hamming,
                                                           info.ECOND_BX,
                                                           info.ECOND_L1A,
                                                           info.ECOND_Orbit,
                                                           hgcal::econd::HeaderDefaults::BitS,
                                                           hgcal::econd::HeaderDefaults::RR);
        econdHeader[1] &= ~(hgcal::ECOND_FRAME::EHCRC_MASK << hgcal::ECOND_FRAME::EHCRC_POS);
        econdHeader[1] |= (hgcal::econd::HeaderDefaults::CRC & hgcal::ECOND_FRAME::EHCRC_MASK)
                          << hgcal::ECOND_FRAME::EHCRC_POS;
        econdPacket.push_back(econdHeader[0]);  // filling EcondHeaders
        econdPacket.push_back(econdHeader[1]);

        for (size_t j = 0; j < info.nErx; ++j) {
          if ((info.enableErx >> j & 1) == 0) {
            LogDebug("[Packer]") << "Skipping eRx=" << j << " for ECON-D " << econd << " @ FED=" << fedPair.first;
            continue;
          }

          size_t eRxIndex = info.StartIndex + j;

          const auto& erxData = allERxData.at(eRxIndex);
          const auto& enabledChannels = enableMaps.at(eRxIndex);

          bool eRxPresent =
              std::any_of(enabledChannels.begin(), enabledChannels.end(), [](bool enabled) { return enabled; });
          bool bitE = true;
          if (!eRxPresent) {
            bitE = false;
            const auto eRxheader = hgcal::econd::eRxSubPacketHeader(hgcal::econd::HeaderDefaults::ERxStatus,
                                                                    hgcal::econd::HeaderDefaults::ERxHamming,
                                                                    bitE,
                                                                    cm0[eRxIndex],
                                                                    cm1[eRxIndex],
                                                                    enabledChannels);  // eRx Header for each eRX
            econdPacket.push_back(eRxheader[0]);                                       // filling ERxHeaders
            CRC_calc.push_back(eRxheader[0]);
          } else {
            const auto eRxheader = hgcal::econd::eRxSubPacketHeader(hgcal::econd::HeaderDefaults::ERxStatus,
                                                                    hgcal::econd::HeaderDefaults::ERxHamming,
                                                                    bitE,
                                                                    cm0[eRxIndex],
                                                                    cm1[eRxIndex],
                                                                    enabledChannels);  // eRx Header for each eRX
            econdPacket.push_back(eRxheader[0]);                                       // filling ERxHeaders
            econdPacket.push_back(eRxheader[1]);

            CRC_calc.push_back(eRxheader[0]);
            CRC_calc.push_back(eRxheader[1]);

            const auto erx_chan_data = hgcal::econd::produceERxData(enabledChannels,
                                                                    erxData,
                                                                    hgcal::econd::HeaderDefaults::CharacterizationMode,
                                                                    info.passThrough);  // eRx data for each eRX
            for (size_t ch = 0; ch < erx_chan_data.size(); ++ch) {
              econdPacket.push_back(erx_chan_data[ch]);  // filling eRx payload(channel data)
              CRC_calc.push_back(erx_chan_data[ch]);
            }
          }
        }  // eRx loop ending

        // OOOOOOOOOOOOOOOOOOOOOOOOOOoooooo========= CRC Calculation
        // ==========oooooooooOOOOOOO
        // OOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOO
        crcvec.assign(CRC_calc.begin(), CRC_calc.end());
        std::transform(crcvec.begin(), crcvec.end(), crcvec.begin(), [](uint32_t w) {
          return ((w << 24) & 0xFF000000) | ((w << 8) & 0x00FF0000) | ((w >> 8) & 0x0000FF00) |
                 ((w >> 24) & 0x000000FF);  // swapping endianness
        });

        auto array = &(crcvec[0]);
        auto bytes = reinterpret_cast<const unsigned char*>(array);
        auto crc32 = boost::crc<32,
                                hgcal::ECOND_FRAME::CRC_POL,
                                hgcal::ECOND_FRAME::CRC_INITREM,
                                hgcal::ECOND_FRAME::CRC_FINALXOR,
                                false,
                                // false>(bytes, 0 * 4);
                                false>(bytes, CRC_calc.size() * 4);

        if ((CRC_calc.size() + 1) % 2 != 0) {
          econdPacket.push_back(crc32);
          econdPacket.push_back(hgcal::econd::HeaderDefaults::Padding);  // padding word
        } else {
          econdPacket.push_back(crc32);
        }
        CRC_calc.clear();
        econdCounter++;
      }  // ECOND loop ending
    }  // CB loop ending

    ////oooooooooooOOOOOOOOOOOO SLink Packet oooooooooooooooo////////
    // oooooooooooOOOOOOOOOOOO//oooooooooooOOOOOOOOOOOO//oooooooooooOO

    for (size_t i = 0; i + 1 < econdPacket.size(); i += 2) {
      std::swap(econdPacket[i],
                econdPacket[i + 1]);  // To get the correct sequence of the data words
    }

    size_t payloadBytes = econdPacket.size() * sizeof(uint32_t);

    size_t remainder = payloadBytes % 16;
    if (remainder != 0) {
      size_t paddingBytes = 16 - remainder;
      // Since each vector element is 4 bytes
      size_t paddingWords = paddingBytes / sizeof(uint32_t);

      for (size_t i = 0; i < paddingWords; ++i) {
        econdPacket.push_back(0);
      }
    }

    size_t payloadBytes_afterPadding = econdPacket.size() * sizeof(uint32_t);
    size_t totalSize =
        sizeof(SLinkRocketHeader_v3) + econdPacket.size() * sizeof(uint32_t) + sizeof(SLinkRocketTrailer_v3);

    constexpr size_t hdrsize = sizeof(SLinkRocketHeader_v3);

    std::vector<unsigned char> slinkPacket(totalSize, 0);

    new (static_cast<void*>(slinkPacket.data()))
        SLinkRocketHeader_v3(fed,
                             hgcal::backend::SLinkHeaderDefaults::L1ATypes,
                             hgcal::backend::SLinkHeaderDefaults::L1APhysics,
                             hgcal::backend::SLinkHeaderDefaults::EmulationFlag,
                             hgcal::backend::SLinkHeaderDefaults::GlobalEventId);
    std::memcpy(slinkPacket.data() + hdrsize, econdPacket.data(), payloadBytes_afterPadding);

    new (static_cast<void*>(slinkPacket.data() + hdrsize + payloadBytes_afterPadding))
        SLinkRocketTrailer_v3(hgcal::backend::SLinkHeaderDefaults::TrailerStatus,
                              hgcal::backend::SLinkHeaderDefaults::CRC,
                              hgcal::backend::SLinkHeaderDefaults::FEDOrbit,
                              hgcal::backend::SLinkHeaderDefaults::FEDBX,
                              totalSize >> SLR_WORD_NUM_BYTES_SHIFT,
                              hgcal::backend::SLinkHeaderDefaults::DAQCRC);

    totalBufferSize += slinkPacket.size();

    if (totalBufferSize > std::numeric_limits<uint32_t>::max()) {
      throw cms::Exception("RawDataBuffer Packer") << "Total SLink packet size exceeds uint32_t capacity";
    }

    allSLinkPackets.push_back({fed, std::move(slinkPacket)});

  }  // FED loop ending

  auto rawDataBuffer = std::make_unique<RawDataBuffer>(static_cast<uint32_t>(totalBufferSize));

  for (const auto& packetInfo : allSLinkPackets) {
    uint32_t fed = packetInfo.fedId;

    const auto& packet = packetInfo.packet;

    uint32_t packetSize = static_cast<uint32_t>(packet.size());

    rawDataBuffer->addSource(fed, packet.data(), packetSize);
  }

  iEvent.put(rawDataBufferPutToken_, std::move(rawDataBuffer));
}

// ------------ method called once each stream before processing any runs, lumis
// or events  ------------
void HGCalFEDRawDataPacker::beginStream(edm::StreamID) {
  // please remove this method if not needed
}

// ------------ method called once each stream after processing all runs, lumis
// and events  ------------
void HGCalFEDRawDataPacker::endStream() {
  // please remove this method if not needed
}

// ------------ method fills 'descriptions' with the allowed parameters for the
// module  ------------
void HGCalFEDRawDataPacker::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  // The following says we do not know what parameters are allowed so do no
  // validation
  //  Please change this to state exactly what you do use, even if it is no
  //  parameters
  edm::ParameterSetDescription desc;
  desc.addUntracked<edm::InputTag>("hgcalDigis", edm::InputTag("hgCalDigitizerProducer", "HGCROCDigis"));

  desc.addUntracked<edm::InputTag>("econdInfo", edm::InputTag("hgCalDigitizerProducer", "HGCECONInfo"));
  desc.add("calibSource", edm::ESInputTag{})->setComment("Label for calibration parameters");

  descriptions.add("rawDataBufferProducer", desc);
}

DEFINE_FWK_MODULE(HGCalFEDRawDataPacker);
