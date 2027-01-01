#ifndef SimCalorimetry_EcalSimProducers_EcalDigiProducer_Ph2_h
#define SimCalorimetry_EcalSimProducers_EcalDigiProducer_Ph2_h

#include "CalibCalorimetry/EcalLaserCorrection/interface/EcalLaserDbService.h"
#include "CalibCalorimetry/EcalLaserCorrection/interface/EcalLaserDbRecord.h"

#include "CondFormats/DataRecord/interface/EcalADCToGeVConstantRcd.h"
#include "CondFormats/DataRecord/interface/EcalCATIAGainRatiosRcd.h"
#include "CondFormats/DataRecord/interface/EcalIntercalibConstantsRcd.h"
#include "CondFormats/DataRecord/interface/EcalLiteDTUPedestalsRcd.h"

#include "CondFormats/EcalObjects/interface/EcalADCToGeVConstant.h"
#include "CondFormats/EcalObjects/interface/EcalIntercalibConstants.h"
#include "CondFormats/EcalObjects/interface/EcalLiteDTUPedestals.h"
#include "CondFormats/EcalObjects/interface/EcalCATIAGainRatios.h"

#include "DataFormats/Math/interface/Error.h"
#include "FWCore/Framework/interface/ProducesCollector.h"
#include "Geometry/CaloGeometry/interface/CaloGeometry.h"
#include "Geometry/Records/interface/CaloGeometryRecord.h"

#include "SimCalorimetry/CaloSimAlgos/interface/CaloTDigitizer.h"
#include "SimCalorimetry/EcalSimAlgos/interface/APDShape.h"
#include "SimCalorimetry/EcalSimAlgos/interface/ComponentShapeCollection.h"
#include "SimCalorimetry/EcalSimAlgos/interface/EBHitResponse.h"
#include "SimCalorimetry/EcalSimAlgos/interface/EBShape.h"
#include "SimCalorimetry/EcalSimAlgos/interface/EcalCorrelatedNoiseMatrix.h"
#include "SimCalorimetry/EcalSimAlgos/interface/EcalDigitizerTraits.h"
#include "SimCalorimetry/EcalSimAlgos/interface/EcalTDigitizer.h"
#include "SimDataFormats/CaloHit/interface/PCaloHit.h"
#include "SimGeneral/MixingModule/interface/DigiAccumulatorMixMod.h"
#include "SimGeneral/NoiseGenerators/interface/CorrelatedNoisifier.h"

#include <array>
#include <vector>

class APDSimParameters;
class ComponentSimParameterMap;
class CaloHitResponse;
class EcalSimParameterMap;
class EcalLiteDTUCoder;

class EcalBaseSignalGenerator;
class CaloGeometry;
class EBDigiCollectionPh2;
class PileUpEventPrincipal;

namespace edm {
  class ConsumesCollector;
  class ProducerBase;
  class Event;
  class EventSetup;
  template <typename T>
  class Handle;
  class ParameterSet;
  class StreamID;
}  // namespace edm

namespace CLHEP {
  class HepRandomEngine;
}

class EcalDigiProducer_Ph2 : public DigiAccumulatorMixMod {
public:
  typedef EcalTDigitizer<EBDigitizerTraits_Ph2> EBDigitizer_Ph2;
  typedef EBDigitizerTraits_Ph2::ElectronicsSim EcalElectronicsSim_Ph2;

  EcalDigiProducer_Ph2(const edm::ParameterSet& params,
                       edm::ProducesCollector producesCollector,
                       edm::ConsumesCollector& iC);
  EcalDigiProducer_Ph2(const edm::ParameterSet& params, edm::ConsumesCollector& iC);
  ~EcalDigiProducer_Ph2() override = default;

  void initializeEvent(edm::Event const& e, edm::EventSetup const& c) override;
  void accumulate(edm::Event const& e, edm::EventSetup const& c) override;
  void accumulate(PileUpEventPrincipal const& e, edm::EventSetup const& c, edm::StreamID const&) override;
  void finalizeEvent(edm::Event& e, edm::EventSetup const& c) override;
  void beginLuminosityBlock(edm::LuminosityBlock const& lumi, edm::EventSetup const& setup) override;

  void setEBNoiseSignalGenerator(EcalBaseSignalGenerator* noiseGenerator);

private:
  virtual void cacheEBDigis(const EBDigiCollectionPh2* ebDigiPtr) const {}

  typedef edm::Handle<std::vector<PCaloHit>> HitsHandle;

  edm::ESGetToken<EcalLiteDTUPedestalsMap, EcalLiteDTUPedestalsRcd> const pedestalToken_;
  edm::ESGetToken<EcalLaserDbService, EcalLaserDbRecord> const laserToken_;
  edm::ESGetToken<EcalADCToGeVConstant, EcalADCToGeVConstantRcd> const agcToken_;
  edm::ESGetToken<EcalIntercalibConstants, EcalIntercalibConstantsRcd> const icalToken_;
  edm::ESGetToken<EcalCATIAGainRatios, EcalCATIAGainRatiosRcd> const gainRatiosToken_;
  edm::ESGetToken<CaloGeometry, CaloGeometryRecord> const geom_token_;
  void accumulateCaloHits(HitsHandle const& ebHandle, int bunchCrossing);

  void checkGeometry(const edm::EventSetup& eventSetup);

  void updateGeometry();

  void checkCalibrations(const edm::Event& event, const edm::EventSetup& eventSetup);

  APDShape m_APDShape;
  ComponentShapeCollection m_ComponentShapes;
  EBShape m_EBShape;

  const std::string m_EBdigiCollection;
  const std::string m_hitsProducerTag;

  bool m_useLCcorrection;

  const bool m_apdSeparateDigi;
  const bool m_componentSeparateDigi;

  const double m_EBs25notCont;

  const unsigned int m_readoutFrameSize;

protected:
  std::unique_ptr<const EcalSimParameterMap> m_ParameterMap;

private:
  const std::string m_apdDigiTag;
  std::unique_ptr<const APDSimParameters> m_apdParameters;

  const std::string m_componentDigiTag;
  std::unique_ptr<const ComponentSimParameterMap> m_componentParameters;

  std::unique_ptr<EBHitResponse_Ph2> m_APDResponse;

  std::unique_ptr<EBHitResponse_Ph2> m_ComponentResponse;

protected:
  std::unique_ptr<EBHitResponse_Ph2> m_EBResponse;

private:
  const bool m_PreMix1;
  unsigned int const m_lowGainPreSamples;
  unsigned int const m_lowGainPostSamples;
  const bool m_sortCollections;

  const edm::EDGetTokenT<std::vector<PCaloHit>> m_HitsEBToken;

  std::unique_ptr<EBDigitizer_Ph2> m_BarrelDigitizer;
  std::unique_ptr<EBDigitizer_Ph2> m_APDDigitizer;
  std::unique_ptr<EBDigitizer_Ph2> m_ComponentDigitizer;

  std::unique_ptr<EcalElectronicsSim_Ph2> m_ElectronicsSim;

  std::unique_ptr<EcalLiteDTUCoder> m_Coder;

  typedef CaloTSamples<float, ecalPh2::sampleSize> EcalSamples_Ph2;
  std::unique_ptr<EcalElectronicsSim<EcalLiteDTUCoder, EcalSamples_Ph2, EcalDataFrame_Ph2>> m_APDElectronicsSim;
  std::unique_ptr<EcalLiteDTUCoder> m_APDCoder;
  std::unique_ptr<EcalElectronicsSim<EcalLiteDTUCoder, EcalSamples_Ph2, EcalDataFrame_Ph2>> m_ComponentElectronicsSim;
  std::unique_ptr<EcalLiteDTUCoder> m_ComponentCoder;

  const CaloGeometry* m_Geometry;

  std::array<std::unique_ptr<CorrelatedNoisifier<EcalCorrMatrix_Ph2>>, 2> m_EBCorrNoise;

  CLHEP::HepRandomEngine* randomEngine_ = nullptr;
};

#endif
