#include "FWCore/Framework/interface/ESTransientHandle.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"

#include "CondFormats/HcalObjects/interface/HcalRecoParamWithPulseShapeHost.h"
#include "CondFormats/HcalObjects/interface/HcalRecoParamWithPulseShapeSoA.h"
#include "CondFormats/DataRecord/interface/HcalRecoParamsRcd.h"
#include "CondFormats/HcalObjects/interface/HcalPulseShapesHost.h"

#include "CalibCalorimetry/HcalAlgos/interface/HcalPulseShape.h"
#include "CalibCalorimetry/HcalAlgos/interface/HcalPulseShapeLookup.h"
#include "RecoLocalCalo/HcalRecAlgos/interface/PulseShapeFunctor.h"
#include "RecoLocalCalo/HcalRecAlgos/interface/HcalConstants.h"
#include "RecoLocalCalo/HcalRecAlgos/interface/HcalPulseShapeLookupRcd.h"
#include "RecoLocalCalo/HcalRecAlgos/interface/HcalChannelProperties.h"
#include "RecoLocalCalo/HcalRecAlgos/interface/HcalChannelPropertiesRecord.h"

#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ESGetToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ESProducer.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ModuleFactory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/host.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"

#include "Geometry/CaloGeometry/interface/CaloGeometry.h"
#include "Geometry/Records/interface/CaloGeometryRecord.h"
#include "Geometry/CaloTopology/interface/HcalTopology.h"
#include "Geometry/HcalTowerAlgo/interface/HcalGeometry.h"
#include "CondFormats/HcalObjects/interface/HcalPulseDelays.h"
#include "CondFormats/HcalObjects/interface/HcalInterpolatedPulseMap.h"
#include "CondFormats/HcalObjects/interface/HcalFloats.h"

#include "DataFormats/HcalDetId/interface/HcalDetId.h"

static HcalPulseShapeLookup::Shape makeShiftedPulse(const HcalInterpolatedPulse& pulse,
                                                    const double dt,
                                                    const unsigned len) {
  std::vector<double> values(len);
  for (unsigned i = 0; i < len; ++i)
    values[i] = pulse(i - dt);

  // Let's keep pulse shapes consistently normalized
  // even if we start chopping off the leading or the
  // trailing part of the pulse
  const double norm = std::accumulate(values.begin(), values.end(), 0.0);
  if (norm <= 0.0)
    // This should not happen for reasonable pulse shapes or time shifts
    throw cms::Exception("makeShiftedPulse: bad pulse shape or time shift");
  for (auto& elem : values)
    elem /= norm;

  return HcalPulseShapeLookup::Shape(values, len);
}

namespace ALPAKA_ACCELERATOR_NAMESPACE {
  class HcalPulseShapeFromLookupESProducer : public ESProducer {
  public:
    HcalPulseShapeFromLookupESProducer(edm::ParameterSet const& iConfig)
        : ESProducer(iConfig),
          globalTimeShift_(iConfig.getParameter<double>("globalTimeShift")),
          pulseShapeLength_(iConfig.getParameter<unsigned>("pulseShapeLength")) {
      auto cc = setWhatProduced(this);
      topoToken_ = cc.consumes();
      geomToken_ = cc.consumes();
      delaysToken_ = cc.consumes();
      pulseMapToken_ = cc.consumes();
    }

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      desc.add<unsigned>("pulseShapeLength", 250U);
      desc.add<double>("globalTimeShift", 0.0);
      descriptions.addWithDefaultLabel(desc);
    }

    std::unique_ptr<hcal::HcalPulseShapesHost> produce(HcalPulseShapeLookupRcd const& rcd) {
      const HcalTopology& htopo = rcd.get(topoToken_);
      const CaloGeometry& geom = rcd.get(geomToken_);
      HcalPulseDelays delays(rcd.get(delaysToken_));
      delays.setTopo(&htopo);
      const HcalInterpolatedPulseMap& pulses = rcd.get(pulseMapToken_);

      // We need to create a LabeledShape object for each unique
      // combination of pulse shape label and pulse shape delay
      std::vector<LabeledShape> shapes;
      shapes.reserve(htopo.ncells());
      typedef std::pair<std::string, float> UniqueKey;
      std::map<UniqueKey, int> shapeNumberLookup;

      // The lookup table from the linearized channel numbers
      // into the pulse shapes. Initialize to an invalid value.
      std::vector<int> shapeTypesTmp(htopo.ncells(), -1);

      const HcalGeometry* hcalGeom =
          static_cast<const HcalGeometry*>(geom.getSubdetectorGeometry(DetId::Hcal, HcalBarrel));
      const std::vector<DetId>& ids = hcalGeom->getValidDetIds(DetId::Hcal, HcalBarrel);

      // Cycle over channels for this subdetector
      for (const DetId& id : ids) {
        const unsigned denseId = htopo.detId2denseId(id);
        const HcalPulseDelay* delay = delays.getValues(id, true);
        const float dt = globalTimeShift_ + delay->delay();
        const UniqueKey pulseKey(delay->label(), dt);
        const std::map<UniqueKey, int>::const_iterator it = shapeNumberLookup.find(pulseKey);
        if (it == shapeNumberLookup.end()) {
          // Construct the pulse shape for this delay value
          const HcalInterpolatedPulse& pulse = pulses.get(pulseKey.first);
          const int newShapeNumber = shapes.size();
          shapes.emplace_back(pulseKey.first, dt, makeShiftedPulse(pulse, dt, pulseShapeLength_));
          shapeNumberLookup[pulseKey] = newShapeNumber;
          shapeTypesTmp.at(denseId) = newShapeNumber;
        } else
          shapeTypesTmp.at(denseId) = it->second;
      }

      // Remove all the invalid entries (shapeType == -1) before creating the lookup
      std::vector<int> shapeTypes;
      shapeTypes.reserve(shapeTypesTmp.size());
      for (const int& shapeType : shapeTypesTmp) {
        if (shapeType < 0) {
          continue;
        }
        shapeTypes.emplace_back(shapeType);
      }

      HcalPulseShapeLookup pulseShapeLookup(shapes, shapeTypes, &htopo);

      // Fill products
      auto hostProduct = std::make_unique<hcal::HcalPulseShapesHost>(cms::alpakatools::host(), shapes.size());
      auto& pulseShapeView = hostProduct->view();

      for (unsigned shapeType = 0; shapeType < pulseShapeLookup.nShapeTypes(); ++shapeType) {
        auto const& pulseShape = pulseShapeLookup.getShape(shapeType);
        FitterFuncs::PulseShapeFunctor functor{pulseShape, false, false, false, 1, 0, 0, hcal::constants::maxSamples};

        for (int i = 0; i < hcal::constants::maxPSshapeBin; i++) {
          pulseShapeView[shapeType].acc25nsVec()[i] = functor.acc25nsVec()[i];
          pulseShapeView[shapeType].diff25nsItvlVec()[i] = functor.diff25nsItvlVec()[i];
        }
        for (int i = 0; i < hcal::constants::nsPerBX; i++) {
          pulseShapeView[shapeType].accVarLenIdxMinusOneVec()[i] = functor.accVarLenIdxMinusOneVec()[i];
          pulseShapeView[shapeType].diffVarItvlIdxMinusOneVec()[i] = functor.diffVarItvlIdxMinusOneVec()[i];
          pulseShapeView[shapeType].accVarLenIdxZEROVec()[i] = functor.accVarLenIdxZEROVec()[i];
          pulseShapeView[shapeType].diffVarItvlIdxZEROVec()[i] = functor.diffVarItvlIdxZEROVec()[i];
        }
      }

      return hostProduct;
    }

  private:
    typedef HcalPulseShapeLookup::LabeledShape LabeledShape;

    double globalTimeShift_;
    unsigned pulseShapeLength_;

    edm::ESGetToken<HcalTopology, HcalRecNumberingRecord> topoToken_;
    edm::ESGetToken<CaloGeometry, CaloGeometryRecord> geomToken_;
    edm::ESGetToken<HcalPulseDelays, HcalPulseDelaysRcd> delaysToken_;
    edm::ESGetToken<HcalInterpolatedPulseMap, HcalInterpolatedPulseMapRcd> pulseMapToken_;
  };
}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

DEFINE_FWK_EVENTSETUP_ALPAKA_MODULE(HcalPulseShapeFromLookupESProducer);
