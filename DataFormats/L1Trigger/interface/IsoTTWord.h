#ifndef DataFormats_L1Trigger_IsoTTWord_h
#define DataFormats_L1Trigger_IsoTTWord_h

// Package:      DataFormats/L1Trigger
// Class:        IsoTTWord
// Description:  Class storing the 64-bit IsoTTWord.
// Author:       Benjamin Radburn-Smith
// Created:      November 2026

#include <ap_int.h>
#include <ap_fixed.h>
#include <vector>
#include <bitset>
#include <cmath>

namespace l1t {
  class IsoTTWord {
  public:
    static constexpr double ETAPHI_LSB = M_PI / (1 << 12);  // l1tGTScales eta_lsb / phi_lsb

    enum IsoTTBitWidths {
      kPtSize = 16,          // Width of the IsoTT pT
      kPtMagSize = 11,       // Width of the IsoTT pT magnitude (unsigned)
      kEtaSize = 14,         // Width of the IsoTT eta
      kPhiSize = 13,         // Width of the IsoTT phi
      kMVAQualitySize = 3,   // Width of the IsoTT track quality MVA
      kUnassignedSize = 18,  // Width of the unassigned bits
      // Complete output word size:
      kIsoTTWordSize = kPtSize + kEtaSize + kPhiSize + kMVAQualitySize + kUnassignedSize  //64b
    };
    enum IsoTTBitLocations {
      kPtLSB = 0,
      kPtMSB = kPtLSB + IsoTTBitWidths::kPtSize - 1,
      kEtaLSB = kPtMSB + 1,
      kEtaMSB = kEtaLSB + IsoTTBitWidths::kEtaSize - 1,
      kPhiLSB = kEtaMSB + 1,
      kPhiMSB = kPhiLSB + IsoTTBitWidths::kPhiSize - 1,
      kMVAQualityLSB = kPhiMSB + 1,
      kMVAQualityMSB = kMVAQualityLSB + IsoTTBitWidths::kMVAQualitySize - 1,
      kUnassignedLSB = kMVAQualityMSB + 1,
      kUnassignedMSB = kUnassignedLSB + IsoTTBitWidths::kUnassignedSize - 1
    };

    typedef ap_ufixed<IsoTTBitWidths::kPtSize, IsoTTBitWidths::kPtMagSize, AP_RND_CONV, AP_SAT> isott_pt_t;
    typedef ap_int<IsoTTBitWidths::kEtaSize> isott_eta_t;
    typedef ap_int<IsoTTBitWidths::kPhiSize> isott_phi_t;
    typedef ap_uint<IsoTTBitWidths::kMVAQualitySize> isott_mvaquality_t;
    typedef ap_uint<IsoTTBitWidths::kUnassignedSize> isott_unassigned_t;
    typedef std::bitset<IsoTTBitWidths::kIsoTTWordSize> isottword_bs_t;
    typedef ap_uint<IsoTTBitWidths::kIsoTTWordSize> isottword_t;

    IsoTTWord() = default;
    IsoTTWord(
        isott_pt_t pt, isott_eta_t eta, isott_phi_t phi, isott_mvaquality_t mvaQuality, isott_unassigned_t unassigned) {
      setIsoTTWord(pt, eta, phi, mvaQuality, unassigned);
    };

    // Getters:
    // Getters for the individual components of the IsoTT word:
    isott_pt_t ptWord() const {
      isott_pt_t ret;
      ret.V = word()(IsoTTBitLocations::kPtMSB, IsoTTBitLocations::kPtLSB);
      return ret;
    }
    isott_eta_t etaWord() const {
      isott_eta_t ret;
      ret.V = word()(IsoTTBitLocations::kEtaMSB, IsoTTBitLocations::kEtaLSB);
      return ret;
    }
    isott_phi_t phiWord() const {
      isott_phi_t ret;
      ret.V = word()(IsoTTBitLocations::kPhiMSB, IsoTTBitLocations::kPhiLSB);
      return ret;
    }
    isott_mvaquality_t mvaQualityWord() const {
      return word()(IsoTTBitLocations::kMVAQualityMSB, IsoTTBitLocations::kMVAQualityLSB);
    }
    isott_unassigned_t unassignedWord() const {
      return word()(IsoTTBitLocations::kUnassignedMSB, IsoTTBitLocations::kUnassignedLSB);
    }

    // Getter for the full IsoTT word:
    isottword_t word() const { return isottword_t(isottWord_.to_string().c_str(), 2); }

    // Getters returning packed bits
    unsigned int ptBits() const { return ptWord().range().to_uint(); }
    unsigned int etaBits() const { return etaWord().range().to_uint(); }
    unsigned int phiBits() const { return phiWord().range().to_uint(); }
    unsigned int mvaQualityBits() const { return mvaQualityWord().to_uint(); }
    unsigned int unassignedBits() const { return unassignedWord().to_uint(); }

    // Getters returning unpacked and converted values for the individual components:
    double pt() const { return ptWord().to_double(); }
    double eta() const { return etaWord().to_int() * ETAPHI_LSB; }
    double phi() const { return phiWord().to_int() * ETAPHI_LSB; }
    unsigned int mvaQuality() const { return mvaQualityWord().to_uint(); }
    unsigned int unassigned() const { return unassignedWord().to_uint(); }

    // Setters:
    void setIsoTTWord(
        isott_pt_t pt, isott_eta_t eta, isott_phi_t phi, isott_mvaquality_t mvaQuality, isott_unassigned_t unassigned);

  private:
    template <class packVarType>
    void packIntoWord(unsigned int& currentOffset, unsigned int wordChunkSize, const packVarType& packVar);

    isottword_bs_t isottWord_;
  };

  typedef std::vector<l1t::IsoTTWord> IsoTTCollection;
}  // namespace l1t

#endif
