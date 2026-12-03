// Package:      DataFormats/L1Trigger
// Class:        IsoTTWord
// Description:  Class storing the 64-bit IsoTTWord.
// Author:       Benjamin Radburn-Smith
// Created:      November 2026

#include "DataFormats/L1Trigger/interface/IsoTTWord.h"

namespace l1t {
  template <class packVarType>
  void IsoTTWord::packIntoWord(unsigned int& currentOffset, unsigned int wordChunkSize, const packVarType& packVar) {
    for (unsigned int b = currentOffset; b < (currentOffset + wordChunkSize); ++b) {
      isottWord_.set(b, packVar[b - currentOffset]);
    }
    currentOffset += wordChunkSize;
  }

  void IsoTTWord::setIsoTTWord(
      isott_pt_t pt, isott_eta_t eta, isott_phi_t phi, isott_mvaquality_t mvaQuality, isott_unassigned_t unassigned) {
    //pack the IsoTT word with the provided components
    unsigned int offset = 0;
    packIntoWord(offset, IsoTTBitWidths::kPtSize, pt);
    packIntoWord(offset, IsoTTBitWidths::kEtaSize, eta);
    packIntoWord(offset, IsoTTBitWidths::kPhiSize, phi);
    packIntoWord(offset, IsoTTBitWidths::kMVAQualitySize, mvaQuality);
    packIntoWord(offset, IsoTTBitWidths::kUnassignedSize, unassigned);
  }
}  // namespace l1t
