#ifndef SimDataFormats_SimCluster_h
#define SimDataFormats_SimCluster_h

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cmath>
#include <functional>
#include <iosfwd>
#include <numeric>
#include <ranges>
#include <span>
#include <tuple>
#include <utility>
#include <vector>
#include <string>
#include <unordered_map>

#include "FWCore/Utilities/interface/EDMException.h"
#include "DataFormats/DetId/interface/DetId.h"
#include "DataFormats/HepMCCandidate/interface/GenParticle.h"
#include "DataFormats/Math/interface/LorentzVector.h"
#include "DataFormats/Math/interface/Point3D.h"
#include "DataFormats/Math/interface/Vector3D.h"
#include "SimDataFormats/CaloHit/interface/PCaloHit.h"
#include "SimDataFormats/EncodedEventId/interface/EncodedEventId.h"
#include "SimDataFormats/Track/interface/SimTrack.h"

namespace io_v1 {
  /** @brief Monte Carlo truth information used for calorimeter reco validation
 *
 * Object with copies to the original SimTrack, and eventual reference to GenParticle
 * Simulated calorimeter hits are saved as a list of pairs (DetId, fraction of reco hit energy contributed by the SimTrack)
 * ('absolute' hit energy is usually not saved)
 *
 * @author original author unknown, re-engineering and slimming by Subir Sarkar
 * (subir.sarkar@cern.ch), some tweaking and documentation by Mark Grimes
 * (mark.grimes@bristol.ac.uk).
 * @date original date unknown, re-engineering Jan-May 2013
 */
  class SimCluster {
    friend std::ostream &operator<<(std::ostream &s, SimCluster const &tp);

  public:
    typedef int Charge;                                       ///< electric charge type
    typedef math::XYZTLorentzVectorD LorentzVector;           ///< Lorentz vector
    typedef math::PtEtaPhiMLorentzVector PolarLorentzVector;  ///< Lorentz vector
    typedef math::XYZPointD Point;                            ///< point in the space
    typedef math::XYZVectorD Vector;                          ///< point in the space

    /// reference to reco::GenParticle
    typedef reco::GenParticleRefVector::iterator genp_iterator;
    typedef std::vector<SimTrack>::const_iterator g4t_iterator;

    // Zero-copy hit+fraction view (iterates as pairs)
    // Not used directly; use the named derived structs below.
    struct HitsAndValuesViewBase {
      std::span<const uint32_t> hits;
      std::span<const float> values;

      struct iterator {
        using iterator_category = std::random_access_iterator_tag;
        using value_type = std::pair<uint32_t, float>;
        using difference_type = std::ptrdiff_t;
        using reference = value_type;  // returned by value
        using pointer = void;

        const uint32_t *h = nullptr;
        const float *v = nullptr;

        reference operator*() const { return {*h, *v}; }

        iterator &operator++() {
          ++h;
          ++v;
          return *this;
        }
        iterator operator++(int) {
          auto tmp = *this;
          ++(*this);
          return tmp;
        }
        iterator &operator--() {
          --h;
          --v;
          return *this;
        }
        iterator operator--(int) {
          auto tmp = *this;
          --(*this);
          return tmp;
        }

        iterator &operator+=(difference_type n) {
          h += n;
          v += n;
          return *this;
        }
        iterator &operator-=(difference_type n) { return (*this) += (-n); }

        friend iterator operator+(iterator it, difference_type n) { return it += n; }
        friend iterator operator-(iterator it, difference_type n) { return it -= n; }
        friend difference_type operator-(iterator a, iterator b) { return a.h - b.h; }

        friend bool operator==(iterator a, iterator b) { return a.h == b.h; }
        friend bool operator!=(iterator a, iterator b) { return !(a == b); }
        friend bool operator<(iterator a, iterator b) { return a.h < b.h; }
      };

      iterator begin() const { return iterator{hits.data(), values.data()}; }
      iterator end() const {
        return iterator{hits.data() + static_cast<std::ptrdiff_t>(hits.size()),
                        values.data() + static_cast<std::ptrdiff_t>(values.size())};
      }

      iterator::value_type operator[](size_t n) const {
        assert(n < values.size());
        return {hits[n], values[n]};
      }

      size_t size() const { return hits.size(); }
      bool empty() const { return hits.empty(); }
    };

    // The second value is exposed through an accessor, not a reference member:
    // a copy of a view must not end up bound to the internals of the view it was
    // copied from, which dangle as soon as that one is destroyed.
    struct HitsAndFractionsView : HitsAndValuesViewBase {
      std::span<const float> fractions() const { return values; }
    };
    struct HitsAndEnergiesView : HitsAndValuesViewBase {
      std::span<const float> energies() const { return values; }
    };

    SimCluster() = default;
    SimCluster(const SimTrack &simtrk);
    SimCluster(EncodedEventId eventID, uint32_t particleID);  // for PU

    ~SimCluster() = default;

    /** Build a SimCluster from a range of SimCluster. Hits and energies are merged, fractions are
     *  left empty (they are recomputed when the collection is finalised), SimTracks are all added in g4Tracks_ */
    template <typename R>
      requires std::ranges::random_access_range<const R> && std::ranges::sized_range<const R> &&
               std::same_as<std::ranges::range_value_t<R>, SimCluster>
    static SimCluster mergeHitsFromCollection(R const &);

    /** @brief PDG ID.
     *
     * Returns the PDG ID of the first associated gen particle. If there are no
     * gen particles associated then it returns type() from the first SimTrack. */
    int pdgId() const {
      if (genParticles_.empty()) {
        assert(!g4Tracks_.empty());
        return g4Tracks_[0].type();
      } else
        return (*genParticles_.begin())->pdgId();
    }

    /** @brief Signal source, crossing number.
     *
     * Note this is taken from the first SimTrack only, but there shouldn't be any
     * SimTracks from different crossings in the SimCluster. */
    EncodedEventId eventId() const { return event_; }

    uint64_t particleId() const { return particleId_; }

    // Setters for G4 and reco::GenParticle
    void addGenParticle(const reco::GenParticleRef &ref) { genParticles_.push_back(ref); }
    void addG4Track(const SimTrack &t) { g4Tracks_.push_back(t); }
    /// iterators
    genp_iterator genParticle_begin() const { return genParticles_.begin(); }
    genp_iterator genParticle_end() const { return genParticles_.end(); }
    g4t_iterator g4Track_begin() const { return g4Tracks_.begin(); }
    g4t_iterator g4Track_end() const { return g4Tracks_.end(); }

    // Getters for Embd and Sim Tracks
    const reco::GenParticleRefVector &genParticles() const { return genParticles_; }
    // Only for clusters from the signal vertex
    const std::vector<SimTrack> &g4Tracks() const { return g4Tracks_; }

    /// @brief Electric charge. Note this is taken from the first SimTrack only.
    float charge() const {
      assert(!g4Tracks_.empty());
      return g4Tracks_[0].charge();
    }
    /// Gives charge in unit of quark charge (should be 3 times "charge()")
    int threeCharge() const { return lrintf(3.f * charge()); }

    /// @brief Four-momentum Lorentz vector. Note this is taken from the first
    /// SimTrack only.
    const math::XYZTLorentzVectorF &p4() const { return theMomentum_; }

    /// @brief spatial momentum vector
    math::XYZVectorF momentum() const { return p4().Vect(); }

    /// @brief Vector to boost to the particle centre of mass frame.
    math::XYZVectorF boostToCM() const { return p4().BoostToCM(); }

    /// @brief Magnitude of momentum vector. Note this is taken from the first
    /// SimTrack only.
    float p() const { return p4().P(); }

    /// @brief Energy. Note this is taken from the first SimTrack only.
    float energy() const { return p4().E(); }

    /// @brief Transverse energy. Note this is taken from the first SimTrack only.
    float et() const { return p4().Et(); }

    /// @brief Mass. Note this is taken from the first SimTrack only.
    float mass() const { return p4().M(); }

    /// @brief Mass squared. Note this is taken from the first SimTrack only.
    float massSqr() const { return pow(mass(), 2); }

    /// @brief Transverse mass. Note this is taken from the first SimTrack only.
    float mt() const { return p4().Mt(); }

    /// @brief Transverse mass squared. Note this is taken from the first SimTrack
    /// only.
    float mtSqr() const { return p4().Mt2(); }

    /// @brief x coordinate of momentum vector. Note this is taken from the first
    /// SimTrack only.
    float px() const { return p4().Px(); }

    /// @brief y coordinate of momentum vector. Note this is taken from the first
    /// SimTrack only.
    float py() const { return p4().Py(); }

    /// @brief z coordinate of momentum vector. Note this is taken from the first
    /// SimTrack only.
    float pz() const { return p4().Pz(); }

    /// @brief Transverse momentum. Note this is taken from the first SimTrack
    /// only.
    float pt() const { return p4().Pt(); }

    /// @brief Momentum azimuthal angle. Note this is taken from the first
    /// SimTrack only.
    float phi() const { return p4().Phi(); }

    /// @brief Momentum polar angle. Note this is taken from the first SimTrack
    /// only.
    float theta() const { return p4().Theta(); }

    /// @brief Momentum pseudorapidity. Note this is taken from the simtrack
    /// before the calorimeter
    float eta() const { return p4().Eta(); }

    /// @brief Rapidity. Note this is taken from the simtrack before the
    /// calorimeter
    float rapidity() const { return p4().Rapidity(); }

    /// @brief Same as rapidity().
    float y() const { return rapidity(); }

    /** @brief Status word.
     *
     * Returns status() from the first gen particle, or -99 if there are no gen
     * particles attached. */
    int status() const { return genParticles_.empty() ? -99 : (*genParticles_[0]).status(); }

    static const unsigned int longLivedTag;  ///< long lived flag

    /// is long lived?
    bool longLived() const { return status() & longLivedTag; }

    /** @brief Gives the total number of SimHits, in the cluster */
    int numberOfSimHits() const { return nsimhits_; }

    /** @brief Gives the total number of SimHits, in the cluster */
    int numberOfRecHits() const { return hits_.size(); }

    /** @brief add rechit with energy */
    void addRecHitAndEnergy(uint32_t hit, float energy) {
      hits_.emplace_back(hit);
      energies_.emplace_back(energy);
    }

    /** @brief add rechit fraction */
    void addHitFraction(float fraction) { fractions_.emplace_back(fraction); }

    /** @brief Returns list of rechit IDs and fractions for this SimCluster (copying legacy API) */
    std::vector<std::pair<uint32_t, float>> hits_and_fractions() const {
      // legacy returns a copy; now deterministic because sortHits() sorted it
      assertFractions_();
      std::vector<std::pair<uint32_t, float>> result;
      result.reserve(hits_.size());
      for (size_t i = 0; i < hits_.size(); ++i) {
        result.emplace_back(hits_[i], fractions_[i]);
      }
      return result;
    }

    /** @brief Returns filtered list of rechit IDs and fractions for this SimCluster based on a predicate (copying) */
    std::vector<std::pair<uint32_t, float>> filtered_hits_and_fractions(
        const std::function<bool(const DetId &)> &predicate) const {
      assertFractions_();
      std::vector<std::pair<uint32_t, float>> result;
      for (size_t i = 0; i < hits_.size(); ++i) {
        DetId detid(hits_[i]);
        if (predicate(detid))
          result.emplace_back(hits_[i], fractions_[i]);
      }
      return result;
    }

    /** @brief Returns list of rechit IDs and energies for this SimCluster (copying legacy API) */
    std::vector<std::pair<uint32_t, float>> hits_and_energies() const {
      assertEnergies_();
      std::vector<std::pair<uint32_t, float>> result;
      result.reserve(hits_.size());
      for (size_t i = 0; i < hits_.size(); ++i)
        result.emplace_back(hits_[i], energies_[i]);
      return result;
    }

    void clearHitsAndEnergies() {
      std::vector<uint32_t>().swap(hits_);
      std::vector<float>().swap(energies_);
    }

    void clearFractions() { std::vector<float>().swap(fractions_); }

    /** @brief returns the accumulated sim energy in the cluster */
    float simEnergy() const { return simhit_energy_; }

    /** @brief add simhit's energy to cluster */
    void addSimHit(const PCaloHit &hit) {
      simhit_energy_ += hit.energy();
      ++nsimhits_;
    }

    // --------------------------------------------------------------------------
    // Producer-side sorting (to be called before putting in the event)
    // --------------------------------------------------------------------------
    /** @brief Sort the hits by (det, subdet, rawId), permuting energies and fractions accordingly.
     *
     *  Required by the per-detector views; called by the producers and by the ROOT read rule. */
    void sortHits() {
      const auto hitKey = [](uint32_t rawid) {
        const DetId id(rawid);
        return std::tuple<int, int, uint32_t>(static_cast<int>(id.det()), id.subdetId(), rawid);
      };
      if (std::is_sorted(hits_.begin(), hits_.end(), [&](uint32_t a, uint32_t b) { return hitKey(a) < hitKey(b); }))
        return;

      if (!energies_.empty())
        assertEnergies_();
      if (!fractions_.empty())
        assertFractions_();

      // Sort by (det, subdet, rawid)
      std::vector<size_t> order(hits_.size());
      std::iota(order.begin(), order.end(), 0);

      std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return hitKey(hits_[a]) < hitKey(hits_[b]); });

      applyPermutation_(hits_, order);
      if (!energies_.empty())
        applyPermutation_(energies_, order);
      if (!fractions_.empty())
        applyPermutation_(fractions_, order);
    }

    // --------------------------------------------------------------------------
    // cost-free views (the hits must be sorted, see sortHits())
    // --------------------------------------------------------------------------
    HitsAndFractionsView hits_and_fractions_view() const {
      assertFractions_();
      return HitsAndFractionsView{{hits_, fractions_}};
    }

    /** @brief Hits and fractions of a single detector (empty view if it has no hits). */
    HitsAndFractionsView hits_and_fractions_view(DetId::Detector det) const {
      assertFractions_();
      auto [b, e] = detRange_(det);
      return HitsAndFractionsView{{{hits_.data() + b, e - b}, {fractions_.data() + b, e - b}}};
    }

    /** @brief Hits and fractions of a single subdetector (empty view if it has no hits). */
    HitsAndFractionsView hits_and_fractions_view(DetId::Detector det, int subdetId) const {
      assertFractions_();
      auto [bb, ee] = subdetRange_(det, subdetId);
      return HitsAndFractionsView{{{hits_.data() + bb, ee - bb}, {fractions_.data() + bb, ee - bb}}};
    }

    HitsAndEnergiesView hits_and_energies_view() const {
      assertEnergies_();
      return HitsAndEnergiesView{{hits_, energies_}};
    }

    /** @brief Hits and energies of a single detector (empty view if it has no hits). */
    HitsAndEnergiesView hits_and_energies_view(DetId::Detector det) const {
      assertEnergies_();
      auto [b, e] = detRange_(det);
      return HitsAndEnergiesView{{{hits_.data() + b, e - b}, {energies_.data() + b, e - b}}};
    }

    /** @brief Hits and energies of a single subdetector (empty view if it has no hits). */
    HitsAndEnergiesView hits_and_energies_view(DetId::Detector det, int subdetId) const {
      assertEnergies_();
      auto [bb, ee] = subdetRange_(det, subdetId);
      return HitsAndEnergiesView{{{hits_.data() + bb, ee - bb}, {energies_.data() + bb, ee - bb}}};
    }

    /** @brief Calls f(hitId, fraction) for the hits of the given detectors.
     *
     * `dets` is used as a set: the hits of each requested detector are visited
     * exactly once, whether or not the detectors are contiguous in the DetId
     * enumeration. If `dets` is empty, f is called for all hits. */
    template <typename F>
    void forEachHitAndFraction(const std::vector<DetId::Detector> &dets, F &&f) const {
      assertFractions_();
      forEachHitIndex_(dets, [&](size_t i) { f(hits_[i], fractions_[i]); });
    }

    /** @brief Calls f(hitId, energy) for the hits of the given detectors.
     *  Same semantics as forEachHitAndFraction(). */
    template <typename F>
    void forEachHitAndEnergy(const std::vector<DetId::Detector> &dets, F &&f) const {
      assertEnergies_();
      forEachHitIndex_(dets, [&](size_t i) { f(hits_[i], energies_[i]); });
    }

  protected:
    uint64_t nsimhits_{0};
    EncodedEventId event_;

    uint32_t particleId_{0};
    float simhit_energy_{0.f};
    std::vector<uint32_t> hits_;
    std::vector<float> fractions_;
    std::vector<float> energies_;

    math::XYZTLorentzVectorF theMomentum_;

    std::vector<SimTrack> g4Tracks_;  ///< Copies of SimTrack used to build SimCluster (usually there is only one)
    /// Ref to GenParticle (in case the SimCluster is created from the entire GenParticle). Usually either empty or length 1
    reco::GenParticleRefVector genParticles_;

  private:
    void assertEnergies_() const {
      if (hits_.size() != energies_.size()) {
        throw edm::Exception(edm::errors::LogicError) << "energies (" + std::to_string(energies_.size()) +
                                                             ") and hits (" + std::to_string(hits_.size()) +
                                                             ") must have the same size.";
      }
    }

    void assertFractions_() const {
      if (hits_.size() != fractions_.size()) {
        throw edm::Exception(edm::errors::LogicError) << "fractions (" + std::to_string(fractions_.size()) +
                                                             ") and hits (" + std::to_string(hits_.size()) +
                                                             ") must have the same size.";
      }
    }

    // The hits are sorted by (det, subdet, rawid), so the hits of a given
    // detector or (detector, subdetector) form a contiguous range that can be
    // located with a binary search. A detector without hits yields an empty
    // range; a set of detectors is handled one detector at a time, so detectors
    // that are not contiguous in the DetId enumeration cannot leak in.

    // Returns the [begin, end) index range within hits_ for a detector.
    std::pair<size_t, size_t> detRange_(DetId::Detector det) const {
      const auto lo = std::lower_bound(
          hits_.begin(), hits_.end(), det, [](uint32_t rawid, DetId::Detector d) { return DetId(rawid).det() < d; });
      const auto hi = std::upper_bound(
          hits_.begin(), hits_.end(), det, [](DetId::Detector d, uint32_t rawid) { return d < DetId(rawid).det(); });
      return {static_cast<size_t>(std::distance(hits_.begin(), lo)),
              static_cast<size_t>(std::distance(hits_.begin(), hi))};
    }

    // Returns the [begin, end) index range within hits_ for a det+subdet pair.
    std::pair<size_t, size_t> subdetRange_(DetId::Detector det, int subdetId) const {
      const auto less = [](uint32_t rawid, const std::pair<DetId::Detector, int> &key) {
        const DetId id(rawid);
        return std::make_pair(id.det(), id.subdetId()) < key;
      };
      const std::pair<DetId::Detector, int> loKey{det, subdetId};
      const std::pair<DetId::Detector, int> hiKey{det, subdetId + 1};
      const auto lo = std::lower_bound(hits_.begin(), hits_.end(), loKey, less);
      const auto hi = std::lower_bound(hits_.begin(), hits_.end(), hiKey, less);
      return {static_cast<size_t>(std::distance(hits_.begin(), lo)),
              static_cast<size_t>(std::distance(hits_.begin(), hi))};
    }

    // Calls f(index) for every hit index of the given detectors (all hits if empty).
    template <typename F>
    void forEachHitIndex_(const std::vector<DetId::Detector> &dets, F &&f) const {
      if (dets.empty()) {
        for (size_t i = 0; i < hits_.size(); ++i)
          f(i);
        return;
      }
      for (auto det : dets) {
        auto [b, e] = detRange_(det);
        for (size_t i = b; i < e; ++i)
          f(i);
      }
    }

    template <typename T>
    static void applyPermutation_(std::vector<T> &v, const std::vector<size_t> &order) {
      std::vector<T> tmp;
      tmp.reserve(v.size());
      for (size_t idx : order)
        tmp.push_back(v[idx]);
      v.swap(tmp);
    }
  };

  template <typename R>
    requires std::ranges::random_access_range<const R> && std::ranges::sized_range<const R> &&
             std::same_as<std::ranges::range_value_t<R>, SimCluster>
  SimCluster SimCluster::mergeHitsFromCollection(R const &inputs) {
    assert(!std::ranges::empty(inputs));
    SimCluster ret;
    ret.event_ = inputs[0].event_;
    ret.particleId_ = inputs[0].particleId_;

    ret.g4Tracks_.reserve(inputs.size());
    std::unordered_map<uint32_t, float> acc_energies;
    for (SimCluster const &other : inputs) {
      ret.simhit_energy_ += other.simhit_energy_;

      assert(other.hits_.size() == other.energies_.size());
      for (std::size_t i = 0; i < other.hits_.size(); i++) {
        acc_energies[other.hits_[i]] += other.energies_[i];
      }

      assert(!other.g4Tracks_.empty());  // otherwise we could end up without any sim track
      ret.g4Tracks_.insert(ret.g4Tracks_.end(), other.g4Tracks_.begin(), other.g4Tracks_.end());
    }

    ret.hits_.reserve(acc_energies.size());
    ret.energies_.reserve(acc_energies.size());
    for (auto const &[detId, energy] : acc_energies) {
      ret.hits_.push_back(detId);
      ret.energies_.push_back(energy);
    }

    ret.nsimhits_ = ret.hits_.size();

    return ret;
  }
}  // namespace io_v1
using SimCluster = io_v1::SimCluster;

#endif  // SimDataFormats_SimCluster_H
