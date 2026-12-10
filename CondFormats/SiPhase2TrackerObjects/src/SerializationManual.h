#include <boost/archive/archive_exception.hpp>

// The generator skips classes nested in a COND_SERIALIZABLE_MANUAL class
template <class Archive>
void TrackerDetToDTCELinkCablingMap::ModuleInfo::serialize(Archive& ar, const unsigned int) {
  ar& boost::serialization::make_nvp("nChips", nChips);
  ar& boost::serialization::make_nvp("nElinks", nElinks);
  ar& boost::serialization::make_nvp("section", section);
  ar& boost::serialization::make_nvp("layer", layer);
  ar& boost::serialization::make_nvp("ring", ring);
  ar& boost::serialization::make_nvp("subtype", subtype);
}
COND_SERIALIZATION_INSTANTIATE(TrackerDetToDTCELinkCablingMap::ModuleInfo);

// Payloads written before moduleInfoByDetId_ existed end right after the two cabling maps: read them with no module
// info, but rethrow if the stream ends inside the module info
template <class Archive>
void TrackerDetToDTCELinkCablingMap::serialize(Archive& ar, const unsigned int) {
  ar& boost::serialization::make_nvp("cablingMapDetIdToDTCELinkId-", cablingMapDetIdToDTCELinkId_);
  ar& boost::serialization::make_nvp("cablingMapDTCELinkIdToDetId-", cablingMapDTCELinkIdToDetId_);
  if constexpr (Archive::is_loading::value) {
    try {
      ar& boost::serialization::make_nvp("moduleInfoByDetId-", moduleInfoByDetId_);
    } catch (boost::archive::archive_exception const& e) {
      if (e.code != boost::archive::archive_exception::input_stream_error || !moduleInfoByDetId_.empty())
        throw;
    }
  } else {
    ar& boost::serialization::make_nvp("moduleInfoByDetId-", moduleInfoByDetId_);
  }
}
COND_SERIALIZATION_INSTANTIATE(TrackerDetToDTCELinkCablingMap);
