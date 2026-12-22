#include "RecoLocalCalo/HGCalRecAlgos/interface/HGCalESProducerTools.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/Utilities/interface/RegexMatch.h"
#include <sstream>  // for std::istringstream
#include <regex>
#include <algorithm>

namespace hgcal {

  // @short search for longest matching key matching a given typecode key in a JSON (following insertion order)
  // allow glob patterns, e.g. 'ML-*', 'M[LH]-[A-Z]3*', etc.
  std::string search_modkey(const std::string& module, const json& data, const std::string& name = "") {
    if (!data.is_object() || data.empty()) {
      cms::Exception ex("InvalidData");
      ex << "'" << name << "' does not have the expected map/dict structure!";
      ex.addContext("Calling hgcal::search_modkey()");
      throw ex;
    }

    std::vector<std::string> matchedKeys;
    for (auto it = data.begin(); it != data.end(); ++it) {
      std::regex re(edm::glob2reg(it.key()));
      if (!std::regex_match(module, re))
        continue;  // key does not match
      edm::LogInfo("search_modkey") << "search_modkey: Matched module='" << module << "' to modkey='" << it.key()
                                    << "'";
      matchedKeys.push_back(it.key());
    }

    //no keys found
    if (matchedKeys.empty()) {
      cms::Exception ex("InvalidData");
      ex << "Could not find matching key for '" << module << "' in '" << name << "'! Returning first key '"
         << data.begin().key() << "'...";
      ex.addContext("Calling hgcal::search_modkey()");
      throw ex;
    }

    //return largest match
    auto largestKey = std::max_element(
        matchedKeys.begin(), matchedKeys.end(), [](const auto& k1, const auto& k2) { return k1.size() < k2.size(); });

    return *largestKey;
  }

  // @short search first match to a given FED index in a JSON (following insertion order)
  // allow glob patterns like. '1*', '1[0-5]', etc. and
  // allow numerical ranges like '0-20', '20-40', etc.
  std::string search_fedkey(const int& fedid, const json& data, const std::string& name = "") {
    if (!data.is_object() || data.empty()) {
      cms::Exception ex("InvalidData");
      ex << "'" << name << "' does not have the expected map/dict structure!";
      ex.addContext("Calling hgcal::search_fedkey()");
      throw ex;
    }

    //this is priority match array: first exact, second by range, third glob, last first one
    auto it = data.begin();
    const std::string sfedid = std::to_string(fedid);
    const std::string default_key = data.begin().key();  // use first key as default
    std::array<std::string, 4> match_cands{"", "", "", default_key};
    while (it != data.end()) {
      std::string fedkey = it.key();

      //exact: no need to search more
      if (fedkey == sfedid) {
        match_cands[0] = fedkey;
        break;
      }

      //not exact: try as numerical range but keep going as this may depend on data ordering
      int low, high;
      char dash;
      std::istringstream iss(fedkey.c_str());
      // parse [integer][character][integer] pattern
      if (iss >> low >> dash >> high && iss.eof() && dash == '-') {
        if (low <= fedid and fedid <= high) {  // matches numerical range
          match_cands[1] = fedkey;
        }
        //not exact: try as glob pattern but keep going as this may depend on data ordering
      } else {
        std::regex re(edm::glob2reg(fedkey));
        if (std::regex_match(sfedid, re)) {  // found matching key !
          match_cands[2] = fedkey;
        }
      }
      ++it;
    }

    //return the first match which is not empty
    auto fedkeyIt = std::find_if(match_cands.begin(), match_cands.end(), [](const auto& s) { return !s.empty(); });
    return *fedkeyIt;
  }

  // @short check if JSON data contains key
  bool check_keys(const json& data,
                  const std::string& firstkey,
                  const std::vector<std::string>& keys,
                  const std::string& fname) {
    bool iscomplete = true;
    for (auto const& key : keys) {
      if (not data[firstkey].contains(key)) {
        edm::LogWarning("checkkeys") << " JSON is missing key '" << key << "' for " << firstkey << "!"
                                     << " Please check file " << fname;
        iscomplete = false;
      }
    }
    return iscomplete;
  }

  // @short check if JSON data contains key
  bool check_keys(const json& data, const std::vector<std::string>& keys, const std::string& fname) {
    bool iscomplete = true;
    for (auto const& key : keys) {
      if (not data.contains(key)) {
        edm::LogWarning("checkkeys") << " JSON is missing key '" << key << "'! Please check file " << fname;
        iscomplete = false;
      }
    }
    return iscomplete;
  }

}  // namespace hgcal
