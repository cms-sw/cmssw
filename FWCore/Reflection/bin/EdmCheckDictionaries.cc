#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "boost/program_options.hpp"

#include "ROOT/REntry.hxx"
#include "ROOT/RField.hxx"
#include "ROOT/RNTuple.hxx"
#include "ROOT/RNTupleModel.hxx"
#include "ROOT/RNTupleReader.hxx"
#include "ROOT/RNTupleWriter.hxx"
#include "TBaseClass.h"
#include "TBufferFile.h"
#include "TClass.h"
#include "TClassEdit.h"
#include "TError.h"
#include "TEnv.h"
#include "THashTable.h"
#include "TInterpreter.h"
#include "TList.h"
#include "TMemFile.h"
#include "TTree.h"

#include "FWCore/Utilities/interface/make_sentry.h"

std::string g_prefix = "";

auto originalErrorHandler() {
  static auto handler = GetErrorHandler();
  return handler;
}

void RootErrorHandler(int level, bool b, char const* location, char const* message) {
  if (level >= kWarning) {
    throw std::runtime_error(g_prefix + std::string(message) + " (from " + location + ")");
  }
  originalErrorHandler()(level, b, location, message);
}

// Round-trips obj through a ROOT streamer to a memory buffer and back, verifying the streamer works.
bool checkStreamerRoundTrip(TClass* cl, void* obj) {
  TBufferFile writeBuffer(TBuffer::kWrite);
  cl->Streamer(obj, writeBuffer);

  TBufferFile readBuffer(TBuffer::kRead, writeBuffer.BufferSize(), writeBuffer.Buffer(), kFALSE);
  void* newObj = cl->New();
  if (not newObj) {
    std::cout << "Could not construct object for streamer read-back of " << cl->GetName() << std::endl;
    return false;
  }
  cl->Streamer(newObj, readBuffer);
  cl->Destructor(newObj);
  return true;
}

// Round-trips obj through a TTree branch stored in a ROOT in-memory file, verifying (de)serialization works.
bool checkTTreeRoundTrip(TClass* cl, void* obj) {
  TMemFile file("checkTTreeRoundTrip.root", "RECREATE");
  TTree tree("t", "t");
  int splitlevel = 0;
  TBranch* branch = tree.Branch(cl->GetName(), cl->GetName(), &obj, 32000, splitlevel);
  if (not branch) {
    std::cout << "Could not create TTree branch for " << cl->GetName() << std::endl;
    return false;
  }
  tree.Fill();

  void* newObj = cl->New();
  if (not newObj) {
    std::cout << "Could not construct object for TTree read-back of " << cl->GetName() << std::endl;
    return false;
  }
  // Pass cl explicitly: the void* template deduction can't identify the real class.
  tree.SetBranchAddress(cl->GetName(), &newObj, cl, kOther_t, true);
  tree.GetEntry(0);
  cl->Destructor(newObj);
  return true;
}

// Round-trips obj through an RNTuple stored in a ROOT in-memory file, verifying (de)serialization works.
bool checkRNTupleRoundTrip(TClass* cl, void* obj) {
  TMemFile file("checkRNTupleRoundTrip.root", "RECREATE");
  {
    auto model = ROOT::RNTupleModel::CreateBare();
    auto field = ROOT::RFieldBase::Create("obj", cl->GetName());
    if (not field) {
      std::cout << "Could not create RNTuple field for " << cl->GetName() << ": " << field.GetError()->GetReport()
                << std::endl;
      return false;
    }
    model->AddField(field.Unwrap());
    model->Freeze();
    auto entry = model->CreateBareEntry();
    entry->BindRawPtr<void>("obj", obj);
    auto writer = ROOT::RNTupleWriter::Append(std::move(model), "ntuple", file);
    writer->Fill(*entry);
    // Destroying the writer commits the dataset
  }

  std::unique_ptr<ROOT::RNTuple> anchor(file.Get<ROOT::RNTuple>("ntuple"));
  if (not anchor) {
    std::cout << "Could not find RNTuple anchor for " << cl->GetName() << std::endl;
    return false;
  }
  auto reader = ROOT::RNTupleReader::Open(*anchor);
  auto entry = reader->GetModel().CreateBareEntry();
  void* newObj = cl->New();
  if (not newObj) {
    std::cout << "Could not construct object for RNTuple read-back of " << cl->GetName() << std::endl;
    return false;
  }
  auto sentry = edm::make_sentry(newObj, [cl](void* p) { cl->Destructor(p); });
  entry->BindRawPtr<void>("obj", newObj);
  reader->LoadEntry(0, *entry);
  return true;
}

bool checkMissingDictionaries(TClass* cl, bool recurseTemplateArgs) {
  g_prefix += ' ';
  auto sentry = edm::make_sentry(&g_prefix, [](std::string* s) { s->pop_back(); });
  if (not cl) {
    std::cout << g_prefix << "TClass is null" << std::endl;
    return false;
  }
  bool success = true;

  THashTable hashTable;
  bool recursive = true;
  cl->GetMissingDictionaries(hashTable, recursive);
  for (auto const& item : hashTable) {
    std::cout << g_prefix << "Missing dictionary for " << item->GetName() << std::endl;
    success = false;
  }

  TClassEdit::TSplitType split(cl->GetName(), TClassEdit::kDropStlDefault);
  // At least one template argument
  if (recurseTemplateArgs and split.IsTemplate()) {
    for (auto it = split.fElements.begin() + 1; it != split.fElements.end(); ++it) {
      if (it->empty())
        continue;
      std::cout << g_prefix << "Recursing to template argument '" << *it << "'" << std::endl;
      success = success & checkMissingDictionaries(TClass::GetClass(it->c_str()), recurseTemplateArgs);
    }
  }

  return success;
}

struct Options {
  bool ioRoundTrip = false;
  bool recurseTemplateArgs = false;
  bool autoParsing = true;
  std::optional<int> rootDebug;
  std::vector<std::string> classNames;
};

int main(int argc, char** argv) {
  namespace po = boost::program_options;

  po::options_description visible("Options");
  // clang-format off
  visible.add_options()
    ("help,h", "Print this help")
    ("io-roundtrip", "Also do IO round trips (streamer, TTree, RNTuple)")
    ("recurse-template-args", "Also check the template arguments recursively")
    ("no-autoparsing", "Disable header auto-parsing")
    ("root-debug", po::value<int>(), "Set ROOT's gDebug to the given level");
  // clang-format on
  po::options_description hidden;
  hidden.add_options()("class-name", po::value<std::vector<std::string>>());
  po::options_description all;
  all.add(visible).add(hidden);
  po::positional_options_description positional;
  positional.add("class-name", -1);

  auto printUsage = [&visible]() {
    std::cout << "Usage: edmCheckDictionaries [options] <list of edm::Wrapper class names>\n"
              << "Checks that TClass::GetClass() works for each argument class name\n\n"
              << visible << std::endl;
  };

  po::variables_map vm;
  try {
    po::store(po::command_line_parser(argc, argv).options(all).positional(positional).run(), vm);
    po::notify(vm);
  } catch (po::error const& e) {
    std::cout << e.what() << std::endl;
    printUsage();
    return EXIT_FAILURE;
  }

  if (vm.count("help") or not vm.count("class-name")) {
    printUsage();
    return EXIT_SUCCESS;
  }

  Options options;
  options.classNames = vm["class-name"].as<std::vector<std::string>>();
  options.ioRoundTrip = vm.count("io-roundtrip") > 0;
  options.recurseTemplateArgs = vm.count("recurse-template-args") > 0;
  options.autoParsing = vm.count("no-autoparsing") == 0;
  if (vm.count("root-debug")) {
    options.rootDebug = vm["root-debug"].as<int>();
  }

  bool success = true;
  bool const autoParsing = options.autoParsing;

  originalErrorHandler();
  SetErrorHandler(RootErrorHandler);
  gInterpreter->SetClassAutoparsing(autoParsing);
  if (options.rootDebug) {
    gDebug = *options.rootDebug;
  }

  for (auto const& className : options.classNames) {
    TClass* cl = nullptr;
    try {
      cl = TClass::GetClass(className.c_str());
      if (cl) {
        std::cout << "Found TClass for " << cl->GetName() << std::endl;
        success = success & checkMissingDictionaries(cl, options.recurseTemplateArgs);

        if (options.ioRoundTrip and not(cl->Property() & kIsAbstract)) {
          void* obj = cl->New();
          if (not obj) {
            std::cout << " construction failed" << std::endl;
            success = false;
            continue;
          }
          auto objSentry = edm::make_sentry(obj, [cl](void* p) { cl->Destructor(p); });

          if (not checkStreamerRoundTrip(cl, obj)) {
            success = false;
          }

          if (not checkTTreeRoundTrip(cl, obj)) {
            success = false;
          }

          if (not checkRNTupleRoundTrip(cl, obj)) {
            success = false;
          }
        }
      }
    } catch (std::runtime_error& e) {
      std::cout << e.what() << std::endl;
      success = false;
      continue;
    }
    if (not cl) {
      std::cout << "No TClass for " << className.c_str() << std::endl;
      success = false;
    }
  }

  // TInterpreter::Print() writes to std::cout, capture the output to
  // be able to inspect it
  std::string autoparsed;
  {
    std::ostringstream captured;
    auto* const originalBuffer = std::cout.rdbuf(captured.rdbuf());
    gInterpreter->Print("autoparsed");
    std::cout.rdbuf(originalBuffer);
    autoparsed = captured.str();
  }
  // The report consists of a header line followed by one line per
  // auto-parsed class
  if (std::count(autoparsed.begin(), autoparsed.end(), '\n') > 1) {
    std::cout << "Classes were auto-parsed, i.e. their dictionaries are not fully loaded" << std::endl;
    std::cout << autoparsed;
    success = false;
  }

  return success ? EXIT_SUCCESS : EXIT_FAILURE;
}
