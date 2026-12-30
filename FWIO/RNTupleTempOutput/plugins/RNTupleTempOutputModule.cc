#include "FWCore/Framework/interface/EventForOutput.h"
#include "FWCore/Framework/interface/LuminosityBlockForOutput.h"
#include "FWCore/Framework/interface/ProcessBlockForOutput.h"
#include "FWCore/Framework/interface/InputProcessBlockForOutput.h"
#include "FWCore/Framework/interface/RunForOutput.h"
#include "FWCore/Framework/interface/FileBlock.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/ServiceRegistry/interface/Service.h"
#include "DataFormats/Provenance/interface/ProductDescription.h"
#include "DataFormats/Provenance/interface/Parentage.h"
#include "DataFormats/Provenance/interface/ParentageRegistry.h"
#include "DataFormats/Provenance/interface/ProductProvenance.h"
#include "FWCore/Framework/interface/ProductProvenanceRetriever.h"
#include "FWCore/Utilities/interface/Algorithms.h"
#include "FWCore/Utilities/interface/EDMException.h"
#include "FWCore/Utilities/interface/TimeOfDay.h"
#include "FWCore/Utilities/interface/WrappedClassName.h"
#include "FWIO/RNTupleTempInput/interface/RNTupleFileBlock.h"

#include "RNTupleTempOutputModule.h"
#include "RootOutputFile.h"

#include "Compression.h"
#include "TObjArray.h"
#include "ROOT/RNTupleDescriptor.hxx"
#include "ROOT/RNTupleReader.hxx"
#include "ROOT/RVersion.hxx"
#include "TDictAttributeMap.h"

#include <fstream>
#include <iomanip>
#include <sstream>
#include "boost/algorithm/string.hpp"

namespace edm::rntuple_temp {
  inline bool RNTupleTempOutputModule::SetStreamerForDataProduct::match(std::string const& iBranchName) const {
    return std::regex_match(iBranchName, branch_);
  }

  std::regex RNTupleTempOutputModule::SetStreamerForDataProduct::convert(
      std::string const& iGlobBranchExpression) const {
    std::string tmp(iGlobBranchExpression);
    boost::replace_all(tmp, "*", ".*");
    boost::replace_all(tmp, "?", ".");
    return std::regex(tmp);
  }

  namespace {
    std::vector<RNTupleTempOutputModule::SetStreamerForDataProduct> fromConfig(
        std::vector<edm::ParameterSet> const& iConfig) {
      std::vector<RNTupleTempOutputModule::SetStreamerForDataProduct> returnValue;
      returnValue.reserve(iConfig.size());

      for (auto const& prod : iConfig) {
        returnValue.emplace_back(prod.getUntrackedParameter<std::string>("product"),
                                 prod.getUntrackedParameter<bool>("useStreamer"));
      }
      return returnValue;
    }

    std::optional<bool> useStreamer(std::string const& iName,
                                    std::vector<RNTupleTempOutputModule::SetStreamerForDataProduct> const& iSpecial) {
      auto nameNoDot = iName.substr(0, iName.size() - 1);
      for (auto const& prod : iSpecial) {
        if (prod.match(nameNoDot)) {
          return prod.useStreamer_;
        }
      }
      return {};
    }

    edm::rntuple_temp::RNTupleTempOutputModule::Optimizations fromConfig(edm::ParameterSet const& iConfig) {
      edm::rntuple_temp::RNTupleTempOutputModule::Optimizations opts;
      opts.approxZippedClusterSize = iConfig.getUntrackedParameter<unsigned long long>("approxZippedClusterSize");
      opts.maxUnzippedClusterSize = iConfig.getUntrackedParameter<unsigned long long>("maxUnzippedClusterSize");
      opts.initialUnzippedPageSize = iConfig.getUntrackedParameter<unsigned long long>("initialUnzippedPageSize");
      opts.maxUnzippedPageSize = iConfig.getUntrackedParameter<unsigned long long>("maxUnzippedPageSize");
      opts.pageBufferBudget = iConfig.getUntrackedParameter<unsigned long long>("pageBufferBudget");
      opts.useBufferedWrite = iConfig.getUntrackedParameter<bool>("useBufferedWrite");
      opts.useDirectIO = iConfig.getUntrackedParameter<bool>("useDirectIO");
      return opts;
    }

    // ROOT compression settings (algorithm * 100 + level) of the configuration
    int compressionSettingsFromConfig(edm::ParameterSet const& iConfig) {
      auto const& algorithm = iConfig.getUntrackedParameter<std::string>("compressionAlgorithm");
      int const level = iConfig.getUntrackedParameter<int>("compressionLevel");
      if (algorithm == "ZLIB") {
        return ROOT::CompressionSettings(ROOT::RCompressionSetting::EAlgorithm::kZLIB, level);
      } else if (algorithm == "LZMA") {
        return ROOT::CompressionSettings(ROOT::RCompressionSetting::EAlgorithm::kLZMA, level);
      } else if (algorithm == "ZSTD") {
        return ROOT::CompressionSettings(ROOT::RCompressionSetting::EAlgorithm::kZSTD, level);
      } else if (algorithm == "LZ4") {
        return ROOT::CompressionSettings(ROOT::RCompressionSetting::EAlgorithm::kLZ4, level);
      }
      throw edm::Exception(errors::Configuration)
          << "RNTupleTempOutputModule configured with unknown compression algorithm '" << algorithm << "'\n"
          << "Allowed compression algorithms are ZLIB, LZMA, LZ4, and ZSTD\n";
    }
  }  // namespace
}  // namespace edm::rntuple_temp
namespace edm::rntuple_temp {
  RNTupleTempOutputModule::RNTupleTempOutputModule(ParameterSet const& pset)
      : edm::one::OutputModuleBase::OutputModuleBase(pset),
        one::OutputModule<WatchInputFiles>(pset),
        rootServiceChecker_(),
        auxItems_(),
        selectedOutputItemList_(),
        fileName_(pset.getUntrackedParameter<std::string>("fileName")),
        logicalFileName_(pset.getUntrackedParameter<std::string>("logicalFileName")),
        catalog_(pset.getUntrackedParameter<std::string>("catalog")),
        maxFileSize_(pset.getUntrackedParameter<int>("maxSize")),
        configuredCompressionSettings_(compressionSettingsFromConfig(pset)),
        optimizations_(fromConfig(pset.getUntrackedParameterSet("rntupleWriteOptions"))),
        dropMetaData_(DropNone),
        moduleLabel_(pset.getParameter<std::string>("@module_label")),
        initializedFromInput_(false),
        outputFileCount_(0),
        inputFileCount_(0),
        branchParents_(),
        productDependencies_(),
        overrideInputFileFieldStorage_(pset.getUntrackedParameter<bool>("overrideInputFileFieldStorage")),
        mergeJob_(pset.getUntrackedParameter<bool>("mergeJob")),
        rootOutputFile_(),
        statusFileName_(),
        overrideGUID_(pset.getUntrackedParameter<std::string>("overrideGUID")),
        noSplitSubFields_(pset.getUntrackedParameterSet("fieldLevelOptimizations")
                              .getUntrackedParameter<std::vector<std::string>>("noSplitSubFields")),
        overrideStreamer_(
            fromConfig(pset.getUntrackedParameterSet("fieldLevelOptimizations")
                           .getUntrackedParameter<std::vector<edm::ParameterSet>>("overrideDataProductStreamer"))),
        allProductsUseStreamer_(
            pset.getUntrackedParameterSet("fieldLevelOptimizations").getUntrackedParameter<bool>("useStreamer")) {
    if (pset.getUntrackedParameter<bool>("writeStatusFile")) {
      std::ostringstream statusfilename;
      statusfilename << moduleLabel_ << '_' << getpid();
      statusFileName_ = statusfilename.str();
    }

    std::string dropMetaData(pset.getUntrackedParameter<std::string>("dropMetaData"));
    if (dropMetaData.empty())
      dropMetaData_ = DropNone;
    else if (dropMetaData == std::string("NONE"))
      dropMetaData_ = DropNone;
    else if (dropMetaData == std::string("DROPPED"))
      dropMetaData_ = DropDroppedPrior;
    else if (dropMetaData == std::string("PRIOR"))
      dropMetaData_ = DropPrior;
    else if (dropMetaData == std::string("ALL"))
      dropMetaData_ = DropAll;
    else {
      throw edm::Exception(errors::Configuration, "Illegal dropMetaData parameter value: ")
          << dropMetaData << ".\n"
          << "Legal values are 'NONE', 'DROPPED', 'PRIOR', and 'ALL'.\n";
    }

    // We don't use this next parameter, but we read it anyway because it is part
    // of the configuration of this module.  An external parser creates the
    // configuration by reading this source code.
    pset.getUntrackedParameterSet("dataset");
  }

  void RNTupleTempOutputModule::beginJob() {}

  void RNTupleTempOutputModule::initialRegistry(edm::ProductRegistry const& iReg) {
    reg_ = std::make_unique<ProductRegistry>(iReg.productList());
  }

  std::string const& RNTupleTempOutputModule::currentFileName() const { return rootOutputFile_->fileName(); }

  RNTupleTempOutputModule::AuxItem::AuxItem() : basketSize_(ProductDescription::invalidBasketSize) {}

  RNTupleTempOutputModule::OutputItem::OutputItem(ProductDescription const* bd,
                                                  EDGetToken const& token,
                                                  bool streamerProduct,
                                                  InputColumnTypes inputColumnTypes)
      : productDescription_(bd),
        token_(token),
        product_(nullptr),
        streamerProduct_(streamerProduct),
        inputColumnTypes_(std::move(inputColumnTypes)) {}

  namespace {
    std::string fixName(std::string_view iName) {
      if (not iName.empty() and iName.back() == '.') {
        iName.remove_suffix(1);
      }
      return std::string(iName);
    }

    // Records, for all the descendants of the field (including the field itself) that have columns,
    // the qualified field name and the on-disk column types of the first column representation.
    // Fields with more than one column representation and projected fields are skipped.
    void collectColumnTypes(ROOT::RNTupleDescriptor const& desc,
                            ROOT::DescriptorId_t fieldId,
                            RNTupleTempOutputModule::InputColumnTypes& result) {
      auto const& fieldDesc = desc.GetFieldDescriptor(fieldId);
      auto const& columnIds = fieldDesc.GetLogicalColumnIds();
      // Background on the RNTuple on-disk layout:
      // - The data of a field are stored in columns. Not all fields have columns: e.g. a float field
      //   has one column for the values, and a std::vector field has one column for the offsets
      //   (the element values are in the columns of its subfield), whereas a class field has none
      //   (its data are in the columns of its subfields).
      // - A column representation is the list of on-disk types used for the columns of a field. For
      //   example a float can be stored as kSplitReal32 (bytes of the values are reordered, usually
      //   compressing better) or kReal32 (no reordering, see noSplitField() in RootOutputRNTuple.cc).
      //   A field normally has one column representation, but can have several if the representation
      //   changes between clusters (e.g. when files written with different representations are merged).
      // - The column cardinality is the number of columns in one column representation, and is the
      //   same for all representations of the field (e.g. 1 for a float, 2 for a std::string: offsets
      //   and characters).
      // - The logical column ids identify the columns of the field in the descriptor. They are ordered
      //   first by the representation, and then by the column within the representation. The number of
      //   ids is therefore the column cardinality times the number of representations. ("Logical" as
      //   opposed to "physical": the columns of a projected field, see below, have their own logical
      //   ids but refer to the physical columns, i.e. the stored data, of another field.)
      // - A projected field is an alternative name (alias) for another field, called the source
      //   field. It has no data of its own, its columns are references to the columns of the source
      //   field. The column types are therefore recorded for the source field only.
      // The field is recorded if it has columns, it is not a projected field, and it has exactly one
      // column representation (the number of the logical column ids equals the column cardinality).
      //
      // Hopefully we'll get this mechanism replaced with something simpler with the RNTuple developers
      if (not columnIds.empty() and not fieldDesc.IsProjectedField() and
          fieldDesc.GetColumnCardinality() == columnIds.size()) {
        std::vector<ROOT::ENTupleColumnType> types;
        types.reserve(columnIds.size());
        for (auto columnId : columnIds) {
          types.push_back(desc.GetColumnDescriptor(columnId).GetType());
        }
        result.emplace(desc.GetQualifiedFieldName(fieldId), std::move(types));
      }
      for (auto const& child : desc.GetFieldIterable(fieldId)) {
        collectColumnTypes(desc, child.GetId(), result);
      }
    }

    // The compression settings of the first column range which has them.
    std::optional<std::uint32_t> compressionSettingsOf(ROOT::RNTupleReader* reader, std::string const& auxiliaryName) {
      if (reader == nullptr or reader->GetNEntries() == 0) {
        return {};
      }
      // The cluster metadata are loaded only when needed, so read a field to load those of the first entry
      reader->GetView<void>(auxiliaryName)(0);
      auto const& desc = reader->GetDescriptor();
      for (auto const& cluster : desc.GetActiveClusterIterable()) {
        for (auto const& columnRange : cluster.GetColumnRangeIterable()) {
          if (not columnRange.IsSuppressed() and columnRange.GetCompressionSettings()) {
            return columnRange.GetCompressionSettings();
          }
        }
      }
      return {};
    }

    std::regex convertBranchExpression(std::string const& iGlobBranchExpression) {
      std::string tmp(iGlobBranchExpression);
      boost::replace_all(tmp, "*", ".*");
      boost::replace_all(tmp, "?", ".");
      return std::regex(tmp);
    }
  }  // namespace

  bool RNTupleTempOutputModule::AliasForBranch::match(std::string const& iBranchName) const {
    return std::regex_match(iBranchName, branch_);
  }

  std::regex RNTupleTempOutputModule::AliasForBranch::convert(std::string const& iGlobBranchExpression) const {
    return convertBranchExpression(iGlobBranchExpression);
  }

  void RNTupleTempOutputModule::fillSelectedItemList(BranchType branchType,
                                                     std::string const& processName,
                                                     ROOT::RNTupleReader* inputReader,
                                                     OutputItemList& outputItemList) {
    SelectedProducts const& keptVector = keptProducts()[branchType];

    ROOT::RNTupleDescriptor const* inputDescriptor =
        (inputReader != nullptr && !overrideInputFileFieldStorage_) ? &inputReader->GetDescriptor() : nullptr;

    // Fill outputItemList with an entry for each branch.
    // The storage of the copied products is taken from the first input file only. The products
    // of later input files are read according to their own storage and written with this one.
    for (auto const& kept : keptVector) {
      ProductDescription const& prod = *kept.first;
      if (branchType == InProcess && processName != prod.processName()) {
        continue;
      }
      bool streamerProduct = allProductsUseStreamer_ or useStreamer(prod.branchName(), overrideStreamer_);
      InputColumnTypes inputColumnTypes;
      if (inputDescriptor != nullptr && !prod.produced()) {
        auto fieldId = inputDescriptor->FindFieldId(fixName(prod.branchName()));
        if (fieldId != ROOT::kInvalidDescriptorId) {
          streamerProduct =
              inputDescriptor->GetFieldDescriptor(fieldId).GetStructure() == ROOT::ENTupleStructure::kStreamer;
          if (mergeJob_ && !streamerProduct) {
            collectColumnTypes(*inputDescriptor, fieldId, inputColumnTypes);
          }
        }
      }
      outputItemList.emplace_back(&prod, kept.second, streamerProduct, std::move(inputColumnTypes));
    }
  }

  void RNTupleTempOutputModule::beginInputFile(FileBlock const& fb) {
    if (isFileOpen()) {
      //Faster to read ChildrenBranches directly from input
      // file than to build it every event
      auto const& branchToChildMap = fb.productDependencies().childLookup();
      for (auto const& parentToChildren : branchToChildMap) {
        for (auto const& child : parentToChildren.second) {
          productDependencies_.insertChild(parentToChildren.first, child);
        }
      }
      rootOutputFile_->beginInputFile(fb, remainingEvents());
    }
  }

  void RNTupleTempOutputModule::openFile(FileBlock const& fb) {
    if (!isFileOpen()) {
      reallyOpenFile();
      beginInputFile(fb);
    }
  }

  void RNTupleTempOutputModule::respondToOpenInputFile(FileBlock const& fb) {
    if (!initializedFromInput_) {
      std::vector<std::string> const& processesWithProcessBlockProducts =
          outputProcessBlockHelper().processesWithProcessBlockProducts();
      unsigned int numberOfProcessesWithProcessBlockProducts = processesWithProcessBlockProducts.size();
      unsigned int numberOfTRNTuples = numberOfRunLumiEventProductTrees + numberOfProcessesWithProcessBlockProducts;
      selectedOutputItemList_.resize(numberOfTRNTuples);

      auto const* rntupleFileBlock = dynamic_cast<RNTupleFileBlock const*>(&fb);
      for (unsigned int i = InEvent; i < NumBranchTypes; ++i) {
        BranchType branchType = static_cast<BranchType>(i);
        if (branchType != InProcess) {
          std::string processName;
          ROOT::RNTupleReader* inputReader = rntupleFileBlock ? (branchType == InEvent ? rntupleFileBlock->eventReader()
                                                                 : branchType == InLumi ? rntupleFileBlock->lumiReader()
                                                                                        : rntupleFileBlock->runReader())
                                                              : nullptr;
          OutputItemList& outputItemList = selectedOutputItemList_[branchType];
          fillSelectedItemList(branchType, processName, inputReader, outputItemList);
        } else {
          // Handle output items in ProcessBlocks
          for (unsigned int k = InProcess; k < numberOfTRNTuples; ++k) {
            OutputItemList& outputItemList = selectedOutputItemList_[k];
            std::string const& processName = processesWithProcessBlockProducts[k - InProcess];
            ROOT::RNTupleReader* inputReader =
                rntupleFileBlock ? rntupleFileBlock->processBlockReader(processName) : nullptr;
            fillSelectedItemList(branchType, processName, inputReader, outputItemList);
          }
        }
      }
      if (mergeJob_ && rntupleFileBlock) {
        // Use the first of Events, LuminosityBlocks, and Runs that has compression information
        for (auto const& [reader, branchType] : {std::pair{rntupleFileBlock->eventReader(), InEvent},
                                                 std::pair{rntupleFileBlock->lumiReader(), InLumi},
                                                 std::pair{rntupleFileBlock->runReader(), InRun}}) {
          inputCompressionSettings_ = compressionSettingsOf(reader, BranchTypeToAuxiliaryBranchName(branchType));
          if (inputCompressionSettings_) {
            break;
          }
        }
      }
      initializedFromInput_ = true;
    }
    ++inputFileCount_;
    beginInputFile(fb);
  }

  void RNTupleTempOutputModule::respondToCloseInputFile(FileBlock const& fb) {
    if (rootOutputFile_)
      rootOutputFile_->respondToCloseInputFile(fb);
  }

  void RNTupleTempOutputModule::setProcessesWithSelectedMergeableRunProducts(std::set<std::string> const& processes) {
    processesWithSelectedMergeableRunProducts_.assign(processes.begin(), processes.end());
  }

  RNTupleTempOutputModule::~RNTupleTempOutputModule() {}

  void RNTupleTempOutputModule::write(EventForOutput const& e) {
    updateBranchParents(e);
    rootOutputFile_->writeOne(e);
    if (!statusFileName_.empty()) {
      std::ofstream statusFile(statusFileName_.c_str());
      statusFile << e.id() << " time: " << std::setprecision(3) << TimeOfDay() << '\n';
      statusFile.close();
    }
  }

  void RNTupleTempOutputModule::writeLuminosityBlock(LuminosityBlockForOutput const& lb) {
    rootOutputFile_->writeLuminosityBlock(lb);
  }

  void RNTupleTempOutputModule::writeRun(RunForOutput const& r) {
    if (!reg_ or (reg_->size() < r.productRegistry().size())) {
      reg_ = std::make_unique<ProductRegistry>(r.productRegistry().productList());
    }
    rootOutputFile_->writeRun(r);
  }

  void RNTupleTempOutputModule::writeProcessBlock(ProcessBlockForOutput const& pb) {
    rootOutputFile_->writeProcessBlock(pb, pb.processName());
  }

  void RNTupleTempOutputModule::writeInputProcessBlock(InputProcessBlockForOutput const& pb) {
    rootOutputFile_->writeProcessBlock(pb, pb.processName());
  }

  void RNTupleTempOutputModule::reallyCloseFile() {
    fillDependencyGraph();
    branchParents_.clear();
    startEndFile();
    writeMetaData();

    writeParameterSetRegistry();
    writeParentageRegistry();
    productDependencies_.clear();
    finishEndFile();

    doExtrasAfterCloseFile();
  }

  // At some later date, we may move functionality from finishEndFile() to here.
  void RNTupleTempOutputModule::startEndFile() {}

  void RNTupleTempOutputModule::writeMetaData() { rootOutputFile_->writeMetaData(*reg_); }

  void RNTupleTempOutputModule::writeParameterSetRegistry() { rootOutputFile_->writeParameterSetRegistry(); }
  void RNTupleTempOutputModule::writeParentageRegistry() { rootOutputFile_->writeParentageRegistry(); }
  void RNTupleTempOutputModule::finishEndFile() {
    rootOutputFile_->finishEndFile();
    rootOutputFile_ = nullptr;
  }  // propagate_const<T> has no reset() function
  void RNTupleTempOutputModule::doExtrasAfterCloseFile() {}
  bool RNTupleTempOutputModule::isFileOpen() const { return rootOutputFile_.get() != nullptr; }
  bool RNTupleTempOutputModule::shouldWeCloseFile() const { return rootOutputFile_->shouldWeCloseFile(); }

  std::pair<std::string, std::string> RNTupleTempOutputModule::physicalAndLogicalNameForNewFile() {
    if (inputFileCount_ == 0) {
      throw edm::Exception(errors::LogicError) << "Attempt to open output file before input file. "
                                               << "Please report this to the core framework developers.\n";
    }
    std::string suffix(".root");
    std::string::size_type offset = fileName().rfind(suffix);
    bool ext = (offset == fileName().size() - suffix.size());
    if (!ext)
      suffix.clear();
    std::string fileBase(ext ? fileName().substr(0, offset) : fileName());
    std::ostringstream ofilename;
    std::ostringstream lfilename;
    ofilename << fileBase;
    lfilename << logicalFileName();
    if (outputFileCount_) {
      ofilename << std::setw(3) << std::setfill('0') << outputFileCount_;
      if (!logicalFileName().empty()) {
        lfilename << std::setw(3) << std::setfill('0') << outputFileCount_;
      }
    }
    ofilename << suffix;
    ++outputFileCount_;

    return std::make_pair(ofilename.str(), lfilename.str());
  }

  void RNTupleTempOutputModule::reallyOpenFile() {
    auto names = physicalAndLogicalNameForNewFile();
    rootOutputFile_ = std::make_unique<RootOutputFile>(this,
                                                       names.first,
                                                       names.second,
                                                       processesWithSelectedMergeableRunProducts_,
                                                       overrideGUID_);  // propagate_const<T> has no reset() function
    // Override the GUID of the first file only, in order to avoid two
    // output files from one Output Module to have identical GUID.
    overrideGUID_.clear();
  }

  void RNTupleTempOutputModule::updateBranchParentsForOneBranch(ProductProvenanceRetriever const* provRetriever,
                                                                BranchID const& branchID) {
    ProductProvenance const* provenance = provRetriever->branchIDToProvenanceForProducedOnly(branchID);
    if (provenance != nullptr) {
      BranchParents::iterator it = branchParents_.find(branchID);
      if (it == branchParents_.end()) {
        it = branchParents_.insert(std::make_pair(branchID, std::set<ParentageID>())).first;
      }
      it->second.insert(provenance->parentageID());
    }
  }

  void RNTupleTempOutputModule::updateBranchParents(EventForOutput const& e) {
    ProductProvenanceRetriever const* provRetriever = e.productProvenanceRetrieverPtr();
    if (producedBranches_.empty()) {
      for (auto const& prod : e.productRegistry().productList()) {
        ProductDescription const& desc = prod.second;
        if (desc.produced() && desc.branchType() == InEvent && !desc.isAlias()) {
          producedBranches_.emplace_back(desc.branchID());
        }
      }
    }
    for (auto const& bid : producedBranches_) {
      updateBranchParentsForOneBranch(provRetriever, bid);
    }
  }

  void RNTupleTempOutputModule::preActionBeforeRunEventAsync(WaitingTaskHolder iTask,
                                                             ModuleCallingContext const& iModuleCallingContext,
                                                             Principal const& iPrincipal) const noexcept {
    if (DropAll != dropMetaData_) {
      auto const* ep = dynamic_cast<EventPrincipal const*>(&iPrincipal);
      if (ep) {
        auto pr = ep->productProvenanceRetrieverPtr();
        if (pr) {
          pr->readProvenanceAsync(iTask, &iModuleCallingContext);
        }
      }
    }
  }

  void RNTupleTempOutputModule::fillDependencyGraph() {
    for (auto const& branchParent : branchParents_) {
      BranchID const& child = branchParent.first;
      std::set<ParentageID> const& eIds = branchParent.second;
      for (auto const& eId : eIds) {
        Parentage entryDesc;
        ParentageRegistry::instance()->getMapped(eId, entryDesc);
        std::vector<BranchID> const& parents = entryDesc.parents();
        for (auto const& parent : parents) {
          productDependencies_.insertChild(parent, child);
        }
      }
    }
  }

  void RNTupleTempOutputModule::fillDescription(ParameterSetDescription& desc) {
    std::string defaultString;

    desc.setComment("Writes runs, lumis, and events into EDM/ROOT files.");
    desc.addUntracked<std::string>("fileName")->setComment("Name of output file.");
    desc.addUntracked<std::string>("logicalFileName", defaultString)
        ->setComment("Passed to job report. Otherwise unused by module.");
    desc.addUntracked<std::string>("catalog", defaultString)
        ->setComment("Passed to job report. Otherwise unused by module.");
    desc.addUntracked<int>("maxSize", 0x7f000000)
        ->setComment(
            "Maximum output file size, in kB.\n"
            "If over maximum, new output file will be started at next input file transition.");
    desc.addUntracked<int>("compressionLevel", 4)->setComment("ROOT compression level of output file.");
    desc.addUntracked<std::string>("compressionAlgorithm", "ZSTD")
        ->setComment(
            "Algorithm used to compress data in the ROOT output file, allowed values are ZLIB, LZMA, LZ4, and ZSTD");
    desc.addOptionalUntracked<int>("basketSize", 16384)->setComment("Default ROOT basket size in output file.");
    desc.addOptionalUntracked<int>("eventAuxiliaryBasketSize", 16384)
        ->setComment("Default ROOT basket size in output file for EventAuxiliary branch.");
    desc.addOptionalUntracked<int>("eventAutoFlushCompressedSize", 20 * 1024 * 1024)->setComment("Not used by RNTuple");
    desc.addOptionalUntracked<int>("splitLevel", 99)->setComment("Default ROOT branch split level in output file.");
    desc.addOptionalUntracked<std::string>("sortBaskets", std::string("sortbasketsbyoffset"))
        ->setComment(
            "Legal values: 'sortbasketsbyoffset', 'sortbasketsbybranch', 'sortbasketsbyentry'.\n"
            "Used by ROOT when fast copying. Affects performance.");
    desc.addOptionalUntracked<int>("treeMaxVirtualSize", -1)->setComment("Not used by RNTuple.");
    desc.addOptionalUntracked<bool>("fastCloning", false)->setComment("Not used by RNTuple");
    desc.addUntracked<bool>("mergeJob", false)
        ->setComment(
            "If true, copy the compression and the column types of the copied products' subfields of the first input "
            "file to the output.");
    desc.addOptionalUntracked<bool>("compactEventAuxiliary", false)->setComment("Not used by RNTuple.");
    desc.addOptionalUntracked<bool>("overrideInputFileSplitLevels", false)->setComment("Not used by RNTuple.");
    desc.addUntracked<bool>("overrideInputFileFieldStorage", false)
        ->setComment(
            "False: use the streamer/native storage of copied products from the first input file (products of later "
            "input files are converted to it). True: always use the configured settings.");
    desc.addUntracked<bool>("writeStatusFile", false)
        ->setComment("Write a status file. Intended for use by workflow management.");
    desc.addUntracked<std::string>("dropMetaData", defaultString)
        ->setComment(
            "Determines handling of per product per event metadata.  Options are:\n"
            "'NONE':    Keep all of it.\n"
            "'DROPPED': Keep it for products produced in current process and all kept products. Drop it for dropped "
            "products produced in prior processes.\n"
            "'PRIOR':   Keep it for products produced in current process. Drop it for products produced in prior "
            "processes.\n"
            "'ALL':     Drop all of it.");
    desc.addUntracked<std::string>("overrideGUID", defaultString)
        ->setComment(
            "Allows to override the GUID of the file. Intended to be used only in Tier0 for re-creating files.\n"
            "The GUID needs to be of the proper format. If a new output file is started (see maxSize), the GUID of\n"
            "the first file only is overridden, i.e. the subsequent output files have different, generated GUID.");
    {
      ParameterSetDescription dataSet;
      dataSet.setAllowAnything();
      desc.addUntracked<ParameterSetDescription>("dataset", dataSet)
          ->setComment("PSet is only used by Data Operations and not by this module.");
    }
    {
      ParameterSetDescription specialSplit;
      specialSplit.addOptionalUntracked<std::string>("branch")->setComment("Not used by RNTuple.");
      specialSplit.addOptionalUntracked<int>("splitLevel")->setComment("Not used by RNTuple.");
      desc.addVPSetUntracked("overrideBranchesSplitLevel", specialSplit, std::vector<ParameterSet>());
    }
    {
      ParameterSetDescription alias;
      alias.addOptionalUntracked<std::string>("branch")->setComment("Not used by RNTuple.");
      alias.addOptionalUntracked<std::string>("alias")->setComment("The alias to give to the TBranch");
      desc.addVPSetOptionalUntracked("branchAliases", alias, std::vector<ParameterSet>());
    }
    {
      ParameterSetDescription optimizations;

      ROOT::RNTupleWriteOptions ops;
      optimizations.addUntracked<unsigned long long>("approxZippedClusterSize", ops.GetApproxZippedClusterSize())
          ->setComment("Approximation of the target compressed cluster size");
      optimizations.addUntracked<unsigned long long>("maxUnzippedClusterSize", ops.GetMaxUnzippedClusterSize())
          ->setComment("Memory limit for committing a cluster. High compression leads to high IO buffer size.");

      optimizations.addUntracked<unsigned long long>("initialUnzippedPageSize", ops.GetInitialUnzippedPageSize())
          ->setComment("Initially, columns start with a page of this size (bytes).");
      optimizations.addUntracked<unsigned long long>("maxUnzippedPageSize", ops.GetMaxUnzippedPageSize())
          ->setComment("Pages can grow only to the given limit (bytes).");
      optimizations.addUntracked<unsigned long long>("pageBufferBudget", 0)
          ->setComment(
              "The maximum size that the sum of all page buffers used for writing into a persistent sink are allowed "
              "to "
              "use."
              " If set to zero, RNTuple will auto-adjust the budget based on the value of 'approxZippedClusterSize'."
              " If set manually, the size needs to be large enough to hold all initial page buffers.");

      optimizations.addUntracked<bool>("useBufferedWrite", ops.GetUseBufferedWrite())
          ->setComment(
              "Turn on use of buffered writing. This buffers compressed pages in memory, reorders them to keep pages "
              "of "
              "the same column adjacent, and coalesces the writes when committing a cluster.");
      optimizations.addUntracked<bool>("useDirectIO", ops.GetUseDirectIO())
          ->setComment(
              "Set use of direct IO. this introduces alignment requirements that may vary between filesystems and "
              "platforms");
      desc.addUntracked("rntupleWriteOptions", optimizations)
          ->setComment("Options to control RNTuple specific output features.");
    }
    {
      ParameterSetDescription fieldLevel;
      fieldLevel.addUntracked<std::vector<std::string>>("noSplitSubFields", {})
          ->setComment(
              "fully qualified subfield names for fields which should not be split. A single value of 'all' means all "
              "possible subfields will be unsplit");
      fieldLevel.addUntracked<bool>("useStreamer", false)
          ->setComment("Use streamer storage for top level fields when storing data products");

      {
        ParameterSetDescription specialStreamer;
        specialStreamer.addUntracked<std::string>("product")->setComment(
            "Name of data product needing a special split setting. The name can contain wildcards '*' and '?'");
        specialStreamer.addUntracked<bool>("useStreamer", true)
            ->setComment("Explicitly set if should or should not use streamer (default is to use streamer)");
        fieldLevel.addVPSetUntracked("overrideDataProductStreamer", specialStreamer, {});
      }
      desc.addUntracked("fieldLevelOptimizations", fieldLevel)
          ->setComment("Options to control specializing how Fields are stored.");
    }
    OutputModule::fillDescription(desc);
  }

  void RNTupleTempOutputModule::fillDescriptions(ConfigurationDescriptions& descriptions) {
    ParameterSetDescription desc;
    RNTupleTempOutputModule::fillDescription(desc);
    descriptions.add("edmOutput", desc);
  }
}  // namespace edm::rntuple_temp

#include "FWCore/Framework/interface/MakerMacros.h"
using edm::rntuple_temp::RNTupleTempOutputModule;
DEFINE_FWK_MODULE(RNTupleTempOutputModule);
