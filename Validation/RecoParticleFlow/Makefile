TMPDIR=test/tmp
RELVALCMD=${CMSSW_BASE}/src/Validation/RecoParticleFlow/test/run_relval.sh
DQM_MC=DQM_V0001_R000000001__Global__CMSSW_X_Y_Z__RECO
PF ?= pf
PF_Label :=
ifeq ($(PF),mlpf)
   PF_Label := _mlpf
endif

conf:
	cd ${TMPDIR} && ${RELVALCMD} conf reco 0 ${PF}

dumpconf:
	cd ${TMPDIR}/conf && python3 -c 'import step3${PF_Label} as step3; print(step3.process.dumpPython())' > step3${PF_Label}_dump.py
	cp ${TMPDIR}/conf/step3${PF_Label}.py test/crab/
	cp ${TMPDIR}/conf/step3${PF_Label}_dump.py test/crab/

QCD: QCD_reco QCD_dqm

SAMPLES := QCD QCDPU ZMMPU ZEEPU TenTauPU NuGunPU TTbarPU

# for QCD_reco etc
RECO_TARGETS := $(addsuffix _reco,$(SAMPLES))

.PHONY: $(RECO_TARGETS) all_reco

$(RECO_TARGETS): %_reco:
	cd ${TMPDIR} && ${RELVALCMD} $* reco 0 ${PF}

all_reco: $(RECO_TARGETS)

dqm: QCD_dqm QCDPU_dqm NuGunPU_dqm

QCD_dqm:
	rm -f ${TMPDIR}/QCD/DQM*.root
	cd ${TMPDIR} && ${RELVALCMD} QCD dqm 0 ${PF}

QCDPU_dqm:
	rm -f ${TMPDIR}/QCDPU/DQM*.root
	cd ${TMPDIR} && ${RELVALCMD} QCDPU dqm 0 ${PF}

ZMMPU_dqm:
	rm -f ${TMPDIR}/ZMMPU/DQM*.root
	cd ${TMPDIR} && ${RELVALCMD} ZMMPU dqm 0 ${PF}

ZEEPU_dqm:
	rm -f ${TMPDIR}/ZEEPU/DQM*.root
	cd ${TMPDIR} && ${RELVALCMD} ZEEPU dqm 0 ${PF}

TenTauPU_dqm:
	rm -f ${TMPDIR}/TenTauPU/DQM*.root
	cd ${TMPDIR} && ${RELVALCMD} TenTauPU dqm 0 ${PF}

NuGunPU_dqm:
	rm -f ${TMPDIR}/NuGunPU/DQM*.root
	cd ${TMPDIR} && ${RELVALCMD} NuGunPU dqm 0 ${PF}

.PHONY: plots # Enable re-running plots

plots:
	rm -Rf plots
	python3 test/compare.py \
	    --sample FlatQCD_noPU:${TMPDIR}/QCD/${DQM_MC}.root:${TMPDIR}/QCD/${DQM_MC}.root \
		--sample FlatQCD_PU25ns:${TMPDIR}/QCDPU/${DQM_MC}.root:${TMPDIR}/QCDPU/${DQM_MC}.root \
		--sample NuGunPU:${TMPDIR}/NuGunPU/${DQM_MC}.root:${TMPDIR}/NuGunPU/${DQM_MC}.root \
		--doResponsePlots --doOffsetPlots --doMETPlots --doPFCandPlots

QCD_plots:
	rm -Rf plots
	python3 test/compare.py \
		--sample FlatQCD_noPU:${TMPDIR}/QCD/${DQM_MC}.root:${TMPDIR}/QCD/${DQM_MC}.root \
		--doResponsePlots --doOffsetPlots --doMETPlots --doPFCandPlots

QCDPU_plots:
	rm -Rf plots
	python3 test/compare.py \
		--sample FlatQCD_PU25ns:${TMPDIR}/QCDPU/${DQM_MC}.root:${TMPDIR}/QCDPU/${DQM_MC}.root \
		--doResponsePlots --doOffsetPlots --doMETPlots --doPFCandPlots

NuGunPU_plots:
	rm -Rf plots
	python3 test/compare.py \
		--sample NuGunPU:${TMPDIR}/NuGunPU/${DQM_MC}.root:${TMPDIR}/NuGunPU/${DQM_MC}.root \
		--doResponsePlots --doOffsetPlots --doMETPlots --doPFCandPlots

plots_with_ref:
	rm -Rf plots
	python3 test/compare.py \
		--sample FlatQCD_noPU:${TMPDIR}/QCD/${DQM_MC}.root:${TMPDIR}/QCD_ref/${DQM_MC}.root \
		--sample NuGunPU:${TMPDIR}/NuGunPU/${DQM_MC}.root:${TMPDIR}/NuGunPU_ref/${DQM_MC}.root \
		--doResponsePlots --doOffsetPlots --doMETPlots --doPFCandPlots
