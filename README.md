# Jet Hadronic Energy Reconstruction with Cells and Tracks

Starter material for the project
[Jet Hadronic Energy Reconstruction with Cells and Tracks](https://hfsf2026.github.io/projects/jetrec-celltracks/)
of the ATLAS Hadronic Final State Forum 2026 ([HFSF2026](https://hfsf2026.github.io/)).
The project asks whether the jet energy can be measured better by inferring it *directly* from the calorimeter cells
and the tracks of a jet (a global reconstruction) instead of first reconstructing individual particles (particle
flow) or calorimeter clusters. The benchmark is the jet energy response $\mathcal{R} = E^\mathrm{reco}/E^\mathrm{truth}$:
its median (calibration closure), its width (resolution) and its non-Gaussian tails, as a function of the jet energy,
transverse momentum and pseudorapidity, and of the physics of the jet (charged and electromagnetic fractions,
pile-up, flavour, ...). These notebooks provide the jet selection and reco-truth matching, cell and track summaries
around each jet, the standard PFlow / EMTopo baselines, and a first set of simple models to beat.

## Quickstart

1. Get an [S3DF](https://s3df.slac.stanford.edu) account (ATLAS group) and log in; contact the workshop organisers
   if you do not have access.
2. Activate the shared environment: `source /sdf/data/atlas/g/HFSWorkshop/setup.sh`
3. Install the Jupyter kernel "HFSF2026 (shared env)" (needed only once):
   `bash /sdf/data/atlas/g/HFSWorkshop/install_kernel.sh`
4. Clone this repository and install the output filter (the repository is public, so notebook outputs must never be
   committed):
   ```bash
   git clone https://github.com/hfsf2026/jetrec.git
   cd jetrec
   nbstripout --install
   ```
5. Open the notebooks in `notebooks/` with the **HFSF2026 (shared env)** kernel.
   On [S3DF OnDemand](https://s3df.slac.stanford.edu/ondemand), start a Jupyter session with the Jupyter Instance
   "Custom Conda Environment..." and the command `source /sdf/data/atlas/g/HFSWorkshop/setup.sh`. For a GPU, choose
   a SLURM partition with GPUs such as `ampere` and request a GPU.

To execute a notebook in batch, run from the repository root, e.g. on 8 cores of a `milano` node (`-A`: your SLURM
account):
```bash
srun -p milano -A atlas:default -c 8 --mem=32G -t 01:00:00 bash -c 'source /sdf/data/atlas/g/HFSWorkshop/setup.sh && \
  cd notebooks && export HFSF_THREADS=8 && \
  jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 --output-dir $SCRATCH/jetrec_executed \
  01_jets_cells_tracks.ipynb'
```
Environment variables: `HFSF_SAMPLE` (`ttbar`, default, or `vbf`), `N_EVENTS` (number of events to read),
`HFSF_THREADS` (CPU threads), `HFSF_PLOT_DIR` (where `C.savefig` writes, default `./plots`, git-ignored).

## Data

| Sample | Path on S3DF | Use |
|---|---|---|
| $t\bar{t}$ single lepton (DSID 601229), mc21 14 TeV, $\langle\mu\rangle = 200$: one file, 13,900 events | `/sdf/data/atlas/g/HFSWorkshop/data/superntuple/ttbar/*.root` | default sample |
| VBF $H\to ZZ\to 4\nu$ (DSID 600026), 100 events | `/sdf/data/atlas/g/HFSWorkshop/data/superntuple/vbf/ntuple.VBF.test.root` | quick tests (`HFSF_SAMPLE=vbf`) |

Both are HL-LHC SuperNtuples (event-level ntuples produced with the SuperHJD framework, ITk + HGTD): one entry per
event with the reconstructed and truth jets, tracks, vertices and the stored calorimeter cells. The two productions
differ slightly (e.g. the ttbar file keeps only tracks with $p_T > 0.5$ GeV and has jet `isHS` flags);
`C.load_superntuple` reads only the branches present in all files. Formats, units and pitfalls are documented in
[hfsf2026/datasets](https://github.com/hfsf2026/datasets) (`docs/superntuple.md`): read it first.

## Notebooks

| Notebook | Content |
|---|---|
| [`01_jets_cells_tracks.ipynb`](notebooks/01_jets_cells_tracks.ipynb) | truth-jet selection and matching; response of PFlow and EMTopo jets vs energy and $\lvert\eta\rvert$; cells (EM / hadronic energy, multiplicity, longitudinal profile) and tracks (charged fraction, pile-up tracks) in the jet; response vs charged fraction; cell timing; event display |
| [`02_baseline_energy_regression.ipynb`](notebooks/02_baseline_energy_regression.ipynb) | per-jet cell and track features; xgboost BDT and MLP regressing $\log(E^\mathrm{truth}/E^\mathrm{PFlow})$; optional DeepSets over the individual cells and tracks (`RUN_DEEPSETS`); closure, resolution and tails vs PFlow and EMTopo on the test set |

`jetrec_utils.py` (imported as `J` in the notebooks) holds the project helpers (branch list, truth-jet selection,
matching, cone sums, padded cell/track sets, the jet table, response statistics). `common.py` (imported as `C`) holds
the helpers shared by all HFSF2026 repositories: do not edit it here, improve it in the
[datasets](https://github.com/hfsf2026/datasets) repository.

## Conventions & pitfalls

- **Units**: GeV, mm, and **ps** for all times. A cell time is only meaningful if `C.cell_time_valid` is true (an
  invalid LAr time is stored as 0). There is no jet energy branch: use `C.energy(pt, eta, m)`.
- **Truth jets and matching**: use `*_truthHSJet_idx` (truth HS jet within $\Delta R < 0.3$, -999 if none), never
  the `matchedTruth_*` or `*_response` branches (no $\Delta R$ requirement), and do not rely on the ordering of the
  truth-jet collections. Truth jets exclude only neutrinos and muons, so electrons and photon-rich jets are part of
  the sample. Do not build truth energy fractions from `TruthPart`: it is incomplete (particles interacting in the
  detector are replaced by their secondaries). Compare methods on the *same* truth jets: the notebooks require a
  matched PFlow and a matched EMTopo jet.
- **Cells are not the jet energy**: only cells with $E > 0.5$ GeV and $E/\sigma_\mathrm{noise} \geq 2$ are stored, at
  the electromagnetic scale and including pile-up. Use `Cell_sampling` (CaloSampling enum, `C.SAMPLING_NAMES`,
  `C.EM_SAMPLINGS`), not `Cell_layer`.
- **Tracks and PV0**: track sums use `J.track_masks` ($p_T > 1$ GeV, quality, and $\sigma(q/p)/|q/p| < 0.5$, which
  removes the rare mis-measured tracks with TeV-PeV $p_T$, but also other poorly measured tracks, a sizeable
  fraction of those with a reconstructed $p_T$ above a few tens of GeV). PV0 is not always the hard-scatter vertex at
  $\langle\mu\rangle = 200$, and then the PV0-track sums describe a pile-up vertex. `REQUIRE_PV0_IS_HS = True`
  (default) keeps only events where PV0 is the true hard-scatter vertex (`C.pv0_is_hs`); this truth-based selection
  does not exist in data, so also look at `False`.
- **ML hygiene**: model inputs are reconstruction-level only (truth columns start with `truth_`, call
  `C.assert_no_truth` before fitting; the jet `isHS` flags and `Track_truthPart_idx` are truth as well), cones are
  built around the *reconstructed* jet axis, the split is by event number (`C.split_by_event_number`), and all
  numbers are quoted on the test split.
- **Closure of a regression**: a model trained to predict the truth energy learns the average for given reco inputs,
  which depends on the training spectrum and its selection threshold, so it does not automatically close in bins of
  truth energy, and near the threshold it looks better than it is. Train below the evaluation threshold (notebook 02
  trains on truth jets down to `TRAIN_TRUTH_PT_MIN`), compare resolutions and tails, and use numerical inversion
  for the closure. The non-Gaussian tails are measured around the median and relative to the core width (beyond
  $3\sigma_{68}$), so that neither a calibration offset nor the core resolution counts as a tail.

## Next steps / ideas

- **Global reconstruction proper**: attention / transformer or graph networks over all cells and tracks of the jet,
  learning the association of tracks and showers instead of the hand-made cone sums of the baseline.
- **Physics mechanisms**: resolution vs the charged and electromagnetic fractions, the particle multiplicity, shower
  overlap and the distance to the nearest jet: which fluctuations does the model learn to correct, and where?
- **Beyond the jet**: larger cones or jet-free, event-level reconstruction, so that leakage and pile-up subtraction
  are learned as well.
- **Pile-up and timing**: resolution vs the number of vertices / $\mu$, with `REQUIRE_PV0_IS_HS = False`; cell times
  against out-of-time pile-up, and HGTD track times (forward region) against in-time pile-up tracks.
- **Flavour**: b vs light jets in $t\bar{t}$ (semileptonic b decays carry neutrinos and muons).
- **Targets and losses**: Huber or quantile losses for the tails, a per-jet resolution estimate, numerical inversion.

## Reference outputs (executed examples)

Executed copies of the notebooks, with all printed outputs and figures, are on S3DF in
`/sdf/data/atlas/g/HFSWorkshop/examples/jetrec/`: open the `.ipynb` files (read-only) in Jupyter, or the `.html` files
in a browser. The individual figures are in `/sdf/data/atlas/g/HFSWorkshop/plots/jetrec/`. Both were produced with
the default settings of the notebooks.
They are **ATLAS internal**: look at them on S3DF, do not post them publicly, and never commit plots, data or
notebook outputs to this public repository (`nbstripout --install` takes care of the outputs).
