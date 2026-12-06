"""Project helpers for the jetrec starter notebooks (jet energy from calorimeter cells + tracks).

Built on ``common.py`` (imported as ``C``). Main entry points:

BRANCHES ............... the SuperNtuple branches the notebooks read
select_truth_jets() .... isolated TruthHSJet selection (one boolean per truth jet)
best_reco_match() ...... per truth jet: the highest-pT reco jet pointing to it via ``*_truthHSJet_idx``
track_masks() .......... PV0-compatible and other (mostly pile-up) tracks, mis-measured tracks removed
cell_group() ........... index of the SAMPLING_GROUPS entry of each cell
cone_sums() ............ cell / track sums inside a cone around given jet axes
cone_constituents() .... padded per-jet sets of cells and tracks (inputs of the optional DeepSets model)
build_jet_table() ...... one row per matched (truth, PFlow) jet pair: reco-only features + ``truth_*`` columns
load_jet_table() ....... build_jet_table() over chunks of a sample (bounded memory)
response_stats() ....... median, resolution and tail fractions of a response distribution
binned_response_stats()  the same in bins of another variable (e.g. the truth energy)
SAMPLING_GROUPS, FEATURES, SET_FEATURES

Conventions: energies in GeV, cell times in ps (only where ``C.cell_time_valid``), cones of R = 0.4 around the
*reconstructed* PFlow jet axis (never the truth axis: model inputs must be available in data).
Every column derived from truth starts with ``truth_`` so that ``C.assert_no_truth`` catches it.
For the median response and the resolution in bins use ``C.binned_stats``.
"""
from __future__ import annotations

import awkward as ak
import numpy as np
import pandas as pd

import common as C

# ----------------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------------
RECO_JETS = {"pflow": "AntiKt4EMPFlowJets", "emtopo": "AntiKt4EMTopoJets"}

BRANCHES = (
    [f"{p}_{v}" for p in RECO_JETS.values() for v in ("pt", "eta", "phi", "m", "truthHSJet_idx")]
    + [f"TruthHSJet_{v}" for v in ("pt", "eta", "phi", "m")]
    + [f"Cell_{v}" for v in ("e", "eta", "phi", "sampling", "time", "provenance")]
    + [f"Track_{v}" for v in ("pt", "eta", "phi", "z0", "theta", "quality", "qOverP", "var_qOverP")]
    + ["RecoVtx_z", "RecoVtx_sumPt2", "TruthVtx_z", "TruthVtx_isHS",
       "averageInteractionsPerCrossing", "eventNumber"]
)

# Truth-jet selection
TRUTH_PT_MIN = 30.0     # GeV
TRUTH_ABSETA_MAX = 2.5
ISO_DR = 0.8            # no other TruthHSJet ...
ISO_PT_MIN = 10.0       # ... with pT > 10 GeV within dR < 0.8

CONE_R = 0.4            # cone around the reco jet axis for the cell / track sums
TRACK_PT_MIN = 1.0      # GeV, for all track sums (same threshold as C.pv_track_mask)
# A few tracks (mostly pixel-only tracks without strip hits) have grossly over-estimated momenta, up to TeV-PeV.
# Remove tracks with a relative momentum uncertainty sigma(q/p) / |q/p| above this value (see C.pv_track_mask).
TRACK_MAX_REL_QOVERP_ERR = 0.5

# Cell energy sums per group of calorimeter samplings (CaloSampling enum, see C.SAMPLING_NAMES).
# The EM layers are kept separate: the longitudinal profile tells how early the shower started.
SAMPLING_GROUPS = {
    "PS": (0, 4),                 # PreSamplerB, PreSamplerE
    "EMB1": (1,), "EMB2": (2,), "EMB3": (3,),
    "EME1": (5,), "EME2": (6,), "EME3": (7,),
    "HEC": (8, 9, 10, 11),
    "TileBar": (12, 13, 14),
    "TileGap": (15, 16, 17),
    "TileExt": (18, 19, 20),
    "FCal": (21, 22, 23),
}
_GROUP_LUT = np.full(32, -1, dtype=np.int64)
for _i, _samplings in enumerate(SAMPLING_GROUPS.values()):
    _GROUP_LUT[list(_samplings)] = _i

# Default reco-level model inputs (all are columns of the table returned by build_jet_table).
FEATURES = (
    ["pflow_pt", "pflow_abseta", "pflow_E"]
    + [f"cell_e_{g}" for g in SAMPLING_GROUPS]
    + ["cell_e_sum", "cell_em_frac", "cell_n", "cell_dr_mean", "cell_time_mean",
       "trk_pv0_sumpt", "trk_pv0_frac", "trk_pv0_n", "trk_pv0_leadpt", "trk_nonpv0_sumpt", "trk_nonpv0_n",
       "npv", "mu"]
)

# Per-element inputs of the optional DeepSets model (see cone_constituents)
SET_FEATURES = ["log_e", "deta", "dphi", "time_ns", "time_valid", "is_track", "is_pv0"]
TRACK_TOKEN = len(C.SAMPLING_NAMES)  # "sampling" index given to tracks (cells use 0..23)


# ----------------------------------------------------------------------------------------------
# Truth-jet selection and reco <-> truth matching
# ----------------------------------------------------------------------------------------------
def select_truth_jets(events, pt_min=TRUTH_PT_MIN, abseta_max=TRUTH_ABSETA_MAX,
                      iso_dr=ISO_DR, iso_pt_min=ISO_PT_MIN) -> ak.Array:
    """Boolean per TruthHSJet: pT > pt_min, |eta| < abseta_max and isolated
    (no *other* TruthHSJet with pT > iso_pt_min within dR < iso_dr)."""
    pt, eta, phi = events.TruthHSJet_pt, events.TruthHSJet_eta, events.TruthHSJet_phi
    dr = C.pairwise_delta_r(eta, phi, eta, phi)                       # [event][jet][other jet]
    idx = ak.local_index(pt)
    other = (idx[:, :, np.newaxis] != idx[:, np.newaxis, :]) & (pt[:, np.newaxis, :] > iso_pt_min)
    min_dr = ak.fill_none(ak.min(ak.where(other, dr, np.inf), axis=-1), np.inf)
    return (pt > pt_min) & (np.abs(eta) < abseta_max) & (min_dr > iso_dr)


def best_reco_match(events, prefix: str) -> ak.Array:
    """For every TruthHSJet: local index of the highest-pT reco jet of collection ``prefix`` whose
    ``<prefix>_truthHSJet_idx`` points to it (dR < 0.3 matching done in the ntuple), or -1 if none.
    Several reco jets can point to the same truth jet (e.g. a split jet): we keep the leading one."""
    link = events[f"{prefix}_truthHSJet_idx"]                          # [event][reco jet], -999 = none
    reco_pt = events[f"{prefix}_pt"]
    truth_idx = ak.local_index(events.TruthHSJet_pt)                   # [event][truth jet]
    points_here = truth_idx[:, :, np.newaxis] == link[:, np.newaxis, :]   # [event][truth][reco]
    cand_pt = ak.where(points_here, reco_pt[:, np.newaxis, :], -1.0)
    best = ak.argmax(cand_pt, axis=-1)
    found = ak.max(cand_pt, axis=-1) > 0
    return ak.fill_none(ak.where(found, best, -1), -1)


def _take(values, idx):
    """values[event][idx] for a jagged index with -1 = missing (NaN there)."""
    safe = ak.where(idx >= 0, idx, 0)
    out = ak.pad_none(values, 1)[safe]                                 # pad: index 0 always exists
    return ak.where(idx >= 0, ak.fill_none(out, np.nan), np.nan)


# ----------------------------------------------------------------------------------------------
# Cells and tracks around jet axes
# ----------------------------------------------------------------------------------------------
def _cone_geometry(jet_eta, jet_phi, obj_eta, obj_phi):
    """deta, dphi, dR of every object w.r.t. every jet axis: arrays shaped [event][jet][object]."""
    deta = obj_eta[:, np.newaxis, :] - jet_eta[:, :, np.newaxis]
    dphi = C.delta_phi(obj_phi[:, np.newaxis, :], jet_phi[:, :, np.newaxis])
    return deta, dphi, np.sqrt(deta ** 2 + dphi ** 2)


def _in_cone(values, like, inside):
    """Per-object values [event][object] of the objects inside each cone: [event][jet][k].
    ``like`` is any [event][jet][object] array (e.g. dR) and ``inside`` the in-cone mask of the same shape."""
    return ak.broadcast_arrays(values[:, np.newaxis, :], like)[0][inside]


def cell_group(sampling) -> ak.Array:
    """Index of the SAMPLING_GROUPS entry of each cell (same jagged structure as ``sampling``)."""
    flat = _GROUP_LUT[ak.to_numpy(ak.flatten(sampling)).astype(np.int64)]
    return ak.unflatten(flat, ak.num(sampling))


def track_masks(events, min_pt=TRACK_PT_MIN, max_rel_qoverp_err=TRACK_MAX_REL_QOVERP_ERR):
    """(pv0, other) boolean masks per track.

    Both use only "good" tracks: pT > min_pt, the quality flag, and sigma(q/p) / |q/p| < max_rel_qoverp_err
    (removes the rare mis-measured tracks with TeV-PeV pT).
    PV0 tracks = C.pv_track_mask (|dz sin(theta)| < 1 mm w.r.t. PV0, plus the cuts above).
    Other = the remaining good tracks: mostly pile-up."""
    pv0 = C.pv_track_mask(events, min_pt=min_pt, max_rel_qoverp_err=max_rel_qoverp_err)
    rel_err = np.sqrt(np.abs(events.Track_var_qOverP)) / np.abs(events.Track_qOverP)
    good = (events.Track_pt > min_pt) & events.Track_quality & (rel_err < max_rel_qoverp_err)
    return pv0, good & ~pv0


def cone_sums(events, jet_eta, jet_phi, r=CONE_R) -> dict:
    """Cell and track quantities inside dR < r of each jet axis (jet_eta / jet_phi: jagged [event][jet]).

    Returns a dict of jagged [event][jet] arrays:
      cell_e_<group>    cell energy sum per sampling group (SAMPLING_GROUPS),
      cell_e_em, cell_e_had, cell_e_sum
                        energy sum of the EM samplings (C.sampling_is_em), of the hadronic samplings, and of all cells,
      cell_n            number of stored cells in the cone,
      cell_dr_mean      energy-weighted mean dR of the cells to the axis (a shower width),
      cell_time_mean    energy-weighted mean time [ps] of the cells with a valid time (0 if there are none),
      cell_n_time       number of cells with a valid time,
      trk_pv0_*         PV0 tracks: pT sum, momentum sum (p = pT cosh(eta)), multiplicity, leading-track pT,
      trk_nonpv0_*      other tracks (pile-up proxy): pT sum, momentum sum and multiplicity.
    """
    out = {}
    # --- cells: keep only the cells inside each cone, [event][jet][k] ---
    _, _, dr = _cone_geometry(jet_eta, jet_phi, events.Cell_eta, events.Cell_phi)
    inside = dr < r
    e = _in_cone(events.Cell_e, dr, inside)
    group = _in_cone(cell_group(events.Cell_sampling), dr, inside)
    for i, name in enumerate(SAMPLING_GROUPS):
        out[f"cell_e_{name}"] = ak.sum(e[group == i], axis=-1)
    out["cell_e_sum"] = ak.sum(e, axis=-1)
    out["cell_e_em"] = ak.sum(e[_in_cone(C.sampling_is_em(events.Cell_sampling), dr, inside)], axis=-1)
    out["cell_e_had"] = out["cell_e_sum"] - out["cell_e_em"]
    out["cell_n"] = ak.num(e, axis=-1)
    t_ok = _in_cone(C.cell_time_valid(events), dr, inside)
    e_t = ak.where(t_ok, e, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["cell_dr_mean"] = ak.nan_to_num(ak.sum(e * dr[inside], axis=-1) / out["cell_e_sum"], nan=0.0)
        out["cell_time_mean"] = ak.nan_to_num(
            ak.sum(e_t * _in_cone(events.Cell_time, dr, inside), axis=-1) / ak.sum(e_t, axis=-1), nan=0.0)
    out["cell_n_time"] = ak.sum(t_ok, axis=-1)

    # --- tracks: good tracks (see track_masks) inside each cone, split into PV0 and other ---
    pv0, other = track_masks(events)
    good = pv0 | other
    _, _, dr = _cone_geometry(jet_eta, jet_phi, events.Track_eta[good], events.Track_phi[good])
    inside = dr < r
    pt = _in_cone(events.Track_pt[good], dr, inside)
    p = pt * np.cosh(_in_cone(events.Track_eta[good], dr, inside))
    is_pv0 = _in_cone(pv0[good], dr, inside)
    for name, m in (("pv0", is_pv0), ("nonpv0", ~is_pv0)):
        out[f"trk_{name}_sumpt"] = ak.sum(pt[m], axis=-1)
        out[f"trk_{name}_sump"] = ak.sum(p[m], axis=-1)
        out[f"trk_{name}_n"] = ak.sum(m, axis=-1)
    out["trk_pv0_leadpt"] = ak.fill_none(ak.max(pt[is_pv0], axis=-1), 0.0)
    return out


def _pad_jets(a, n, fill=0.0):
    """Jagged [event][jet][element] -> numpy [n_jet, n] (truncated / padded with ``fill``)."""
    return ak.to_numpy(ak.fill_none(ak.pad_none(ak.flatten(a, axis=1), n, axis=1, clip=True), fill))


def cone_constituents(events, jet_eta, jet_phi, r=CONE_R, n_cells=128, n_tracks=32) -> dict:
    """Padded per-jet sets of the cells and tracks inside dR < r of each jet axis (DeepSets inputs).

    Cells are sorted by energy, tracks (PV0 and other good tracks, see track_masks) by pT; at most ``n_cells`` /
    ``n_tracks`` are kept. Returns numpy arrays with one row per jet (same order as ``ak.flatten(jet_eta)``):
      x        [n_jet, n_cells + n_tracks, len(SET_FEATURES)] float32 with SET_FEATURES =
               log(E or pT / GeV), deta, dphi, cell time [ns] (0 if invalid), time_valid, is_track, is_pv0
      sampling [n_jet, n_cells + n_tracks] int64: CaloSampling index for cells, TRACK_TOKEN for tracks
      mask     [n_jet, n_cells + n_tracks] bool: False = padding
    """
    # --- cells ---
    deta, dphi, dr = _cone_geometry(jet_eta, jet_phi, events.Cell_eta, events.Cell_phi)
    inside = dr < r
    e = _in_cone(events.Cell_e, dr, inside)
    order = ak.argsort(e, axis=-1, ascending=False)

    def cells(values):  # per-cell values of the in-cone cells, sorted like ``order``
        return _in_cone(values, dr, inside)[order]
    t_ok = cells(C.cell_time_valid(events))
    t_ns = ak.where(t_ok, cells(events.Cell_time) / 1000.0, 0.0)
    c_mask = _pad_jets(ak.ones_like(order, dtype=bool), n_cells, False)
    zeros = np.zeros(c_mask.shape)
    c_x = np.stack([np.log(_pad_jets(e[order], n_cells, 1.0)), _pad_jets(deta[inside][order], n_cells),
                    _pad_jets(dphi[inside][order], n_cells), _pad_jets(t_ns, n_cells),
                    _pad_jets(t_ok, n_cells, False), zeros, zeros], axis=-1)
    c_samp = _pad_jets(cells(events.Cell_sampling), n_cells, 0).astype(np.int64)

    # --- tracks ---
    pv0, other = track_masks(events)
    good = pv0 | other
    deta, dphi, dr = _cone_geometry(jet_eta, jet_phi, events.Track_eta[good], events.Track_phi[good])
    inside = dr < r
    pt = _in_cone(events.Track_pt[good], dr, inside)
    order = ak.argsort(pt, axis=-1, ascending=False)
    t_mask = _pad_jets(ak.ones_like(order, dtype=bool), n_tracks, False)
    zeros = np.zeros(t_mask.shape)
    t_x = np.stack([np.log(_pad_jets(pt[order], n_tracks, 1.0)), _pad_jets(deta[inside][order], n_tracks),
                    _pad_jets(dphi[inside][order], n_tracks), zeros, zeros, np.ones(t_mask.shape),
                    _pad_jets(_in_cone(pv0[good], dr, inside)[order], n_tracks, False)], axis=-1)
    t_samp = np.full(t_mask.shape, TRACK_TOKEN, dtype=np.int64)

    mask = np.concatenate([c_mask, t_mask], axis=1)
    x = np.concatenate([c_x, t_x], axis=1).astype(np.float32)
    x[~mask] = 0.0
    return {"x": x, "sampling": np.concatenate([c_samp, t_samp], axis=1), "mask": mask}


# ----------------------------------------------------------------------------------------------
# The jet table
# ----------------------------------------------------------------------------------------------
def _jet_table_chunk(events, with_sets, event_offset, truth_pt_min):
    sel = select_truth_jets(events, pt_min=truth_pt_min)
    match = {k: best_reco_match(events, p) for k, p in RECO_JETS.items()}
    keep = sel & (match["pflow"] >= 0)                                 # [event][truth jet]

    cols = {"truth_idx": ak.local_index(events.TruthHSJet_pt)[keep]}
    for v in ("pt", "eta", "phi", "m"):
        cols[f"truth_{v}"] = events[f"TruthHSJet_{v}"][keep]
    for k, prefix in RECO_JETS.items():
        idx = match[k][keep]
        cols[f"{k}_idx"] = idx
        for v in ("pt", "eta", "phi", "m"):
            cols[f"{k}_{v}"] = _take(events[f"{prefix}_{v}"], idx)
    cols.update(cone_sums(events, cols["pflow_eta"], cols["pflow_phi"]))

    per_event = {
        "event": np.arange(len(events)) + event_offset,              # row in the (selected) events array
        "eventNumber": ak.to_numpy(events.eventNumber),
        "mu": ak.to_numpy(events.averageInteractionsPerCrossing),
        "npv": ak.to_numpy(ak.sum(events.RecoVtx_sumPt2 > 0, axis=1)),
        "truth_pv0_is_hs": C.pv0_is_hs(events),
    }
    n_jets = ak.to_numpy(ak.num(cols["truth_pt"]))
    df = pd.DataFrame({k: np.repeat(v, n_jets) for k, v in per_event.items()})
    for k, v in cols.items():
        df[k] = ak.to_numpy(ak.flatten(v))
    sets = cone_constituents(events, cols["pflow_eta"], cols["pflow_phi"]) if with_sets else None
    return df, sets


def build_jet_table(events, with_sets: bool = False, event_offset: int = 0, chunk_size: int = 1000,
                    truth_pt_min: float = TRUTH_PT_MIN):
    """One row per selected truth jet (``select_truth_jets`` with pT > ``truth_pt_min``) with a matched PFlow jet.

    Columns
      event, eventNumber, mu, npv                  event bookkeeping and pile-up (reco level)
      pflow_{pt,eta,abseta,phi,m,E}, pflow_idx     matched PFlow jet (the highest-pT one pointing to the truth jet)
      emtopo_{pt,eta,phi,m,E}, emtopo_idx          matched EMTopo jet (NaN / -1 if none): for comparison only
      cell_*, trk_*                                sums around the PFlow axis (see cone_sums)
      cell_em_frac, trk_pv0_frac                   EM fraction of the cell sum, PV0-track pT sum / PFlow pT
      truth_{idx,pt,eta,phi,m,E}, truth_pv0_is_hs  truth jet and truth-based event flag (never use them as model inputs)
    ``event`` is the row index in ``events`` (+ event_offset). Events are processed in chunks of ``chunk_size``
    to bound the memory of the [event][jet][cell or track] arrays.
    With ``with_sets=True`` also returns the padded cell/track sets of cone_constituents, aligned with the rows.
    """
    frames, sets = [], []
    for start in range(0, len(events), chunk_size):
        df, s = _jet_table_chunk(events[start:start + chunk_size], with_sets, event_offset + start, truth_pt_min)
        frames.append(df)
        sets.append(s)
    df = pd.concat(frames, ignore_index=True)
    df["truth_E"] = C.energy(df.truth_pt, df.truth_eta, df.truth_m)
    df["pflow_E"] = C.energy(df.pflow_pt, df.pflow_eta, df.pflow_m)
    df["emtopo_E"] = C.energy(df.emtopo_pt, df.emtopo_eta, df.emtopo_m)
    df["pflow_abseta"] = np.abs(df.pflow_eta)
    df["cell_em_frac"] = (df.cell_e_em / df.cell_e_sum.where(df.cell_e_sum > 0)).fillna(0.0)
    df["trk_pv0_frac"] = df.trk_pv0_sumpt / df.pflow_pt
    if not with_sets:
        return df
    return df, {k: np.concatenate([s[k] for s in sets]) for k in sets[0]}


def load_jet_table(sample: str = "ttbar", n_events: int | None = None, require_pv0_is_hs: bool = True,
                   with_sets: bool = False, truth_pt_min: float = TRUTH_PT_MIN, step_size: str = "200 MB",
                   verbose: bool = True):
    """Read ``sample`` chunk by chunk (only BRANCHES) and run build_jet_table on each chunk.

    require_pv0_is_hs: keep only events whose PV0 is the truth hard-scatter vertex (C.pv0_is_hs), so that the
    PV0-track features really describe hard-scatter tracks. This is a truth-based *event* selection for studies.
    """
    frames, sets, n_read, n_kept = [], [], 0, 0
    for chunk in C.iterate_superntuple(sample, BRANCHES, n_events=n_events, step_size=step_size):
        n_read += len(chunk)
        if require_pv0_is_hs:
            chunk = chunk[C.pv0_is_hs(chunk)]
        if len(chunk) == 0:
            continue
        res = build_jet_table(chunk, with_sets=with_sets, event_offset=n_kept, truth_pt_min=truth_pt_min)
        n_kept += len(chunk)
        frames.append(res[0] if with_sets else res)
        if with_sets:
            sets.append(res[1])
        if verbose:
            print(f"  read {n_read} events, kept {n_kept}, jets so far: {sum(len(f) for f in frames)}")
    if require_pv0_is_hs and verbose:
        print(f"REQUIRE_PV0_IS_HS: kept {n_kept} / {n_read} events ({n_kept / max(n_read, 1):.1%})")
    df = pd.concat(frames, ignore_index=True)
    if not with_sets:
        return df
    return df, {k: np.concatenate([s[k] for s in sets]) for k in sets[0]}


# ----------------------------------------------------------------------------------------------
# Response statistics
# ----------------------------------------------------------------------------------------------
TAIL_NSIGMA = 3.0      # non-Gaussian tail: |R - median| > 3 sigma68 ...
GAUSS_TAIL = 0.0027    # ... which contains 0.27 % of a Gaussian distribution
LARGE_DEV = 0.3        # large mis-measurement: |R / median - 1| > 0.3


def response_stats(r) -> dict:
    """Summary of a response array R = E / E_truth (NaNs dropped):

      median        closure (1 for a perfect calibration)
      resolution    sigma68 / median, with sigma68 = (q84 - q16) / 2 (a robust sigma / mu that ignores outliers)
      tail_3sigma   non-Gaussian tails: fraction of jets with |R - median| > TAIL_NSIGMA * sigma68. A Gaussian has
                    GAUSS_TAIL = 0.27 % there; more than that measures tails beyond the Gaussian core.
      tail_30pct    large mis-measurements: fraction of jets with |R / median - 1| > LARGE_DEV. Where the resolution
                    is poor (low energies) this also counts a large part of the Gaussian core.
    Both tails are taken around the median, so that a calibration offset is not counted as a tail.
    """
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return {"n": 0, "median": np.nan, "resolution": np.nan, "tail_3sigma": np.nan, "tail_30pct": np.nan}
    q16, med, q84 = np.percentile(r, [16, 50, 84])
    sigma68 = (q84 - q16) / 2
    return {"n": len(r), "median": med, "resolution": sigma68 / med,
            "tail_3sigma": np.mean(np.abs(r - med) > TAIL_NSIGMA * sigma68),
            "tail_30pct": np.mean(np.abs(r / med - 1) > LARGE_DEV)}


def binned_response_stats(x, r, bins, min_count: int = 20) -> pd.DataFrame:
    """response_stats(r) in bins of x: one row per bin (NaN where fewer than ``min_count`` jets), plus the
    geometric bin centre ``center_geom`` (for log-spaced bins) and binomial uncertainties ``<tail>_err``.
    (For the median and resolution alone, C.binned_stats does the same with uncertainties.)"""
    x, r = np.asarray(x, dtype=float), np.asarray(r, dtype=float)
    bins = np.asarray(bins, dtype=float)
    which = np.digitize(x, bins) - 1
    rows = []
    for b in range(len(bins) - 1):
        s = response_stats(r[which == b])
        if s["n"] < min_count:
            s = {k: (v if k == "n" else np.nan) for k, v in s.items()}
        rows.append(s)
    df = pd.DataFrame(rows)
    for t in ("tail_3sigma", "tail_30pct"):
        df[f"{t}_err"] = np.sqrt(df[t] * (1 - df[t]) / df["n"].clip(lower=1))
    with np.errstate(invalid="ignore"):
        df["center_geom"] = np.sqrt(bins[1:] * bins[:-1])
    return df
