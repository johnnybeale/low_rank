"""Ensemble models and error-free structure factors for the TtCarH time series.

Steps
-----
1. States: the six deposited models (populations.PDB), prepared so that the
   only differences between states are real coordinate/occupancy changes:
     * 9S0J (different crystal batch, cell ~1% larger) is superposed onto the
       dark model chain by chain (CA atoms) and placed in the dark cell;
     * every state gets the dark model's waters;
     * every atom that exists in the dark model gets the dark B-factor; other
       atoms keep their own B divided by that state's median B ratio to dark.
   -> states/<state>.cif
2. Ensembles: for each delay, one model in which every state is present as its
   own set of alternate conformers with occupancy  p_state(t) x deposited occ.
   Atoms identical in all states (the shared waters) are written once.
   -> ensembles/t_<i>_<delay>.cif
3. Structure factors to 1.5 A, no errors: Fcalc from the ensemble model
   (atoms) plus a flat bulk-solvent term per state (k_sol 0.35, B_sol 46),
   mixed with the same populations.  The atom part of each ensemble is checked
   against sum_i p_i Fcalc_i.
   -> mtz/dark.mtz, mtz/t_<i>_<delay>.mtz (FP, SIGFP=1, PHIC = true phase),
      sf.npz (hkl, complex F of every state and delay, populations)

Run:  ../.venv/bin/python simulate.py
"""
from __future__ import annotations

import os
import string
import sys
from typing import TypeAlias

import gemmi
import numpy as np
from numpy.typing import NDArray

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import populations as pop  # noqa: E402

DMIN = 1.5
K_SOL, B_SOL = 0.35, 46.0
AtomFactors: TypeAlias = tuple[NDArray[np.int64], NDArray[np.complex64]]
SUPERPOSE = {"I5"}  # states from a non-isomorphous crystal


# --------------------------------------------------------------------------
# 1. states
# --------------------------------------------------------------------------
def load(state):
    st = gemmi.read_structure(os.path.join(HERE, "pdb", pop.PDB[state] + ".cif"))
    st.setup_entities()
    st.remove_hydrogens()
    return st


def key(ch, r, a):
    return (ch.name, r.seqid.num, r.seqid.icode, r.name, a.name, a.altloc)


def kabsch(P, Q):
    """R, t minimising |R P + t - Q| (rows are points)."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def prepare_states():
    dark = load("dark")
    dark_atoms = {key(ch, r, a): a for ch in dark[0] for r in ch for a in r}
    dark_ca = {(ch.name, r.seqid.num): np.array(r["CA"][0].pos.tolist())
               for ch in dark[0] for r in ch if r.find_atom("CA", "*")}
    waters = [(ch.name, r) for ch in dark[0] for r in ch if r.is_water()]
    states, report = {}, {}
    for s in pop.STATES:
        st = dark if s == "dark" else load(s)
        if s != "dark":
            st.remove_waters()
            st.remove_empty_chains()
            if s in SUPERPOSE:
                moved = {}
                for name in sorted({ch.name for ch in st[0]}):
                    P, Q = [], []
                    for ch in st[0]:
                        if ch.name != name:
                            continue
                        for r in ch:
                            if r.find_atom("CA", "*") and (name, r.seqid.num) in dark_ca:
                                P.append(r["CA"][0].pos.tolist())
                                Q.append(dark_ca[(name, r.seqid.num)])
                    R, t = kabsch(np.array(P), np.array(Q))
                    rmsd = np.sqrt(np.mean(np.sum((np.array(P) @ R.T + t - np.array(Q)) ** 2, 1)))
                    moved[name] = round(float(rmsd), 3)
                    for ch in st[0]:
                        if ch.name == name:
                            for r in ch:
                                for a in r:
                                    p = R @ np.array(a.pos.tolist()) + t
                                    a.pos = gemmi.Position(*p)
                report["superposed_CA_rmsd"] = moved
            st.cell = dark.cell
            st.spacegroup_hm = dark.spacegroup_hm
            # B-factors from the dark model
            ratios = [a.b_iso / dark_atoms[key(ch, r, a)].b_iso
                      for ch in st[0] for r in ch for a in r if key(ch, r, a) in dark_atoms]
            med = float(np.median(ratios))
            for ch in st[0]:
                for r in ch:
                    for a in r:
                        k = key(ch, r, a)
                        a.b_iso = dark_atoms[k].b_iso if k in dark_atoms else a.b_iso / med
            for cname, w in waters:
                st[0][cname].add_residue(w)
            n_w = sum(1 for ch in st[0] for r in ch if r.is_water())
            assert n_w == len(waters), (s, n_w, len(waters))
            report[s] = dict(b_ratio=med)
        states[s] = st
        os.makedirs(os.path.join(HERE, "states"), exist_ok=True)
        st.make_mmcif_document().write_file(os.path.join(HERE, "states", f"{s}.cif"))
    return states, report


# --------------------------------------------------------------------------
# 2. ensembles
# --------------------------------------------------------------------------
LETTERS = string.ascii_uppercase + string.ascii_lowercase


def altloc_letter(i_state, alt):
    """Two letters per state: its own A/B conformers (or blank) -> A/B for dark,
    C/D for I1, ... ."""
    return LETTERS[2 * i_state + (1 if alt == "B" else 0)]


def make_ensemble(states, p, cutoff=1e-6):
    """One model containing every state as alternate conformers with occupancy
    p_state x deposited occupancy.  Atoms identical in all states are merged."""
    residues = {}   # (chain, seqnum, icode, resname, het) -> {atomkey: [(state, atom)]}
    order = []
    for i, s in enumerate(pop.STATES):
        for ch in states[s][0]:
            for r in ch:
                rk = (ch.name, r.seqid.num, r.seqid.icode, r.name, r.het_flag)
                if rk not in residues:
                    residues[rk] = {}
                    order.append(rk)
                for a in r:
                    residues[rk].setdefault((a.name, a.altloc), []).append((i, a))
    ens = gemmi.Structure()
    ens.cell = states["dark"].cell
    ens.spacegroup_hm = states["dark"].spacegroup_hm
    model = gemmi.Model("1")
    chains = {}
    for rk in order:
        cname, num, icode, rname, het = rk
        res = gemmi.Residue()
        res.name, res.seqid, res.het_flag = rname, gemmi.SeqId(num, icode), het
        for (aname, alt), lst in residues[rk].items():
            same = (len(lst) == len(pop.STATES) and all(
                b.pos.dist(lst[0][1].pos) < 1e-3 and abs(b.b_iso - lst[0][1].b_iso) < 1e-3 for _, b in lst))
            if same:  # shared atom: one copy, total occupancy unchanged
                at = lst[0][1].clone()
                res.add_atom(at)
                continue
            for i, a in lst:
                if p[i] <= cutoff:
                    continue
                at = a.clone()
                at.altloc = altloc_letter(i, alt)
                at.occ = float(a.occ * p[i])
                res.add_atom(at)
        if len(res):
            if cname not in chains:
                chains[cname] = gemmi.Chain(cname)
            chains[cname].add_residue(res)
    for ch in chains.values():
        model.add_chain(ch)
    ens.add_model(model)
    ens.setup_entities()
    return ens


# --------------------------------------------------------------------------
# 3. structure factors
# --------------------------------------------------------------------------
def _asu_sorted(asu: gemmi.ComplexAsuData) -> AtomFactors:
    hkl = np.array(asu.miller_array, dtype=int)
    v = np.array(asu.value_array)
    o = np.lexsort((hkl[:, 2], hkl[:, 1], hkl[:, 0]))
    return hkl[o], v[o]


def f_atoms(st: gemmi.Structure, *, resolution: float | None = None) -> AtomFactors:
    """Calculate the atomic contribution, using the script limit when omitted."""
    limit = DMIN if resolution is None else resolution
    dc = gemmi.DensityCalculatorX()
    dc.d_min = limit
    dc.rate = 1.5
    dc.set_refmac_compatible_blur(st[0])
    dc.set_grid_cell_and_spacegroup(st)
    dc.put_model_density_on_grid(st[0])
    grid = gemmi.transform_map_to_f_phi(dc.grid)
    return _asu_sorted(grid.prepare_asu_data(dmin=limit, unblur=dc.blur))


def inv_d2(cell: gemmi.UnitCell, hkl: NDArray[np.int64]) -> NDArray[np.float64]:
    """1/d^2 for each reflection, from the fractionalisation matrix."""
    M = np.array(cell.frac.mat.tolist())
    result: NDArray[np.float64] = np.sum((hkl @ M) ** 2, 1)
    return result


def f_mask(
    st: gemmi.Structure, *, resolution: float | None = None
) -> tuple[NDArray[np.int64], NDArray[np.complex128], float]:
    """Flat bulk solvent: k_sol exp(-B_sol s^2/4) x FT(solvent mask)."""
    if not np.isfinite(B_SOL) or B_SOL <= 0:
        msg = f"Expected a finite positive solvent B, got {B_SOL}"
        raise ValueError(msg)
    limit = DMIN if resolution is None else resolution
    grid = gemmi.FloatGrid()
    grid.setup_from(st, spacing=limit / 4)
    masker = gemmi.SolventMasker(gemmi.AtomicRadiiSet.Refmac)
    masker.put_mask_on_float_grid(grid, st[0])     # 1 = solvent, 0 = macromolecule
    solvent_fraction = float(np.mean(np.array(grid, copy=False)))
    hkl, fm = _asu_sorted(gemmi.transform_map_to_f_phi(grid).prepare_asu_data(dmin=limit))
    s2 = inv_d2(st.cell, hkl)
    solvent = np.asarray(K_SOL * np.exp(-B_SOL * s2 / 4) * fm, dtype=np.complex128)
    return hkl, solvent, solvent_fraction


def write_mtz(path, hkl, F, cell, sg, extra=None):
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup = sg
    mtz.set_cell_for_all(cell)
    mtz.add_dataset("sim")
    cols = [("FP", "F", np.abs(F)), ("SIGFP", "Q", np.ones(len(F))),
            ("PHIC", "P", np.degrees(np.angle(F)))]
    for name, typ, v in cols + (extra or []):
        mtz.add_column(name, typ)
    data = np.column_stack([hkl] + [c[2] for c in cols + (extra or [])]).astype(np.float32)
    mtz.set_data(data)
    mtz.write_to_file(path)


def main():
    for d in ("ensembles", "mtz"):
        os.makedirs(os.path.join(pop.OUT, d), exist_ok=True)
    if pop.STATE_SET == "states":
        states, report = prepare_states()
    else:  # pre-built models (e.g. states_clean from clean_states.py)
        states, report = {}, {"state_set": pop.STATE_SET}
        for s in pop.STATES:
            st = gemmi.read_structure(os.path.join(HERE, pop.STATE_SET, f"{s}.cif"))
            st.setup_entities()
            states[s] = st
    print("state preparation:", report)
    # per-state structure factors (atoms + solvent)
    Fs, hkl0 = [], None
    for s in pop.STATES:
        hkl, fa = f_atoms(states[s])
        hkl_m, fm, solv = f_mask(states[s])
        assert np.array_equal(hkl, hkl_m)
        hkl0 = hkl if hkl0 is None else hkl0
        assert np.array_equal(hkl, hkl0), "hkl sets differ between states"
        Fs.append((fa, fm))
        print(f"  {s}: {len(hkl)} reflections to {DMIN} A, solvent fraction {solv:.3f}")
    Fa = np.array([f[0] for f in Fs])
    Fm = np.array([f[1] for f in Fs])
    Fstate = Fa + Fm
    sg = gemmi.find_spacegroup_by_name(states["dark"].spacegroup_hm)
    cell = states["dark"].cell
    write_mtz(os.path.join(pop.OUT, "mtz", "dark.mtz"), hkl0, Fstate[0], cell, sg)
    for i, s in enumerate(pop.STATES[1:], 1):
        write_mtz(os.path.join(pop.OUT, "mtz", f"state_{s}.mtz"), hkl0, Fstate[i], cell, sg)
    # ensembles
    P = pop.populations(pop.DELAYS)
    Ft, checks = [], []
    for j, t in enumerate(pop.DELAYS):
        ens = make_ensemble(states, P[:, j])
        tag = f"t{j:02d}_{t:.2e}s"
        ens.make_mmcif_document().write_file(os.path.join(pop.OUT, "ensembles", f"{tag}.cif"))
        ens.write_pdb(os.path.join(pop.OUT, "ensembles", f"{tag}.pdb"))   # for Coot
        _, fa_ens = f_atoms(ens)
        lin = P[:, j] @ Fa
        checks.append(float(np.linalg.norm(fa_ens - lin) / np.linalg.norm(lin)))
        F = fa_ens + P[:, j] @ Fm         # each state's own solvent, population-weighted
        Ft.append(F)
        write_mtz(os.path.join(pop.OUT, "mtz", f"{tag}.mtz"), hkl0, F, cell, sg)
    Ft = np.array(Ft)
    np.savez_compressed(os.path.join(pop.OUT, "sf.npz"), hkl=hkl0, F_state=Fstate, F_t=Ft,
                        delays=pop.DELAYS, P=P, states=np.array(pop.STATES),
                        cell=np.array(cell.parameters), sg=states["dark"].spacegroup_hm)
    print(f"ensemble Fcalc vs sum p_i Fcalc_i: max relative difference {max(checks):.2e}")
    print(f"wrote {len(pop.DELAYS)} ensembles and MTZ files; mean |F| dark {np.abs(Fstate[0]).mean():.1f}")


if __name__ == "__main__":
    main()
