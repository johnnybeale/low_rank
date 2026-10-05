"""Cleaned intermediate models: dark everywhere except where the change is real.

Each cleaned intermediate is a copy of states/dark.cif in which
  * the cofactors (B12, 5AD) of every chain are replaced by the intermediate's
    (5AD is simply absent where the intermediate has none, e.g. I5), and
  * protein residues that are "changed" take the intermediate's coordinates
    (all atoms and alternate conformers of that residue) in all four chains.
A residue number is "changed" in an intermediate when
  - it lies within RADIUS of a dark cofactor atom (in any chain), and
  - its all-atom RMS shift vs dark exceeds RMS_MIN in at least MIN_CHAINS chains
    (alternate conformers averaged per atom, so A/B label swaps do not count).
Everything else -- other residues, waters, B-factors -- is identical to dark.

Edit the thresholds below, or put residue numbers in KEEP / DROP to override.
Writes states_clean/<state>.cif/.pdb and states_clean/changed_residues.csv.

Run:  ../.venv/bin/python clean_states.py
"""
import collections
import csv
import os
import sys

import gemmi
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import populations as pop  # noqa: E402

RADIUS = 8.0       # A from the cofactors
RMS_MIN = 0.75     # A, residue RMS shift vs dark
MIN_CHAINS = 3     # of 4
KEEP = {}          # e.g. {"I1": {131, 132}} -- always take the intermediate coordinates
DROP = {}          # e.g. {"I1": {81}}       -- always keep dark
COFACTORS = ("B12", "5AD")
OUTDIR = os.path.join(HERE, "states_clean")


def load(s):
    st = gemmi.read_structure(os.path.join(HERE, "states", f"{s}.cif"))
    st.setup_entities()
    return st


def mean_pos(res):
    at = collections.defaultdict(list)
    for a in res:
        at[a.name].append(np.array(a.pos.tolist()))
    return {n: np.mean(v, 0) for n, v in at.items()}


def changed_residues(dark, st):
    cof = np.array([a.pos.tolist() for ch in dark[0] for r in ch if r.name in COFACTORS for a in r])
    dres = {(ch.name, r.seqid.num): r for ch in dark[0] for r in ch if not r.is_water()}
    rms_by_num = collections.defaultdict(dict)
    near = set()
    for ch in st[0]:
        for r in ch:
            if r.is_water() or r.name in COFACTORS:
                continue
            k = (ch.name, r.seqid.num)
            if k not in dres or dres[k].name != r.name:
                continue
            a, b = mean_pos(dres[k]), mean_pos(r)
            common = [n for n in a if n in b]
            rms_by_num[r.seqid.num][ch.name] = float(np.sqrt(np.mean([np.sum((a[n] - b[n]) ** 2) for n in common])))
            if min(np.min(np.linalg.norm(cof - p, axis=1)) for p in a.values()) <= RADIUS:
                near.add(r.seqid.num)
    out = {}
    for num, d in rms_by_num.items():
        n_moved = sum(v > RMS_MIN for v in d.values())
        if num in near and n_moved >= MIN_CHAINS:
            out[num] = d
    return out


def build(dark, st, nums):
    new = dark.clone()
    model = new[0]
    src = {(ch.name, r.seqid.num): r for ch in st[0] for r in ch if not r.is_water()}
    src_cof = collections.defaultdict(list)
    for ch in st[0]:
        for r in ch:
            if r.name in COFACTORS:
                src_cof[ch.name].append(r)
    for ch in model:
        # replace changed protein residues in place
        for i in range(len(ch)):
            r = ch[i]
            k = (ch.name, r.seqid.num)
            if r.seqid.num in nums and k in src and src[k].name == r.name:
                for j in reversed(range(len(r))):
                    del r[j]
                for atom in src[k]:
                    r.add_atom(atom)
        # remove dark cofactors, add the intermediate's
        for i in reversed(range(len(ch))):
            if ch[i].name in COFACTORS:
                del ch[i]
        for r in src_cof.get(ch.name, []):
            ch.add_residue(r)
    new.setup_entities()
    return new


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    dark = load("dark")
    dark.make_mmcif_document().write_file(os.path.join(OUTDIR, "dark.cif"))
    dark.write_pdb(os.path.join(OUTDIR, "dark.pdb"))
    rows = []
    for s in pop.STATES[1:]:
        st = load(s)
        ch = changed_residues(dark, st)
        nums = (set(ch) | KEEP.get(s, set())) - DROP.get(s, set())
        clean = build(dark, st, nums)
        clean.make_mmcif_document().write_file(os.path.join(OUTDIR, f"{s}.cif"))
        clean.write_pdb(os.path.join(OUTDIR, f"{s}.pdb"))
        names = {r.seqid.num: r.name for c in dark[0] for r in c}
        for num in sorted(nums):
            d = ch.get(num, {})
            rows.append(dict(state=s, residue=f"{names.get(num, '?')}{num}",
                             **{f"rms_{c}": round(d.get(c, float("nan")), 2) for c in "ABCD"}))
        # how far is the cleaned model from dark, and from the deposited intermediate?
        print(f"{s}: {len(nums)} changed residues + cofactors: "
              + ", ".join(f"{names.get(n, '?')}{n}" for n in sorted(nums)))
    with open(os.path.join(OUTDIR, "changed_residues.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["state", "residue", "rms_A", "rms_B", "rms_C", "rms_D"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
