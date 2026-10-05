"""Light-minus-dark (FoFo) difference maps for every simulated MTZ, with Xtrapol8.

reference_mtz = mtz/dark.mtz, triggered_mtz = mtz/<delay>.mtz (and the five
pure states mtz/state_I*.mtz), reference_pdb = states/dark.pdb.
FoFo only (no extrapolation, no refinement), unweighted fofo by default.

Run:  ../.venv/bin/python run_xtrapol8.py [--only t00_1.00e-09s] [--jobs 4] [--fofo qfofo]
Output: xtrapol8_fofo/<fofo>/<name>/x8out/<name>_mFoFo.mtz (+ .ccp4), with
        input.phil and run.log in xtrapol8_fofo/<fofo>/<name>/
"""
import argparse
import sys
import glob
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import populations as pop  # noqa: E402
PHENIX_PYTHON = "/Applications/phenix-1.21.2-5419/build/bin/phenix.python"
FEXTR = "/Applications/Xtrapol8/Fextr.py"
CCP4_SETUP = "/Applications/ccp4-8.0/bin/ccp4.setup-sh"

PHIL = """input {{
  reference_mtz = "{ref}"
  triggered_mtz = "{trig}"
  reference_pdb = "{pdb}"
  high_resolution = None
  low_resolution = None
}}
occupancies {{
  list_occ = 0.3
}}
scaling {{
  b_scaling = no *isotropic anisotropic
}}
f_and_maps {{
  fofo_type = {fofo_choice}
  f_extrapolated_and_maps = *fextr
  negative_and_missing = *no_fill
}}
map_explorer {{
  radius = 5
  z_score = 2.0
  occupancy_estimation = *difference_map_maximization difference_map_PearsonCC distance_analysis
}}
refinement {{
  run_refinement = False
}}
output {{
  outdir = "{outdir}"
  open_coot = False
  generate_fofo_only = True
}}
"""


def fofo_choice(kind):
    return " ".join(("*" if k == kind else "") + k for k in ("qfofo", "fofo", "kfofo"))


def run_one(trig, fofo):
    name = os.path.splitext(os.path.basename(trig))[0]
    rundir = os.path.join(pop.OUT, "xtrapol8_fofo", fofo, name)
    outdir = os.path.join(rundir, "x8out")   # Xtrapol8 must create this itself
    if os.path.isdir(outdir):
        return name, 0, len(glob.glob(os.path.join(outdir, "*.mtz")))  # already done
    os.makedirs(rundir, exist_ok=True)
    phil = os.path.join(rundir, "input.phil")
    with open(phil, "w") as f:
        f.write(PHIL.format(ref=os.path.join(pop.OUT, "mtz", "dark.mtz"), trig=trig,
                            pdb=os.path.join(HERE, "states", "dark.pdb"),
                            fofo_choice=fofo_choice(fofo), outdir=outdir))
    cmd = f'source "{CCP4_SETUP}" >/dev/null 2>&1; "{PHENIX_PYTHON}" "{FEXTR}" "{phil}"'
    with open(os.path.join(rundir, "run.log"), "w") as log:
        r = subprocess.run(["bash", "-c", cmd], stdout=log, stderr=subprocess.STDOUT, cwd=rundir)
    mtzs = glob.glob(os.path.join(outdir, "*FoFo*.mtz"))
    return name, r.returncode, len(mtzs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--fofo", default="fofo", choices=["fofo", "qfofo", "kfofo"])
    a = ap.parse_args()
    trig = sorted(glob.glob(os.path.join(pop.OUT, "mtz", "t*.mtz"))) + \
        sorted(glob.glob(os.path.join(pop.OUT, "mtz", "state_*.mtz")))
    if a.only:
        trig = [t for t in trig if os.path.splitext(os.path.basename(t))[0] in a.only]
    with ThreadPoolExecutor(a.jobs) as ex:
        for name, rc, n in ex.map(lambda t: run_one(t, a.fofo), trig):
            print(f"{name}: exit {rc}, {n} mtz written", flush=True)


if __name__ == "__main__":
    main()
