#!/usr/bin/env python3
"""Check that the active Python environment has what the grid needs.
  source /sf/daq/source-conda
  conda activate /sf/cristallina/config/python/.pixi/envs/crmx-proc
  python check_env.py
"""
import importlib
import sys

ok = True
print("python", sys.version.split()[0], sys.executable)
for m, minimum in (("numpy", "2.0"), ("scipy", "1.13"), ("sklearn", "1.5"), ("gemmi", "0.6.7"), ("matplotlib", "3.8")):
    try:
        v = importlib.import_module(m).__version__
        print(f"  {m:11s} {v}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"  {m:11s} MISSING ({type(e).__name__}: {e})")
try:
    import gemmi
    need = ["ComplexAsuData", "ReciprocalAsu", "as_refln_blocks", "DensityCalculatorX", "SolventMasker",
            "transform_map_to_f_phi", "Int8Grid", "FloatGrid"]
    missing = [n for n in need if not hasattr(gemmi, n)]
    if missing:
        ok = False
    print("  gemmi functions:", "all present" if not missing else f"MISSING {missing}")
except ImportError:
    pass
print("environment OK" if ok else "environment NOT OK")
sys.exit(0 if ok else 1)
