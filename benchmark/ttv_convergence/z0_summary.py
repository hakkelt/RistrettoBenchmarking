# Per (case, method): the first counted iteration at which each initial split reaches the race
# target, and the NRMSE after the first and the last counted iteration.
#
#   python3 benchmark/ttv_convergence/z0_summary.py benchmark/ttv_convergence/results/z0_all/z0_all.tsv
import csv, sys
from collections import defaultdict
rows = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1]), delimiter="\t"):
    rows[(r["case"], r["method"], r["z0"])].append((int(r["iterations"]), float(r["nrmse"]), float(r["target"])))
keys = sorted({(c, m) for c, m, _ in rows})
print(f"{'case':40s} {'method':8s} " + "  ".join(f"{z:>22s}" for z in ("Bx0", "zero", "prox")))
for c, m in keys:
    cells = []
    for z in ("Bx0", "zero", "prox"):
        pts = sorted(rows.get((c, m, z), []))
        if not pts:
            cells.append(f"{'-':>22s}"); continue
        t = pts[0][2]
        hit = next((k for k, e, _ in pts if e <= t), None)
        cells.append(f"{str(hit) if hit else 'never':>5s} e1={pts[0][1]:.4f} eN={pts[-1][1]:.4f}")
    print(f"{c:40s} {m:8s} " + "  ".join(cells))
