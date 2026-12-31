import numpy as np
from tsf.filters import TubeFilter, default_tuning, tube_setup
from tsf.model import Truck
from tsf.sets import lp_max
import dataclasses

p = Truck()
base = default_tuning("tube", p)

def test(label, **changes):
    tuning = dataclasses.replace(base, **changes)
    try:
        s = tube_setup(p, 12.0, -1, 0.25, tuning=tuning)
        flt = TubeFilter(p, 12.0, -1, tuning=tuning)
    except (ValueError, RuntimeError) as e:
        print(label, "-> no filter:", e)
        return
    bound = np.rad2deg(lp_max([0, 0, 1], s.X_tilde.A, s.X_tilde.b))
    lo, hi = 0.0, np.deg2rad(60)
    for _ in range(20):
        mid = (lo + hi) / 2
        if flt.solve(np.array([0, 0, 0, mid]), 0.0).ok:
            lo = mid
        else:
            hi = mid
    print(f"{label}: u_tilde/u_max={s.u_tilde / p.u_max:.2f}  "
          f"hitch bound={bound:.1f}  accepted={np.rad2deg(lo):.1f}")

#test("base")
#for a in [10, 15, 20]:
#    test(f"angle_lim={a}", angle_lim=np.deg2rad(a))

base = dataclasses.replace(base, angle_lim=np.deg2rad(20))

#for q in [10, 100]:
#    test(f"Q angles={q}", Q=np.diag([1.0, q, q]))
#for q in [10, 100]:
#    test(f"Q py={q}", Q=np.diag([q, 1.0, 1.0]))
test("21 deg", angle_lim=np.deg2rad(21), Q=np.diag([1.0, 100.0, 100.0]))