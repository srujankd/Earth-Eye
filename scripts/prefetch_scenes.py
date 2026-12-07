"""Download and cache Landsat scenes ahead of time so the app answers fast.

    python -m scripts.prefetch_scenes                 # summers 2015, 2020, 2025, 2026
    python -m scripts.prefetch_scenes --years 2019 2024
"""

import argparse
import time

from backend.geo import analysis
from backend.tools import _period


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", type=int, nargs="+", default=[2015, 2020, 2025, 2026])
    ap.add_argument("--max-cloud", type=float, default=20.0)
    args = ap.parse_args()
    for y in args.years:
        t0 = time.time()
        try:
            comp, df = _period(f"{y}-06-01", f"{y}-08-31", args.max_cloud, True)
        except Exception as exc:
            print(f"{y}: {exc}")
            continue
        top = df.dropna(subset=["mean_c"]).head(3)
        hottest = ", ".join(f"{r.neighborhood} {analysis.c_to_f(r.mean_c):.1f}F"
                            for r in top.itertuples())
        dates = ", ".join(s["date"] for s in comp.scenes)
        print(f"summer {y}: {len(comp.scenes)} scenes ({dates}); city mean "
              f"{analysis.c_to_f(df.attrs['city_mean_c']):.1f}F; hottest: {hottest} "
              f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
