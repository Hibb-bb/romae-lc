"""Check that the GPU backends run, on a tiny example.

    python -m period.check_gpu            # prints what works
    python -m period.check_gpu --shell    # the last line is for a shell: eval it

Checks: cupy sees a GPU; cuPeriod runs GLS and PDM with backend "gpu";
nifty-ls runs with its cufinufft backend. nifty-ls has two GPU backends and
each is checked alone: ``cufinufft`` (one Fourier term: ``nifty_ls``,
``nifty_ls_mb``) and ``cufinufft_chi2`` (two or three terms: ``nifty_ls_n2``,
``nifty_ls_n3``). With ``--shell`` the last line is
``CUPERIOD_GPU=1 NIFTY_GPU=1 NIFTY_CHI2_GPU=0`` (1 = works), so a job script
can fall back to the CPU for just the part that does not work.
"""

from __future__ import annotations

import sys

import numpy as np


def _example():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0.0, 300.0, 300))
    y = 15.0 + 0.3 * np.sin(2 * np.pi * t / 1.7) + 0.02 * rng.normal(size=t.size)
    return {"x_TEST": (t, y, np.full(t.size, 0.02))}


def check_cupy() -> bool:
    try:
        import cupy

        n = cupy.cuda.runtime.getDeviceCount()
        name = cupy.cuda.runtime.getDeviceProperties(0)["name"].decode() if n else "none"
        print(f"cupy {cupy.__version__}: {n} GPU(s), device 0: {name}")
        return n > 0
    except Exception as exc:
        print(f"cupy does not see a GPU: {type(exc).__name__}: {exc}")
        return False


def check_methods(names, label: str) -> bool:
    from period.grid import frequency_grid
    from period.methods import run_method

    bands = _example()
    grid = frequency_grid(300.0, p_min=0.5, p_max=50.0)
    ok = True
    for name in names:
        res = run_method(name, bands, grid, 3, "gpu")
        good = res.ok and res.periods.size > 0 and abs(res.periods[0] - 1.7) < 0.02
        ok &= bool(good)
        detail = res.error or f"backend {res.backend}, best period {res.periods[0]:.4f} d (true 1.7)"
        print(f"{label} {name:10s} on the GPU: {'ok' if good else 'FAILED'}  {detail}")
    return ok


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    has_gpu = check_cupy()
    cup_ok = check_methods(["gls", "pdm"], "cuPeriod") if has_gpu else False
    nifty_ok = check_methods(["nifty_ls"], "nifty-ls") if has_gpu else False
    chi2_ok = check_methods(["nifty_ls_n2"], "nifty-ls") if has_gpu else False
    if not has_gpu:
        print("no GPU: both tools must run on the CPU")
    if "--shell" in argv:
        print(f"CUPERIOD_GPU={int(cup_ok)} NIFTY_GPU={int(nifty_ok)} NIFTY_CHI2_GPU={int(chi2_ok)}")
    return 0 if (cup_ok and nifty_ok and chi2_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
