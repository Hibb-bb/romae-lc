"""Classical period-finding baselines and the shared scoring.

This package has its own Python environment (``period/.venv``) and must not
import ``src`` or ``experiments``. Results go from one side to the other as
files (see ``period/README.md`` for the file format).

Modules:
    data          read stars from the arrow files (pyarrow only)
    grid          the trial-frequency grid of a star
    peaks         the shared peak picker (numpy only)
    methods       one wrapper per baseline (cuPeriod, nifty-ls)
    metrics       matching, recall at k, phase dispersion (numpy only)
    io            the candidates file (parquet)
    run_baselines the command that runs the baselines
    score         the command that prints the tables
"""
