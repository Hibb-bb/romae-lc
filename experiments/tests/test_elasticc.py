"""CPU tests of the ELAsTiCC reader (experiments.eval.elasticc_feats): difference flux to magnitudes."""

from __future__ import annotations

import numpy as np

from experiments.eval import elasticc_feats as ef


def test_columns_never_hold_the_true_brightness():
    assert not any(c.startswith("SIM_MAG") for c in ef.COLUMNS)
    assert [c for c in ef.COLUMNS if c.startswith("SIM_")] == [f"SIM_TEMPLATEMAG_{b}" for b in ef.BANDS]


def test_difference_flux_becomes_the_right_magnitude():
    # a star of magnitude 20 in the reference image; today it is at 19.5, 20 and 20.5
    ref = 10 ** (-0.4 * (20.0 - 27.5))
    true = np.array([19.5, 20.0, 20.5])
    flux = 10 ** (-0.4 * (true - 27.5)) - ref
    assert flux[0] > 0 > flux[2]  # the difference flux has both signs
    keep, mag, err = ef.to_magnitudes(flux, np.full(3, 10.0), np.array(["r"] * 3), np.zeros(3, int), {"r": 20.0})
    assert keep.all() and np.allclose(mag, true, atol=1e-6)
    assert np.allclose(err, 2.5 / np.log(10) * 10.0 / (ref + flux))


def test_points_without_a_magnitude_are_dropped():
    ref = 10 ** (-0.4 * (20.0 - 27.5))
    flux = np.array([0.0, -2 * ref, 0.0, 0.0, -ref + 20.0, 0.0])
    err = np.array([10.0, 10.0, 10.0, 0.0, 10.0, 10.0])
    band = np.array(["r", "r", "g", "r", "r", "r"])
    flags = np.array([0, 0, 0, 0, 0, 1024 | 4096])
    keep, mag, _ = ef.to_magnitudes(flux, err, band, flags, {"r": 20.0, "g": 99.0}, min_snr=3.0)
    # kept; total flux below zero; band without a reference; no error; total flux of 2 errors; saturated
    assert keep.tolist() == [True, False, False, False, False, False]
    assert np.isfinite(mag[0]) and np.isnan(mag[1:]).all()


def test_record_is_grouped_by_band_sorted_in_time_and_starts_at_zero():
    row = dict(SNID=7, ELASTICC_class="RRL", MJD=[60010.0, 60000.5, 60003.0, 60001.0, 60002.0], BAND=["r", "g", "r", "Y", "g"],
               FLUXCAL=[5.0, -5.0, 0.0, 1.0, 2.0], FLUXCALERR=[1.0] * 5, PHOTFLAG=[0] * 5, **{f"SIM_TEMPLATEMAG_{b}": 20.0 for b in ef.BANDS})  # fmt: skip
    r = ef.to_record(row)
    assert r.band.tolist() == [1, 1, 2, 2, 5] and np.allclose(r.t, [0.0, 1.5, 2.5, 9.5, 0.5])
    assert r.meta == dict(id="7", class_str="RRL", n_raw=5, n_kept=5) and not np.isfinite(r.period)
    assert r.y[1] < r.y[0]  # more flux is a smaller magnitude
    only = ef.to_record(row, bands=("g", "r"))
    assert only.band.tolist() == [1, 1, 2, 2] and only.t.min() == 0.0
    assert ef.to_record(dict(row, **{f"SIM_TEMPLATEMAG_{b}": 99.0 for b in ef.BANDS})) is None


def test_the_lsst_bands_have_wavelengths():
    assert list(ef.WAVELENGTHS) == list(ef.BANDS) and ef.WAVELENGTHS["g"] < ef.WAVELENGTHS["r"] < ef.WAVELENGTHS["Y"]
    assert set(ef.PERIODIC) < set(ef.VARIABLE)


def test_the_data_folder_comes_from_the_environment_and_a_missing_one_is_named(tmp_path, monkeypatch):
    import importlib

    import pytest

    monkeypatch.setenv("ELASTICC_DATA_ROOT", str(tmp_path) + "/")
    try:
        assert importlib.reload(ef).ROOT == str(tmp_path)
        with pytest.raises(SystemExit, match="ELASTICC_DATA_ROOT"):
            ef.main(["--ckpt", "none.pt", "--out", str(tmp_path / "out"), "--device", "cpu"])
    finally:
        monkeypatch.delenv("ELASTICC_DATA_ROOT")
        importlib.reload(ef)
    assert ef.ROOT == "/projects/bfrf/ELAsTiCC"
