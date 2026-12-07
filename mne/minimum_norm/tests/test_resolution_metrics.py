# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

"""
Test the following properties for resolution metrics.

Peak localisation error of MNE is the same for PSFs and CTFs.
Peak localisation error of sLORETA for PSFs is zero.
Currently only for fixed source orientations.
"""

import numpy as np
import pytest
from numpy.testing import assert_, assert_array_almost_equal, assert_array_equal

import mne
from mne.datasets import testing
from mne.minimum_norm.resolution_matrix import make_inverse_resolution_matrix
from mne.minimum_norm.spatial_resolution import (
    _rectify_resolution_matrix,
    resolution_metrics,
)

data_path = testing.data_path(download=False)
subjects_dir = data_path / "subjects"
fname_inv = (
    data_path / "MEG" / "sample" / "sample_audvis_trunc-meg-eeg-oct-6-meg-inv.fif"
)
fname_evoked = data_path / "MEG" / "sample" / "sample_audvis_trunc-ave.fif"
fname_fwd = data_path / "MEG" / "sample" / "sample_audvis_trunc-meg-eeg-oct-4-fwd.fif"
fname_cov = data_path / "MEG" / "sample" / "sample_audvis_trunc-cov.fif"


@testing.requires_testing_data
def test_resolution_metrics_surface():
    """Test resolution metrics on surfaces."""
    fwd = mne.read_forward_solution(fname_fwd)
    # forward operator with fixed source orientations
    fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, copy=False)

    # noise covariance matrix
    noise_cov = mne.read_cov(fname_cov)
    # evoked data for info
    evoked = mne.read_evokeds(fname_evoked, 0)

    # fixed source orientation
    inv = mne.minimum_norm.make_inverse_operator(
        info=evoked.info,
        forward=fwd,
        noise_cov=noise_cov,
        loose=0.0,
        depth=None,
        fixed=True,
    )

    # regularisation parameter based on SNR
    snr = 3.0
    lambda2 = 1.0 / snr**2
    # resolution matrices for fixed source orientation
    # compute resolution matrix for MNE
    rm_mne = make_inverse_resolution_matrix(fwd, inv, method="MNE", lambda2=lambda2)
    # compute very smooth MNE
    rm_mne_smooth = make_inverse_resolution_matrix(
        fwd, inv, method="MNE", lambda2=100.0
    )
    # compute resolution matrix for sLORETA
    rm_lor = make_inverse_resolution_matrix(fwd, inv, method="sLORETA", lambda2=lambda2)

    # Compute localisation error (STCs)
    # Peak
    le_mne_psf = resolution_metrics(
        rm_mne, fwd["src"], function="psf", metric="peak_err"
    )
    le_mne_ctf = resolution_metrics(
        rm_mne, fwd["src"], function="ctf", metric="peak_err"
    )
    le_lor_psf = resolution_metrics(
        rm_lor, fwd["src"], function="psf", metric="peak_err"
    )
    # Centre-of-gravity
    cog_mne_psf = resolution_metrics(
        rm_mne, fwd["src"], function="psf", metric="cog_err"
    )
    cog_mne_ctf = resolution_metrics(
        rm_mne, fwd["src"], function="ctf", metric="cog_err"
    )

    # Compute spatial spread (STCs)
    # Spatial deviation
    sd_mne_psf = resolution_metrics(rm_mne, fwd["src"], function="psf", metric="sd_ext")
    sd_mne_psf_smooth = resolution_metrics(
        rm_mne_smooth, fwd["src"], function="psf", metric="sd_ext"
    )
    sd_mne_ctf = resolution_metrics(rm_mne, fwd["src"], function="ctf", metric="sd_ext")
    sd_lor_ctf = resolution_metrics(rm_lor, fwd["src"], function="ctf", metric="sd_ext")
    # Maximum radius
    mr_mne_psf = resolution_metrics(
        rm_mne, fwd["src"], function="psf", metric="maxrad_ext", threshold=0.6
    )
    mr_mne_psf_smooth = resolution_metrics(
        rm_mne_smooth, fwd["src"], function="psf", metric="maxrad_ext", threshold=0.6
    )
    mr_mne_ctf = resolution_metrics(
        rm_mne, fwd["src"], function="ctf", metric="maxrad_ext", threshold=0.6
    )
    mr_lor_ctf = resolution_metrics(
        rm_lor, fwd["src"], function="ctf", metric="maxrad_ext", threshold=0.6
    )
    # lower threshold -> larger spatial extent
    mr_mne_psf_0 = resolution_metrics(
        rm_mne, fwd["src"], function="psf", metric="maxrad_ext", threshold=0.0
    )
    mr_mne_psf_9 = resolution_metrics(
        rm_mne, fwd["src"], function="psf", metric="maxrad_ext", threshold=0.9
    )

    # Compute relative amplitude (STCs)
    ra_mne_psf = resolution_metrics(
        rm_mne, fwd["src"], function="psf", metric="peak_amp"
    )
    ra_mne_ctf = resolution_metrics(
        rm_mne, fwd["src"], function="ctf", metric="peak_amp"
    )

    # Tests
    with pytest.raises(ValueError, match="is not a recognized metric"):
        resolution_metrics(rm_mne, fwd["src"], function="psf", metric="foo")
    with pytest.raises(ValueError, match="a recognised resolution function"):
        resolution_metrics(rm_mne, fwd["src"], function="foo", metric="peak_err")

    # For MNE: PLE for PSF and CTF equal?
    assert_array_almost_equal(le_mne_psf.data, le_mne_ctf.data)
    assert_array_almost_equal(cog_mne_psf.data, cog_mne_ctf.data)
    # For MNE: SD and maxrad for PSF and CTF equal?
    assert_array_almost_equal(sd_mne_psf.data, sd_mne_ctf.data)
    assert_array_almost_equal(mr_mne_psf.data, mr_mne_ctf.data)
    assert_((mr_mne_psf_0.data > mr_mne_psf_9.data).all())
    # For MNE: RA for PSF and CTF equal?
    assert_array_almost_equal(ra_mne_psf.data, ra_mne_ctf.data)
    # Zero PLE for sLORETA?
    assert_((le_lor_psf.data == 0.0).all())
    # Spatial deviation and maxrad of CTFs for MNE and sLORETA equal?
    assert_array_almost_equal(sd_mne_ctf.data, sd_lor_ctf.data)
    assert_array_almost_equal(mr_mne_ctf.data, mr_lor_ctf.data)
    # Smooth MNE has larger spatial extent?
    assert_(np.sum(sd_mne_psf_smooth.data) > np.sum(sd_mne_psf.data))
    assert_(np.sum(mr_mne_psf_smooth.data) > np.sum(mr_mne_psf.data))

    # test "rectification" of resolution matrix
    r1 = np.ones([8, 4])
    r2 = _rectify_resolution_matrix(r1)

    assert_array_equal(r2, np.sqrt(2) * np.ones((4, 4)))


def _make_dummy_src(kind):
    """Build a minimal in-memory surface, volume, or mixed SourceSpaces."""
    surf_lh = {
        "type": "surf",
        "id": 101,
        "vertno": np.array([0, 2]),
        "rr": np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.02, 0.0, 0.0]]),
        "inuse": np.array([1, 0, 1]),
        "nuse": 2,
        "np": 3,
        "subject_his_id": "sample",
    }
    surf_rh = {
        "type": "surf",
        "id": 102,
        "vertno": np.array([1, 2]),
        "rr": np.array([[0.05, 0.0, 0.0], [0.06, 0.0, 0.0], [0.07, 0.0, 0.0]]),
        "inuse": np.array([0, 1, 1]),
        "nuse": 2,
        "np": 3,
        "subject_his_id": "sample",
    }
    vol = {
        "type": "vol",
        "id": 103,
        "vertno": np.array([0, 1]),
        "rr": np.array([[0.02, 0.03, 0.0], [0.02, 0.05, 0.0]]),
        "inuse": np.array([1, 1]),
        "nuse": 2,
        "np": 2,
        "subject_his_id": "sample",
    }
    if kind == "surface":
        return mne.SourceSpaces([surf_lh, surf_rh])
    if kind == "volume":
        return mne.SourceSpaces([vol])
    assert kind == "mixed"
    return mne.SourceSpaces([surf_lh, surf_rh, vol])


@pytest.mark.parametrize(
    "kind, expected_cls",
    [
        ("surface", mne.SourceEstimate),
        ("volume", mne.VolSourceEstimate),
        ("mixed", mne.MixedSourceEstimate),
    ],
)
@pytest.mark.parametrize(
    "metric", ("peak_err", "cog_err", "sd_ext", "maxrad_ext", "peak_amp", "sum_amp")
)
@pytest.mark.parametrize("function", ("psf", "ctf"))
def test_resolution_metrics_src_kinds(kind, expected_cls, metric, function):
    """Test resolution_metrics for surface, volume, and mixed source spaces."""
    src = _make_dummy_src(kind)
    n_verts = sum(len(s["vertno"]) for s in src)
    resmat = np.eye(n_verts)

    stc = resolution_metrics(resmat, src, function=function, metric=metric)
    assert isinstance(stc, expected_cls)
    assert stc.data.shape == (n_verts, 1)
    assert stc.subject == "sample"
    if metric in ("peak_err", "cog_err", "sd_ext", "maxrad_ext"):
        assert_array_almost_equal(stc.data[:, 0], np.zeros(n_verts))
    else:
        assert_array_almost_equal(stc.data[:, 0], np.ones(n_verts))

    # Non-square (3 * n_verts, n_verts) resolution matrix should rectify cleanly
    resmat_3 = np.repeat(resmat, 3, axis=0)
    stc_3 = resolution_metrics(resmat_3, src, function=function, metric=metric)
    assert isinstance(stc_3, expected_cls)
    assert stc_3.data.shape == (n_verts, 1)


def test_resolution_metrics_mixed_leakage_distance():
    """Verify Euclidean localization error across cortical and subcortical vertices."""
    src = _make_dummy_src("mixed")
    # 6 vertices total: 2 lh, 2 rh, 2 vol. Swap peaks of vertex 0 ([0,0,0]) and
    # vertex 4 ([0.02, 0.03, 0] m) -> expected distance = sqrt(2^2 + 3^2) cm
    resmat = np.eye(6)
    resmat[:, 0] = 0.0
    resmat[4, 0] = 1.0
    stc_ple = resolution_metrics(resmat, src, function="psf", metric="peak_err")
    assert isinstance(stc_ple, mne.MixedSourceEstimate)
    assert_array_almost_equal(stc_ple.data[0, 0], np.hypot(2.0, 3.0))
    assert_array_almost_equal(stc_ple.data[1:, 0], np.zeros(5))

    # Vector PSF on mixed SourceSpaces requires Forward or InverseOperator for normals
    with pytest.raises(TypeError, match="vector mixed"):
        mne.minimum_norm.get_point_spread(np.eye(18), src, [0, 4], vector=True)
