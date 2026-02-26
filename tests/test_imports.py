"""Tests to verify imports of fw_tsw and power_spherical after pip install -e ."""

import pytest


def test_import_power_spherical():
    """Power spherical distributions should be importable."""
    from power_spherical import (
        PowerSpherical,
        HypersphericalUniform,
        MarginalTDistribution,
    )
    assert PowerSpherical is not None
    assert HypersphericalUniform is not None
    assert MarginalTDistribution is not None


def test_import_tw_concurrent_lines():
    """TWConcurrentLines should be importable from fw_tsw."""
    from fw_tsw.tsw import TWConcurrentLines, DbTSW, FWTSW
    assert TWConcurrentLines is not None
    assert DbTSW is not None
    assert FWTSW is not None


def test_import_generate_trees_frames():
    """generate_trees_frames should be importable from fw_tsw."""
    from fw_tsw.utils import generate_trees_frames, calculate_geometric_median
    assert callable(generate_trees_frames)
    assert callable(calculate_geometric_median)


def test_import_fw_tsw_package():
    """Top-level fw_tsw package should export all public names."""
    from fw_tsw import (
        TWConcurrentLines,
        DbTSW,
        FWTSW,
        generate_trees_frames,
        calculate_geometric_median,
    )
    assert TWConcurrentLines is not None
    assert DbTSW is not None
    assert FWTSW is not None
    assert callable(generate_trees_frames)
    assert callable(calculate_geometric_median)
