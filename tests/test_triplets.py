"""Preserve upstream triplet metadata and Gamma/NAC state transitions."""

from copy import deepcopy

import numpy as np
import pytest

from phono3py_gpu.interaction import InteractionKernel


@pytest.mark.parametrize("fixture", ["si", "nacl"])
@pytest.mark.parametrize("mesh_symmetry", [False, True])
@pytest.mark.parametrize("directional", [False, True])
@pytest.mark.parametrize("average", [False, True])
def test_triplet_setup(fixture, mesh_symmetry, directional, average, request):
    ph = deepcopy(request.getfixturevalue(fixture))
    ph.mesh_numbers = [3, 3, 3]
    ph.init_phph_interaction(
        average_degenerate_weights=average, exclude_gamma_acoustic=average
    )
    reference = ph.phph_interaction
    reference._is_mesh_symmetry = mesh_symmetry
    if directional:
        reference.nac_q_direction = [1.0, 0.0, 0.0]
    engine = InteractionKernel.__new__(InteractionKernel)
    engine.pp = deepcopy(reference)
    gamma = reference.bz_grid.gp_Gamma
    for gp in [gamma, 1, len(reference.bz_grid.addresses) - 1]:
        if (
            gp != gamma
            and reference.nac_q_direction is not None
            and reference._done_nac_at_gamma
            and mesh_symmetry
        ):
            with pytest.raises(RuntimeError, match="Gamma"):
                reference.set_grid_point(gp)
            with pytest.raises(RuntimeError, match="Gamma"):
                engine.set_grid_point(gp)
            reference.nac_q_direction = None
            engine.pp.nac_q_direction = None
        reference.set_grid_point(gp)
        engine.set_grid_point(gp)
        for actual, expected in zip(
            engine.pp.get_triplets_at_q(), reference.get_triplets_at_q(), strict=True
        ):
            np.testing.assert_equal(actual, expected)
        np.testing.assert_array_equal(
            engine.pp.phonons.frequencies, reference.phonons.frequencies
        )
        assert engine.pp._done_nac_at_gamma == reference._done_nac_at_gamma
