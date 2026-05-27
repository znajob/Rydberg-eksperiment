import numpy as np

from rydberg_qrc.hamiltonian import RydbergHamiltonian


def test_dimensions_and_hermiticity():
    H = RydbergHamiltonian(2, 2, 1.0, 1.0, 1.0)
    assert H.num_sites == 4
    assert H.dim == 16
    M = H.matrix(omega=1.3, delta=-0.7)
    assert M.shape == (16, 16)
    assert np.allclose(M, M.conj().T)


def test_interaction_diagonal_in_computational_basis():
    # The interaction term is diagonal in the {|g>,|r>} product basis.
    H = RydbergHamiltonian(2, 2, 1.0, 1.0, 2.0)
    Hint = H.interaction_term
    assert np.allclose(Hint, np.diag(np.diag(Hint)))
    # |rrrr> (index 15) sees all six pairs.
    assert np.isclose(Hint[15, 15], H.V[np.triu_indices(4, 1)].sum())


def test_detuning_counts_excitations():
    # With omega=0, H = -delta * sum n_i + H_int is diagonal; the |gggg>
    # ground product state has zero energy.
    H = RydbergHamiltonian(2, 2, 1.0, 1.0, 1.0)
    M = H.matrix(omega=0.0, delta=0.5)
    assert np.isclose(M[0, 0], 0.0)
