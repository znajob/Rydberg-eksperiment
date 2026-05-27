import numpy as np

from rydberg_qrc.geometry import grid_positions, distance_matrix, interaction_matrix


def test_2x2_rectangle_distances():
    a, b = 2.0, 3.0
    pos = grid_positions(2, 2, a, b)
    # Row-major: (0,0), (0,b), (a,0), (a,b)
    expected = np.array([[0, 0], [0, b], [a, 0], [a, b]])
    assert np.allclose(pos, expected)

    d = distance_matrix(pos)
    diag = np.hypot(a, b)
    # site 0 to {1: b, 2: a, 3: diagonal}
    assert np.isclose(d[0, 1], b)
    assert np.isclose(d[0, 2], a)
    assert np.isclose(d[0, 3], diag)
    assert np.allclose(np.diag(d), 0.0)


def test_interaction_matrix_scaling():
    pos = grid_positions(2, 2, 1.0, 1.0)
    C6 = 5.0
    V = interaction_matrix(pos, C6)
    d = distance_matrix(pos)
    assert np.allclose(np.diag(V), 0.0)
    # Off-diagonal must equal C6 / r^6.
    assert np.isclose(V[0, 1], C6 / d[0, 1] ** 6)
    assert np.allclose(V, V.T)
