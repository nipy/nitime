import numpy as np

from nitime.utils import unwrap_phases


def test_phase_rows():
    phases = np.array([[0., 3., -3.], [0., -3., 3.]])
    expected = np.unwrap(phases, axis=-1)
    assert unwrap_phases(phases) is phases
    np.testing.assert_allclose(phases, expected)
