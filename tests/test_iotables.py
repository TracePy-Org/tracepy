"""Regression tests for saving optics tables."""

import numpy as np
import pandas as pd
import pytest

from tracepy import save_optics


@pytest.mark.parametrize('surfaces, expected', [
    ([{'P': 2., 'action': 'stop', 'Diam': 1.}],
     [[0., 0., 2., 0., 0., 0.]]),
    ([{'P': [1., 2., 3.], 'action': 'stop', 'Diam': 1.}],
     [[1., 2., 3., 0., 0., 0.]]),
    ([{'P': [1., 2., 3.], 'D': [4., 5., 6.], 'action': 'stop', 'Diam': 2.},
      {'P': np.array([7., 8., 9.]), 'action': 'stop', 'Diam': 3.}],
     [[1., 2., 3., 4., 5., 6.], [7., 8., 9., 0., 0., 0.]]),
    ([{'P': [1., 2., 3.], 'D': [4., 5., 6.], 'action': 'stop', 'Diam': 2.}],
     [[1., 2., 3., 4., 5., 6.]]),
])
def test_save_optics_coordinates(tmp_path, surfaces, expected):
    filename = tmp_path / 'optics.csv'
    original_keys = [set(surface) for surface in surfaces]
    save_optics(surfaces, str(filename))

    table = pd.read_csv(filename, index_col=0)
    assert table.columns.tolist() == ['action', 'Diam', 'X', 'Y', 'Z', 'Alpha', 'Beta', 'Gamma']
    np.testing.assert_allclose(table[['X', 'Y', 'Z', 'Alpha', 'Beta', 'Gamma']], expected)
    assert table['Diam'].tolist() == [surface['Diam'] for surface in surfaces]
    assert [set(surface) for surface in surfaces] == original_keys
