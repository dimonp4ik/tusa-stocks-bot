from unittest.mock import patch

import pytest

from src import okx_trader as okx


@pytest.mark.parametrize('reply', [
    [None],
    {},
    [{'instId': 'OTHER', 'pos': '2', 'avgPx': '105'}],
    [{'instId': 'TEST', 'pos': '0', 'avgPx': '92'}],
    [{'instId': 'TEST', 'pos': '2', 'avgPx': 'inf'}],
    [{'instId': 'TEST', 'pos': True, 'avgPx': '105'}],
    [{'instId': 'TEST', 'pos': '2', 'avgPx': True}],
    [{'instId': 'TEST', 'pos': '2', 'avgPx': '105'}, {'instId': 'TEST', 'pos': '-1', 'avgPx': '94'}],
])
def test_position_average_requires_one_valid_open_position(reply):
    with patch.object(okx, '_request', return_value=(True, reply)):
        assert okx.get_position_avg_px({}, 'TEST') is None


def test_position_average_skips_rows_for_closed_positions():
    rows = [{'instId': 'TEST', 'pos': '0', 'avgPx': '92'},
            {'instId': 'TEST', 'pos': '-2', 'avgPx': '105.25'}]
    with patch.object(okx, '_request', return_value=(True, rows)):
        assert okx.get_position_avg_px({}, 'TEST') == 105.25
        assert okx.get_position_size({}, 'TEST') == (True, 2.)


@pytest.mark.parametrize('sizes', [[True], ['1e308', '1e308']])
def test_position_size_rejects_boolean_and_overflow(sizes):
    rows = [{'instId': 'TEST', 'pos': size} for size in sizes]
    with patch.object(okx, '_request', return_value=(True, rows)):
        assert okx.get_position_size({}, 'TEST')[0] is False
