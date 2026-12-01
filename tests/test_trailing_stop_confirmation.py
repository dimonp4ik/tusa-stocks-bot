import pytest
from unittest.mock import call, patch

from src import autotrader as at


@pytest.mark.parametrize(("direction", "old", "new", "acknowledged_stop"), [
    ("LONG", 99., 100., 100.01), ("SHORT", 101., 100., 99.99),
])
def test_trailing_stop_retries_when_acknowledged_but_still_at_prior_level(
        direction, old, new, acknowledged_stop):
    pos = dict(id=7, user_id=1, direction=direction, inst_id="TEST-X", sl_algo_id="algo", sl_px=old)
    with (patch.object(at, "AUTOTRADE_ENABLED", True),
          patch.object(at, "at_open_positions_for_signal", return_value=[pos]),
          patch.object(at, "at_get", return_value={"user_id": 1}),
          patch.object(at, "_creds_of", return_value={"test": True}),
          patch.object(at.okx, "get_xperp_spec", return_value={"tickSz": .01}),
          patch.object(at.okx, "get_live_protection_sl",
                       side_effect=[(True, old), (True, old), (True, old), (True, acknowledged_stop)]),
          patch.object(at.okx, "amend_protection_sl", return_value=(True, {})) as amend,
          patch.object(at, "at_update_position_sl") as write):
        at.update_trailing({"id": 8}, new)
        write.assert_not_called()
        at.update_trailing({"id": 8}, new)
    assert amend.call_args_list == [call({"test": True}, "TEST-X", "algo", new)] * 2
    write.assert_called_once_with(7, acknowledged_stop)


def test_equal_cached_stop_still_verifies_legacy_acknowledgement_against_okx():
    pos = dict(id=7, user_id=1, direction="SHORT", inst_id="TEST-X", sl_algo_id="algo", sl_px=100.)
    with (patch.object(at, "AUTOTRADE_ENABLED", True),
          patch.object(at, "at_open_positions_for_signal", return_value=[pos]),
          patch.object(at, "at_get", return_value={"user_id": 1}),
          patch.object(at, "_creds_of", return_value={"test": True}),
          patch.object(at.okx, "get_xperp_spec", return_value={"tickSz": .01}),
          patch.object(at.okx, "get_live_protection_sl", side_effect=[(True, 101.), (True, 100.)]),
          patch.object(at.okx, "amend_protection_sl", return_value=(True, {})) as amend,
          patch.object(at, "at_update_position_sl") as write):
        at.update_trailing({"id": 8}, 100.)
    amend.assert_called_once_with({"test": True}, "TEST-X", "algo", 100.)
    write.assert_not_called()


def test_tp1_breakeven_does_not_store_an_unconfirmed_amendment():
    pos = dict(id=7, user_id=1, direction="LONG", inst_id="TEST-X",
               sl_algo_id="algo", sl_px=99., entry_px=100.)
    with (patch.object(at, "AUTOTRADE_ENABLED", True),
          patch.object(at, "at_open_positions_for_signal", return_value=[pos]),
          patch.object(at, "at_get", return_value={"user_id": 1}),
          patch.object(at, "_creds_of", return_value={"test": True}),
          patch.object(at.okx, "get_xperp_spec", return_value={"tickSz": .01}),
          patch.object(at.okx, "get_live_protection_sl", return_value=(True, 99.)),
          patch.object(at.okx, "amend_protection_sl", return_value=(True, {})) as amend,
          patch.object(at, "at_update_position_sl") as write):
        at.mirror_transition({"id": 8, "symbol": "TESTUSDT", "entry_price": 99.98},
                             "TP1_PARTIAL", 105., notify=lambda *_: None)
    amend.assert_called_once_with({"test": True}, "TEST-X", "algo", 100.)
    write.assert_not_called()
