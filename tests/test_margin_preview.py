from unittest.mock import patch

import main


def test_preview_is_an_example_only():
    with (patch.dict(main._at_onboarding, {17: {}}),
          patch.object(main, "at_set_mode") as save,
          patch.object(main, "_reply") as reply):
        main._at_ask_size(17, 130, resize=True)
        text = reply.call_args.args[1]
        assert "Последний известный баланс" in text
        assert "3% — маржа $3.90, позиция ≈ $39.00" in text
        assert "5% — маржа $6.50, позиция ≈ $65.00" in text
        for bal in (None, 0, float("nan")):
            main._at_ask_size(17, bal)
            assert "$" not in reply.call_args.args[1]
        save.assert_not_called()


def test_size_confirmation_matches_saved_fraction():
    with (patch.dict(main._at_onboarding, {17: {"step": "resize_percent", "data": {}}}),
          patch.object(main, "at_set_mode") as save,
          patch.object(main, "_reply") as reply):
        assert main._at_handle_text(17, 17, "4,5", 11)
        save.assert_called_once_with(17, "percent", 4.5)
        assert "4.5% от депозита" in reply.call_args.args[1]


def test_preview_in_menu_uses_personal_setting_and_known_balance_only():
    with (patch.object(main, "get_bot_state", return_value=None),
          patch.object(main, "_execution_state_text", return_value="PAPER"),
          patch.object(main, "_at_reply_kb") as reply):
        user = dict(size_mode="percent", size_value=4.5, last_balance=130)
        main._at_show_menu(17, user)
        text = reply.call_args.args[1]
        assert "4.5% от текущего депозита" in text
        assert "маржа $5.85, позиция ≈ $58.50" in text
        for change in (dict(last_balance=None), dict(size_mode="fixed"), dict(size_value=11)):
            main._at_show_menu(17, dict(user, **change))
            assert "позиция ≈" not in reply.call_args.args[1]
