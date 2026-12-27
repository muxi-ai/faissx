import logging

import pytest

from faissx.server import auth


@pytest.mark.parametrize("value", ["good:tenant,supersecret", "supersecret:"])
def test_malformed_api_key_entry_is_not_logged(monkeypatch, caplog, value):
    monkeypatch.setattr(auth, "API_KEYS", {})
    monkeypatch.setenv(auth.ENV_API_KEYS_VAR, value)

    with caplog.at_level(logging.DEBUG):
        auth.load_api_keys_from_env()

    assert "Error loading API keys" in caplog.text
    assert "supersecret" not in caplog.text
