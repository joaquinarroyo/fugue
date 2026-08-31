"""Tests for figs.i18n string registry."""

from __future__ import annotations

import pytest

from fugue.figs import i18n


@pytest.fixture(autouse=True)
def restore_lang():
    """Snapshot/restore the global _LANG so tests don't leak side effects."""
    prev = i18n.get_lang()
    yield
    i18n.set_lang(prev)


def test_default_language_is_spanish() -> None:
    # Default state at import; restore_lang fixture protects subsequent tests
    assert i18n.get_lang() == "es"


def test_set_lang_to_english() -> None:
    i18n.set_lang("en")
    assert i18n.get_lang() == "en"


def test_set_lang_invalid_raises() -> None:
    with pytest.raises(ValueError, match="Unknown language"):
        i18n.set_lang("fr")


def test_pt_returns_spanish_when_set() -> None:
    i18n.set_lang("es")
    assert "Tiempo" in i18n.pt("wallclock_ylabel")
    assert "Energía" in i18n.pt("energy_ylabel")


def test_pt_returns_english_when_set() -> None:
    i18n.set_lang("en")
    assert "time" in i18n.pt("wallclock_ylabel").lower()
    assert "energy" in i18n.pt("energy_ylabel").lower()


def test_tt_returns_spanish_when_set() -> None:
    i18n.set_lang("es")
    assert i18n.tt("col_model") == "Modelo"


def test_tt_returns_english_when_set() -> None:
    i18n.set_lang("en")
    assert i18n.tt("col_model") == "Model"


def test_unknown_key_raises_keyerror() -> None:
    with pytest.raises(KeyError):
        i18n.pt("nonexistent_key")
    with pytest.raises(KeyError):
        i18n.tt("nonexistent_key")


def test_all_keys_present_in_both_languages() -> None:
    """If a key exists in es, it must also exist in en (and vice versa)."""
    es_plot = set(i18n._PLOT["es"].keys())
    en_plot = set(i18n._PLOT["en"].keys())
    assert es_plot == en_plot, f"Plot key drift: {es_plot ^ en_plot}"

    es_table = set(i18n._TABLE["es"].keys())
    en_table = set(i18n._TABLE["en"].keys())
    assert es_table == en_table, f"Table key drift: {es_table ^ en_table}"
