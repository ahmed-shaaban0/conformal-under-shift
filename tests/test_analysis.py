import pytest

from conformal import analysis


def test_average_reports_the_interval_over_the_rows():
    rows = [{"k": "a", "v": "0.8"}, {"k": "a", "v": "0.9"}, {"k": "b", "v": "1"}]
    first, second = analysis.average(rows, ("k",), ("v",))
    assert first["count"] == 2
    assert first["v"] == pytest.approx(0.85)
    assert first["v_half_width"] == pytest.approx(12.706 * 0.05, abs=1e-3)
    assert second["v_half_width"] == ""


def test_the_step_size_is_chosen_on_development_streams_only():
    def row(images, gamma, error):
        keys = {"images": images, "method": "aci", "models": "single"}
        return keys | {"gamma": str(gamma), "window_error": str(error)}

    rows = [row("dev", 0.01, 0.02), row("dev", 0.05, 0.04)]
    rows += [row("test", 0.01, 0.09), row("test", 0.05, 0.01)]
    assert analysis.choose_gamma(rows)[0] == 0.01


def test_a_free_repair_beats_labels_only_if_it_covers_with_smaller_sets():
    def row(coverage, size):
        return {"coverage": coverage, "set_size": size}

    condition = ("noise", "fashion", 3)
    table = {
        (*condition, 0, "labels", 50, "lac"): row(0.90, 3.0),
        (*condition, 0, "weighted", 0, "lac"): row(0.95, 9.0),
        (*condition, 1, "none", 0, "lac"): row(0.80, 1.0),
        (*condition, 1, "weighted", 0, "lac"): row(0.91, 4.0),
    }
    assert not analysis.beaten(table, condition, 0)
    table[(*condition, 1, "none", 0, "lac")] = row(0.93, 2.0)
    assert analysis.beaten(table, condition, 0)
