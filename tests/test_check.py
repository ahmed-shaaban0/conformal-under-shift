"""The numbers in the README and the report agree with the result files."""

from conformal import check


def test_a_number_without_a_phrase_and_a_missing_phrase_are_found():
    missing, left = check.unexplained("coverage 90 % with 12 labels", ["coverage 90 %", "5 sets"])
    assert missing == ["5 sets"]
    assert len(left) == 1 and "12 labels" in left[0]


def test_every_number_in_the_texts_agrees_with_the_result_files():
    assert check.check() == []
