import pytest

from i23d.size import SizeError, parse_size


@pytest.mark.parametrize("text,m,axis", [
    ("about 90 cm tall", 0.9, "y"), ("90cm", 0.9, "longest"), ("60 cm wide", 0.6, "x"),
    ("1.2 m", 1.2, "longest"), ("1,2 m deep", 1.2, "z"), ("3 ft long", 0.9144, "longest"),
    ("5 ft 6 in tall", 1.6764, "y"), ("5'6\" tall", 1.6764, "y"), ("height 250 mm", 0.25, "y"),
    ("roughly 12 inches across", 0.3048, "x"), ("~45 cm long", 0.45, "longest"),
])
def test_parses(text, m, axis):
    s = parse_size(text)
    assert s.metres == pytest.approx(m, abs=1e-6) and s.axis == axis


@pytest.mark.parametrize("text", ["", "90", "tall", "90 x 40 cm", "90 cm tall and 40 cm wide", "90 cm wobbly",
                                  "0.1 mm", "500 m", "1 m 20 cm"])
def test_rejects(text):
    with pytest.raises(SizeError):
        parse_size(text)


def test_regression_hints_all_parse():
    import json

    from conftest import REG

    for meta in REG.glob("*/meta.json"):
        parse_size(json.loads(meta.read_text())["size_hint"])
