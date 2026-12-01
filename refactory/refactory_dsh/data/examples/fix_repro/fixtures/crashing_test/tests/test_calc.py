from calc import add


def test_add():
    assert add(2, 3) == expected_total  # noqa: F821 (the NameError this fixture is for)
