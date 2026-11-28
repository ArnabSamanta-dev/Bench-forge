from click._compat import get_canonical_encoding, is_ascii_encoding


def test_get_canonical_encoding():
    assert get_canonical_encoding("ascii") == "ascii"
    assert get_canonical_encoding("US-ASCII") == "ascii"
    assert get_canonical_encoding("utf-8") == "utf-8"
    assert get_canonical_encoding("UTF8") == "utf-8"
    assert get_canonical_encoding("latin1") == "iso8859-1"
    assert get_canonical_encoding("unknown-encoding-xyz") is None


def test_is_ascii_encoding_with_canonical_helper():
    assert is_ascii_encoding("ascii") is True
    assert is_ascii_encoding("US-ASCII") is True
    assert is_ascii_encoding("utf-8") is False
    assert is_ascii_encoding("invalid-encoding") is False
