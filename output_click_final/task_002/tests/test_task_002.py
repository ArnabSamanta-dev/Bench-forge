import pytest
from click._compat import get_best_encoding


class CustomStream:
    def __init__(self, encoding):
        self.encoding = encoding


def test_get_best_encoding_valid():
    assert get_best_encoding(CustomStream("utf-8")) == "utf-8"
    assert get_best_encoding(CustomStream("ascii")) == "utf-8"
    assert get_best_encoding(CustomStream(None)) == "utf-8"


def test_get_best_encoding_invalid_type():
    with pytest.raises(TypeError, match="Expected string for encoding, got int"):
        get_best_encoding(CustomStream(123))

    with pytest.raises(TypeError, match="Expected string for encoding, got bytes"):
        get_best_encoding(CustomStream(b"utf-8"))

    with pytest.raises(TypeError, match="Expected string for encoding, got list"):
        get_best_encoding(CustomStream(["utf-8"]))
