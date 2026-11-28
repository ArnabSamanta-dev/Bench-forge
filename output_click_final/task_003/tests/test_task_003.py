import io
from click._compat import _FixupStream


class ChunkedStream(io.BytesIO):
    def __init__(self, initial_bytes: bytes, chunk_size: int = 3):
        super().__init__(initial_bytes)
        self._chunk_size = chunk_size

    def read1(self, size: int = -1) -> bytes:
        if size == 0:
            return b""
        if size < 0:
            limit = self._chunk_size
        else:
            limit = min(size, self._chunk_size)
        return super().read(limit)


def test_read1_default_size():
    stream = _FixupStream(io.BytesIO(b"hello world"))
    assert stream.read1() == b"hello world"


def test_read1_exact_false():
    raw = ChunkedStream(b"hello world", chunk_size=3)
    stream = _FixupStream(raw)
    assert stream.read1(10, exact=False) == b"hel"


def test_read1_exact_true():
    raw = ChunkedStream(b"hello world", chunk_size=3)
    stream = _FixupStream(raw)
    assert stream.read1(10, exact=True) == b"hello worl"
    assert stream.read1(10, exact=True) == b"d"
    assert stream.read1(10, exact=True) == b""


def test_read1_exact_zero():
    stream = _FixupStream(io.BytesIO(b"hello"))
    assert stream.read1(0, exact=True) == b""
    assert stream.read1(0, exact=False) == b""


def test_read1_no_underlying_read1_exact():
    class SimpleStream:
        def __init__(self, data: bytes):
            self._data = data
            self._pos = 0

        def read(self, size: int = -1) -> bytes:
            if self._pos >= len(self._data):
                return b""
            if size < 0:
                chunk = self._data[self._pos:]
            else:
                chunk = self._data[self._pos:self._pos + min(size, 2)]
            self._pos += len(chunk)
            return chunk

    stream = _FixupStream(SimpleStream(b"abcdef"))
    assert stream.read1(5, exact=True) == b"abcde"
