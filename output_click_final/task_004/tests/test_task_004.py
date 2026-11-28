import io
import pytest
from click._compat import readable, _FixupStream


class CustomBrokenReader:
    def read(self, n=0):
        raise UnicodeDecodeError("utf-8", b"\xff\x00\xed\xa0\x80", 0, 1, "invalid start byte")


class CustomNullAndSurrogateStream(io.BytesIO):
    def read(self, size=-1):
        return b"\x00\xff\xed\xa0\x80some_bytes"


class RaisingReadableStream:
    def readable(self):
        raise ValueError("embedded null byte or invalid state")


def test_readable_function_exists():
    stream = io.BytesIO(b"hello")
    assert readable(stream) is True


def test_readable_on_broken_unicode_reader():
    stream = CustomBrokenReader()
    # Should not raise UnicodeDecodeError, should return False
    assert readable(stream) is False


def test_readable_on_raising_readable_method():
    stream = RaisingReadableStream()
    assert readable(stream) is False


def test_fixup_stream_readable_with_surrogates_and_null():
    raw = CustomNullAndSurrogateStream()
    fixup = _FixupStream(raw)
    assert fixup.readable() is True
    assert readable(fixup) is True


def test_fixup_stream_readable_delegation():
    raw = CustomBrokenReader()
    fixup = _FixupStream(raw)
    assert fixup.readable() is False
    fixup_forced = _FixupStream(raw, force_readable=True)
    assert fixup_forced.readable() is True
