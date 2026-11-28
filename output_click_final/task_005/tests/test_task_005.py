import pytest
from click._compat import _FixupStream

def test_writable_validation_invalid_stream():
    class BadStream:
        def readable(self):
            return False

    stream = BadStream()
    fixup = _FixupStream(stream)
    with pytest.raises(TypeError, match="Stream must have a write method"):
        fixup.writable()
