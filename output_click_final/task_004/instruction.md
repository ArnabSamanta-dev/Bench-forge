In `src/click/_compat.py`, enhance stream reading and readability checking (`readable` on `_FixupStream`, and reading via `_FixupStream.read1` / underlying reading behavior) to handle streams containing invalid unicode or special characters (such as null bytes `\x00` and surrogate escapes/unpaired surrogates).

Specifically:
1. A top-level function or helper `readable(stream: t.Any) -> bool` should be exposed in `click._compat` (or callable as `readable(stream)`) that checks whether a given stream object is readable.
   - If the stream provides a `readable()` method, `readable(stream)` should invoke it and return the boolean result.
   - If the stream does not provide `readable()`, attempting to read 0 bytes/characters (`read(0)`) should determine readability: returning `True` on success, or `False` if reading raises an exception.
   - If `read(0)` raises an exception due to decoding errors or stream status, it should return `False`.
   - When checking readability on streams that might contain null bytes, surrogates, or special characters, `readable(stream)` should not raise an unhandled `UnicodeError` or `ValueError`; it must return a boolean safely.
2. In `_FixupStream.readable(self) -> bool`:
   - Delegate to or maintain consistency with the readability check logic.
3. In `_FixupStream`, reading methods (like `read1` or when wrapping binary streams) must not crash when streams contain null bytes (`b"\x00"`) or byte sequences with surrogates/special characters.
