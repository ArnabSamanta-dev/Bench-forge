Enhance `_FixupStream.read1` in `click._compat` to support an optional `size` parameter and an optional `exact` boolean flag.

### Requirements

1. **Optional `size` parameter**:
   - `read1` should accept `size` as an optional integer argument defaulting to `-1`.
   - If `size` is negative (or omitted/defaulted to `-1`), the underlying stream call should read without specifying a positive size limit (or delegate with `-1` if accepted).

2. **Optional `exact` flag**:
   - `read1(size=-1, exact=False)`: Add an optional keyword-friendly flag `exact: bool = False`.
   - When `exact=True` and `size > 0`:
     - `read1` must continue to repeatedly read chunks (using `read1` on the underlying stream if available, otherwise `read`) until either `size` bytes have been accumulated or EOF is reached (i.e., a read returns empty bytes `b""`).
     - It should return the accumulated bytes, which will have a length up to `size` (or fewer only if EOF was reached).
   - When `exact=False` (default behavior):
     - Retain standard `read1` semantics: make at most one call to the underlying stream's `read1` (if available) or `read`.
     - If `size < 0` (or `-1`):
       - If the underlying stream has `read1`, call `f()` or `f(size)`.
       - Otherwise call `self._stream.read()` or `self._stream.read(size)`.
   - When `exact=True` and `size <= 0`:
     - If `size == 0`, return `b""` immediately.
     - If `size < 0`, read until EOF is reached.
