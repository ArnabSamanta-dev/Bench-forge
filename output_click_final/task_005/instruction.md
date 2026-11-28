# Objective
Add strict input validation to the `writable` method in `src/click/_compat.py` to ensure that it correctly handles or rejects invalid/malformed inputs with a clear error message or behavior, without altering the correct behavior for valid streams.

# Requirements
1. Modify `writable()` in `src/click/_compat.py` to validate the input stream properly.
2. Ensure that if a stream does not support writing and raises unexpected non-standard errors or has malformed methods, it is handled gracefully or rejected with a appropriate exception where required, while maintaining full compatibility with all standard file and stream objects.
3. Do not break any existing tests or valid streaming behavior.
