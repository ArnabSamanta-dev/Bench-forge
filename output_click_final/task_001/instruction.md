Add a public helper function `get_canonical_encoding` in `click._compat` adjacent to `is_ascii_encoding` and refactor `is_ascii_encoding` to compose with it.

### Required Behavior
- Function signature: `get_canonical_encoding(encoding: str) -> str | None`
- Look up the Python codec for `encoding` using standard codec lookup mechanisms.
- Return the normalized canonical codec name (for example, return `"ascii"` for `"US-ASCII"` or `"utf-8"` for `"UTF8"`).
- If `encoding` is invalid or lookup fails with a `LookupError`, return `None`.
- Refactor `is_ascii_encoding(encoding: str) -> bool` to utilize `get_canonical_encoding(encoding)` to determine if the canonical encoding name is `"ascii"`.
