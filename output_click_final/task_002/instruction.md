Ensure that `get_best_encoding` enforces type checking on the resolved stream encoding.

When resolving the stream encoding, if the retrieved encoding value is not a string (`str`), `get_best_encoding` must raise a `TypeError` with a message formatted as `Expected string for encoding, got <type_name>` (where `<type_name>` is the type name of the invalid encoding object, such as `int` or `bytes`).

Streams with valid string encodings or `None` as the `encoding` attribute should continue to behave as expected.
