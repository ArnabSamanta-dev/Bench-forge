# syntax=docker/dockerfile:1
FROM click-base:8.5.0

WORKDIR /repo

# Copy the repository snapshot at the pinned base commit
COPY repo/ /repo/

# Install editable package using BuildKit pip cache
RUN --mount=type=cache,target=/root/.cache/pip \
    if [ -f pyproject.toml ] || [ -f setup.py ]; then pip install --no-deps -e .; fi
