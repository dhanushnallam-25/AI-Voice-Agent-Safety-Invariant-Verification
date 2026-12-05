# syntax=docker/dockerfile:1
# For reproducible builds, pin the base image by digest in the release pipeline.
ARG PYTHON_IMAGE=python:3.12.10-slim-bookworm

FROM ${PYTHON_IMAGE} AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
RUN python -m venv /opt/venv
COPY requirements.lock ./
RUN /opt/venv/bin/pip install --require-hashes -r requirements.lock

FROM builder AS test
COPY requirements-dev.lock ./
RUN /opt/venv/bin/pip install --require-hashes -r requirements-dev.lock
COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests
COPY policies ./policies
RUN PYTHONHASHSEED=0 /opt/venv/bin/python -m pytest -p no:cacheprovider && touch /build/.tests-passed

FROM ${PYTHON_IMAGE} AS runtime
ENV PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TZ=UTC \
    PATH=/opt/venv/bin:$PATH
RUN useradd --system --uid 10001 --no-create-home app
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
# Depending on this file makes a failing test stage fail the image build.
COPY --from=test /build/.tests-passed ./
COPY src ./src
COPY policies ./policies
USER app
CMD ["python", "-m", "src"]
