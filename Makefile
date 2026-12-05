PYTHON ?= python
IMAGE ?= yubi-voice-safety:0.1.0

.PHONY: install lock build test lint typecheck check benchmark run simulate serve clean

install:
	$(PYTHON) -m pip install --require-hashes -r requirements-dev.lock
	$(PYTHON) -m pip install --no-deps -e .

lock:
	uv pip compile pyproject.toml --universal --python-version 3.12 --generate-hashes -o requirements.lock
	uv pip compile pyproject.toml --universal --python-version 3.12 --generate-hashes --extra dev -o requirements-dev.lock

build:
	docker build -t $(IMAGE) .

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

typecheck:
	$(PYTHON) -m mypy

check: lint typecheck test

benchmark:
	$(PYTHON) -m src.reporting.benchmark

run:
	$(PYTHON) -m src

# Red-team suite: compliant and adversarial traffic; exits 1 on any HARD bypass.
simulate:
	$(PYTHON) -m src.simulator

HOST ?= 127.0.0.1
PORT ?= 8000
serve:
	$(PYTHON) -m uvicorn --factory src.api.app:create_app --host $(HOST) --port $(PORT)

clean:
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for n in ('__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache', '.hypothesis') for p in pathlib.Path('.').rglob(n) if '.venv' not in p.parts]"
