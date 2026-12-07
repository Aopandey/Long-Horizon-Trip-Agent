# Common tasks. Each target is one command; see README.md.
PY ?= python3
VENV ?= .venv
BIN := $(VENV)/bin
CONFIG ?= configs/example.yaml

.PHONY: setup test lint data offline pipeline report demo docker-build docker-offline up

setup:            ## create the virtual environment and install the package
	$(PY) -m venv $(VENV) && $(BIN)/pip install -e ".[dev,supabase]"

test:             ## unit tests (no model needed)
	$(BIN)/pytest -m "not ollama" -q

lint:             ## style and lint checks, as in CI
	$(BIN)/ruff check trip_agent tests && $(BIN)/ruff format --check trip_agent tests

data:             ## rebuild the synthetic dataset and validate it
	$(BIN)/python scripts/generate_synthetic_data.py && $(BIN)/trip-agent validate data/

offline:          ## whole pipeline end to end with no model server (reference replay)
	$(BIN)/trip-agent pipeline configs/ci-reference.yaml

pipeline:         ## whole pipeline for CONFIG (needs Ollama; Supabase if the config uses it)
	$(BIN)/trip-agent pipeline $(CONFIG)

report:           ## summary tables for CONFIG from stored runs
	$(BIN)/trip-agent report $(CONFIG)

demo:             ## rebuild demo/index.html from the runs in demo/trips.yaml (reads Supabase)
	$(BIN)/python scripts/build_demo.py

docker-build:     ## build the isolated runtime image
	docker build -t trip-agent .

docker-offline: docker-build  ## offline pipeline inside the container
	docker run --rm trip-agent pipeline configs/ci-reference.yaml

up:               ## model server + model download + pipeline, all in containers
	docker compose up agent
