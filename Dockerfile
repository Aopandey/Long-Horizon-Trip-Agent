# Isolated runtime for the agent: Python 3.12, the package and its data, nothing from the host.
# Build: docker build -t trip-agent .
# Offline check (no model, no keys): docker run --rm trip-agent pipeline configs/ci-reference.yaml
# With a model server and Supabase: see docker-compose.yml.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, so code edits do not reinstall them.
COPY pyproject.toml README.md ./
COPY trip_agent ./trip_agent
RUN pip install ".[supabase]"

COPY configs ./configs
COPY data ./data
COPY examples ./examples

# Run as an unprivileged user; results go to runs_local/ and reports/ (mount them to keep them).
RUN useradd --create-home agent && mkdir -p runs_local reports && chown -R agent /app
USER agent

ENTRYPOINT ["trip-agent"]
CMD ["--help"]
