# Deployment guide

## Recommended use

Deploy this project first as a historical research runner or paper-trading service on an isolated Linux host. The release workflow publishes a versioned GHCR image:

```text
ghcr.io/devansh1012007/btc-trading-agents:<version>
```

The existing `docker-compose.yml` defaults to historical mode and paper environment. Preserve those defaults for automated and unattended deployments.

## Paper deployment checklist

- Use a dedicated host or isolated VM.
- Pin a released image tag; do not deploy `latest` for reproducible experiments.
- Mount market data, model artifacts, logs, registry state, and emergency-stop controls on persistent storage.
- Keep exchange credentials absent for offline/historical runs; use exchange sandbox credentials for paper integrations when needed.
- Verify the kill switch, persisted circuit breakers, position limits, and restart behavior.
- Set memory/CPU limits and rotate logs.
- Record the config, dataset hash, model version, and source commit for each run.

## Live trading boundary

The repository has a live execution mode, but release automation does not deploy it or enable it. Do not set live execution variables or provide real exchange credentials as part of a generic deployment. Live use requires a separate operator decision, exchange-specific validation, monitoring, loss limits, and an emergency response procedure.

## Rollback

Pin the prior image tag and configuration. Stop the running container before restoring its registry/database state. Verify the emergency-stop control is active before restarting a paper or live process.

## CI readiness

A live CI run on 2026-12-09 reported type-check and Ruff failures. The reported Mypy findings include missing annotations and untyped return values in state/reporting modules; Ruff reports import-order and unused-import issues across tests. These checks must be resolved and a fresh CI run must pass before creating a release tag. Do not weaken or bypass the checks solely to obtain a green badge.
