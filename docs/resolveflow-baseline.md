# ResolveFlow Agent baseline

## Upstream

- Repository: `JoshuaC215/agent-service-toolkit`
- Commit: `082425dbe927eb593591ff273098acae16cdaffc`
- Commit date: 2026-07-26
- Development branch: `feat/resolveflow-baseline`
- Upstream remote: `upstream`

## Environment

- Python: 3.12.13
- uv: 0.11.33, installed under the project-local `.tooling` directory
- Dependencies: installed from the committed `uv.lock` with `uv sync --frozen`
- Docker CLI: 29.6.2
- Docker Compose: 5.3.1
- Docker engine: 29.6.2 running with WSL 2
- Container baseline: PostgreSQL, FastAPI, and Streamlit all healthy

## Verification

The deterministic core, client, and agent loading tests passed:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\core tests\client -q
# 41 passed

.\.venv\Scripts\python.exe -m pytest tests\agents -q
# 19 passed
```

The complete upstream suite did not finish within the 120-second command budget. Service,
voice, smoke, and Docker integration suites therefore remain outside this baseline claim.

## Known warnings

- `langgraph-supervisor` still calls the deprecated `langgraph.prebuilt.create_react_agent` API.
- The upstream research assistant imports integrations from the sunsetted
  `langchain-community` package.
- Pytest cannot create `.pytest_cache` in the current managed workspace, which does not affect
  test results.
