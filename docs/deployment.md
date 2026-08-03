# Deployment and security checklist

## Local Docker demo

Docker Compose starts MySQL, Redis 8, Milvus Standalone (with etcd and MinIO), FastAPI, and
Streamlit. Database ports are bound to `127.0.0.1`, so they are not exposed on external network
interfaces. Allocate at least 8 GB to Docker Desktop for the Milvus demo.

```powershell
docker compose up --build --detach
python scripts\smoke_resolveflow.py --external
docker compose ps
```

The first start downloads BGE-M3 into the persistent `bge_model_cache` volume. Application health
remains in `starting` state until the model is loaded and the Milvus collection has been indexed.

Run the deterministic duplicate-charge scenario after the stack is healthy. It verifies the
structured interrupt, Redis resume state, MySQL audit rows, refund idempotency, and the Milvus
evidence entity without spending model tokens:

```powershell
docker compose exec agent_service python scripts/validate_refund_demo.py
```

The browser-level scenario creates an incomplete refund in the customer view, asks ResolveFlow to
list that customer's MySQL orders, selects one by ordinal, and then approves it in a separate
reviewer workspace. It also verifies that no reviewer action is rendered as a customer message and
checks the grounded citation after resume. The standalone order lookup scenario verifies the same
customer-scoped data boundary:

```powershell
python scripts/e2e_ui_tests.py refund_approval
python scripts/e2e_ui_tests.py order_lookup
```

The opt-in online check makes exactly two DeepSeek calls:

```powershell
python scripts/validate_deepseek_e2e.py --confirm-api-cost
```

## MySQL schema migrations

The FastAPI lifespan runs `alembic upgrade head` before seeding reference data. A pre-Alembic
database is adopted only when all eight expected business tables exist; a partial unmanaged schema
fails closed. Existing rows are preserved when the initial schema is stamped at revision
`20260730_0001`.

```powershell
docker compose exec agent_service alembic current
docker compose exec agent_service alembic history
```

Run downgrades only against a disposable or restored database. MySQL DDL is non-transactional, so
backup and restore remain the production rollback strategy.

## Authenticated deployment

Production mode fails closed when `AUTH_SECRET` is missing. Store secrets only in the deployment
platform's secret manager or an ignored local `.env` file:

```dotenv
MODE=production
AUTH_SECRET=generate-a-long-random-value
DEEPSEEK_API_KEY=your-provider-key
DEFAULT_MODEL=deepseek-v4-flash
USE_FAKE_MODEL=false
```

The FastAPI endpoints require `Authorization: Bearer <AUTH_SECRET>`. The public `/health` endpoint
remains unauthenticated for container health probes, and Docker Compose passes the same token to
Streamlit so the frontend can call the protected backend.

Before exposing the demo publicly:

- terminate TLS at a reverse proxy or managed platform;
- expose only Streamlit and, when required, the authenticated API port;
- keep MySQL, Redis, Milvus, MinIO, etcd, and provider keys off public interfaces;
- rotate `AUTH_SECRET` and provider keys after any suspected disclosure;
- configure request limits, timeouts, logs, backups, and an explicit data-retention policy;
- use sandbox payment APIs before demonstrating real financial actions; the included refund action
  writes an auditable local MySQL record but does not contact a payment provider.

The current Compose setup is a secure local/demo baseline, not a multi-tenant production platform.
