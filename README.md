# faceid — Consent-Gated Face Identification Pipeline

Ingest a face image → embedding → resolve against a **closed gallery of enrolled, consented
reference identities**. Output: matched identity + confidence, or `unknown`.

> **Guardrails (non-negotiable):** closed gallery only, consent record required per identity,
> full deletion/revocation, append-only audit log. Not built to de-anonymize people who haven't
> opted in — doing so may be illegal (BIPA, GDPR, state biometric laws). See `PLAN.md`.

## Status
**Phases 0-7 complete.** Scaffolding, detection+alignment, embedding, consent-gated gallery + index
(FAISS default / pgvector), matching, serving (Typer CLI + FastAPI), evaluation, and hardening. The
operating threshold (0.2781) is calibrated on LFW at 0.1% FAR (TAR 98.0%, rank-1 97.7%) — see
`eval_report.md`.

### Runtime guarantees (Phase 7)
- **Consent expiry is enforced at query time** in the resolve path (`Matcher.identify`) across both
  stores — an expired identity returns `unknown` and shows `expired` in `list`, even before any
  sweep. `faceid reconcile` deactivates all expired identities in one audited pass.
- **Right-to-be-forgotten** removes embeddings, index entries, and consent PII; the purge audit row
  is id+action+timestamp only (no name, no biometric). Verified live against Supabase.
- **Hash-only logging** is structural: `faceid/log.py`'s redaction filter blocks any ndarray/bytes
  from reaching a log line.
- **Rate limiting** is pluggable (`faceid/ratelimit.py`): in-memory dev default, Redis for prod,
  keyed by principal (API key/operator) not just IP.

## CLI
```bash
uv run faceid enroll --name "Alice" --consent alice-subject-ref path/to/a.jpg path/to/b.jpg
uv run faceid match path/to/query.jpg --k 5      # prints decision / id / score / top-k
uv run faceid list                               # identities + consent status
uv run faceid purge 3 --yes                       # right-to-be-forgotten
```

## HTTP API
```bash
uv run uvicorn faceid.api:app --port 8000         # docs at http://127.0.0.1:8000/docs
# enroll (multipart): images[] + name + consent_ref (empty consent -> 4xx)
curl -X POST localhost:8000/enroll -F name=Alice -F consent_ref=alice-ref -F images=@a.jpg
curl -X POST localhost:8000/match  -F image=@query.jpg    # -> {decision, identity_id, score, candidates, query_image_hash}
curl localhost:8000/identities
curl -X DELETE localhost:8000/identity/3
```
`/match` is rate-limited (in-memory fixed window; see the `TODO(prod)` in `api.py`). Uploads are
processed transiently and never persisted — only the SHA-256 query hash is logged.

## Stack
- Detection: InsightFace RetinaFace/SCRFD (default, offline) **or** NVIDIA NIM (self-hosted
  FaceDetect container — build.nvidia.com's hosted catalog has no face-detect endpoint)
- Embedding (later): InsightFace ArcFace r100, 512-d — bundled in the `buffalo_l` pack
- Storage: **Supabase** (Postgres + pgvector) — no local DB footprint
- CLI: Typer · Config: Pydantic Settings + `config.yaml` · Tests: pytest

## Setup
```bash
uv sync --extra dev                 # creates .venv (Python 3.12), installs deps
cp .env.example .env                # then fill in Supabase + NVIDIA credentials
uv run python scripts/db_init.py    # create pgvector extension + tables in Supabase
uv run faceid --help
uv run pytest -q
```

## Detection backend swap
Set `FACEID_DETECTOR_BACKEND=insightface` or `=nim` (env overrides `config.yaml`). No code change.
```bash
uv run python scripts/detect_demo.py path/to/face.jpg
```
