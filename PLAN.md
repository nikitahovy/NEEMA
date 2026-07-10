# PLAN.md — Face Identification Pipeline

A pipeline that ingests a face image, converts it to an embedding, and resolves it against a gallery of **enrolled, consented reference identities** ("digital twins"). Output is either a matched identity + confidence, or `unknown`.

## Scope & guardrails (non-negotiable, build these in from Phase 0)

- **Closed gallery only.** The system identifies faces *only* against an operator-controlled enrollment set. No scraping, no open-world lookup, no "identify this stranger."
- **Consent manifest.** Every enrolled identity must have a consent record (who, when, purpose, expiry). Enrollment fails without it.
- **Deletion / revocation.** A subject can be fully purged (images, embeddings, index entries, logs) via one command.
- **Audit log.** Every match query is logged (timestamp, query hash, result, operator) — append-only.
- **Legitimate deployments** for this design: device/app authentication, organizing your own photo library, access control for a consented population, or research on a licensed dataset. It is not built to de-anonymize people who haven't opted in, and doing so may be illegal (BIPA, GDPR, state biometric laws).

---

## Tech stack

| Concern | Choice | Notes |
|---|---|---|
| Detection + alignment | **NVIDIA NIM for Object Detection / FaceDetect (TAO)** _or_ InsightFace `RetinaFace` | See "Detection backend" below. NIM = TRT-optimized, self-hostable on your GPU nodes |
| Embedding (identity) | InsightFace `ArcFace` (r100), 512-d, ONNX | **NVIDIA has no drop-in recognition-embedding NIM** — keep ArcFace or train one with TAO metric-learning |
| Similarity | Cosine (normalized dot product) | |
| ANN index | FAISS (`IndexFlatIP` small, `HNSW` large) | pgvector on Supabase as the hosted alt |
| Metadata store | SQLite (local) / Postgres (Supabase) | identities, consent, audit |
| Serving | FastAPI + Uvicorn | |
| CLI | Typer | enroll / match / purge / evaluate |
| Config | Pydantic Settings + `config.yaml` | |
| Tests | pytest | |

Pick one of FAISS **or** pgvector per deployment, not both. Local/offline → FAISS + SQLite. Hosted → pgvector + Postgres.

### Detection backend: NVIDIA NIM vs InsightFace

Two ways to run Phase 1 (detection + landmarks). Make `detect.py` a thin interface with two swappable implementations so you can benchmark both.

| | NVIDIA NIM detection | InsightFace RetinaFace |
|---|---|---|
| Deploy | Hosted API (`build.nvidia.com`, OpenAI-style, `nvapi-` key) **or** self-hosted NIM Docker container on your NVIDIA GPU | pip install, runs in-process |
| Speed on your hardware | TensorRT-optimized; strong on a dedicated GPU node | Good with CUDA, no container overhead |
| Output | Bounding boxes + confidence (FaceDetect adds nothing about identity/attributes by design) | Boxes **+ 5-pt landmarks** needed for alignment |
| Best when | You want detection running as a managed microservice on a GPU node in the homelab | You want zero infra and landmarks in one call |

**Gotcha:** NVIDIA's TAO "FaceNet"/FaceDetect gives you *detection only* — bounding boxes, no embeddings and no landmarks. If you route detection through NIM, you still need landmarks for alignment (add a landmark step) and you still need ArcFace for the identity vector. Detection ≠ recognition; NVIDIA covers the first, not the second.

**Homelab fit:** the clean architecture is a self-hosted detection NIM container pinned to one GPU node, with `embed.py` + FAISS running local. That keeps the whole recognition path on hardware you control (better for the consent posture too — reference biometrics never leave your network). If you'd rather not stand up a container yet, start with the hosted NIM endpoint or just InsightFace, and swap later behind the same interface.

---

## Repo structure

```
face-id/
  pyproject.toml
  config.yaml
  README.md
  .gitignore              # data/enrolled/, *.onnx, *.db must be ignored
  src/faceid/
    config.py             # settings, thresholds, paths
    detect.py             # detect + align -> canonical 112x112 crop
    embed.py              # crop -> 512-d L2-normalized vector
    gallery.py            # enroll / list / purge identities + consent
    index.py              # FAISS or pgvector wrapper (build, add, search)
    match.py              # query embedding -> identity + score + decision
    pipeline.py           # image path -> end-to-end result
    audit.py              # append-only query log
    api.py                # FastAPI routes
    cli.py                # Typer commands
  tests/
    test_detect.py test_embed.py test_gallery.py test_match.py
  scripts/
    calibrate_threshold.py
    evaluate.py
  data/
    enrolled/             # consented reference images (gitignored)
    models/               # downloaded model packs
```

---

## Data model

**identities**: `id`, `name`, `created_at`, `consent_ref` (FK), `active`
**consent**: `id`, `subject_ref`, `purpose`, `granted_at`, `expires_at`, `source`
**embeddings**: `id`, `identity_id`, `vector` (512 f32), `source_image_hash`, `created_at`
**audit**: `id`, `ts`, `operator`, `query_image_hash`, `matched_identity`, `score`, `decision`

---

## Phased build

### Phase 0 — Scaffolding
- Init `pyproject.toml`, dependencies, `config.py`, `.gitignore`.
- Download `buffalo_l` model pack into `data/models/`.
- Stand up DB schema (identities, consent, embeddings, audit).
- **Accept:** `faceid --help` runs; `pytest` collects; model loads without error.

### Phase 1 — Detection + alignment (`detect.py`)
- Define a `Detector` protocol (`detect(image) -> list[Face]` where `Face` has box, confidence, landmarks).
- Implement two backends behind it: `NimDetector` (NVIDIA NIM — hosted `nvapi-` endpoint or self-hosted container URL) and `InsightFaceDetector` (RetinaFace). Backend chosen by config.
- If NIM detection returns boxes only, run a lightweight landmark step to produce the 5 points needed for alignment. Align + crop to canonical 112×112.
- Handle: 0 faces (raise/return empty), N faces (return all, caller decides).
- **Accept:** both backends, given the same test image, return an aligned 112×112 crop; no-face image returns empty cleanly; swapping the backend needs only a config change.

### Phase 2 — Embedding (`embed.py`)
- Crop → ArcFace → 512-d vector, L2-normalized.
- Batch support (list of crops → matrix).
- **Accept:** same face across two images has cosine sim high (> ~0.5); two different faces low. Assert normalization (‖v‖ ≈ 1).

### Phase 3 — Gallery + index (`gallery.py`, `index.py`)
- `enroll(name, image_paths, consent)`: detect → embed → store embeddings + consent. **Refuse if no consent record.**
- Build FAISS `IndexFlatIP` (or upsert pgvector rows). Persist index to disk / DB.
- `purge(identity)`: remove embeddings, index entries, source images, and flag audit.
- **Accept:** enroll 3 identities × 3 images; index size matches; purge removes all traces (verify by re-query returning `unknown`).

### Phase 4 — Matching (`match.py`)
- Query image → embedding → top-k ANN search → best score.
- Decision rule: `identity` if `best_score >= threshold` else `unknown`. Return top-k for transparency.
- **Accept:** enrolled subject resolves to correct identity; a non-enrolled face returns `unknown`.

### Phase 5 — Serving (`api.py`, `cli.py`)
- CLI: `enroll`, `match`, `list`, `purge`, `evaluate`.
- API: `POST /enroll`, `POST /match` (multipart image), `DELETE /identity/{id}`. Every `/match` writes an audit row.
- **Accept:** end-to-end `curl` match returns JSON `{identity, score, decision, topk}`; audit row appears.

### Phase 6 — Threshold calibration + evaluation (`scripts/`)
- On a labeled val split, sweep threshold; compute **TAR@FAR** (target e.g. FAR ≤ 0.1%) and **rank-1 accuracy**.
- Write chosen threshold back to `config.yaml`.
- **Accept:** `evaluate.py` prints ROC points, rank-1 acc, and the FAR-constrained operating threshold.

### Phase 7 — Hardening
- Enforce consent expiry (expired identities auto-deactivate).
- Right-to-be-forgotten command verified end-to-end.
- Rate-limit `/match`; hash-only logging (never store raw query images by default).
- **Accept:** expired identity returns `unknown`; purge is provably complete; logs contain no raw biometrics.

---

## Key decisions to lock early
- **Embedding model** fixed at build time; changing it invalidates the whole gallery (re-enroll required). Version it in config.
- **Threshold is a policy dial**, not a constant — calibrate per deployment against a real FAR target.
- **Small gallery (<10k):** `IndexFlatIP` (exact) is fine and simplest. Go HNSW/IVF only when latency demands it.
- **NVIDIA covers detection, not recognition.** Use NIM/TAO for the detection stage if you want it on a GPU node; the identity embedding stays ArcFace (or a TAO-trained metric model). Don't grab TAO "FaceNet" expecting vectors — it's a detector.
- **Keep raw biometrics on your own network.** Self-hosted NIM container over hosted API whenever the reference set is real people's faces.

## First instruction to Claude Code
> Implement Phase 0 and Phase 1 only. Set up the repo per the structure above, wire config + DB schema including the consent and audit tables, and build `detect.py` as a `Detector` protocol with two backends: `InsightFaceDetector` (RetinaFace, default) and `NimDetector` (NVIDIA NIM, backend + endpoint + API key read from config/env). Include the landmark step so both backends produce aligned 112×112 crops. Write tests for both. Stop after Phase 1 acceptance passes so I can review before embedding.
