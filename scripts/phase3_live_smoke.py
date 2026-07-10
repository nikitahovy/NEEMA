"""Live Phase 3 smoke test against Supabase. Enrolls, searches (FAISS + pgvector), purges, verifies.

    uv run python scripts/phase3_live_smoke.py

Creates temp identities, then purges them — leaves the DB as it found it.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402
from insightface.data import get_image  # noqa: E402

from faceid.config import get_settings  # noqa: E402
from faceid.consent import Consent  # noqa: E402
from faceid.detect import InsightFaceDetector, align_face  # noqa: E402
from faceid.embed import Embedder  # noqa: E402
from faceid.gallery import Gallery  # noqa: E402
from faceid.index import FaissIndex, PgvectorIndex  # noqa: E402
from faceid.store import PostgresStore  # noqa: E402

NOW = datetime.now(tz=timezone.utc)


def _make_images(tmp: Path) -> dict[int, list[str]]:
    img = get_image("t1")
    det = InsightFaceDetector(get_settings())
    faces = sorted(det.detect(img), key=lambda f: f.box[0])
    h, w = img.shape[:2]
    people = {}
    for k in range(2):
        x1, y1, x2, y2 = faces[k].box
        pw, ph = (x2 - x1) * 0.6, (y2 - y1) * 0.6
        sub = img[max(0, int(y1 - ph)):min(h, int(y2 + ph)),
                  max(0, int(x1 - pw)):min(w, int(x2 + pw))]
        pa, pb = tmp / f"sm{k}_a.jpg", tmp / f"sm{k}_b.jpg"
        cv2.imwrite(str(pa), sub)
        cv2.imwrite(str(pb), cv2.convertScaleAbs(sub, alpha=1.05, beta=12))
        people[k] = [str(pa), str(pb)]
    return people


def main() -> int:
    s = get_settings()
    store = PostgresStore(s)
    gallery = Gallery(store=store, settings=s)
    embedder = Embedder(s)
    det = InsightFaceDetector(s)

    tmp = Path("/private/tmp/faceid_smoke")
    tmp.mkdir(exist_ok=True)
    imgs = _make_images(tmp)
    consent = Consent("smoke-subject", "smoke-test", granted_at=NOW,
                      expires_at=NOW + timedelta(days=1), source="smoke")

    ids = {}
    try:
        for k in range(2):
            ids[k] = gallery.enroll(f"SMOKE_person{k}", imgs[k],
                                    consent=Consent(f"smoke-{k}", "smoke-test", NOW,
                                                    NOW + timedelta(days=1), "smoke"),
                                    operator="smoke", now=NOW)
        print("enrolled ids:", ids)

        # query = person0 image
        im = cv2.imread(imgs[0][0])
        f = max(det.detect(im), key=lambda f: (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]))
        q = embedder.embed(align_face(im, f, 112))

        faiss_idx = FaissIndex.build_from_store(store)
        top = faiss_idx.search(q, k=3, query_version=embedder.version())
        print("FAISS top:", top, "-> match id0?", top and top[0][0] == ids[0])

        pg_idx = PgvectorIndex(store, s)
        pgtop = pg_idx.search(q, k=3, query_version=embedder.version())
        print("pgvector top:", pgtop, "-> match id0?", pgtop and pgtop[0][0] == ids[0])

        # purge id0, confirm erasure
        gallery.purge(ids[0], operator="smoke")
        after = FaissIndex.build_from_store(store).search(q, k=5, query_version=embedder.version())
        print("after purge, id0 present?", any(i == ids[0] for i, _ in after))
        gone = all(i.id != ids[0] for i in gallery.list_identities(now=NOW))
        print("id0 absent from listing?", gone)
    finally:
        # cleanup: purge anything we created
        for k, iid in ids.items():
            try:
                store.purge_identity(iid)
            except Exception:
                pass
    print("remaining SMOKE identities:",
          [i.name for i in gallery.list_identities(now=NOW) if i.name.startswith("SMOKE_")])
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
