"""Live Phase 7 parity check against Supabase: query-time consent expiry + PII-free RTBF.

    uv run python scripts/phase7_live_check.py

Enrolls a temp identity, then proves (against real Postgres): it matches while consent is valid,
returns unknown once consent has expired (checked at query time), reconcile deactivates it, and
purge leaves zero embeddings AND zero consent PII, with a PII-free audit row remaining. Cleans up.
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
from faceid.db import connect  # noqa: E402
from faceid.detect import InsightFaceDetector, align_face  # noqa: E402
from faceid.gallery import Gallery  # noqa: E402
from faceid.match import Matcher  # noqa: E402
from faceid.store import PostgresStore  # noqa: E402

NOW = datetime.now(tz=timezone.utc)
SUBJECT = "phase7-subject-CHECK"


def _img(tmp: Path) -> str:
    img = get_image("t1")
    det = InsightFaceDetector(get_settings())
    f = sorted(det.detect(img), key=lambda f: f.box[0])[0]
    h, w = img.shape[:2]
    x1, y1, x2, y2 = f.box
    pw, ph = (x2 - x1) * 0.6, (y2 - y1) * 0.6
    sub = img[max(0, int(y1 - ph)):min(h, int(y2 + ph)), max(0, int(x1 - pw)):min(w, int(x2 + pw))]
    p = tmp / "p7.jpg"
    cv2.imwrite(str(p), sub)
    return str(p)


def _consent_rows() -> int:
    with connect() as c, c.cursor() as cur:
        cur.execute("select count(*) from consent where subject_ref = %s", (SUBJECT,))
        return int(cur.fetchone()[0])


def main() -> int:
    s = get_settings()
    store = PostgresStore(s)
    gallery = Gallery(store=store, settings=s)
    tmp = Path("/private/tmp/faceid_p7"); tmp.mkdir(exist_ok=True)
    img = _img(tmp)

    consent = Consent(SUBJECT, "parity-check", granted_at=NOW,
                      expires_at=NOW + timedelta(days=1), source="check")
    iid = gallery.enroll("SMOKE_p7", [img], consent=consent, operator="check", now=NOW)
    print(f"enrolled id={iid}, consent rows={_consent_rows()}")

    matcher = Matcher(store=store, settings=s)
    now_valid, now_expired = NOW, NOW + timedelta(days=2)

    r1 = matcher.identify(img, now=now_valid)
    print(f"while valid   -> {r1.decision} (id={r1.identity_id})")
    r2 = matcher.identify(img, now=now_expired)
    print(f"after expiry  -> {r2.decision} (id={r2.identity_id})   [expected unknown]")

    deact = gallery.reconcile(now=now_expired, operator="check")
    print(f"reconcile deactivated: {deact}")

    removed = gallery.purge(iid, operator="check")
    with connect() as c, c.cursor() as cur:
        cur.execute("select count(*) from embeddings where identity_id = %s", (iid,))
        emb = int(cur.fetchone()[0])
        cur.execute("select count(*) from identities where id = %s", (iid,))
        idn = int(cur.fetchone()[0])
        cur.execute("select action, detail, matched_identity from audit where detail like %s "
                    "and action='purge' order by ts desc limit 1", (f"%identity={iid}%",))
        prow = cur.fetchone()
    print(f"purge: removed={removed}  embeddings_left={emb}  identity_left={idn}  "
          f"consent_left={_consent_rows()}")
    print(f"purge audit row: {prow}   (PII-free: {'SMOKE_p7' not in str(prow)})")

    ok = (r1.decision == "identity" and r2.decision == "unknown" and deact == [iid]
          and emb == 0 and idn == 0 and _consent_rows() == 0 and prow is not None
          and "SMOKE_p7" not in str(prow))
    print("\nPARITY OK" if ok else "\nPARITY FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
