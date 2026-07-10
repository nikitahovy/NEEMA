"""Phase 6 — evaluation + threshold hardening on a LARGE impostor set.

Phase 4 calibrated on the LFW *test* slice (~497 impostor pairs) which only resolves FAR ~0.2%.
This uses the identity-labeled LFW `people` set (funneled, full 250x250): each unique face is
embedded once, then many genuine (same-person) and impostor (different-person) pairs are formed
from the embedding matrix. That yields millions of impostor comparisons — enough to resolve the
0.1% FAR target (and often 0.01%).

Reports: TAR@FAR at 1% / 0.1% / 0.01% (only those the impostor set can resolve), rank-1 accuracy,
genuine vs impostor score distributions (+ ASCII histogram), and the operating threshold at 0.1%
FAR. Writes the threshold to config.yaml ONLY if 0.1% is resolvable; otherwise it FAILS LOUDLY and
leaves the Phase 4 value in place. Saves eval_report.md. Reclaims the LFW download afterward.

    uv run python -u scripts/evaluate.py --min-faces 12 --max-images 2500

Dataset/protocol is printed and saved so the number is reproducible.
"""

from __future__ import annotations

import argparse
import itertools
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from faceid.config import REPO_ROOT, get_settings  # noqa: E402
from faceid.detect import InsightFaceDetector, align_face  # noqa: E402
from faceid.embed import Embedder  # noqa: E402

TARGET_FARS = [0.01, 0.001, 0.0001]  # 1%, 0.1%, 0.01%
WRITE_TARGET_FAR = 0.001             # operating point we write to config


def die(msg: str) -> None:
    print(f"EVALUATION FAILED: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(2)


def embed_people(images: np.ndarray, det, emb, size: int):
    """Embed each LFW image once. Returns (matrix (M,512), keep-mask)."""
    vecs, keep = [], []
    n = len(images)
    for i, arr in enumerate(images):
        img = cv2.cvtColor((arr * 255).astype("uint8"), cv2.COLOR_RGB2BGR)
        faces = det.detect(img)
        if faces:
            f = max(faces, key=lambda f: (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]))
            vecs.append(emb.embed(align_face(img, f, size)))
            keep.append(True)
        else:
            keep.append(False)
        if (i + 1) % 200 == 0:
            print(f"  embedded {i + 1}/{n} (detected {len(vecs)})", flush=True)
    return np.vstack(vecs).astype(np.float32), np.array(keep)


def genuine_impostor(E: np.ndarray, labels: np.ndarray, rng, max_impostor: int):
    """Cosine sims for all genuine pairs and a large sample of impostor pairs."""
    genuine = []
    by_label: dict[int, list[int]] = {}
    for idx, lab in enumerate(labels):
        by_label.setdefault(int(lab), []).append(idx)
    for idxs in by_label.values():
        for a, b in itertools.combinations(idxs, 2):
            genuine.append(float(E[a] @ E[b]))

    # Impostor: sample random cross-label index pairs.
    m = len(labels)
    impostor = []
    tries = 0
    seen = set()
    while len(impostor) < max_impostor and tries < max_impostor * 3:
        i, j = int(rng.integers(m)), int(rng.integers(m))
        tries += 1
        if i == j or labels[i] == labels[j]:
            continue
        key = (i, j) if i < j else (j, i)
        if key in seen:
            continue
        seen.add(key)
        impostor.append(float(E[i] @ E[j]))
    return np.array(genuine), np.array(impostor)


def rank1(E: np.ndarray, labels: np.ndarray) -> float | None:
    """Gallery = first image per identity; probes = the rest; nearest-neighbour identity match."""
    by_label: dict[int, list[int]] = {}
    for idx, lab in enumerate(labels):
        by_label.setdefault(int(lab), []).append(idx)
    gal_idx, gal_lab, probe = [], [], []
    for lab, idxs in by_label.items():
        gal_idx.append(idxs[0]); gal_lab.append(lab)
        for p in idxs[1:]:
            probe.append((lab, p))
    if not probe or len(gal_idx) < 2:
        return None
    G = E[gal_idx]              # (P, 512)
    gal_lab = np.array(gal_lab)
    correct = 0
    for true_lab, p in probe:
        sims = G @ E[p]
        if gal_lab[int(np.argmax(sims))] == true_lab:
            correct += 1
    return correct / len(probe)


def tar_at_far(genuine: np.ndarray, impostor: np.ndarray, target_far: float):
    """Return (threshold, tar, achieved_far) for the smallest threshold with FAR<=target, or None
    if the impostor set is too small to resolve target_far."""
    n = len(impostor)
    if n < 1.0 / target_far:
        return None
    k = int(np.floor(target_far * n))          # allowed false accepts
    imp_sorted = np.sort(impostor)[::-1]
    # threshold just above the (k)-th highest impostor -> exactly k impostors accepted
    thr = float(imp_sorted[k]) + 1e-6 if k < n else float(imp_sorted[-1])
    far = float(np.mean(impostor >= thr))
    tar = float(np.mean(genuine >= thr))
    return thr, tar, far


def ascii_hist(genuine: np.ndarray, impostor: np.ndarray, width: int = 50) -> str:
    bins = np.linspace(-0.2, 1.0, 25)
    gh, _ = np.histogram(genuine, bins=bins)
    ih, _ = np.histogram(impostor, bins=bins)
    mx = max(gh.max(), ih.max(), 1)
    lines = ["  bin      impostor(I) / genuine(G)"]
    for b in range(len(bins) - 1):
        gi = int(gh[b] / mx * width)
        ii = int(ih[b] / mx * width)
        lines.append(f"  {bins[b]:+.2f}  I{'#' * ii}")
        lines.append(f"         G{'*' * gi}")
    return "\n".join(lines)


def write_threshold(value: float) -> None:
    cfg = REPO_ROOT / "config.yaml"
    text = cfg.read_text()
    new, n = re.subn(r"(?m)^(\s*threshold:\s*)([0-9.]+)(.*)$",
                     lambda m: f"{m.group(1)}{value:.4f}{m.group(3)}", text, count=1)
    if n != 1:
        die(f"could not locate 'threshold:' in {cfg}")
    cfg.write_text(new)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-faces", type=int, default=12, help="LFW min faces per person")
    ap.add_argument("--max-images", type=int, default=2500, help="cap embedded images (compute)")
    ap.add_argument("--max-impostor", type=int, default=2_000_000, help="impostor pairs to sample")
    ap.add_argument("--keep-data", action="store_true", help="do not delete data/lfw afterwards")
    ap.add_argument("--dry-run", action="store_true", help="never write config.yaml")
    args = ap.parse_args()

    try:
        from sklearn.datasets import fetch_lfw_people
    except ImportError:
        die("needs scikit-learn: uv add scikit-learn")

    data_home = REPO_ROOT / "data" / "lfw"
    data_home.mkdir(parents=True, exist_ok=True)
    print(f"fetching LFW people (min_faces_per_person={args.min_faces}) into {data_home} ...",
          flush=True)
    people = fetch_lfw_people(min_faces_per_person=args.min_faces, color=True, resize=1.0,
                              slice_=None, funneled=True, data_home=str(data_home))
    images, labels = people.images, people.target
    print(f"loaded {len(images)} images, {len(set(labels))} identities", flush=True)

    # Deterministic subsample to cap compute (keep labels aligned).
    rng = np.random.default_rng(0)
    if len(images) > args.max_images:
        sel = rng.choice(len(images), size=args.max_images, replace=False)
        images, labels = images[sel], labels[sel]
        print(f"subsampled to {len(images)} images ({len(set(labels))} identities)", flush=True)

    s = get_settings()
    det, emb = InsightFaceDetector(s), Embedder(s)
    print("embedding faces (once each) ...", flush=True)
    E, keep = embed_people(images, det, emb, s.image_size)
    labels = labels[keep]
    print(f"embedded {len(E)} faces ({keep.sum()}/{len(keep)} detected)", flush=True)

    genuine, impostor = genuine_impostor(E, labels, rng, args.max_impostor)
    r1 = rank1(E, labels)
    version = emb.version()

    if len(genuine) == 0 or len(impostor) == 0:
        die(f"insufficient pairs (genuine={len(genuine)}, impostor={len(impostor)}).")

    far_res = 1.0 / len(impostor)
    rows = []
    for tf in TARGET_FARS:
        res = tar_at_far(genuine, impostor, tf)
        rows.append((tf, res))

    write_res = tar_at_far(genuine, impostor, WRITE_TARGET_FAR)

    # ---- report ----
    lines = []
    lines.append("# faceid — Evaluation Report (Phase 6)\n")
    lines.append(f"- **Dataset:** LFW (funneled, full 250x250), scikit-learn `fetch_lfw_people` "
                 f"min_faces_per_person={args.min_faces}")
    lines.append(f"- **Embedding model:** {version}")
    lines.append(f"- **Faces embedded:** {len(E)}  across **{len(set(labels))} identities**")
    lines.append(f"- **Genuine pairs:** {len(genuine):,}   **Impostor pairs:** {len(impostor):,}")
    lines.append(f"- **FAR resolution:** {far_res:.4%} (1 / impostor pairs)\n")
    lines.append("## Score distributions")
    lines.append(f"- genuine : mean {genuine.mean():.3f}  std {genuine.std():.3f}")
    lines.append(f"- impostor: mean {impostor.mean():.3f}  std {impostor.std():.3f}\n")
    lines.append("```")
    lines.append(ascii_hist(genuine, impostor))
    lines.append("```\n")
    lines.append(f"## Rank-1 identification accuracy: "
                 f"{'%.4f' % r1 if r1 is not None else 'n/a'}\n")
    lines.append("## TAR @ FAR")
    lines.append("| target FAR | resolvable | threshold | TAR | achieved FAR |")
    lines.append("|---|---|---|---|---|")
    for tf, res in rows:
        if res is None:
            lines.append(f"| {tf:.2%} | no (need >= {int(1/tf):,} impostors) | — | — | — |")
        else:
            thr, tar, far = res
            lines.append(f"| {tf:.2%} | yes | {thr:.4f} | {tar:.4f} | {far:.4%} |")
    lines.append("")

    resolvable_01 = write_res is not None
    if resolvable_01:
        thr, tar, far = write_res
        lines.append(f"## Operating threshold @ 0.1% FAR: **{thr:.4f}**  (TAR {tar:.4f})")
    else:
        lines.append("## Operating threshold @ 0.1% FAR: NOT RESOLVABLE — Phase 4 threshold kept.")

    report = "\n".join(lines)
    print("\n" + report, flush=True)
    (REPO_ROOT / "eval_report.md").write_text(report + "\n")
    print(f"\nsaved {REPO_ROOT / 'eval_report.md'}", flush=True)

    # ---- write threshold (guarded) ----
    if not resolvable_01:
        _cleanup(data_home, args.keep_data)
        die(f"impostor set ({len(impostor)}) cannot resolve 0.1% FAR; refusing to overwrite "
            "the Phase 4 threshold with a weaker number.")
    thr = write_res[0]
    if args.dry_run:
        print(f"(dry-run) would write match.threshold = {thr:.4f}", flush=True)
    else:
        write_threshold(thr)
        print(f"wrote match.threshold = {thr:.4f} to config.yaml", flush=True)

    _cleanup(data_home, args.keep_data)
    return 0


def _cleanup(data_home: Path, keep: bool) -> None:
    if keep:
        print(f"(kept dataset at {data_home})", flush=True)
        return
    import shutil
    shutil.rmtree(data_home, ignore_errors=True)
    print(f"reclaimed {data_home}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
