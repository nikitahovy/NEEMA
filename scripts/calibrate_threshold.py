"""Calibrate the match threshold on REAL labeled pairs. Never guesses, never uses synthetic pairs.

Data sources (pick one):
  --data DIR   A labeled directory: DIR/<person>/<image>.jpg. Genuine pairs come from folders with
               >=2 photos; impostor pairs come from different folders.
  --lfw        The LFW pairs benchmark via scikit-learn (downloaded into data/lfw, gitignored).

It sweeps thresholds, computes TAR@FAR (true accept rate at a target false accept rate) and rank-1
accuracy, prints the operating threshold for the target FAR, and writes it to config.yaml.

FAIL-LOUD: if no genuine (same-person, different-photo) pairs are available, it exits non-zero and
writes nothing. Calibrating on degraded/synthetic pairs is explicitly refused.

    uv run python scripts/calibrate_threshold.py --data data/calib --target-far 0.001
    uv run python scripts/calibrate_threshold.py --lfw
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

from faceid.config import get_settings, REPO_ROOT  # noqa: E402
from faceid.detect import InsightFaceDetector, align_face  # noqa: E402
from faceid.embed import Embedder  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def die(msg: str) -> "None":
    print(f"CALIBRATION FAILED: {msg}", file=sys.stderr)
    raise SystemExit(2)


class FaceEncoder:
    def __init__(self):
        s = get_settings()
        self.det = InsightFaceDetector(s)
        self.emb = Embedder(s)
        self.size = s.image_size
        self._cache: dict[str, np.ndarray | None] = {}

    def encode(self, path: str) -> np.ndarray | None:
        if path in self._cache:
            return self._cache[path]
        img = cv2.imread(path)
        vec = None
        if img is not None:
            faces = self.det.detect(img)
            if faces:
                f = max(faces, key=lambda f: (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]))
                vec = self.emb.embed(align_face(img, f, self.size))
        self._cache[path] = vec
        return vec

    def version(self) -> str:
        return self.emb.version()


# ------------------------------------------------------------------ dataset loaders
def load_folder(root: Path) -> dict[str, list[str]]:
    people: dict[str, list[str]] = {}
    for person_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        imgs = [str(f) for f in sorted(person_dir.iterdir()) if f.suffix.lower() in IMG_EXT]
        if imgs:
            people[person_dir.name] = imgs
    return people


def genuine_impostor_from_folders(people: dict[str, list[str]], enc: FaceEncoder,
                                  max_impostor: int = 200_000):
    genuine, impostor = [], []
    # Genuine: all within-person pairs.
    for imgs in people.values():
        for a, b in itertools.combinations(imgs, 2):
            va, vb = enc.encode(a), enc.encode(b)
            if va is not None and vb is not None:
                genuine.append(float(np.dot(va, vb)))
    # Impostor: cross-person pairs (first image of each person, capped).
    reps = [(name, imgs[0]) for name, imgs in people.items()]
    for (na, a), (nb, b) in itertools.combinations(reps, 2):
        va, vb = enc.encode(a), enc.encode(b)
        if va is not None and vb is not None:
            impostor.append(float(np.dot(va, vb)))
        if len(impostor) >= max_impostor:
            break
    return np.array(genuine), np.array(impostor)


def rank1_accuracy(people: dict[str, list[str]], enc: FaceEncoder) -> float | None:
    """Gallery = first photo per person; probes = the rest. Fraction of probes whose nearest
    gallery vector is the same person."""
    gallery, probes = [], []
    for name, imgs in people.items():
        gv = enc.encode(imgs[0])
        if gv is None:
            continue
        gallery.append((name, gv))
        for p in imgs[1:]:
            pv = enc.encode(p)
            if pv is not None:
                probes.append((name, pv))
    if not probes or len(gallery) < 2:
        return None
    names = [n for n, _ in gallery]
    G = np.vstack([v for _, v in gallery])
    correct = 0
    for true_name, pv in probes:
        sims = G @ pv
        if names[int(np.argmax(sims))] == true_name:
            correct += 1
    return correct / len(probes)


def load_lfw(target_far: float):
    try:
        from sklearn.datasets import fetch_lfw_pairs
    except ImportError:
        die("--lfw needs scikit-learn. Run: uv add scikit-learn")
    data_home = REPO_ROOT / "data" / "lfw"
    data_home.mkdir(parents=True, exist_ok=True)
    print(f"fetching LFW pairs into {data_home} (first run downloads ~200MB) ...")
    # slice_=None keeps the full 250x250 funneled image; the default tight crop has no context
    # and the detector misses it (same failure mode as a pre-aligned crop).
    pairs = fetch_lfw_pairs(subset="test", color=True, resize=1.0, slice_=None,
                            data_home=str(data_home), funneled=True)
    enc = FaceEncoder()
    genuine, impostor = [], []
    for (imgA, imgB), label in zip(pairs.pairs, pairs.target):
        va = _encode_array(enc, imgA)
        vb = _encode_array(enc, imgB)
        if va is None or vb is None:
            continue
        sim = float(np.dot(va, vb))
        (genuine if label == 1 else impostor).append(sim)
    return np.array(genuine), np.array(impostor), enc.version()


def _encode_array(enc: FaceEncoder, arr: np.ndarray) -> np.ndarray | None:
    # LFW arrays are RGB float [0,1]; convert to BGR uint8 for the detector.
    img = cv2.cvtColor((arr * 255).astype("uint8"), cv2.COLOR_RGB2BGR)
    faces = enc.det.detect(img)
    if not faces:
        return None
    f = max(faces, key=lambda f: (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]))
    return enc.emb.embed(align_face(img, f, enc.size))


# ------------------------------------------------------------------ sweep + write
def operating_threshold(genuine: np.ndarray, impostor: np.ndarray, target_far: float):
    """Smallest threshold with FAR <= target_far; return (threshold, TAR_at_threshold, achieved_FAR)."""
    candidates = np.unique(np.concatenate([genuine, impostor, [1.0]]))
    best = None
    for t in np.sort(candidates):
        far = float(np.mean(impostor >= t)) if len(impostor) else 0.0
        if far <= target_far:
            tar = float(np.mean(genuine >= t)) if len(genuine) else 0.0
            best = (float(t), tar, far)
            break
    return best


def write_threshold(value: float) -> None:
    cfg = REPO_ROOT / "config.yaml"
    text = cfg.read_text()
    # Surgical replace of the threshold line under match: (preserves comments/formatting).
    new, n = re.subn(r"(?m)^(\s*threshold:\s*)([0-9.]+)(.*)$",
                     lambda m: f"{m.group(1)}{value:.4f}{m.group(3)}", text, count=1)
    if n != 1:
        die(f"could not locate 'threshold:' in {cfg}")
    cfg.write_text(new)
    print(f"wrote match.threshold = {value:.4f} to {cfg}")


def main() -> int:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", type=str, help="labeled dir: <root>/<person>/<image>")
    src.add_argument("--lfw", action="store_true", help="use LFW pairs benchmark")
    ap.add_argument("--target-far", type=float, default=0.001, help="target false accept rate")
    ap.add_argument("--dry-run", action="store_true", help="do not write config.yaml")
    args = ap.parse_args()

    rank1 = None
    if args.lfw:
        genuine, impostor, version = load_lfw(args.target_far)
    else:
        root = Path(args.data)
        if not root.is_dir():
            die(f"--data path is not a directory: {root}")
        people = load_folder(root)
        multi = {k: v for k, v in people.items() if len(v) >= 2}
        if not multi:
            die(
                f"no genuine pairs: no person in {root} has >=2 photos. "
                "Provide same-person, different-photo images, or use --lfw. "
                "Refusing to calibrate on synthetic/degraded pairs."
            )
        enc = FaceEncoder()
        genuine, impostor = genuine_impostor_from_folders(people, enc)
        rank1 = rank1_accuracy(people, enc)
        version = enc.version()

    if len(genuine) == 0:
        die("no usable genuine pairs (faces not detected in same-person images).")
    if len(impostor) == 0:
        die("no usable impostor pairs.")

    far_resolution = 1.0 / len(impostor)
    print(f"\nembedding version : {version}")
    print(f"genuine pairs     : {len(genuine)}  (mean sim {genuine.mean():.3f})")
    print(f"impostor pairs    : {len(impostor)}  (mean sim {impostor.mean():.3f})")
    print(f"FAR resolution    : {far_resolution:.4%}  (target FAR {args.target_far:.4%})")
    if far_resolution > args.target_far:
        print(f"WARNING: too few impostor pairs to resolve FAR={args.target_far:.4%}; "
              f"reported threshold uses FAR<= {far_resolution:.4%}.")

    result = operating_threshold(genuine, impostor, args.target_far)
    if result is None:
        die("no threshold achieves the target FAR (impostor scores too high).")
    threshold, tar, far = result
    if rank1 is not None:
        print(f"rank-1 accuracy   : {rank1:.4f}")
    print(f"\nOPERATING THRESHOLD : {threshold:.4f}")
    print(f"TAR@FAR             : TAR={tar:.4f} at FAR={far:.4%}")

    if not args.dry_run:
        write_threshold(threshold)
    else:
        print("(dry-run: config.yaml not modified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
