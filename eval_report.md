# faceid — Evaluation Report (Phase 6)

- **Dataset:** LFW (funneled, full 250x250), scikit-learn `fetch_lfw_people` min_faces_per_person=10
- **Embedding model:** buffalo_l/w600k_r50
- **Faces embedded:** 2492  across **158 identities**
- **Genuine pairs:** 77,669   **Impostor pairs:** 2,000,000
- **FAR resolution:** 0.0000% (1 / impostor pairs)

## Score distributions
- genuine : mean 0.679  std 0.119
- impostor: mean 0.008  std 0.062

```
  bin      impostor(I) / genuine(G)
  -0.20  I
         G
  -0.15  I####
         G
  -0.10  I#####################
         G
  -0.05  I##############################################
         G
  -0.00  I##################################################
         G
  +0.05  I###########################
         G
  +0.10  I########
         G
  +0.15  I#
         G
  +0.20  I
         G
  +0.25  I
         G
  +0.30  I
         G
  +0.35  I
         G
  +0.40  I
         G
  +0.45  I
         G
  +0.50  I
         G
  +0.55  I
         G
  +0.60  I
         G
  +0.65  I
         G*
  +0.70  I
         G*
  +0.75  I
         G
  +0.80  I
         G
  +0.85  I
         G
  +0.90  I
         G
  +0.95  I
         G
```

## Rank-1 identification accuracy: 0.9773

## TAR @ FAR
| target FAR | resolvable | threshold | TAR | achieved FAR |
|---|---|---|---|---|
| 1.00% | yes | 0.1605 | 0.9800 | 1.0000% |
| 0.10% | yes | 0.2781 | 0.9799 | 0.1000% |
| 0.01% | yes | 0.6452 | 0.7595 | 0.0100% |

## Operating threshold @ 0.1% FAR: **0.2781**  (TAR 0.9799)
