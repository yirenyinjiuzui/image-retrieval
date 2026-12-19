"""Region matching, a small RootSIFT–VLAD index and geometric reranking."""
from dataclasses import dataclass

import cv2
import numpy as np


def region_grid():
    boxes = [[0., 0., 1., 1.]]
    for side, steps in ((.75, 2), (.5, 3), (1/3, 4)):
        starts = np.linspace(0, 1-side, steps)
        boxes.extend([x, y, x+side, y+side] for y in starts for x in starts)
    boxes.extend([[0, 0, .5, 1], [.5, 0, 1, 1], [0, 0, 1, .5], [0, .5, 1, 1]])
    return np.asarray(boxes, np.float32)


def iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    wh = np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    common = np.maximum(0, wh).prod(-1)
    area = (a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1)
    return common / np.maximum(area - common, 1e-8)


REGIONS = region_grid()
ALLOWED = iou(REGIONS[:, None], REGIONS[None, :]) <= .40


def combine(scores):
    """Reward strong evidence for the weaker target too."""
    scores = np.asarray(scores)
    return .5 * (scores.mean(axis=0) + scores.min(axis=0))


def assign(sim):
    """Select one region per target in one image. Rows are targets."""
    sim = np.asarray(sim)
    if sim.shape not in ((1, 34), (2, 34)) or not np.isfinite(sim).all():
        raise ValueError("Expected one or two finite scores per region")
    if len(sim) == 1:
        return np.array([sim[0].argmax()])
    a, b = sim[0, :, None], sim[1, None, :]
    joint = .25*(a+b) + .5*np.minimum(a, b)
    best = np.where(ALLOWED, joint, -np.inf).argmax()
    return np.array(np.unravel_index(best, joint.shape))


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def dense_scores(queries, gallery):
    """Score precomputed descriptors, e.g. DINOv2. Yields score and region IDs."""
    q = unit(np.asarray(queries, np.float32))
    for features in gallery:
        sim = q @ unit(np.asarray(features, np.float32)).T
        ids = assign(sim)
        yield float(combine(sim[np.arange(len(ids)), ids])), ids


LBP = np.array([n.bit_count() if ((n ^ ((n << 1) | (n >> 7))) & 255).bit_count() <= 2
                else 9 for n in range(256)], np.uint8)


def appearance(bgr, regions=REGIONS):
    small = cv2.resize(bgr, (322, 322), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    code = np.zeros_like(gray)
    offsets = [(-1,-1), (-1,0), (-1,1), (0,1), (1,1), (1,0), (1,-1), (0,-1)]
    for bit, shift in enumerate(offsets):
        code |= (np.roll(gray, shift, axis=(0, 1)) >= gray).astype(np.uint8) << bit
    hsv, lab = cv2.cvtColor(small, cv2.COLOR_BGR2HSV), cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    channels = [(hsv, [0,1], [16,4], [0,180,0,256], .50),
                (lab, [1,2], [8,8], [0,256,0,256], .25),
                (hsv, [2], [8], [0,256], .15), (LBP[code], [0], [10], [0,10], .10)]
    vectors = []
    for x, y, r, b in np.rint(regions * 322).astype(int):
        parts = []
        for image, dims, bins, limits, weight in channels:
            hist = cv2.calcHist([image[y:b, x:r]], dims, None, bins, limits).ravel()
            parts.append(np.sqrt(hist * weight / hist.sum()))
        vectors.append(np.concatenate(parts))
    return np.stack(vectors)


@dataclass
class Features:
    size: tuple
    points: np.ndarray
    descriptors: np.ndarray
    hist: np.ndarray


def describe(bgr, target=False):
    h, w = bgr.shape[:2]
    limit, cap = (800, 1500) if target else (640, 800)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    scale = min(1., limit / max(w, h))
    if scale < 1:
        gray = cv2.resize(gray, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
    key, desc = cv2.SIFT_create(nfeatures=cap, contrastThreshold=.025).detectAndCompute(gray, None)
    pts = np.float32([p.pt for p in key[:cap]]).reshape(-1, 2) / scale
    sift = desc[:cap] if desc is not None else np.empty((0, 128), np.float32)
    root = np.sqrt(sift / np.maximum(sift.sum(axis=1, keepdims=True), 1e-8))
    hist = appearance(bgr, REGIONS[:1] if target else REGIONS)
    return Features((w, h), pts, root, hist)


def vocabulary(items, clusters=16):
    # Fit on gallery features only. Bound the contribution from each image.
    sample = np.concatenate([it.descriptors[:64] for it in items])
    if len(sample) < 2:
        return np.empty((0, 128), np.float32)
    cv2.setRNGSeed(41)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, .0001)
    return cv2.kmeans(sample, min(clusters, len(sample)), None, criteria, 1,
                      cv2.KMEANS_PP_CENTERS)[2]


def vlad(desc, centers):
    residuals = np.zeros_like(centers)
    if len(centers) and len(desc):
        matches = cv2.BFMatcher().match(desc, centers)
        labels = np.array([m.trainIdx for m in matches])
        np.add.at(residuals, labels, desc - centers[labels])
    v = unit(residuals).ravel()
    return unit(np.sign(v) * np.sqrt(np.abs(v)))


def geometry(target, scene):
    """Return a plausible projected box, evidence weight and RANSAC inlier count."""
    miss = (None, 0., 0)
    if min(len(target.points), len(scene.points)) < 6:
        return miss
    neighbors = cv2.BFMatcher().knnMatch(target.descriptors, scene.descriptors, k=2)
    matches = sorted([a for a, b in neighbors if a.distance < .75*b.distance],
                     key=lambda m: m.distance)
    unique = {}
    for m in matches:
        unique.setdefault(m.trainIdx, m.queryIdx)
    if len(unique) < 6:
        return miss
    src, dst = target.points[list(unique.values())], scene.points[list(unique)]
    matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, 6., maxIters=1500, confidence=.995)
    if matrix is None or mask is None:
        return miss
    n = int(mask.sum())
    if n < 6 or n / len(unique) < .25:
        return miss
    w, h = target.size
    corners = np.float32([[[0,0], [w,0], [w,h], [0,h]]])
    polygon = cv2.perspectiveTransform(corners, matrix)[0]
    if not np.isfinite(polygon).all() or not cv2.isContourConvex(polygon):
        return miss
    size = np.asarray(scene.size)
    lo, hi = polygon.min(0), polygon.max(0)
    ratio = abs(cv2.contourArea(polygon)) / size.prod()
    if not .002 <= ratio <= 1.05 or (lo < -.15*size).any() or (hi > 1.15*size).any():
        return miss
    lo, hi = np.maximum(lo, 0), np.minimum(hi, size)
    if (hi-lo < 4).any():
        return miss
    box = np.concatenate([lo/size, hi/size]).tolist()
    return box, float(n/(n+10) * np.sqrt(n/len(unique))), n


def rerank(targets, scene, ids):
    regions = REGIONS[ids].tolist()
    hits = [geometry(t, scene) for t in targets]
    if len(hits) == 2 and all(h[0] is not None for h in hits) and iou(hits[0][0], hits[1][0]) > .6:
        hits[np.argmin([h[1] for h in hits])] = (None, 0., 0)
    boxes = [h[0] or r for h, r in zip(hits, regions)]
    evidence = float(combine([h[1] for h in hits]))
    if len(boxes) == 2 and iou(*boxes) > .6:
        return regions, evidence, [0, 0]
    return boxes, evidence, [h[2] for h in hits]


class Index:
    def __init__(self, gallery):
        if not gallery:
            raise ValueError("Empty gallery")
        self.images = list(gallery)
        self.items = [describe(image) for image in self.images]
        self.centers = vocabulary(self.items)
        self.vectors = np.stack([vlad(i.descriptors, self.centers) for i in self.items])

    def search(self, crops, shortlist=800):
        if not (1 <= len(crops) <= 2) or shortlist < 0:
            raise ValueError("Specify one or two crops and a nonnegative shortlist size")
        targets = [describe(image, target=True) for image in crops]
        qhist = np.vstack([t.hist for t in targets])
        qvlad = np.stack([vlad(t.descriptors, self.centers) for t in targets])
        results = []
        for i, scene in enumerate(self.items):
            sim = .80*(qhist @ scene.hist.T) + .20*(qvlad @ self.vectors[i])[:, None]
            ids = assign(sim)
            base = float(combine(sim[np.arange(len(ids)), ids]))
            regions = REGIONS[ids].tolist()
            results.append(dict(id=i, base=base, score=base, regions=regions, boxes=regions,
                                inliers=[0]*len(targets), ids=ids))
        results.sort(key=lambda x: (-x['base'], x['id']))
        for rank, item in enumerate(results, 1):
            ids = item.pop('ids')
            item['initial'] = rank
            if rank <= shortlist:
                boxes, evidence, inliers = rerank(targets, self.items[item['id']], ids)
                item.update(boxes=boxes, score=item['base'] + .25*evidence, inliers=inliers)
        return sorted(results, key=lambda x: (-x['score'], x['id']))
