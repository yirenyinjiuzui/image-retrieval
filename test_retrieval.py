import unittest
from pathlib import Path

import numpy as np

from fixtures import samples
from retrieval import Index, REGIONS, appearance, assign, combine, dense_scores, iou, vlad
from verify import read_counts, summarize


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards, cls.scenes = samples()
        cls.index = Index(cls.scenes)

    def test_descriptor(self):
        hist = appearance(self.cards[0])
        self.assertEqual(hist.shape, (34, 146))
        np.testing.assert_allclose(np.linalg.norm(hist, axis=1), 1., atol=1e-6)
        vector = vlad(self.index.items[0].descriptors, self.index.centers)
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1., places=5)

    def test_joint_optimum(self):
        scores = np.random.default_rng(3).random((2, 34))
        scores[:, 3] = 1
        a, b = assign(scores)
        self.assertLessEqual(iou(REGIONS[a], REGIONS[b]), .400001)
        best = max(combine([scores[0,i], scores[1,j]]) for i in range(34)
                   for j in range(34) if iou(REGIONS[i], REGIONS[j]) <= .40)
        self.assertAlmostEqual(combine([scores[0,a], scores[1,b]]), best)

    def test_precomputed_embeddings(self):
        feats = np.zeros((34, 384), np.float32)
        feats[30, 0] = 2
        feats[31, 1] = 3
        score, ids = next(dense_scores(np.eye(2, 384), [feats]))
        self.assertAlmostEqual(score, 1.)
        self.assertEqual(ids.tolist(), [30,31])

    def test_dual(self):
        ranked = self.index.search(self.cards[:2])
        self.assertEqual({r['id'] for r in ranked[:2]}, {2,11})
        for row in ranked[:2]:
            self.assertGreaterEqual(min(row['inliers']), 6)
        for row in ranked:
            self.assertLessEqual(iou(*row['boxes']), .600001)
            self.assertGreaterEqual(row['score'], row['base'])
            for x,y,r,b in row['boxes']:
                self.assertTrue(0 <= x < r <= 1 and 0 <= y < b <= 1)

    def test_single_and_shortlist(self):
        ranked = self.index.search(self.cards[:1], shortlist=1)
        self.assertEqual(len(ranked), 12)
        for row in ranked:
            if row['initial'] > 1:
                self.assertEqual(row['score'], row['base'])
                self.assertEqual(row['regions'], row['boxes'])

    def test_blank_tie(self):
        blank = np.zeros((128,128,3), np.uint8)
        ranked = Index([blank, blank]).search([blank])
        self.assertEqual([r['id'] for r in ranked], [0,1])
        self.assertTrue(all(r['inliers']==[0] and np.isfinite(r['score']) for r in ranked))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self.index.search(self.cards[:3])
        with self.assertRaises(ValueError):
            assign(np.full((1,34), np.nan))
        with self.assertRaises(ValueError):
            Index([])

    def test_study(self):
        rows = read_counts(Path(__file__).with_name('study.csv'))
        result = summarize(rows)
        self.assertEqual(result['dino_masks'], 175)
        self.assertEqual(result['overlap'], 133)
        rows[0]['dino_masks'] -= 1
        with self.assertRaises(ValueError):
            summarize(rows)


if __name__ == '__main__':
    unittest.main()
