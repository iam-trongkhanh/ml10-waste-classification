"""Kiểm thử logic, dùng dữ liệu giả nhỏ, không phải kết quả ML10."""
import unittest
import numpy as np
import pandas as pd
from src.week4_extensions import (LABELS, select_shots, classifier, pseudo_labels,
                                  pairs_for_split, multihot, multi_score)

class Extensions(unittest.TestCase):
    def test_nested_shots(self):
        y=np.repeat(np.arange(9),25)
        a=select_shots(y,5,7); b=select_shots(y,10,7)
        self.assertEqual(len(a),45)
        self.assertTrue(set(a)<=set(b))
        np.testing.assert_array_equal(np.bincount(y[a]),[5]*9)

    def test_pseudo_excludes_labeled_and_respects_threshold(self):
        class Fake:
            classes_=np.arange(9)
            def predict_proba(self,X):
                p=np.zeros((len(X),9));p[:,0]=.91;p[:,1]=.09
                p[-1,:2]=[.6,.4];return p
        indices=np.arange(10,20)
        ii,yp,conf=pseudo_labels(Fake(),np.zeros((20,3)),indices,cap=3)
        self.assertEqual(len(ii),3);self.assertTrue(set(ii)<=set(indices))
        self.assertTrue(np.all(conf>=.9));self.assertTrue(np.all(yp==0))

    def test_pair_split_and_targets(self):
        y=np.repeat(np.arange(9),4)
        frame=pd.DataFrame({'y':y},index=np.arange(36))
        pairs=pairs_for_split(frame,42,100)
        targets=multihot(y,pairs)
        self.assertTrue(np.all(targets.sum(axis=1)==2))
        self.assertTrue(all(y[a]!=y[b] for a,b in pairs))
        self.assertEqual(multi_score(targets,targets)['exact_match'],1)

    def test_classifier(self):
        y=np.repeat(np.arange(9),5)
        X=np.eye(9)[y]
        m=classifier().fit(X,y)
        np.testing.assert_array_equal(m.predict(X),y)

if __name__=='__main__': unittest.main()
