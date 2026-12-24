"""Cross-check paper IDs and the archived numerical results without any MR images."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from reproduction import BASE, NETWORKS
from reproduction.report import summarize, load


class PaperResults(unittest.TestCase):
    def test_replay(self):
        # Verify both tables and all patient differences against independent manuscript files.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            summarize(out)
            for name in ('scores.tex','seeds.tex','paired_points.csv'):
                self.assertEqual((out/name).read_text(),(BASE/'expected'/name).read_text())
            with (out/'paired.csv').open() as f:
                tests = [r for r in csv.DictReader(f) if r['holm']]
            self.assertEqual(len(tests),4)
            self.assertTrue(all(r['group']=='42+43+44' and float(r['holm'])==8/2**20 for r in tests))

    def test_geometry_replay(self):
        from reproduction.geometry_report import summarize as summarize_geometry
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            summarize_geometry(out)
            for name in ('reconstruction.tex', 'crop_sensitivity.csv'):
                self.assertEqual((out/name).read_text(), (BASE/'expected'/name).read_text())
            with (out/'input_agreement.csv').open() as stream:
                rows = {(r['comparator'], r['metric']): r for r in csv.DictReader(stream)}
            self.assertEqual(len(rows), 6)
            self.assertAlmostEqual(float(rows['planning', 'dice']['median']), .771, places=3)
            self.assertAlmostEqual(float(rows['planning', 'hd95_mm']['median']), 34.17, places=2)
            self.assertAlmostEqual(float(rows['thick', 'dice']['median']), .932, places=3)
            self.assertAlmostEqual(float(rows['skip', 'dice']['median']), .931, places=3)

    def test_invalid_scores(self):
        with self.assertRaises(ValueError):
            load([])
        with self.assertRaises(ValueError):
            load([BASE/'scores.csv']*2)

    def test_methods(self):
        self.assertEqual(NETWORKS,dict(E1='e1',E2='e3',E3='e4',E4='loss_only'))


class PaperTraining(unittest.TestCase):
    def test_dispatch(self):
        # Exercise actual optimization for each arm using synthetic train and validation crops.
        import nibabel as nib
        import torch
        from reproduction import run
        cfg = dict(steps=2,seed=42,width=2,batch=1,patch=[6,6,2],lr=.001,boundary_weight_mm=.1)
        rows = {s:dict(subject_id=s,split=s) for s in ('train','validation','test')}
        def pair(config,row,folder):
            self.assertNotEqual(row['split'],'test')
            a = np.ones((8,8,12),dtype='f4')
            return nib.Nifti1Image(a,np.eye(4)),a[:,:,1::3].copy(),a
        def features(folder,sid,head,x):
            if head in ('e1','loss_only'):
                return x
            self.assertIn(head,('e3','e4','band'))
            return np.stack([x]*4,axis=-1)
        with tempfile.TemporaryDirectory() as tmp, patch.object(run,'ROOT',Path(tmp)), \
                patch('src.train.device',return_value='cpu'), patch('src.train.cohort',return_value=rows), \
                patch('src.train.pair',side_effect=pair), patch('src.train.features',side_effect=features):
            for name in NETWORKS:
                run.fit(cfg,'original','thick',name,42)
                path=Path(tmp)/'models/original/thick'/name/'42/model.pt'
                state=torch.load(path,weights_only=True,map_location='cpu')
                self.assertEqual(state['enc.0.weight'].shape[1],4 if name in ('E2','E3') else 1)
                with self.assertRaises(FileExistsError):
                    run.fit(cfg,'original','thick',name,42)
