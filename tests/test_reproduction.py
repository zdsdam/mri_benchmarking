"""Cross-check benchmark IDs and the archived numerical results without any MR images."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from reproduction import BASE, NETWORKS
from reproduction.report import summarize, load


class ReplayTests(unittest.TestCase):
    def test_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            summarize(out)
            # Check representative means for both protocols and an original seed with failed predictions.
            with (out/'means.csv').open() as stream:
                means = {(r['protocol'], r['scope'], r['group'], r['method']): r
                         for r in csv.DictReader(stream)}
            thick = means['thick', 'full', '42+43', 'SMORE']
            self.assertAlmostEqual(float(thick['ventricle']), 1.485, places=3)
            self.assertAlmostEqual(float(thick['psnr']), 36.88, places=2)
            skipped = means['skip', 'missing', '42+43', 'E4']
            self.assertAlmostEqual(float(skipped['ssim']), .9355, places=4)
            self.assertAlmostEqual(float(means['thick', 'full', '44', 'E2']['ventricle']), 13.552, places=3)
            # Confirm that significance testing is restricted to the prespecified comparison family.
            with (out/'paired.csv').open() as f:
                tests = [r for r in csv.DictReader(f) if r['holm']]
            self.assertEqual(len(tests),4)
            self.assertTrue(all(r['group']=='42+43+44' and float(r['holm'])==8/2**20 for r in tests))

    def test_geometry_replay(self):
        from reproduction.geometry_report import summarize as summarize_geometry
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            summarize_geometry(out)
            # Check the crop sensitivity fixture independently of the geometry summary.
            filename = 'crop_sensitivity.csv'
            self.assertEqual((out/filename).read_text(), (BASE/'expected'/filename).read_text())
            with (out/'geometry_summary.csv').open() as stream:
                geometry = {(r['protocol'], r['method']): r for r in csv.DictReader(stream)}
            self.assertEqual(len(geometry), 13)
            self.assertAlmostEqual(float(geometry['thick', 'E4']['ventricle_dice']), .9493, places=4)
            self.assertAlmostEqual(float(geometry['thick', 'SMORE']['thalamus_hd95_mm']), 1.09, places=2)
            # Verify agreement summaries for the planning mask and both sparse protocols.
            with (out/'input_agreement.csv').open() as stream:
                rows = {(r['comparator'], r['metric']): r for r in csv.DictReader(stream)}
            self.assertEqual(len(rows), 6)
            self.assertAlmostEqual(float(rows['planning', 'dice']['median']), .771, places=3)
            self.assertAlmostEqual(float(rows['planning', 'hd95_mm']['median']), 34.17, places=2)
            self.assertAlmostEqual(float(rows['thick', 'dice']['median']), .932, places=3)
            self.assertAlmostEqual(float(rows['skip', 'dice']['median']), .931, places=3)

    # Missing and duplicate score rows must fail before summarization.
    def test_invalid_scores(self):
        with self.assertRaises(ValueError):
            load([])
        with self.assertRaises(ValueError):
            load([BASE/'scores.csv']*2)

    # Keep the public method IDs mapped to their historical implementation keys.
    def test_methods(self):
        self.assertEqual(NETWORKS,dict(E1='e1',E2='e3',E3='e4',E4='loss_only'))


class TrainingTests(unittest.TestCase):
    def test_dispatch(self):
        # Exercise actual optimization for each arm using synthetic train and validation crops.
        import nibabel as nib
        import torch
        from reproduction import run
        cfg = dict(steps=2,seed=42,width=2,batch=1,patch=[6,6,2],lr=.001,boundary_weight_mm=.1)
        rows = {s:dict(subject_id=s,split=s) for s in ('train','validation','test')}
        # Reject any training or validation call that reaches the held-out split.
        def pair(config,row,folder):
            self.assertNotEqual(row['split'],'test')
            a = np.ones((8,8,12),dtype='f4')
            return nib.Nifti1Image(a,np.eye(4)),a[:,:,1::3].copy(),a
        # Match the input channel layout expected by each benchmark arm.
        def features(folder,sid,head,x):
            if head in ('e1','loss_only'):
                return x
            self.assertIn(head,('e3','e4','band'))
            return np.stack([x]*4,axis=-1)
        # Fit every arm on CPU and check its input channels and overwrite protection.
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
