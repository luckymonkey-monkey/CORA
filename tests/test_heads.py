import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from cora import SemanticTemporalCORA, NativeFusion
from cora.cli import loss, load_data


class HeadsTest(unittest.TestCase):
    def test_heads(self):
        torch.set_num_threads(2)
        for model, steps in [(SemanticTemporalCORA(16, 8), 3), (NativeFusion('native_cora', 16, 8), 41)]:
            model.eval()
            road, cabin = torch.randn(2, steps, 16), torch.randn(2, steps, 16)
            out = model(road, cabin)
            expected = out.get('expected_gaze_logits', out.get('expected'))
            changed = model(road, cabin + 1)
            torch.testing.assert_close(expected, changed.get('expected_gaze_logits', changed.get('expected')))
            self.assertEqual(out['logits'].shape, (2, 7))
            objective = loss(out, torch.tensor([1, 2]), torch.tensor([0, 4]))
            objective.backward()
            self.assertTrue(torch.isfinite(objective))
            self.assertGreater(model.correction.weight.grad.abs().sum().item(), 0)

    def test_cli_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(42)
            for split in ('train', 'val'):
                np.savez(root/f'{split}.npz', road=rng.normal(size=(7, 2, 16)).astype('float32'),
                         cabin=rng.normal(size=(7, 2, 16)).astype('float32'),
                         ids=np.array([f'{split}-{i}' for i in range(7)]), labels=np.arange(7), gaze=np.arange(7))
            subprocess.run([sys.executable, '-m', 'cora.cli', 'train', '--train', str(root/'train.npz'),
                            '--val', str(root/'val.npz'), '--output', str(root/'run'), '--epochs', '1',
                            '--hidden', '8'], check=True, capture_output=True)
            # Inference accepts no ground-truth labels or gaze inputs.
            data = load_data(root/'val.npz')
            np.savez(root/'input.npz', **{k:data[k] for k in ('road', 'cabin', 'ids')})
            subprocess.run([sys.executable, '-m', 'cora.cli', 'infer', '--data', str(root/'input.npz'),
                            '--checkpoint', str(root/'run/best.pt'), '--output', str(root/'pred.npz')],
                           check=True, capture_output=True)
            with np.load(root/'pred.npz') as result:
                self.assertEqual(result['probabilities'].shape, (7, 7))
                np.testing.assert_allclose(result['probabilities'].sum(-1), 1, atol=1e-6)
            failed = subprocess.run([sys.executable, '-m', 'cora.cli', 'train', '--train', str(root/'train.npz'),
                                     '--val', str(root/'train.npz'), '--output', str(root/'bad'), '--epochs', '1'],
                                    capture_output=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse((root/'bad').exists())


if __name__ == '__main__':
    unittest.main()
