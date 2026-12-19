import unittest

import torch
import torch.nn.functional as F

from models.MFDRNet import LayerNorm2d, MFDRNet, dwt_init, idwt_init
from mtrain_adam import structure_loss


class MFDRNetTests(unittest.TestCase):
    def test_wavelet_roundtrip(self):
        x = torch.randn(2, 3, 8, 10, dtype=torch.float64, requires_grad=True)
        y = idwt_init(torch.cat(dwt_init(x), dim=1))
        torch.testing.assert_close(y, x)
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x))

    def test_channel_normalization(self):
        x = torch.randn(2, 8, 3, 5)
        expected = F.layer_norm(x.permute(0, 2, 3, 1), (8,))
        torch.testing.assert_close(LayerNorm2d(8)(x), expected.permute(0, 3, 1, 2))

    def test_training_step(self):
        torch.manual_seed(42)
        model = MFDRNet().cuda().train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.5, 0.999))
        inputs = [torch.randn(2, 3, 320, 320, device='cuda') for _ in range(3)]
        mask = torch.randint(2, (2, 1, 320, 320), device='cuda').float()
        outputs = model(*inputs)
        self.assertEqual(len(outputs), 4)
        for output in outputs:
            self.assertEqual(output.shape, mask.shape)
        loss = sum(structure_loss(output, mask) for output in outputs)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        gate = next(model.fusion_HH[0][0].gate.parameters())
        self.assertTrue(torch.isfinite(gate.grad).all())
        before = gate.detach().clone()
        optimizer.step()
        self.assertFalse(torch.equal(gate, before))


if __name__ == '__main__':
    unittest.main()
