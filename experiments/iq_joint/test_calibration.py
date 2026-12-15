import unittest
from unittest.mock import patch
import torch
from calibration import (ARMS, Calibration, Calibrated, evidence, patch_stats, objective,
                         combine, power)
from calibration_run import trained
from many import Many
from panel import SCREEN_ARMS
from predict import modes
from source_projection import fit_corrections


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_cached_quadratic_and_gradients(self):
        for n in (256,8192):
            target,full,a,b,y,s = torch.randn(6,3,n,dtype=torch.complex64)
            z = patch_stats(target,full,a,b,y,s)
            feat = evidence(y,full-a-b,a,b)
            for arm in ARMS:
                layer = Calibration(arm)
                with torch.no_grad():
                    layer.layers[-1].weight.normal_(std=.05)
                coeff = layer(feat)
                corrected = combine(full,a,b,coeff)
                def p(v):
                    return power(v).reshape(3,-1,64).mean(-1)
                rr = p(target-full)
                delta = p(corrected-full)
                cost = p(target-corrected)+.05*delta
                if arm=="V4":
                    cost = cost + .5*delta*(rr/(rr+p(y-s)+1e-6))
                actual = objective(arm,coeff,z)
                direct = (cost/(rr.mean(1,True)+1e-4)).mean()
                torch.testing.assert_close(direct,actual)
                direct_grad = torch.autograd.grad(direct,layer.layers[-1].weight,retain_graph=True)[0]
                actual_grad = torch.autograd.grad(actual,layer.layers[-1].weight)[0]
                torch.testing.assert_close(direct_grad,actual_grad,atol=2e-6,rtol=1e-4)

    def test_inference_and_scope(self):
        net = Many("N5").eval()
        y = torch.randn(3,256,dtype=torch.complex64)
        for arm in ARMS:
            self.assertIn(arm,SCREEN_ARMS)
            self.assertEqual(modes(arm),["raw","restored"])
            head = Calibration(arm)
            model = Calibrated(net,head)
            with torch.no_grad():
                torch.testing.assert_close(model(y),net(y))
                head.layers[-1].bias.fill_(.2)
                torch.testing.assert_close(model(y[:1]),model(y)[:1],rtol=1e-4,atol=1e-5)
                torch.testing.assert_close(model(y,omit="full"),model(y))
                torch.testing.assert_close(model(y,omit="calibration"),net(y))
        with patch("calibration_run.b.read",return_value=dict(side="wisig",stage="V1",
                parent="",source="",extra="",reader_seed=2026092701,steps=3584,seed=2026121591,
                target_reads=0,U_label_reads=0)),patch("calibration_run.load") as open_model:
            with self.assertRaises(ValueError):
                trained("lora","V1")
            open_model.assert_not_called()

    def test_hidden_reference_diagnostic(self):
        a,b = torch.randn(2,8,64,dtype=torch.complex64)
        residual = -.75*a-.25*b
        fitted = dict(fit_corrections(a,b,residual,slice(0,32)))
        torch.testing.assert_close(fitted["convex"],residual,atol=2e-6,rtol=1e-5)
