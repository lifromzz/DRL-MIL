"""Numerical and integration checks for the revised manuscript protocol."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import json

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from Config.base import fold_for, run_directory
from Config.train_args import get_args
from Lightning.BagDataset_GPU import Bags, partitions
from Lightning.Lightning_single_opti import MIL, wrong_class
from Lightning.metric_LG import metrics, summarize
from train.analyze import masks
from train.manage import main


def options(model="abmil", encoder="pg", protocol="cptac-patient", *extra):
    return get_args(["--protocol", protocol, "--encoder", encoder, "--model", model,
                     "--features", ".", "--device", "cpu", *extra])


class ProtocolTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_negative_logits_gradients_and_inference(self):
        logits = torch.tensor([[5., -4., -2.], [-1., 2., -5.]], requires_grad=True)
        y = torch.tensor([0, 1])
        self.assertEqual(wrong_class(logits, y).tolist(), [2, 0])
        model = MIL(options())
        output = model(torch.randn(9, 1536))
        y = y[:1]
        reference = F.cross_entropy(output["direct_logits"], y)
        direct_params = list(model.direct.parameters())
        ref_grad = torch.autograd.grad(reference, direct_params, retain_graph=True)
        d2g = model.gated_head(output["direct"].detach())
        g2d = model.direct_head(output["gated"])
        expected = reference + F.cross_entropy(output["gated_logits"], y) + 0.1 * (
            F.cross_entropy(d2g, d2g[:, 1:].argmax(1) + 1) +
            F.cross_entropy(g2d, g2d[:, 1:].argmax(1) + 1))
        loss = model.loss(output, y)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        for p, grad in zip(direct_params, ref_grad):
            torch.testing.assert_close(p.grad, grad)
        self.assertTrue(all(p.grad is not None for p in model.gfu.parameters()))
        self.assertTrue(all(p.grad is not None for p in model.gated.parameters()))
        self.assertFalse({id(p) for p in direct_params} & {id(p) for p in model.gated.parameters()})
        direct = output["direct"]
        gate = model.gfu.attn_b(direct)
        fused = gate * direct + (1 - gate) * model.gfu.attn_a(output["gated"])
        torch.testing.assert_close(output["fused"], fused)
        expected = (model.direct_head(direct).softmax(1) + model.gated_head(fused).softmax(1)) / 2
        torch.testing.assert_close(output["probs"], expected)

    def test_backbones_scores_parameter_counts_and_optimizer(self):
        # Full model, residual-MLP single model and width from Supplementary Section 5.
        counts = {"abmil": [(9467920, 9467148, 2308), (9455624, 9454854, 2306)],
                  "ilra": [(27864078, 27864095, 13848), (27859974, 27859993, 13846)],
                  "transmil": [(6399022, 6398792, 3377), (6394918, 6394690, 3375)],
                  "wikg": [(4998158, 4998285, 2694), (4994054, 4994183, 2692)]}
        for name, values in counts.items():
            for protocol, (full, matched, width) in zip(("bracs-patient", "cptac-patient"), values):
                with self.subTest(name=name, protocol=protocol):
                    args = options(name, "pg", protocol)
                    model = MIL(args)
                    self.assertEqual(sum(p.numel() for p in model.parameters()), full)
                    opts, sched = model.optimizers()
                    self.assertEqual(len(opts), 1)
                    self.assertIsInstance(opts[0], torch.optim.Adam)
                    self.assertEqual(opts[0].defaults["lr"], 1e-4)
                    self.assertEqual(opts[0].defaults["weight_decay"], 0 if name == "ilra" else 1e-5)
                    self.assertEqual((sched[0].T_max, sched[0].eta_min), (50, 5e-6))
                    args = options(name, "pg", protocol, "--profile", "components", "--variant", "matched")
                    model = MIL(args)
                    self.assertEqual(sum(p.numel() for p in model.parameters()), matched)
                    self.assertEqual(model.mlp[0].out_features, width)
                    self.assertEqual((args.metric, args.epochs), ("auc", 20))
                    del model, opts, sched
            for encoding in ("bt", "pg"):
                args = options(name, encoding)
                model = MIL(args).eval()
                x = torch.randn(11, args.input_dim)
                with torch.no_grad():
                    plain = model(x)
                    ranked = model(x, scores=True)
                    torch.testing.assert_close(plain["probs"], ranked["probs"])
                    for branch in ("direct_scores", "gated_scores"):
                        self.assertEqual(ranked[branch].shape, (len(x),))
                        self.assertTrue(torch.isfinite(ranked[branch]).all())
                model.train()
                loss = model.loss(model(x), torch.tensor([1]))
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(torch.isfinite(model.gated_head.weight.grad).all())
                del model, loss

    def test_component_controls(self):
        args = options("ilra", "pg", "bracs-patient", "--variant", "single")
        model = MIL(args)
        self.assertEqual(model.direct_head.in_features, 256)
        self.assertEqual(model(torch.randn(9, 1536))["probs"].shape, (1, 7))
        args = options("abmil", "pg", "bracs-patient", "--variant", "cosine", "--profile", "components")
        model = MIL(args)
        output = model(torch.randn(7, 1536))
        y = torch.tensor([2])
        ibc = sum(F.cross_entropy(output[k], y) for k in ("direct_logits", "gated_logits"))
        cosine = F.cosine_similarity(output["direct"], output["gated"]).square().mean()
        torch.testing.assert_close(model.loss(output, y), ibc + 0.1 * cosine)

    def test_metrics_and_control_sets(self):
        self.assertEqual(metrics([0, 1, 2], np.eye(3)), dict(accuracy=100, auc=100, f1=100, mcc=100))
        rows = [dict(seed=i, accuracy=i, auc=i, f1=i, mcc=i) for i in range(5)]
        stats = summarize(rows)["mcc"]
        self.assertAlmostEqual(stats["sd"], np.sqrt(2.5))
        self.assertAlmostEqual(stats["ci95"][1], 2 + 2.7764451 / np.sqrt(2), places=5)
        scores = torch.stack((torch.arange(20.), -torch.arange(20.), torch.arange(20.)))
        a, c, info = masks(scores, .5)
        self.assertEqual((int(a.sum()), int(c.sum()), info["supplemented"]), (10, 10, 10))
        a, c, info = masks(scores, .1)
        self.assertEqual((int(a.sum()), int(c.sum()), info["supplemented"]), (2, 2, 0))
        self.assertFalse((a & c).any())

    def test_official_and_patient_protocols(self):
        self.assertEqual([fold_for("bracs-official", seed) for seed in range(5)], [0] * 5)
        official = partitions(options(protocol="bracs-official"), 3, True)
        self.assertEqual([len(x) for x in official.values()], [395, 65, 87])
        for protocol, expected in (("bracs-patient", 189), ("cptac-patient", 441)):
            args = options(protocol=protocol)
            self.assertEqual((args.metric, args.epochs, args.beta), ("accuracy", 50, .1))
            test_ids = []
            for seed in range(5):
                frames = partitions(args, seed, True)
                test_ids.extend(frames["test"].patient_id.unique())
            self.assertEqual(len(set(test_ids)), expected)
            self.assertEqual(len(test_ids), expected)

    def test_fit_does_not_require_test_then_restore(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            argv = ["--protocol", "cptac-patient", "--model", "abmil", "--encoder", "pg",
                    "--features", folder, "--split-dir", folder, "--output", folder,
                    "--device", "cpu", "--seeds", "0", "--epochs", "2"]
            def add(part):
                names = [part + str(i) for i in range(3)]
                frame = pd.DataFrame(dict(path=names, STAS=range(3), patient_id=names))
                frame.to_csv(root / f"fold0_{part}.csv", index=False)
                for name in names:
                    torch.save(torch.randn(7, 1536), root / (name + ".pt"))
                return frame
            add("train")
            add("val")
            main(argv + ["--phase", "fit"])
            out = run_directory(get_args(argv)) / "seed0"
            history = pd.read_csv(out / "history.csv")
            state = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
            self.assertEqual(state["epoch"], history.accuracy.idxmax() + 1)
            self.assertFalse((out / "test_metrics.json").exists())
            frame = add("test")
            main(argv + ["--phase", "test"])
            self.assertEqual(json.loads((out / "test_metrics.json").read_text())["n"], 3)
            with self.assertRaises(ValueError):
                Bags(frame, root, 2048)[0]
            frame["patient_id"] = "train0"
            frame.to_csv(root / "fold0_test.csv", index=False)
            with self.assertRaisesRegex(ValueError, "patient_id overlap"):
                partitions(get_args(argv), 0, True)
