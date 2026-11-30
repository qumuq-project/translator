import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from qumuq.model import TranslatorModel
from qumuq.prepare import read_dataset, split_dataset
from qumuq.train import Pairs, save, resume


class PipelineTests(unittest.TestCase):
    def test_dataset_validation_and_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            records = [{"qum": " салам  ", "ru": "привет"}] * 2
            path.write_text("\n".join(json.dumps(record) for record in records))
            self.assertEqual(read_dataset(path), [{"qum": "салам", "ru": "привет"}])
            path.write_text('{"qum": "", "ru": "привет"}')
            with self.assertRaises(ValueError):
                read_dataset(path)
        with self.assertRaises(ValueError):
            split_dataset(records, validation_size=0, test_size=1)

    def test_causal_mask_and_length(self):
        torch.manual_seed(42)
        model = TranslatorModel(16, width=8, heads=2, layers=1, ff=16,
                                dropout=0.0, max_length=8).eval()
        source = torch.tensor([[4, 6, 3]])
        first = model(source, torch.tensor([[2, 7, 8]]))
        second = model(source, torch.tensor([[2, 7, 9]]))
        torch.testing.assert_close(first[:, :2], second[:, :2])
        with self.assertRaises(ValueError):
            model(source, torch.ones((1, 9), dtype=torch.long))

    def test_pairs_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            np.save(path / "train.tokens.npy", np.array([6, 7, 8]))
            np.save(path / "train.offsets.npy", np.array([0, 1, 3]))
            data = Pairs(path, "train")
            self.assertEqual(data.example(0)[0].tolist(), [5, 6, 3])
            self.assertEqual(data.example(1)[1].tolist(), [2, 6, 3])
            model = TranslatorModel(16, width=8, heads=2, layers=1, ff=16, dropout=0.0)
            optimizer = torch.optim.AdamW(model.parameters())
            source, target = data.batch([0, 1], "cpu")
            model(source, target[:, :-1]).square().mean().backward()
            optimizer.step()
            expected = {key: value.clone() for key, value in model.state_dict().items()}
            args = SimpleNamespace(token_budget=32, accumulate=1)
            save(model, optimizer, args, 1, 2.0, path, 5, {}, 0, 1,
                 torch.device("cpu"), "last.pt")
            with torch.no_grad():
                model.embedding.weight.zero_()
            state = resume(path, path, {}, args, model, optimizer, torch.device("cpu"))
            self.assertEqual(state, (0, 1, 1, 2.0, 5))
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, expected[key])


if __name__ == "__main__":
    unittest.main()
