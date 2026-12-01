import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from qumuq import train

from qumuq.prepare import read_dataset, split_dataset, train_only_types


class SplitTests(unittest.TestCase):
    def test_required_types_and_shared_text_stay_in_train(self):
        required = [{"qum": f"q{i}", "ru": f"r{i}", "type": kind}
                    for i, kind in enumerate(train_only_types)]
        related = {"qum": "q0", "ru": "another translation", "type": "newspaper"}
        remaining = [{"qum": f"text{i}", "ru": f"translation{i}", "type": "literature"}
                     for i in range(10)]
        records = required + [related] + remaining
        split = split_dataset(records, validation_size=2, test_size=2)
        self.assertEqual(split, split_dataset(records, validation_size=2, test_size=2))
        for record in required + [related]:
            self.assertIn(record, split["train"])
        for name in ("valid", "test"):
            self.assertEqual(len(split[name]), 2)
            self.assertTrue(all(record["type"] == "literature" for record in split[name]))
        pairs = [{(record["qum"], record["ru"]) for record in split[name]}
                 for name in ("train", "valid", "test")]
        self.assertFalse(pairs[0] & pairs[1] or pairs[0] & pairs[2] or pairs[1] & pairs[2])

    def test_duplicate_keeps_required_type_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            ordinary = {"qum": "салам", "ru": "привет", "type": "newspaper"}
            required = dict(ordinary, type="conversation", source="phrases")
            for records in ([ordinary, required], [required, ordinary]):
                path.write_text("\n".join(json.dumps(record) for record in records))
                self.assertEqual(read_dataset(path), [required])
        with self.assertRaises(ValueError):
            split_dataset([required] * 5, validation_size=1, test_size=1)

    def test_training_rejects_old_split(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            args = SimpleNamespace(device="cpu", data=directory, output=directory)
            for report in (None, {"splits": {}}):
                if report is not None:
                    (path / "report.json").write_text(json.dumps(report))
                with patch.object(train, "_get_args", return_value=args):
                    with self.assertRaisesRegex(SystemExit, "old or unknown split"):
                        train.main([])
