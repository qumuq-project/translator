import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


spec = importlib.util.spec_from_file_location("launcher", Path(__file__).resolve().parents[1] / "train.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class DownloadTests(unittest.TestCase):
    def test_download_is_validated_before_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            for content, valid in ((b'{"qum":"1","ru":"one"}\n', True),
                                   (b'<html>error</html>', False)):
                response = io.BytesIO(content)
                response.headers = {"Content-Length": str(len(content))}
                with patch.object(launcher, "urlopen", return_value=response):
                    if valid:
                        launcher.download_dataset("https://example.com/data", path)
                    else:
                        with self.assertRaises(ValueError):
                            launcher.download_dataset("https://example.com/data", path)
                self.assertEqual(path.read_bytes(), b'{"qum":"1","ru":"one"}\n')
                self.assertFalse(path.with_suffix(".jsonl.part").exists())


if __name__ == "__main__":
    unittest.main()
