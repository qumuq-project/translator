import argparse
import json
import os
import signal
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from qumuq.config import load_env
from qumuq import prepare, train


def download_dataset(url, path):
    if not url.startswith(("https://", "http://")):
        raise ValueError("Dataset URL must use HTTP or HTTPS.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".part")
    try:
        with urlopen(url, timeout=60) as response, temporary_path.open("wb") as output:
            total = int(response.headers.get("Content-Length", 0))
            downloaded = 0
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                downloaded += len(chunk)
                print(f"\rDownloaded {downloaded // 1024} KiB"
                      + (f" / {total // 1024} KiB" if total else ""), end="", flush=True)
            if total and downloaded != total:
                raise ValueError("Dataset download is incomplete.")
        if not prepare.read_dataset(temporary_path):
            raise ValueError("Downloaded dataset is empty.")
        os.replace(temporary_path, path)
        print()
    finally:
        temporary_path.unlink(missing_ok=True)


def run_prepare(dataset, output, arguments):
    # Publish prepared data only after every split has been written successfully.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        prepared = Path(directory) / "data"
        prepare.main(["--dataset", str(dataset), "--output", str(prepared)] + arguments)
        if output.exists():
            if any(output.iterdir()):
                raise ValueError("Prepared data directory is not empty.")
            output.rmdir()
        prepared.rename(output)


def run_train(arguments):
    handlers = {name: signal.getsignal(name) for name in (signal.SIGINT, signal.SIGTERM)}
    try:
        train.main(arguments)
    finally:
        for name, handler in handlers.items():
            signal.signal(name, handler)


def smoke_test(device, steps, training_arguments):
    print("Testing training on a small synthetic dataset.", flush=True)
    with tempfile.TemporaryDirectory(prefix="smoke-", dir=ROOT / "artifacts") as directory:
        directory = Path(directory)
        dataset = directory / "mini.jsonl"
        # Synthetic pairs check the pipeline; they do not measure translation quality.
        records = [{"qum": f"{i} + {j}", "ru": f"{i} плюс {j}"}
                   for i in range(8) for j in range(4)]
        dataset.write_text("\n".join(json.dumps(record, ensure_ascii=False)
                                      for record in records), encoding="utf-8")
        run_prepare(dataset, directory / "data", [
            "--validation-size", "2", "--test-size", "2", "--vocab-size", "300",
        ])
        arguments = [argument for argument in training_arguments if argument != "--resume"]
        run_train(arguments + [
            "--data", str(directory / "data"), "--output", str(directory / "model"),
            "--device", device, "--epochs", str(steps), "--max-steps", str(steps),
            "--token-budget", "128", "--accumulate", "1",
            "--save-every", "1", "--eval-every", "1", "--patience", str(steps + 1),
        ])
        if train.STOP:
            return False
        checkpoint = directory / "model/last.pt"
        if not checkpoint.exists():
            raise RuntimeError("Test training did not save a checkpoint.")
    print("Test training passed.", flush=True)
    return True


def main():
    os.chdir(ROOT)
    load_env()
    parser = argparse.ArgumentParser(
        description="Test the pipeline, download the dataset and train. Training options are forwarded.",
        epilog="Example: python train.py --max-steps 1000 --save-every 100 --eval-every 250")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/qumuq.jsonl"))
    parser.add_argument("--dataset-url", default=os.environ.get("DATASET_URL", ""))
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=3)
    parser.add_argument("--training-help", action="store_true")
    arguments, training_arguments = parser.parse_known_args()
    if arguments.training_help:
        train._get_args(["--help"])
        return
    if arguments.smoke_steps <= 0:
        parser.error("smoke-steps must be positive.")
    settings = train._get_args(training_arguments)
    device = str(train.device_for(settings.device))
    print(f"Device: {device}", flush=True)
    data, output = Path(settings.data), Path(settings.output)
    checkpoint = output / "last.pt"
    if checkpoint.exists() and not arguments.smoke_only:
        print("Continuing training from last.pt.", flush=True)
        run_train(training_arguments + ["--resume"])
        return
    if settings.resume and not arguments.smoke_only:
        parser.error("No last.pt found to resume.")
    (ROOT / "artifacts").mkdir(exist_ok=True)
    if not smoke_test(device, arguments.smoke_steps, training_arguments):
        print("Test interrupted. Full training was not started.")
        return
    if arguments.smoke_only:
        return
    if not data.exists() or not any(data.iterdir()):
        if not arguments.dataset.exists():
            if not arguments.dataset_url:
                raise SystemExit("Test passed. Set DATASET_URL in .env or provide --dataset PATH.")
            download_dataset(arguments.dataset_url, arguments.dataset)
        run_prepare(arguments.dataset, data, ["--max-length", str(settings.max_length)])
    run_train(training_arguments)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(130)
