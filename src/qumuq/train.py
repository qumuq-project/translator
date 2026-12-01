import os
import math
import json
import random

import numpy as np

import signal
import time

import hashlib
import pathlib

import argparse

import torch
from torch.nn.utils.rnn import pad_sequence

from qumuq.model import TranslatorModel, device_for
from qumuq.config import load_env, setting

import sentencepiece as spm

STOP = False

# for safe stopping (ctrl + c)
def stop(signum, frame):
    global STOP
    STOP = True


class Pairs:
    def __init__(self, data_directory, split):
        self.tokens = np.load(
            data_directory / f"{split}.tokens.npy", mmap_mode="r"
        )
        self.offsets = np.load(
            data_directory / f"{split}.offsets.npy", mmap_mode="r"
        )
        lengths = np.diff(self.offsets)
        if (self.offsets.ndim != 1 or len(self.offsets) < 3
                or len(lengths) % 2 or self.offsets[0] != 0
                or self.offsets[-1] != len(self.tokens) or (lengths <= 0).any()):
            raise ValueError(f"Invalid or empty {split} data.")
        self.lengths = lengths.reshape(-1, 2).max(axis=1) + 2

    def __len__(self):
        return len(self.lengths) * 2

    def example(self, example_index):
        pair, direction = divmod(example_index, 2)
        kumyk_start, russian_start, pair_end = self.offsets[
            2 * pair : 2 * pair + 3
        ]
        kumyk_tokens, russian_tokens = (
            self.tokens[kumyk_start:russian_start].tolist(),
            self.tokens[russian_start:pair_end].tolist(),
        )
        source_tokens, target_tokens, language_token = (
            (kumyk_tokens, russian_tokens, 5)
            if direction == 0
            else (russian_tokens, kumyk_tokens, 4)
        )
        return (
            torch.tensor([language_token] + source_tokens + [3]),
            torch.tensor([2] + target_tokens + [3]),
        )


    def batch(self, example_indices, device):
        source_tokens, target_tokens = zip(
            *(self.example(example_index) for example_index in example_indices)
        )
        return (
            pad_sequence(source_tokens, batch_first=True).to(device),
            pad_sequence(target_tokens, batch_first=True).to(device),
        )

    def batches(self, budget, seed, limit=None):
        example_indices = list(range(min(len(self), limit or len(self))))
        random_generator = random.Random(seed)
        random_generator.shuffle(example_indices)
        batches = []
        for start in range(0, len(example_indices), 2048):
            sorted_indices = sorted(
                example_indices[start : start + 2048],
                key=lambda example_index: self.lengths[example_index // 2],
            )
            batch = []
            for example_index in sorted_indices:
                if (
                    batch
                    and (len(batch) + 1)
                    * int(self.lengths[example_index // 2])
                    > budget
                ):
                    batches.append(batch)
                    batch = []
                batch.append(example_index)
            if batch:
                batches.append(batch)
        random_generator.shuffle(batches)
        return batches


@torch.inference_mode()
def validate(model, data, device, budget):
    model.eval()
    loss, target_token_count = 0.0, 0
    for example_indices in data.batches(budget, 42):
        source_tokens, target_tokens = data.batch(example_indices, device)
        logits = model(source_tokens, target_tokens[:, :-1])
        loss += torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            target_tokens[:, 1:].reshape(-1),
            ignore_index=0,
            reduction="sum",
        ).item()
        target_token_count += target_tokens[:, 1:].ne(0).sum().item()
    model.train()
    return loss / target_token_count


def _get_args(argv=None):
    load_env()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="artifacts/data")
    parser.add_argument("--output", default="artifacts/model")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=setting("EPOCHS", 10))
    parser.add_argument("--token-budget", type=int, default=setting("TOKEN_BUDGET", 1024))
    parser.add_argument("--accumulate", type=int, default=setting("ACCUMULATE", 4))
    parser.add_argument("--max-steps", type=int, default=setting("MAX_STEPS", 0))
    parser.add_argument("--save-every", type=int, default=setting("SAVE_EVERY", 250))
    parser.add_argument("--eval-every", type=int, default=setting("EVAL_EVERY", 1000))
    parser.add_argument("--resume", action="store_true")

    for name, default in {
        "width": 256, "heads": 4, "layers": 4, "ff": 1024,
        "max_length": 512, "warmup_steps": 1000, "patience": 5,
        "seed": 42, "threads": 6,
        "dropout": 0.1, "learning_rate": 0.0005,
        "weight_decay": 0.01, "label_smoothing": 0.1, "grad_clip": 1.0,
    }.items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(default),
                            default=setting(name.upper(), default))
    args = parser.parse_args(argv)
    for name in ("epochs", "token_budget", "accumulate", "save_every", "eval_every",
                 "width", "heads", "layers", "ff", "max_length", "warmup_steps",
                 "patience", "threads", "learning_rate", "grad_clip"):
        if getattr(args, name) <= 0:
            parser.error(f"{name} must be positive.")
    if args.width % 2 or args.width % args.heads:
        parser.error("width must be even and divisible by heads.")
    if (args.max_steps < 0 or args.weight_decay < 0 or args.seed < 0
            or not 0 <= args.dropout < 1 or not 0 <= args.label_smoothing < 1):
        parser.error("Invalid training settings.")
    return args


def _get_vocab_size(data_directory):
    tokenizer = spm.SentencePieceProcessor(
        model_file=str(data_directory / "tokenizer.model")
    )

    special_token_ids = (
        tokenizer.pad_id(),
        tokenizer.unk_id(),
        tokenizer.bos_id(),
        tokenizer.eos_id(),
        tokenizer.piece_to_id("<2qum>"),
        tokenizer.piece_to_id("<2ru>")
    )

    if special_token_ids != (0, 1, 2, 3, 4, 5):
        raise ValueError(
            f"Unexpected special-token IDs: {special_token_ids}"
        )

    return tokenizer.vocab_size()


def fingerprint_data(data_directory):
    filenames = [
        "tokenizer.model",
        "train.tokens.npy",
        "train.offsets.npy",
        "valid.tokens.npy",
        "valid.offsets.npy"
    ]
    fingerprints = {}
    for filename in filenames:
        with (data_directory / filename).open("rb") as data_file:
            fingerprints[filename] = hashlib.file_digest(
                data_file, "sha256"
            ).hexdigest()
    return fingerprints


def legacy_data_matches(checkpoint, data_directory):
    if "data_fingerprint" in checkpoint:
        return False
    report_path = data_directory / "report.json"
    return (
        report_path.exists()
        and checkpoint.get("data_report") == report_path.read_text()
    )


def resume(output_directory, data_directory, data_fingerprint, args, model, optimizer, device):
    checkpoint = torch.load(
        output_directory / "last.pt",
        map_location="cpu",
        weights_only=False,
    )
    if checkpoint.get(
            "data_fingerprint"
    ) != data_fingerprint and not legacy_data_matches(
        checkpoint, data_directory
    ):
        raise SystemExit("Checkpoint/data mismatch.")
    if (
            checkpoint["args"]["token_budget"] != args.token_budget
            or checkpoint["args"]["accumulate"] != args.accumulate
    ):
        raise SystemExit(
            "Resume requires the same batch budget and accumulation."
        )
    config = dict(checkpoint["config"])
    config.setdefault("max_length", 512)
    if config != model.config:
        raise SystemExit("Resume requires the same model configuration.")
    for name in ("learning_rate", "warmup_steps", "weight_decay", "label_smoothing", "seed", "patience"):
        if name in checkpoint["args"] and checkpoint["args"][name] != getattr(args, name):
            raise SystemExit(f"Resume requires the same {name}.")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    (
        epoch,
        start_batch,
        step,
        best_validation_nll,
        validations_without_improvement,
    ) = (
        checkpoint[k]
        for k in ("epoch", "next_batch", "step", "best", "stale")
    )
    torch.set_rng_state(checkpoint["torch_rng"])
    random.setstate(checkpoint["python_rng"])
    if device.type == "mps" and checkpoint.get("mps_rng") is not None:
        torch.mps.set_rng_state(checkpoint["mps_rng"])
    if device.type == "cuda" and checkpoint.get("cuda_rng") is not None:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])

    return (
        epoch,
        start_batch,
        step,
        best_validation_nll,
        validations_without_improvement,
    )


def save(model, optimizer, args, step, best_validation_nll, output_directory,
         validations_without_improvement, data_fingerprint, current_epoch, next_batch, device, name):
    state = dict(
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        config=model.config,
        args=vars(args),
        epoch=current_epoch,
        next_batch=next_batch,
        step=step,
        best=best_validation_nll,
        stale=validations_without_improvement,
        data_fingerprint=data_fingerprint,
        torch_rng=torch.get_rng_state(),
        python_rng=random.getstate(),
        mps_rng=(
            torch.mps.get_rng_state() if device.type == "mps" else None
        ),
        cuda_rng=(
            torch.cuda.get_rng_state_all()
            if device.type == "cuda"
            else None
        ),
    )
    temporary_path = output_directory / (name + ".tmp")
    torch.save(state, temporary_path)
    os.replace(temporary_path, output_directory / name)


def report(step, start_time, metrics_file, **values):
    values.update(
        step=step, elapsed_seconds=round(time.monotonic() - start_time, 1)
    )
    line = json.dumps(values)
    print(line, flush=True)
    metrics_file.write(line + "\n")


def main(argv=None):
    global STOP
    STOP = False
    args = _get_args(argv)

    # initialization
    device = device_for(args.device)
    data_directory, output_directory = (
        pathlib.Path(args.data),
        pathlib.Path(args.output),
    )

    report_path = data_directory / "report.json"
    if (not report_path.exists()
            or json.loads(report_path.read_text()).get("split_policy") != "train_only_types_v1"):
        raise SystemExit(
            "Data uses an old or unknown split. Prepare it again in a new directory "
            "and choose a fresh --output; vocabulary, idioms and conversation must stay in train."
        )

    torch.set_num_threads(args.threads)
    torch.backends.mha.set_fastpath_enabled(False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_directory.mkdir(parents=True, exist_ok=True)
    if (output_directory / "last.pt").exists() and (not args.resume):
        raise SystemExit(
            "Checkpoint exists: use --resume or a fresh --output."
        )

    # tokenizer loading
    vocab_size = _get_vocab_size(data_directory)

    # model loading/training settings
    model = TranslatorModel(
        vocab_size, width=args.width, heads=args.heads, layers=args.layers,
        ff=args.ff, dropout=args.dropout, max_length=args.max_length
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.98),
        eps=1e-09,
        weight_decay=args.weight_decay,
    )
    training_data, validation_data = (
        Pairs(data_directory, "train"),
        Pairs(data_directory, "valid"),
    )

    for data in (training_data, validation_data):
        if data.lengths.max() > args.max_length:
            raise ValueError("Data exceeds max-length; prepare it again with the same limit.")

    # training initialization
    epoch = 0
    start_batch = 0
    step = 0
    best_validation_nll = float('inf')
    validations_without_improvement = 0

    data_fingerprint = fingerprint_data(data_directory)

    if args.resume:
        (
            epoch,
            start_batch,
            step,
            best_validation_nll,
            validations_without_improvement,
        ) = resume(
            output_directory,
            data_directory,
            data_fingerprint,
            args,
            model,
            optimizer,
            device,
        )

    if validations_without_improvement >= args.patience:
        print("Training already early-stopped. Use a fresh output directory for a new run.")
        return
    if args.max_steps and step >= args.max_steps:
        print("Step limit already reached.")
        return

    metrics_file = (output_directory / "metrics.jsonl").open("a", buffering=1)

    # safe stop
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    start_time = time.monotonic()
    print(
        json.dumps(
            {
                "device": str(device),
                "parameters": sum((p.numel() for p in model.parameters())),
                "args": vars(args),
            }
        ),
        flush=True,
    )

    # training process
    model.train()

    for current_epoch in range(epoch, args.epochs):
        batches = training_data.batches(args.token_budget, args.seed + current_epoch)
        first_batch = start_batch if current_epoch == epoch else 0
        for batch_index in range(first_batch, len(batches), args.accumulate):
            group = batches[batch_index: batch_index + args.accumulate]
            optimizer.zero_grad(set_to_none=True)
            examples = [
                training_data.batch(example_indices, device)
                for example_indices in group
            ]
            target_token_count = sum(
                (
                    target_tokens[:, 1:].ne(0).sum().item()
                    for _, target_tokens in examples
                )
            )
            summed_loss = 0.0
            for source_tokens, target_tokens in examples:
                logits = model(source_tokens, target_tokens[:, :-1])
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, vocab_size),
                    target_tokens[:, 1:].reshape(-1),
                    ignore_index=0,
                    label_smoothing=args.label_smoothing,
                    reduction="sum",
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        "Non-finite loss; previous checkpoint preserved."
                    )
                (loss / target_token_count).backward()
                summed_loss += loss.item()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.grad_clip, error_if_nonfinite=True
            )
            step += 1

            # learning rate update
            learning_rate = args.learning_rate * min(step / args.warmup_steps, math.sqrt(args.warmup_steps / step))
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = learning_rate

            optimizer.step()
            next_batch = batch_index + len(group)

            if step == 1 or step % 10 == 0:
                report(
                    step, start_time, metrics_file,
                    epoch=current_epoch + 1,
                    batch=next_batch,
                    batches=len(batches),
                    train_loss=summed_loss / target_token_count,
                    lr=learning_rate,
                    grad_norm=float(gradient_norm),
                    target_tokens=target_token_count,
                )

            # checkpoints saving
            if (
                step == 10
                or step % args.save_every == 0
                or STOP
                or (args.max_steps and step >= args.max_steps)
            ):
                save(
                    model, optimizer, args, step, best_validation_nll, output_directory,
                    validations_without_improvement, data_fingerprint, current_epoch, next_batch, device,
                    name="last.pt"
                )

            # best checkpoint saving
            if step % args.eval_every == 0 or next_batch == len(batches):
                validation_nll = validate(
                    model, validation_data, device, args.token_budget
                )
                improved = validation_nll < best_validation_nll
                validations_without_improvement = (
                    0 if improved else validations_without_improvement + 1
                )
                if improved:
                    best_validation_nll = validation_nll
                    save(
                        model, optimizer, args, step, best_validation_nll, output_directory,
                        validations_without_improvement, data_fingerprint, current_epoch, next_batch, device,
                        name="best.pt"
                    )

                report(
                    step, start_time, metrics_file,
                    epoch=current_epoch + 1,
                    validation_nll=validation_nll,
                    best_validation_nll=best_validation_nll,
                    validation_examples=len(validation_data),
                )

                save(
                    model, optimizer, args, step, best_validation_nll, output_directory,
                    validations_without_improvement, data_fingerprint, current_epoch, next_batch, device,
                    name="last.pt"
                )

                if validations_without_improvement >= args.patience:
                    report(
                        step, start_time, metrics_file,
                        status="early_stopped"
                    )
                    return

            # safe stop implementation
            if STOP or (args.max_steps and step >= args.max_steps):
                report(
                    step, start_time, metrics_file,
                    status="interrupted" if STOP else "step_limit"
                )
                return

        start_batch = 0

    report(
        step, start_time, metrics_file,
        status="completed"
    )


if __name__ == "__main__":
    main()
