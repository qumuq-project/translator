import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

import sentencepiece as spm

from qumuq.config import load_env, setting


train_only_types = ("vocabulary", "idioms", "conversation")


pad_token = 0
unk_token = 1
bos_token = 2
eos_token = 3
ru2qum_token = 4
qum2ru_token = 5


def iter_sentences(records):
    for record in records:
        yield record["qum"]
        yield record["ru"]


def train_tokenizer(
        training_records,
        output_directory,
        vocab_size=16000):
    output_directory.mkdir(parents=True, exist_ok=True)

    spm.SentencePieceTrainer.train(
        sentence_iterator=iter_sentences(training_records),
        model_prefix=str(output_directory / "tokenizer"),
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=1.0,
        byte_fallback=True,
        pad_id=pad_token,
        unk_id=unk_token,
        bos_id=bos_token,
        eos_id=eos_token,
        user_defined_symbols=["<2qum>", "<2ru>"],
        num_threads=6,
        hard_vocab_limit=False
    )

    return spm.SentencePieceProcessor(
        model_file=str(output_directory / "tokenizer.model")
    )

def read_dataset(dataset_path):
    with dataset_path.open(encoding="utf-8") as dataset_file:
        records = []
        seen = {}
        for number, line in enumerate(dataset_file, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at line {number}") from error
            if not isinstance(record, dict) or any(
                not isinstance(record.get(language), str) or not record[language].strip()
                for language in ("qum", "ru")
            ):
                raise ValueError(f"Expected non-empty qum and ru strings at line {number}")
            record = dict(record)
            for language in ("qum", "ru"):
                record[language] = " ".join(record[language].split())
            if "type" in record and not isinstance(record["type"], str):
                raise ValueError(f"Expected a string type at line {number}")
            pair = (record["qum"], record["ru"])
            if pair not in seen:
                seen[pair] = len(records)
                records.append(record)
            elif record.get("type") in train_only_types:
                # A dictionary or phrase pair must stay in train even if it also appears in prose.
                records[seen[pair]] = record
        return records

def split_dataset(records, validation_size=2000, test_size=2000, seed=42):
    if validation_size <= 0 or test_size <= 0:
        raise ValueError("Validation and test sizes must be positive.")

    required_records = [record for record in records if record.get("type") in train_only_types]
    required_qum = {record["qum"] for record in required_records}
    required_ru = {record["ru"] for record in required_records}
    training_records, remaining_records = [], []
    for record in records:
        if record["qum"] in required_qum or record["ru"] in required_ru:
            training_records.append(record)
        else:
            remaining_records.append(record)

    if validation_size + test_size > len(remaining_records):
        raise ValueError("Not enough non-dictionary records for validation and test.")
    random_generator = random.Random(seed)
    random_generator.shuffle(remaining_records)
    training_start = validation_size + test_size
    training_records.extend(remaining_records[training_start:])
    if not training_records:
        raise ValueError("At least one pair must remain in the training set.")
    random_generator.shuffle(training_records)
    return {
        "train": training_records,
        "valid": remaining_records[:validation_size],
        "test": remaining_records[validation_size:training_start],
    }

def encode_dataset(records, tokenizer, output_directory, split_name):
    token_ids = []
    offsets = [0]
    dataset_path = output_directory / f"{split_name}.jsonl"

    with dataset_path.open("w", encoding="utf-8") as dataset_file:
        for record in records:
            for language in ("qum", "ru"):
                sentence_token_ids = tokenizer.encode(record[language])
                token_ids.extend(sentence_token_ids)
                offsets.append(len(token_ids))

            serialized_record = json.dumps(record, ensure_ascii=False)
            dataset_file.write(serialized_record + "\n")

    np.save(
        output_directory / f"{split_name}.tokens.npy",
        np.asarray(token_ids, dtype=np.int32),
    )
    np.save(
        output_directory / f"{split_name}.offsets.npy",
        np.asarray(offsets, dtype=np.int64),
    )


def main(argv=None):
    load_env()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", type=Path, default=Path("datasets/qumuq.jsonl")
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--validation-size", type=int, default=setting("VALIDATION_SIZE", 2000))
    parser.add_argument("--test-size", type=int, default=setting("TEST_SIZE", 2000))
    parser.add_argument("--vocab-size", type=int, default=setting("VOCAB_SIZE", 16000))
    parser.add_argument("--seed", type=int, default=setting("SEED", 42))
    parser.add_argument("--max-length", type=int, default=setting("MAX_LENGTH", 512))
    args = parser.parse_args(argv)
    if args.max_length < 3 or args.vocab_size < 262:
        parser.error("max-length must be at least 3 and vocab-size at least 262.")

    output_directory = args.output
    if output_directory.exists() and any(output_directory.iterdir()):
        raise FileExistsError("Choose an empty output directory.")

    records = read_dataset(args.dataset)
    datasets = split_dataset(
        records,
        validation_size=args.validation_size,
        test_size=args.test_size,
        seed=args.seed,
    )

    output_directory.mkdir(parents=True, exist_ok=True)
    tokenizer = train_tokenizer(
        datasets["train"], output_directory, vocab_size=args.vocab_size
    )

    report = {
        "input_pairs": len(records), "max_length": args.max_length,
        "split_policy": "train_only_types_v1", "train_only_types": train_only_types,
        "seed": args.seed, "types": dict(Counter(record.get("type", "untyped") for record in records)),
        "splits": {}
    }
    for split_name, split_records in datasets.items():
        filtered_records = [
            record for record in split_records
            if all(len(tokenizer.encode(record[language])) + 2 <= args.max_length
                   for language in ("qum", "ru"))
        ]
        required_pairs = {(record["qum"], record["ru"]) for record in split_records
                          if record.get("type") in train_only_types}
        kept_pairs = {(record["qum"], record["ru"]) for record in filtered_records}
        if not required_pairs <= kept_pairs:
            raise ValueError("A required training pair exceeds max-length; increase it instead of dropping the pair.")
        if not filtered_records:
            raise ValueError(f"No usable pairs in {split_name}; adjust split sizes or max-length.")
        encode_dataset(filtered_records, tokenizer, output_directory, split_name)
        report["splits"][split_name] = {
            "pairs": len(filtered_records),
            "too_long": len(split_records) - len(filtered_records),
            "types": dict(Counter(record.get("type", "untyped") for record in filtered_records))
        }
    (output_directory / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
