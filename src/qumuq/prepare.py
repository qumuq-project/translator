import argparse
import json
import random
from pathlib import Path

import numpy as np

import sentencepiece as spm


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
        return [json.loads(line) for line in dataset_file]

def split_dataset(records, validation_size=2000, test_size=2000, seed=42):
    if validation_size < 0 or test_size < 0:
        raise ValueError("Split sizes must be non-negative.")

    if validation_size + test_size >= len(records):
        raise ValueError("At least one pair must remain in the training set.")

    shuffled_records = records.copy()
    random.Random(seed).shuffle(shuffled_records)

    test_start = validation_size
    training_start = validation_size + test_size

    return {
        "train": shuffled_records[training_start:],
        "valid": shuffled_records[:test_start],
        "test": shuffled_records[test_start:training_start],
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", type=Path, default=Path("datasets/qumuq.jsonl")
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--validation-size", type=int, default=2000)
    parser.add_argument("--test-size", type=int, default=2000)
    parser.add_argument("--vocab-size", type=int, default=16000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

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

    for split_name, split_records in datasets.items():
        encode_dataset(split_records, tokenizer, output_directory, split_name)


if __name__ == "__main__":
    main()



