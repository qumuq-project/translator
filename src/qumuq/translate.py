import argparse
import hashlib
from pathlib import Path

import sentencepiece as spm
import torch

from qumuq.model import TranslatorModel, device_for
from qumuq.prepare import eos_token, ru2qum_token, qum2ru_token


def load_translator(checkpoint_path, tokenizer_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    expected = checkpoint.get("data_fingerprint", {}).get("tokenizer.model")
    if expected and hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() != expected:
        raise ValueError("Checkpoint/tokenizer mismatch.")
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    if (tokenizer.pad_id(), tokenizer.unk_id(), tokenizer.bos_id(), tokenizer.eos_id(),
            tokenizer.piece_to_id("<2qum>"), tokenizer.piece_to_id("<2ru>")) != (0, 1, 2, 3, 4, 5):
        raise ValueError("Unexpected tokenizer special-token IDs.")
    model = TranslatorModel(**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    if tokenizer.vocab_size() != model.config["vocab_size"]:
        raise ValueError("Checkpoint/tokenizer vocabulary mismatch.")
    model.eval()
    return model, tokenizer


def translate(text, direction, model, tokenizer, device, max_length=192):
    if not text.strip():
        raise ValueError("Text must not be empty.")
    language_token = {"ru-qum": ru2qum_token, "qum-ru": qum2ru_token}[direction]
    tokens = [language_token] + tokenizer.encode(text) + [eos_token]
    if len(tokens) > model.positional_encoding.count:
        raise ValueError("Text exceeds max-length; split it into shorter sentences.")
    source = torch.tensor([tokens], dtype=torch.long, device=device)
    generated = model.generate(source, max_length=max_length)[0].tolist()
    if eos_token in generated:
        generated = generated[:generated.index(eos_token)]
    return tokenizer.decode(generated)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    parser.add_argument("--direction", choices=("ru-qum", "qum-ru"), default="ru-qum")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/model/best.pt"))
    parser.add_argument("--tokenizer", type=Path, default=Path("artifacts/data/tokenizer.model"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-length", type=int, default=192)
    args = parser.parse_args()
    device = device_for(args.device)
    model, tokenizer = load_translator(args.checkpoint, args.tokenizer, device)
    print(translate(args.text, args.direction, model, tokenizer, device, args.max_length))


if __name__ == "__main__":
    main()
