import argparse
import json
from pathlib import Path

from qumuq.model import device_for
from qumuq.prepare import read_dataset
from qumuq.translate import load_translator, translate


def main():
    from sacrebleu.metrics import BLEU, CHRF

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("artifacts/data/test.jsonl"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/model/best.pt"))
    parser.add_argument("--tokenizer", type=Path, default=Path("artifacts/data/tokenizer.model"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = device_for(args.device)
    model, tokenizer = load_translator(args.checkpoint, args.tokenizer, device)
    records = read_dataset(args.data)
    if not records:
        raise ValueError("Evaluation data is empty.")
    for source, target in (("ru", "qum"), ("qum", "ru")):
        predictions = [
            translate(record[source], f"{source}-{target}", model, tokenizer,
                      device, model.positional_encoding.count)
            for record in records
        ]
        references = [[record[target] for record in records]]
        bleu, chrf = BLEU(), CHRF()
        print(json.dumps({
            "direction": f"{source}-{target}", "pairs": len(records),
            "bleu": bleu.corpus_score(predictions, references).score,
            "chrf": chrf.corpus_score(predictions, references).score,
            "bleu_signature": str(bleu.get_signature()),
            "chrf_signature": str(chrf.get_signature()),
        }))


if __name__ == "__main__":
    main()
