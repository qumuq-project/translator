import math

import torch
import torch.nn as nn


__all__ = [
    "PositionalEncoding",
    "TranslatorModel",
    "device_for"
]

from qumuq.prepare import (pad_token,
                           unk_token,
                           bos_token,
                           eos_token,
                           ru2qum_token,
                           qum2ru_token)


class PositionalEncoding(nn.Module):
    def __init__(self,
                 count=512,
                 width=256):
        super().__init__()
        if count <= 0 or width <= 0 or width % 2:
            raise ValueError("Position count must be positive and width must be positive and even.")

        self.count = count
        self.width = width

        self.register_buffer(
            "positional_embedding_table",
            self._get_table()
        )

    def _get_table(self):
        pos = torch.arange(self.count).unsqueeze(1)

        div = torch.exp(
            torch.arange(0, self.width, 2) * (-math.log(10000) / self.width)
        )
        positional_encodings = torch.zeros(self.count, self.width)

        positional_encodings[:, 0::2] = torch.sin(pos * div)
        positional_encodings[:, 1::2] = torch.cos(pos * div)

        return positional_encodings

    def get_positional_encoding(self, position):
        return self.positional_embedding_table[position]


class TranslatorModel(nn.Module):
    def __init__(self,
                 vocab_size,
                 width=256,
                 heads=4,
                 layers=4,
                 ff=1024,
                 dropout=0.1,
                 max_length=512):
        super().__init__()

        self.config = {
            "vocab_size": vocab_size,
            "width": width,
            "heads": heads,
            "layers": layers,
            "ff": ff,
            "dropout": dropout,
            "max_length": max_length
        }

        self.embedding = nn.Embedding(vocab_size, width, padding_idx=0)

        self.positional_encoding = PositionalEncoding(
            count=max_length,
            width=width
        )

        self.dropout = nn.Dropout(p=dropout)

        self.transformer = nn.Transformer(
            d_model=width,
            nhead=heads,
            num_encoder_layers=layers,
            num_decoder_layers=layers,
            dim_feedforward=ff,
            dropout=dropout,
            batch_first=True
        )

        self.output = nn.Linear(width, vocab_size, bias=False)

        # weights tying
        self.output.weight = self.embedding.weight
        nn.init.normal_(self.embedding.weight, mean=0, std=width**(-0.5))

        # padding embedding
        with torch.no_grad():
            self.embedding.weight[0].zero_()

    def prepare_input_embeddings(self, token_ids):
        if token_ids.size(1) > self.positional_encoding.count:
            raise ValueError("Sequence exceeds the model maximum length.")
        token_embeddings = self.embedding(token_ids)
        sequence_length = token_ids.size(1)
        positional_encodings = self.positional_encoding.get_positional_encoding(
            slice(0, sequence_length)
        )

        return self.dropout(
            token_embeddings * math.sqrt(self.config['width']) + positional_encodings
        )

    def forward(self, src, tgt):
        target_length = tgt.size(1)

        causal_mask = torch.triu(
            torch.ones(
                target_length,
                target_length,
                dtype=torch.bool,
                device=tgt.device
            ),
            1
        )

        source_padding_mask = src.eq(0)
        target_padding_mask = tgt.eq(0)

        hidden_states = self.transformer(
            self.prepare_input_embeddings(src),
            self.prepare_input_embeddings(tgt),
            tgt_mask=causal_mask,
            src_key_padding_mask=source_padding_mask,
            tgt_key_padding_mask=target_padding_mask,
            memory_key_padding_mask=source_padding_mask,
        )

        return self.output(hidden_states)

    @torch.inference_mode()
    def generate(self, src, max_length=192):
        if not 1 <= max_length <= self.positional_encoding.count:
            raise ValueError("Generation length must be within the model maximum length.")
        self.eval()
        padding = src.eq(0)

        memory = self.transformer.encoder(
            self.prepare_input_embeddings(src),
            src_key_padding_mask=padding
        )

        batch_size = src.size(0)

        tgt = torch.full(
            size=(batch_size, 1),
            fill_value=bos_token,
            dtype=torch.long,
            device=src.device
        )

        done_with_generation = torch.zeros(
            batch_size,
            dtype=torch.bool,
            device=src.device
        )

        for _ in range(max_length):
            generated_tokens_count = tgt.size(1)

            mask = torch.triu(
                input=torch.ones(
                    generated_tokens_count, generated_tokens_count,
                    dtype=torch.bool,
                    device=src.device
                ),
                diagonal=1
            )
            logits = self.output(
                self.transformer.decoder(
                    self.prepare_input_embeddings(tgt),
                    memory,
                    tgt_mask=mask,
                    memory_key_padding_mask=padding
                )[:, -1]
            )

            logits[:, [
                pad_token,
                unk_token,
                bos_token,
                ru2qum_token,
                qum2ru_token
            ]] = -float('inf')
            token = logits.argmax(-1).masked_fill(
                mask=done_with_generation,
                value=eos_token
            )
            tgt = torch.cat(
                tensors=(tgt, token[:, None]),
                dim=1
            )
            done_with_generation |= token.eq(eos_token)

            if done_with_generation.all():
                break

        return tgt[:, 1:]


def device_for(name='auto'):
    if name != 'auto':
        return torch.device(name)
    return torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')


if __name__ == "__main__":
    translator = TranslatorModel(
        vocab_size=10,
    )
    print(translator.generate(
        src=torch.tensor([
        [4, 6, 3],
        [4, 7, 3],
    ], dtype=torch.long)
    ))
