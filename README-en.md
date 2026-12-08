# Qumuq-Translator (qumuq:10M-v1)

[README на русском](https://github.com/qumuq-project/translator/blob/main/README.md)

## Abstract
A Russian–Kumyk translator based on the encoder–decoder architecture introduced in the original paper [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762). The model was trained on a custom dataset of over 860K parallel Russian–Kumyk sentence pairs collected from newspapers, books, textbooks, and dictionaries and translated into Russian using Gemini.

## Architecture
The dataset was tokenized using SentencePiece BPE with a shared vocabulary of 16,000 tokens for both languages. The detailed configuration is provided below:
<table>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Value</th>
      <th>.env variable</th>
      <th>CLI argument</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Embedding dimension</td>
      <td>256</td>
      <td><code>WIDTH</code></td>
      <td><code>--width</code></td>
    </tr>
    <tr>
      <td>Layers in each encoder and decoder</td>
      <td>4</td>
      <td><code>LAYERS</code></td>
      <td><code>--layers</code></td>
    </tr>
    <tr>
      <td>Attention heads</td>
      <td>4</td>
      <td><code>HEADS</code></td>
      <td><code>--heads</code></td>
    </tr>
    <tr>
      <td>Attention head dimension</td>
      <td>256/4=64</td>
      <td colspan="2"><em>computed automatically</em></td>
    </tr>
    <tr>
      <td>FFN configuration</td>
      <td>1024, ReLU</td>
      <td><code>FF</code> (<code>=1024</code>)</td>
      <td><code>--ff</code> (<code>1024</code>)</td>
    </tr>
    <tr>
      <td>Positional encoding</td>
      <td>Sinusoidal (fixed)</td>
      <td colspan="2"><em>not configurable; defined in code</em></td>
    </tr>
    <tr>
      <td>Maximum sequence length</td>
      <td>512 tokens</td>
      <td><code>MAX_LENGTH</code></td>
      <td><code>--max-length</code></td>
    </tr>
    <tr>
      <td>Weight tying</td>
      <td>Enabled</td>
      <td colspan="2"><em>not configurable; defined in code</em></td>
    </tr>
    <tr>
      <td>SentencePiece BPE vocabulary size</td>
      <td>16,000</td>
      <td><code>VOCAB_SIZE</code> (<code>=16000</code>)</td>
      <td><em>not available</em></td>
    </tr>
  </tbody>
</table>

## Dataset
The dataset was built from scratch and published on [Kaggle](https://www.kaggle.com/datasets/osmanof/qumuq-a-kumykrussian-parallel-corpus), where more detailed information about its structure is available. The dataset can also be downloaded directly from [Hugging Face](https://huggingface.co/datasets/osmanof/qumuq/blob/main/qumuq_pc.jsonl), as is done in the code.

## Getting Started

The entire pipeline is launched through `train.py`:

```bash
uv sync
uv run python train.py
```

### GPU/CPU
The project was developed and trained on a MacBook Pro using MPS. However, if CUDA is available, `train.py` will select it first. Otherwise, it will check for MPS. If neither CUDA nor MPS is available, training will run on the CPU (which should certainly be available).

### Smoke Test
When the pipeline is launched, `train.py` runs three training steps on a small test corpus with a reduced number of batches. If the test completes successfully without errors, the full dataset is downloaded from [Hugging Face](https://huggingface.co/datasets/osmanof/qumuq/blob/main/qumuq_pc.jsonl), and training begins on it. The dataset URL is specified in the `DATASET_URL` variable in the `.env` file. The test corpus is deleted after the smoke test.

### Training Configuration

#### Optimizer Parameters
The AdamW optimizer is used with the following parameters:

<table>
  <thead>
    <tr>
      <th align="left">Parameter</th>
      <th align="left">Value</th>
      <th align="left">.env variable</th>
      <th align="left">CLI argument</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Epochs</td>
      <td>10</td>
      <td><code>EPOCHS</code></td>
      <td><code>--epochs</code></td>
    </tr>
    <tr>
      <td>β<sub>1</sub> and β<sub>2</sub></td>
      <td>0.9 and 0.98</td>
      <td colspan="2" align="center"><em>not configurable; defined in code</em></td>
    </tr>
    <tr>
      <td>Learning rate</td>
      <td>Max. 0.0005</td>
      <td><code>LEARNING_RATE</code></td>
      <td><code>--learning-rate</code></td>
    </tr>
    <tr>
      <td>ε</td>
      <td>10<sup>-9</sup></td>
      <td colspan="2" align="center"><em>not configurable; defined in code</em></td>
    </tr>
    <tr>
      <td>Weight decay</td>
      <td>0.01</td>
      <td><code>WEIGHT_DECAY</code></td>
      <td><code>--weight-decay</code></td>
    </tr>
    <tr>
      <td>Warmup</td>
      <td>1,000 steps</td>
      <td><code>WARMUP_STEPS</code></td>
      <td><code>--warmup-steps</code></td>
    </tr>
    <tr>
      <td>Label smoothing</td>
      <td>0.1</td>
      <td><code>LABEL_SMOOTHING</code></td>
      <td><code>--label-smoothing</code></td>
    </tr>
    <tr>
      <td>Dropout</td>
      <td>0.1</td>
      <td><code>DROPOUT</code></td>
      <td><code>--dropout</code></td>
    </tr>
    <tr>
      <td>Gradient norm clipping</td>
      <td>1.0</td>
      <td><code>GRAD_CLIP</code></td>
      <td><code>--grad-clip</code></td>
    </tr>
    <tr>
      <td>Token budget</td>
      <td>1024</td>
      <td><code>TOKEN_BUDGET</code></td>
      <td><code>--token-budget</code></td>
    </tr>
    <tr>
      <td>Gradient accumulation</td>
      <td>4 batches</td>
      <td><code>ACCUMULATE</code></td>
      <td><code>--accumulate</code></td>
    </tr>
  </tbody>
</table>

#### Training Parameters

<table>
  <thead>
    <tr>
      <th align="left">Parameter</th>
      <th align="left">Value</th>
      <th align="left">.env variable</th>
      <th align="left">CLI argument</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Seed</td>
      <td>42</td>
      <td><code>SEED</code></td>
      <td><code>--seed</code></td>
    </tr>
    <tr>
      <td>CPU threads</td>
      <td>6</td>
      <td><code>THREADS</code></td>
      <td><code>--threads</code></td>
    </tr>
    <tr>
      <td>Device</td>
      <td>In order of priority: CUDA, MPS, CPU</td>
      <td><em>not available</em></td>
      <td><code>--device</code></td>
    </tr>
    <tr>
      <td>Early stopping</td>
      <td>5 validation runs without improvement</td>
      <td><code>PATIENCE</code></td>
      <td><code>--patience</code></td>
    </tr>
    <tr>
      <td>Checkpoint saving frequency</td>
      <td>Every 250 steps; also after the first 10 steps</td>
      <td><code>SAVE_EVERY</code></td>
      <td><code>--save-every</code></td>
    </tr>
    <tr>
      <td>Validation frequency</td>
      <td>Every 1,000 steps and at the end of each epoch</td>
      <td><code>EVAL_EVERY</code></td>
      <td><code>--eval-every</code></td>
    </tr>
    <tr>
      <td>Maximum number of steps</td>
      <td>0 (i.e., no limit on the number of steps)</td>
      <td><code>MAX_STEPS</code></td>
      <td><code>--max-steps</code></td>
    </tr>
  </tbody>
</table>

#### Resuming Training
If `train.py` detects a `last.pt` file in the `--output` directory and none of the protected configuration fields have been modified, training will resume automatically. Protected fields include all architecture parameters (e.g., the number of layers and attention heads), as well as all training settings except gradient norm clipping and the number of epochs.

### Recommendations
Based on my experience training a translator with a larger number of parameters, I recommend increasing the early stopping patience when scaling up the model, as premature early stopping may occur. No premature early stopping was observed in this particular implementation.

It is worth noting that stopping training midway through an epoch may reduce model quality. The model at the end of the previous epoch (100%) often performs better than at 40% of the current epoch, but may perform worse than at 80–90% of the current epoch.

### Commands

Python 3.11+ is required. Example commands:

```bash
python train.py --smoke-only
python train.py --dataset datasets/qumuq.jsonl
python train.py --dataset-url https://example.com/qumuq.jsonl
python train.py --max-steps 1000 --save-every 100 --eval-every 250
python train.py --token-budget 1024 --accumulate 4 --epochs 20
python train.py --device cpu --smoke-steps 2
python train.py --training-help
```

Running the training command again automatically resumes training from `last.pt`, skipping the smoke test, dataset download, and preparation. Pressing Ctrl+C saves the training state at the end of the current step, allowing for a safe interruption.

The remaining commands can also be run separately:

```bash
uv run python -m qumuq.prepare
uv run python -m qumuq.train
uv run python -m qumuq.train --resume
uv run python -m qumuq.translate "Привет" --direction ru-qum
uv run --extra eval python -m qumuq.evaluate
```

The corpus should be placed in `datasets/qumuq.jsonl`, with one sentence pair per line.

```json
{"qum": "Салам", "ru": "Привет"}
```

## Training
Training saves `last.pt`, `best.pt`, and `metrics.jsonl` in `artifacts/model`.
Pressing Ctrl+C saves the training state after the current step. To start a new training run, specify a different `--output` directory. If early stopping was triggered, training will not resume.

The device is selected automatically: CUDA, MPS, or CPU. You can explicitly specify `--device cpu`. If memory is insufficient, decrease `TOKEN_BUDGET` and increase `ACCUMULATE`.

## Metrics
BLEU and chrF scores were measured on 679 test sentence pairs:

| Russian → Kumyk | Kumyk → Russian |
|--|--|
| 22.08 / 56.72 | 23.86 / 51.83 |
