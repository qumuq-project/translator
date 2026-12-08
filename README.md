# Qumuq-Translator (qumuq:10M-v1)

[README on english](https://github.com/qumuq-project/translator/blob/main/README-en.md)

## Аннотация
Русско-кумыкский переводчик, построенный на архитектуре Encoder-Decoder из оригинальной работы [Attention Is All You Need (Vaswani et. al, 2017)](https://arxiv.org/abs/1706.03762). Обучен на собранном датасете из 860К+ параллельных русско-кумыкских записей, взятых из газет, книг, учебников, словарей и переведенных на русский язык с помощью Gemini.

## Архитектура
Датасет токенизировался с помощью SentencePiece BPE с размером словаря 16 000 (общий на оба языка). Подробная конфигурация представлена ниже:
<table>
  <thead>
    <tr>
      <th>Параметр</th>
      <th>Значение</th>
      <th>Параметр .env</th>
      <th>Аргумент CLI</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Размерность эмбеддинга</td>
      <td>256</td>
      <td><code>WIDTH</code></td>
      <td><code>--width</code></td>
    </tr>
    <tr>
      <td>Слоев в Encoder и Decoder</td>
      <td>4</td>
      <td><code>LAYERS</code></td>
      <td><code>--layers</code></td>
    </tr>
    <tr>
      <td>Голов внимания</td>
      <td>4</td>
      <td><code>HEADS</code></td>
      <td><code>--heads</code></td>
    </tr>
    <tr>
      <td>Размерность головы внимания</td>
      <td>256/4=64</td>
      <td colspan="2"><em>вычисляется автоматически</em></td>
    </tr>
    <tr>
      <td>Параметры FNN</td>
      <td>1024, ReLU</td>
      <td><code>FF</code> (<code>=1024</code>)</td>
      <td><code>--ff</code> (<code>1024</code>)</td>
    </tr>
    <tr>
      <td>Позиционное кодирование</td>
      <td>синусоидальное (фиксированное)</td>
      <td colspan="2"><em>нет; задается в коде</em></td>
    </tr>
    <tr>
      <td>Макс. длина последовательности</td>
      <td>512 токенов</td>
      <td><code>MAX_LENGTH</code></td>
      <td><code>--max-length</code></td>
    </tr>
    <tr>
      <td>Weights-Tying</td>
      <td>есть</td>
      <td colspan="2"><em>нет; задается в коде</em></td>
    </tr>
     <tr>
      <td>Размер словаря SP-BPE</td>
      <td>16 000</td>
      <td><code>VOCAB_SIZE</code> (<code>=16000</code>)</td>
      <td colspan="2"><em>нет</em></td>
    </tr>
  </tbody>
</table>



## Датасет
Датасет собирался с нуля. Опубликован в [Kaggle](https://www.kaggle.com/datasets/osmanof/qumuq-a-kumykrussian-parallel-corpus); по ссылке можно найти более подробную информацию о его структуре. Также скачать датасет можно по [этой ссылке Huggingface](https://huggingface.co/datasets/osmanof/qumuq/blob/main/qumuq_pc.jsonl) (что и делается в коде).

## Запуск

Запуск всего пайплайна реализован в `train.py`:

```bash
uv sync
uv run python train.py
```
### GPU/CPU
Проект разрабатывался на Macbook Pro с MPS, обучение также проводилось на нем. Однако, если есть доступ к CUDA, `train.py` выберет его. Если же CUDA нет, он начнет искать MPS. Если и MPS не найдется, обучение будет проходить на CPU (думаю, он точно найдется).

### Тест
При запуске пайплайна train.py выполнит три шага на небольшом тестовом корпусе с уменьшенным числом батчей. Если все пройдет успешно и без ошибок, загрузится весь датасет из [Huggingface](https://huggingface.co/datasets/osmanof/qumuq/blob/main/qumuq_pc.jsonl) и запустится обучение на нем (ссылка размещена в `DATASET_URL` в файле `.env`. После проверки тестовый корпус удалится.

### Конфигурации обучения

#### Параметры оптимизатора
Используется оптимизатор AdamW со следующими параметрами:

<table>
  <thead>
    <tr>
      <th align="left">Параметр</th>
      <th align="left">Значение</th>
      <th align="left">Параметр .env</th>
      <th align="left">Аргумент CLI</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Эпох</td>
      <td>10</td>
      <td><code>EPOCHS</code></td>
      <td><code>--epochs</code></td>
    </tr>
    <tr>
      <td>β<sub>1</sub> и β<sub>2</sub></td>
      <td>0.9 и 0.98</td>
      <td colspan="2" align="center"><em>нет; задается в коде</em></td>
    </tr>
    <tr>
      <td>Learning rate</td>
      <td>макс. 0.0005</td>
      <td><code>LEARNING_RATE</code></td>
      <td><code>--learning-rate</code></td>
    </tr>
    <tr>
      <td>ε</td>
      <td>10<sup>-9</sup></td>
      <td colspan="2" align="center"><em>нет; задается в коде</em></td>
    </tr>
    <tr>
      <td>Weight decay</td>
      <td>0.01</td>
      <td><code>WEIGHT_DECAY</code></td>
      <td><code>--weight-decay</code></td>
    </tr>
    <tr>
      <td>Warmup</td>
      <td>1000 шагов</td>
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
      <td>Gradient-norm clip</td>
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
      <td>Накопление градиентов</td>
      <td>4 батча</td>
      <td><code>ACCUMULATE</code></td>
      <td><code>--accumulate</code></td>
    </tr>
  </tbody>
</table>



#### Параметры обучения

<table>
  <thead>
    <tr>
      <th align="left">Параметр</th>
      <th align="left">Значение</th>
      <th align="left">Параметр .env</th>
      <th align="left">Аргумент CLI</th>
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
      <td>CPU потоков</td>
      <td>6</td>
      <td><code>THREADS</code></td>
      <td><code>--threads</code></td>
    </tr>
    <tr>
      <td>Устройство</td>
      <td>в след. порядке: CUDA, MPS, CPU</td>
      <td><em>нет</em></td>
      <td><code>--device</code></td>
    </tr>
    <tr>
      <td>Early stopping</td>
      <td>5 валидаций без улучшения</td>
      <td><code>PATIENCE</code></td>
      <td><code>--patience</code></td>
    </tr>
    <tr>
      <td>Checkpoint saving каждые</td>
      <td>250 шагов; через первые 10 шагов</td>
      <td><code>SAVE_EVERY</code></td>
      <td><code>--save-every</code></td>
    </tr>
    <tr>
      <td>Валидация каждые</td>
      <td>1000 шагов и в конце эпохи</td>
      <td><code>EVAL_EVERY</code></td>
      <td><code>--eval-every</code></td>
    </tr>
    <tr>
      <td>Макс. число шагов</td>
      <td>0 (т.е. нет ограничений на число шагов)</td>
      <td><code>MAX_STEPS</code></td>
      <td><code>--max-steps</code></td>
    </tr>
  </tbody>
</table>


#### Продолжение обучения
Если `train.py` увидит файл `last.pt` в папке `--output` и если не менялись защищенные поля, то обучение продолжится автоматически. К защищенным полям относятся все параметры архитектуры (например, количество слоев/голов), а также все настройки обучения, кроме `Gradient-norm clip` и количества эпох.

### Рекомендации
По опыту обучения переводчика с большим числом параметров, рекомендую увеличить значение early stopping, если планируете увеличивать количество параметров, поскольку возможна ложная ранняя остановка. В конкретно этой реализации ложных ранних остановок не наблюдалось.

Важно отметить, что остановка обучения на середине эпохи может ухудшить качество модели. Зачастую 100% предыдущей эпохи лучше, чем 40% текущей (но может быть хуже, чем 80-90% текущей).

### Команды

Используется Python 3.11+. Примеры команд:
```bash
python train.py --smoke-only
python train.py --dataset datasets/qumuq.jsonl
python train.py --dataset-url https://example.com/qumuq.jsonl
python train.py --max-steps 1000 --save-every 100 --eval-every 250
python train.py --token-budget 1024 --accumulate 4 --epochs 20
python train.py --device cpu --smoke-steps 2
python train.py --training-help
```

Повторный запуск команды обучения автоматически продолжает `last.pt`, пропуская тест,
скачивание и подготовку. После Ctrl+C состояние сохраняется в конце текущего шага (безопасная остановка).

Остальные команды доступны отдельно:

```bash
uv run python -m qumuq.prepare
uv run python -m qumuq.train
uv run python -m qumuq.train --resume
uv run python -m qumuq.translate "Привет" --direction ru-qum
uv run --extra eval python -m qumuq.evaluate
```

Корпус нужно положить в `datasets/qumuq.jsonl`: одна пара на строку.

```json
{"qum": "Салам", "ru": "Привет"}
```

## Обучение
Обучение сохраняет `last.pt`, `best.pt` и `metrics.jsonl` в `artifacts/model`.
Ctrl+C сохраняет состояние после текущего шага. Для нового обучения можно указать
другой `--output`. Если была раняя остановка, продолжение не запустится.

Устройство выбирается автоматически: CUDA, MPS или CPU. Можно передать
`--device cpu`. При нехватке памяти можно уменьшить `TOKEN_BUDGET` и увеличить `ACCUMULATE`.

## Метрики
На 679 тестовой паре замерены BLEU/chrF:
| Русский -> Кумыкский | Кумыкский -> Русский |
|--|--|
| 22,08 / 56,72 | 23,86 / 51,83 |

