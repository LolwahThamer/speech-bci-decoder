# Decoding attempted speech from brain signals

[![demo](https://github.com/LolwahThamer/speech-bci-decoder/actions/workflows/demo.yml/badge.svg)](https://github.com/LolwahThamer/speech-bci-decoder/actions/workflows/demo.yml)

Neural networks that turn recordings from the speech motor cortex of a man with ALS into phonemes, then words. The best model runs live in your browser.

**[Try the live demo](https://lolwahthamer.github.io/speech-bci-decoder/)** · [Notebook](notebooks/speech_bci_decoder.ipynb)

![The dashboard decoding a held-out recording into the sentence "this is really very good"](assets/decoder.gif)

## Results

The selected model, a GRU with one input layer per recording day, reaches a 16.4% phoneme error rate (PER) and a 26.7% word error rate (WER) on 1,426 held-out sentences.

| Experiment | Dev PER | Test PER | WER, lexicon | WER, bigram LM |
|---|---:|---:|---:|---:|
| **E1 GRU (selected on dev)** | **12.2%** | **16.4%** | **28.7%** | **26.7%** |
| E2 Transformer | 19.0% | 22.9% | 40.1% | 35.8% |
| E3 GRU, no day layers | 16.5% | 20.7% | 34.9% | 33.1% |
| E4 Transformer, no day layers | 15.2% | 17.9% | 32.3% | 29.2% |
| E5 Transformer, strong time masking | 15.4% | 19.1% | 33.7% | 30.2% |

The GRU did better than the Transformer even though both share about 4.4M parameters, because the Transformer overfitted the 7,264 training sentences. Masking 40% of each trial instead of 5% lowered its PER by 3.9 points.

Day layers helped only the GRU: they cut its PER by 4.3 points but raised the Transformer's by 5.0. Later sessions are also harder to decode. The GRU's mean PER per session went from 13.5% in 2023 to 28.0% in 2025.

Some test sentences, with the errors in bold:

| Prompted | Decoded |
|---|---|
| this is really very good | this is really very good |
| you can see the code at this point as well | you can see the **cold** at this point as well |
| he said the decision to part ways was mutual | he said the decision to part ways was **usual** |

## How it works

```mermaid
flowchart LR
    A["Neural input<br/>512 features<br/>every 20 ms"] --> B["Gaussian<br/>smoothing"]
    B --> C["Day layer<br/>one per session"]
    C --> D["Patching<br/>280 ms windows<br/>every 80 ms"]
    D --> E["GRU or<br/>Transformer"]
    E --> F["CTC<br/>phonemes"]
    F --> G["Lexicon +<br/>bigram LM<br/>words"]
```

The recordings don't say when each sound was attempted, so the models are trained with CTC loss, which sums over every possible alignment. A Viterbi search then picks the word sequence that best balances phoneme distance against a bigram language model.

## Run it

### Decode the 24 sample recordings

This works on any laptop, without a GPU or the full dataset.

```bash
git clone https://github.com/LolwahThamer/speech-bci-decoder.git
cd speech-bci-decoder
pip install -r requirements.txt
python scripts/decode_demo.py             # add --trial 10 for one recording
```

The script also checks that its output matches the notebook's PyTorch predictions.

### Open the dashboard locally

```bash
cd docs
python -m http.server 8000                # then open http://localhost:8000
```

### Train the models

The full run takes about 5 hours on a free Kaggle T4 GPU.

1. Join the [Brain-to-Text '25](https://www.kaggle.com/competitions/brain-to-text-25) competition to get the data.
2. In Kaggle, create a notebook and import `notebooks/speech_bci_decoder.ipynb`.
3. Add the competition as an input and set the accelerator to GPU T4.
4. Run all cells. For a quick pipeline test first, set `QUICK_RUN = True` in section 2.

## Repository

```
notebooks/   full project with saved outputs: EDA, training, evaluation, export
scripts/     decode_demo.py, a small CPU version of the full decoder
docs/        browser dashboard, served by GitHub Pages
  model/     exported ONNX model, language model and 24 sample recordings
results/     final results table, library versions and full configuration
```

## Data

[Brain-to-Text '25](https://www.kaggle.com/competitions/brain-to-text-25) (Card et al., 2024): 9,498 labelled sentences from one participant, recorded over 45 sessions and 20 months. The competition's test labels are private, so this project splits the labelled data as follows:

| Split | Trials | Source | Used for |
|---|---:|---|---|
| Train | 7,264 | 90% of the official training files | training |
| Dev | 808 | the other 10%, stratified by session | model and checkpoint selection, language model tuning |
| Test | 1,426 | official validation files | final results |

The full dataset is not included here. The 24 sample recordings come from the test split.

## Limitations

- All data come from one participant, and each model was trained with one random seed.
- The decoder can only output words from its training sentences. 6.7% of the test words are not among them.
- The demo replays recordings. It is not a real-time or clinical system.
- Card et al. report a 2.5% WER with a 5-gram model and large language model rescoring, so a stronger language model is the clearest next step.

## References

1. N. S. Card et al. An accurate and rapidly calibrating speech neuroprosthesis. *N. Engl. J. Med.*, 2024. [Data](https://doi.org/10.5061/dryad.dncjsxm85)
2. F. R. Willett et al. A high-performance speech neuroprosthesis. *Nature*, 2023. (day layers and patching)
3. E. Feghhi et al. Time-masked Transformers with lightweight test-time adaptation for neural speech decoding. [arXiv:2507.02800](https://arxiv.org/abs/2507.02800), 2025. (time masking)

## Author and license

Lolwah Thamer Alenezi, MSc student in Data Science and Artificial Intelligence, Abdullah Al Salem University. Built for DAI 503 Machine Learning, December 2026.

The code is under the [MIT License](LICENSE). The dataset is released as CC0. Bundled libraries and fonts keep their own licenses: ONNX Runtime Web (MIT), [GSAP](https://gsap.com/standard-license), and Fraunces and IBM Plex (SIL OFL, in `docs/fonts/`).
