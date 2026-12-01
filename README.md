<div align="center">

# Swarit Indic Talk <img src="https://img.shields.io/badge/Rebuild-B23A48?style=for-the-badge" alt="Rebuild" height="34" align="center">

### Rebuilding a weights-only multilingual voice assistant into a working, tested system

[![Report](https://img.shields.io/badge/Report-PDF-B23A48?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](report/Swarit_Indic_Talk_Report.pdf)
[![Kaggle Demo](https://img.shields.io/badge/Kaggle-Demo_Notebook-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/jyothiradithyalingam/swarit-05-demo)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-Model-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/VectorNotion/swarit-indic-talk)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-4.57_%7C_5.x-FF9D00?style=flat-square)
![Gradio](https://img.shields.io/badge/Gradio-6-F97316?style=flat-square&logo=gradio&logoColor=white)
![Languages](https://img.shields.io/badge/Languages-12-2E7D32?style=flat-square)
![Hardware](https://img.shields.io/badge/GPU-2_x_NVIDIA_T4-76B900?style=flat-square&logo=nvidia&logoColor=white)
![Status](https://img.shields.io/badge/Status-Working_demo%2C_tested-2E7D32?style=flat-square)

**Assamese · Bengali · English · Gujarati · Hindi · Kannada · Malayalam · Marathi · Odia · Punjabi · Tamil · Telugu**

| Real-speech CER | Indic CER after recovery | Time per spoken turn | Languages end to end |
|:---:|:---:|:---:|:---:|
| **0.03 – 0.11** | **1.32 → 0.19** | **~16 s** | **12 / 12** |

[Overview](#overview) · [Method](#method) · [Results](#results) · [Kaggle notebooks](#kaggle-notebooks) · [Reproducing](#reproducing) · [Limitations](#limitations)

</div>

---

## Overview

Swarit Indic Talk is a speech-in, speech-out assistant for 12 languages. It was published at [`VectorNotion/swarit-indic-talk`](https://huggingface.co/VectorNotion/swarit-indic-talk) as a single 14.3 GB weights file, with no inference code, no tokenizers, no runtime configuration and no documentation of its custom compressed formats. As released, the model cannot be run.

This repository reconstructs every missing piece and runs the system as a working, tested voice assistant on free Kaggle GPUs. The full write-up is in the [project report](report/Swarit_Indic_Talk_Report.pdf).

## Abstract

We recover every missing component needed to run the system end to end. We do this from the released weights and the public upstream base models only, with no retraining.

- **Vocabulary.** The extended vocabulary of 33,724 new Indic tokens is reconstructed from the embedding geometry. Average Indic character error rate (CER) drops from 1.32 to about 0.19.
- **Weight formats.** Two custom 4-bit weight formats are decoded and checked against the upstream weights, with correlations of 0.989 and 0.994.
- **Settings.** Hidden runtime settings are identified empirically: adapter strength, classifier label order, and speech-synthesis language codes.
- **System.** The components are assembled into a hands-free voice assistant.

On real human speech through the full pipeline, speech recognition CER is 0.03–0.11 across the five languages tested. All 12 languages complete a full spoken turn. A turn takes about 16 s on 2 x NVIDIA T4. Four of the five released components are recovered. The fifth, a conversation-state module, cannot be interpreted, because its output label names were never published.

## System components

| Component | Upstream base | Role | Status |
|---|---|---|---|
| Speech recognition | [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | Speech to text, language tag | Recovered |
| Response model | [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) + Swarit LoRA | Short reply in the user's language | Recovered |
| Speech synthesis | [Qwen/Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) | Text to speech, two speaker voices | Recovered |
| Conversation detector | [facebook/wav2vec2-xls-r-300m](https://huggingface.co/facebook/wav2vec2-xls-r-300m) | Language ID, speech activity, end of turn | Recovered |
| Conversation state | [joeddav/xlm-roberta-large-xnli](https://huggingface.co/joeddav/xlm-roberta-large-xnli) | Goal and slot tracking | Not recoverable (no label names) |

## Method

### 1. Vocabulary recovery

The speech recognition and synthesis models extend the Qwen vocabulary with 33,724 Indic tokens. The tokenizer that defines these tokens was not released.

**Key observation.** Each new token embedding stays close to the mean of the base-vocabulary embeddings of the string it represents (median cosine similarity 0.92). This means the new rows were initialised as sub-token means and only lightly fine-tuned.

**Procedure.** We build about 2 million candidate strings from Indic text. We then match each new row to its nearest candidate mean. This takes three iterations:

| Version | Change | Avg. Indic CER |
|---|---|---|
| v1 | Nearest neighbour on cosine similarity | 1.32 |
| v2 | CSLS hubness penalty plus one-to-one string assignment | 0.23 |
| v3 | Anagram ties broken by corpus frequency (mean pooling ignores character order) | 0.21 |

- **Why v2 was needed.** In v1, one hub string matched 9,133 of the 33,724 rows.
- **Final setting.** The demo uses v3 by default and v2 for Assamese and Odia, where v2 measures better. This brings the average Indic CER to about 0.19.

Implementation: `lib/swarit_vocab.py` (`recover_v2`, `build_candidates_freq`, `dedupe_anagrams`).

### 2. Decoding the 4-bit formats

Two parts are stored in an undocumented 4-bit packing:

- the Gemma per-layer embeddings;
- the whole detector.

We unpacked each one under every plausible convention and correlated the result with the upstream weights. One convention fits both formats:

| Tensor group | Rule | Correlation with upstream |
|---|---|---|
| Gemma per-layer embeddings | `(q - 8) * scale` | 0.989 |
| Detector (wav2vec2 + heads) | `(q - 8) * scale`, low nibble first, row-major, group size 32 | 0.994 |

Incorrect conventions scored near 0, or as low as -0.45.

Implementation: `lib/swarit_gemma.py`, `lib/swarit_detector.py`.

### 3. Hidden settings

- **LoRA scale.** We scanned the scale against the negative log-likelihood of a reference agent reply. Scale 2 is best (NLL 1.56, compared with 1.94 at 0). At scale 6 and above the replies degenerate, and at 12 they are empty.
- **Detector labels.**
  - The language head uses alphabetical ISO order. It reaches 86.7% accuracy on 120 FLEURS clips.
  - Voice activity class 1 is speech: probability 0.79 for speech against 0.03 for silence.
  - Turn class 1 is "complete": 0.83 for complete turns against 0.26 for cut-off ones.
- **Synthesis language codes.**
  - We synthesised each sentence under all 11 candidate codes, transcribed it back, and assigned codes by minimum round-trip CER.
  - The best text encoding was chosen per language in the same way.

### 4. Runtime

The speech models need `transformers` 4.57, while Gemma 4 needs 5.x. The system therefore runs as two processes:

- **Speech server** (`lib/speech_server.py`): an HTTP service running on the older library.
- **Main notebook process:** runs Gemma and the detector.

Two further details:

- Speech synthesis runs in fp32, because fp16 produced invalid values on T4.
- A custom code-predictor loop replaces `generate()` and gives identical output.

## Results

All numbers come from the Kaggle runs linked below. Raw outputs are in `notebooks/*/results/`.

**Speech recognition on real speech (FLEURS), full demo pipeline**

| Language | English | Tamil | Telugu | Bengali | Hindi |
|---|---|---|---|---|---|
| CER | 0.03 | 0.03 | 0.09 | 0.10 | 0.11 |

The language tag was correct in 5 of 5 cases.

**Speech recognition, all languages (10 FLEURS test clips each, final vocabulary)**

| bn | hi | te | pa | as | ml | mr | kn | gu | ta | or | en |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.08 | 0.09 | 0.15 | 0.17 | 0.17 | 0.19 | 0.19 | 0.20 | 0.22 | 0.28 | 0.28 | 0.04 |

**Latency per spoken turn** (average of 12 turns, 2 x T4)

| Detector | Speech recognition | Gemma reply | Speech synthesis | Total |
|---|---|---|---|---|
| 0.1 s | 1.1 s | 3.8 s | 11.2 s | 16.1 s (for about 5.5 s of reply audio) |

**End-to-end tests**

- 12 of 12 languages completed a full turn. The synthetic user speech was generated by the system's own synthesis.
- A 3-turn conversation kept its context across turns.
- Hands-free mode was verified interactively in the browser.

## Demo

The demo notebook launches a Gradio interface with a public share link. It offers three input modes:

- **Hands-free:** the user speaks freely. An energy-based voice activity check and the detector's end-of-turn head decide when the user has finished, and the system then replies on its own.
- **Push-to-talk.**
- **Typed input.**

Further features:

- Conversation history is passed to the response model.
- The user can choose a female or male voice and override the language.
- A details panel reports the detected language and the time taken by each stage.

## Kaggle notebooks

| Notebook | Purpose |
|---|---|
| [swarit-01-fetch-weights](https://www.kaggle.com/code/jyothiradithyalingam/swarit-01-fetch-weights) | Downloads the 14.3 GB release inside Kaggle and verifies the checksum |
| [swarit-02-gemma-probe](https://www.kaggle.com/code/jyothiradithyalingam/swarit-02-gemma-probe) | Decodes the Gemma 4-bit per-layer embeddings |
| [swarit-02b-gemma-tune](https://www.kaggle.com/code/jyothiradithyalingam/swarit-02b-gemma-tune) | LoRA scale scan, precision and speed tests |
| [swarit-03-asr-tts-probe](https://www.kaggle.com/code/jyothiradithyalingam/swarit-03-asr-tts-probe) | First load of the speech models, language-code probe |
| [swarit-03b-vocab-recovery](https://www.kaggle.com/code/jyothiradithyalingam/swarit-03b-vocab-recovery) | Vocabulary recovery v1 and evaluation |
| [swarit-03c-vocab-v2](https://www.kaggle.com/code/jyothiradithyalingam/swarit-03c-vocab-v2) | Vocabulary v2, synthesis language codes |
| [swarit-03d-vocab-v3](https://www.kaggle.com/code/jyothiradithyalingam/swarit-03d-vocab-v3) | Vocabulary v3 and final recognition evaluation |
| [swarit-04-detector-probe](https://www.kaggle.com/code/jyothiradithyalingam/swarit-04-detector-probe) | Detector decoding, label order, head evaluation |
| [swarit-05-demo](https://www.kaggle.com/code/jyothiradithyalingam/swarit-05-demo) | Full demo and end-to-end tests |

## Repository structure

```
lib/
  swarit_vocab.py       vocabulary recovery (v1-v3)
  swarit_gemma.py       Gemma loading, 4-bit per-layer embedding decode, LoRA
  swarit_detector.py    detector decode and inference
  speech_server.py      HTTP speech server (recognition and synthesis)
  env_check.py          GPU and internet check for Kaggle sessions
make_nb.py              builds a Kaggle notebook from lib files and a test script
notebooks/
  <step>/               Kaggle script or notebook, test script, kernel-metadata.json
  <step>/results/       measured outputs (JSON) from the Kaggle run
report/
  Swarit_Indic_Talk_Report.pdf   project report (5 pages)
```

## Reproducing

1. **Run the fetch notebook first.** Run `swarit-01-fetch-weights` on Kaggle. Later notebooks read the weights from its output as a kernel source.
2. **Rebuild a notebook after editing a library or test script.** Run from the repository root:
   ```
   python3 make_nb.py notebooks/05_demo/swarit-05-demo.ipynb "Swarit Indic Talk rebuild demo" "Full voice assistant demo" \
       lib/env_check.py @lib/swarit_vocab.py @lib/speech_server.py @lib/swarit_gemma.py @lib/swarit_detector.py \
       -- notebooks/05_demo/test_part.py
   ```
   A library prefixed with `@` is written to disk inside the notebook rather than executed inline. This lets the separate speech-server process import it.
3. **Push with the Kaggle CLI, with a GPU accelerator set explicitly.** Without the flag, the run can stay queued indefinitely.
   ```
   kaggle kernels push -p notebooks/05_demo --accelerator NvidiaTeslaT4
   ```
   Change the `id` and `kernel_sources` fields in `kernel-metadata.json` to your own Kaggle username before pushing.
4. **Start the demo.** Open `swarit-05-demo` in an interactive Kaggle session (GPU T4 x2, internet on) and choose Run All. Start-up takes 15–20 minutes. The Gradio link is printed when it is ready. Batch runs skip the interface and run the end-to-end tests instead.

## Limitations

- **Synthesis speed.** Speech synthesis is about 2.1x slower than real time on T4 and accounts for about 70% of each turn.
- **Synthesis quality.** Quality varies by language. It is weakest for English, Punjabi and Assamese.
- **Recovered vocabulary.** The vocabulary is an approximation of the original. Some tokens still have characters in the wrong order. Odia and Tamil have the highest error.
- **Hindi and Marathi.** The two share a script, so short Hindi utterances can be recognised as Marathi. The language override in the interface corrects this.
- **Conversation state.** The conversation-state module is unused because its label names were never published.
- **Small evaluation sets.** Results use 10 clips per language and 5 real end-to-end clips. They show trends, not precise accuracy.

## Future work

- Streaming synthesis of the first sentence, to reduce time to first audio from about 16 s to about 5 s.
- A per-language search for synthesis codes and text encodings, starting with English, Punjabi and Assamese.
- Larger evaluation on real recordings and real conversations.
- bfloat16 inference on newer GPUs (L4, A100), which may allow faster half-precision synthesis.

## License and attribution

The code in this repository is original work. The model weights are not included. They remain under the terms of the [original release](https://huggingface.co/VectorNotion/swarit-indic-talk) and its upstream components:

- Qwen3-ASR, Qwen3-TTS, Gemma 4 and wav2vec2 XLS-R: Apache-2.0.
- XLM-R encoder: MIT.

Evaluation uses the [FLEURS](https://huggingface.co/datasets/google/fleurs) dataset.
