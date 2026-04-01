# 🔄 CycleGAN Emotional Voice Conversion (EVC)

> **Transforming the emotional tone of human speech using unpaired generative adversarial networks — while preserving speaker identity and linguistic content.**

**Authors:** Lilit Mnatsakanyan & Ararat Davtyan  
**Supervisor:** Varazdat Avetisyan, Ph.D.  
**Dataset:** RAVDESS | **Framework:** PyTorch | **Architecture:** CycleGAN + U-Net + PatchGAN

---

## 📋 Table of Contents

- [Overview](#overview)
- [Motivation & Background](#motivation--background)
- [Related Work](#related-work)
- [Dataset](#dataset)
- [Architecture](#architecture)
  - [CycleGAN Framework](#cyclegan-framework)
  - [Generator: U-Net](#generator-u-net)
  - [Discriminator: PatchGAN](#discriminator-patchgan)
- [Implementation](#implementation)
  - [Audio Preprocessing](#audio-preprocessing)
  - [Loss Functions](#loss-functions)
  - [Training Configuration](#training-configuration)
- [Results & Evaluation](#results--evaluation)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [References](#references)

---

## Overview

This project presents a complete implementation of an **Emotional Voice Conversion (EVC)** system using the **CycleGAN** architecture. The goal is to transform the emotional tone of a speaker's voice — for example, from *neutral* to *angry* and back — while preserving the original speaker identity, linguistic content, and speech structure.

Unlike most voice conversion approaches, this system is trained on **unpaired (non-parallel) data**, meaning the model does not require the same utterance to be recorded in both source and target emotions. CycleGAN's cycle-consistency constraint makes this possible, learning the mapping between emotional distributions entirely from separate audio samples.

**Current emotion pair:** `NEUTRAL ↔ ANGRY`  
The architecture is generalized and can be retrained for any emotion pair available in the dataset.

---

## Motivation & Background

Voice emotion conversion sits at the intersection of several high-impact application domains:

- **Text-to-Speech (TTS) systems** — making synthesized speech more expressive and context-aware
- **Social Robotics** — enabling robots to respond with emotionally appropriate vocal output
- **Mental Health Applications** — tools for emotional regulation, therapy support, or emotional feedback systems
- **Entertainment & Media** — post-production voice editing without re-recording

The key challenge in EVC is that paired emotional speech data is scarce and expensive to collect. Traditional approaches (e.g., DBN+NN, VAE-GAN) require the same sentence spoken in different emotions by the same speaker. CycleGAN sidesteps this requirement entirely, making it far more practical for real-world deployment where unpaired data is the norm.

---

## Related Work

Three foundational papers were surveyed and compared as the basis for this project:

| Criterion | Luo et al. (2017) | Luo et al. (2019) | Zhou et al. (2020) |
|---|---|---|---|
| **Model** | DBN + NN | VA-GAN (VAE+GAN) | **CycleGAN** |
| **F0 Modeling** | MCC + AS-CWT | CWT-F0 + XWT-F0 | MCEP + CWT-F0 |
| **Parallel Data Required** | ✅ Yes | ✅ Yes | ❌ **No** |
| **Vocoder** | STRAIGHT | STRAIGHT | WORLD |
| **Dataset Language** | Japanese | Japanese | English |
| **Evaluation Metric** | MOS + RMSE | MOS + RMSE | MCD + PCC + XAB |

**Key takeaway:** Luo et al. (2017) and (2019) both rely on older architectures (DBN+NN and VAE+GAN respectively) and mandate parallel training data. Zhou et al. (2020)'s CycleGAN approach removes the parallel data requirement — a significant practical advantage — and forms the primary inspiration for this implementation.

---

## Dataset

### RAVDESS — Ryerson Audio-Visual Database of Emotional Speech and Song

The RAVDESS dataset was created by Livingstone & Russo in 2018 and published in *PLOS ONE*. It is one of the most widely used benchmarks for emotional speech research.

**Key statistics:**
- **24 professional actors** (12 male, 12 female)
- **Language:** Standard Canadian English
- **8 emotional categories:** `neutral`, `calm`, `happy`, `sad`, `angry`, `fearful`, `disgust`, `surprised`
- **2 intensity levels** per emotion: *normal* and *strong*
- **2 reference sentences** per actor per emotion
- **7,356 total audio files**
- **Recording quality:** 48 kHz, high fidelity

**Why RAVDESS for this task:**
- Clear, standardized emotion labels
- High recording quality (48 kHz)
- Diverse speaker pool, reducing speaker-specific overfitting

**Important note on "unpaired" usage:** Although RAVDESS recordings across emotions share the same sentences, the acoustic features — pitch, tempo, rhythm, and energy — differ meaningfully by emotion. During CycleGAN training, samples are treated as fully **unpaired**: the model is not told which neutral recording corresponds to which angry recording. It learns the emotion-to-emotion mapping solely from the distributional differences between the two sets.

---

## Architecture

### CycleGAN Framework

CycleGAN was selected from the Generative Adversarial Network family for its ability to learn image-to-image (or in this case, spectrogram-to-spectrogram) translations without requiring paired examples.

The system consists of **four neural networks** working in adversarial collaboration:

```
Domain A (Neutral)          Domain B (Angry)
      │                           │
      ▼          G_AB             ▼
  Real A ──────────────────► Fake B ──► D_B (real/fake?)
      ▲          G_BA             │
      └──────────────────────────┘
             Cycle: A → B → A
```

| Component | Role |
|---|---|
| **G_AB** | Generator: Neutral → Angry |
| **G_BA** | Generator: Angry → Neutral |
| **D_A** | Discriminator: Is this sample real Neutral or generated? |
| **D_B** | Discriminator: Is this sample real Angry or generated? |

**Cycle-Consistency Principle:** If a neutral sample is converted to angry and then back to neutral, the result must closely match the original. This constraint prevents the model from discarding speech content during conversion and forces it to only modify the emotional characteristics.

---

### Generator: U-Net

The generator is built on a **U-Net architecture** — an encoder-decoder network with skip connections between symmetric layers.

**Input/Output shape:** `(B, 1, 80, 128)` — a batch of single-channel 80-band mel-spectrograms with 128 time frames.

```
Input Mel-Spectrogram
    (B, 1, 80, 128)
         │
  ┌──────▼──────┐  Encoder (Downsampling)
  │  Conv2D×4   │  64 → 128 → 256 → 512 channels
  │ LeakyReLU   │  BatchNorm (all except first layer)
  └──────┬──────┘
         │ (skip connections)
  ┌──────▼──────┐  Bottleneck
  │  Conv2D     │  512 channels, size preserved
  │  ReLU       │
  └──────┬──────┘
         │
  ┌──────▼──────┐  Decoder (Upsampling)
  │ ConvTrans×4 │  512 → 256 → 128 → 64 channels
  │ ReLU + Skip │  Dropout on first 3 decoder layers
  └──────┬──────┘
         │
  ┌──────▼──────┐  Output
  │  Conv2D     │  Tanh activation
  └──────┴──────┘
    (B, 1, 80, 128)
```

**Why U-Net?**
- Skip connections preserve fine-grained spectral details that would otherwise be lost through downsampling
- Structure-preserving by design — ideal for voice conversion where speech content must remain intact
- Proven effective for tasks where input and output share the same spatial structure

**Total parameters: 8,655,169**

---

### Discriminator: PatchGAN

Rather than classifying an entire spectrogram as real or fake, the **PatchGAN discriminator** divides the input into overlapping patches and classifies each one independently.

**Input shape:** `(B, 1, 80, 128)` mel-spectrogram  
**Output shape:** `(B, 1, 8, 14)` — a matrix of real/fake confidence scores

```
Architecture:
  Conv2D → LeakyReLU(0.2)           [no BatchNorm on first layer]
  Conv2D → BatchNorm → LeakyReLU
  Conv2D → BatchNorm → LeakyReLU
  Conv2D → BatchNorm → LeakyReLU   [stride=1, finer resolution]
  Conv2D → Sigmoid                  [output: patch-level scores]
```

**Why PatchGAN?**
- Focuses on local texture and acoustic patterns rather than global structure
- Forces the generator to produce realistic local spectral patterns, not just globally plausible outputs
- Particularly well-suited for audio, where local frequency patterns encode emotional intensity

**Total parameters: 2,763,521**

---

## Implementation

### Audio Preprocessing

Raw `.wav` files are converted to **normalized mel-spectrograms** before being fed to the model:

1. **Load audio** at 22,050 Hz using `librosa`
2. **Silence removal** using `librosa.effects.trim` (top_db=20)
3. **Padding / truncation** to exactly 3 seconds (fixed-length segments)
4. **Mel-spectrogram extraction** — 80 mel bands, FFT size 1024, hop length 256
5. **Convert to dB scale** using `power_to_db`
6. **Normalization** to the `[-1, 1]` range for model compatibility

**Output shape:** `(80, 128)` — 80 frequency bands × 128 time frames

During reconstruction, the `mel_to_audio()` function uses `librosa.feature.inverse.mel_to_audio` (Griffin-Lim algorithm) to convert generated spectrograms back to waveforms.

### Loss Functions

Three loss terms jointly train the CycleGAN generators:

#### 1. Adversarial Loss (LSGAN)
```
L_GAN = E[(D(G(x)) - 1)²]
```
Uses **Least Squares GAN (LSGAN)** instead of the original binary cross-entropy. LSGAN provides more stable gradients and avoids the vanishing gradient problem common in standard GANs, especially during early training.

#### 2. Cycle-Consistency Loss
```
L_cycle = ||G_BA(G_AB(A)) - A||₁  +  ||G_AB(G_BA(B)) - B||₁
```
Ensures that converting A→B→A reconstructs the original A. This is the core constraint that preserves speech content through the conversion. **Weight: λ_cycle = 10**

#### 3. Identity Loss
```
L_id = ||G_AB(B) - B||₁  +  ||G_BA(A) - A||₁
```
Penalizes unnecessary changes when the input already belongs to the target domain. Helps preserve tonal and spectral characteristics that should remain stable. **Weight: λ_id = 5**

**Total Generator Loss:**
```
L_G = L_GAN(G_AB) + L_GAN(G_BA) + λ_cycle · L_cycle + λ_id · L_id
```

#### Experience Replay Buffer
To further stabilize discriminator training, a **replay buffer** of size 50 stores previously generated samples. The discriminator is updated using a mix of new and historical fakes, preventing the discriminators from overfitting to the latest generator output.

---

### Training Configuration

| Hyperparameter | Value |
|---|---|
| Sample Rate | 22,050 Hz |
| Mel Bands (N_MELS) | 80 |
| FFT Size | 1,024 |
| Hop Length | 256 |
| Max Frames | 128 |
| Batch Size | 8 |
| Epochs | 100 (with early stopping) |
| Learning Rate | 0.0002 |
| Optimizer | Adam (β₁=0.5, β₂=0.9) |
| λ_cycle | 10 |
| λ_id | 5 |
| Loss Type | LSGAN (MSE-based) |
| Replay Buffer Size | 50 |
| Early Stopping Patience | 15 epochs |
| MCD Evaluation Frequency | Every 10 epochs |
| Device | CUDA (GPU) / CPU fallback |

**Weight Initialization:** All Conv2D and ConvTranspose2D layers initialized with `N(0, 0.02)`. BatchNorm weights initialized with `N(1.0, 0.02)`.

---

## Results & Evaluation

### Training Dynamics

The model was trained for 50 epochs on the RAVDESS neutral/angry split. Key observations from the loss curves:

- **Generator Loss** decreased steadily from ~7 to ~3, stabilizing after epoch 20
- **Discriminator Loss** (D_A and D_B) converged to a balanced equilibrium around 0.05–0.10, indicating neither network dominated the other
- **Cycle-Consistency Loss** dropped sharply in the first 10 epochs and plateaued at ~0.15
- **Identity Loss** converged smoothly, showing the generators learned to preserve domain-matching inputs

**Best model checkpoint:** Epoch 35 | Best cycle loss: **0.1464** | Final Generator loss: **3.0854**

### Quantitative Evaluation — MCD (Mel Cepstral Distortion)

MCD measures the spectral distance between the converted output and the target emotion distribution. Lower values indicate better conversion quality.

```
MCD = (10/ln(10)) × √(2 × Σ (c_i_converted - c_i_target)²)
```

- MCD is computed every 10 epochs using held-out test samples
- An initial spike around epoch 20 (as the GAN learns to diverge from identity) followed by a sharp drop indicates the model successfully specializes toward the target emotion
- Final MCD indicates convincing neutral→angry conversion in the spectrogram domain

### Qualitative Evaluation — Spectrogram Analysis

Side-by-side spectrogram comparison (Original NEUTRAL vs. Converted ANGRY) shows:
- **Increased high-frequency energy** in the converted output, consistent with the acoustic properties of angry speech
- **Preservation of temporal structure** — the speech rhythm and timing are maintained
- **More intense harmonic patterns** in the lower frequency bands

### Subjective Evaluation — MOS (Mean Opinion Score)

A **Mean Opinion Score** listening test was conducted with human evaluators who rated:
1. The naturalness of the converted voice
2. The perceived emotional correctness (did it sound angry?)
3. Preservation of speaker identity

Listeners compared NORMAL and ANGRY versions produced by the model, confirming that the conversion was perceptually distinguishable and emotionally coherent.

---

## Project Structure

```
📦 cyclegan-evc/
├── 📓 cyclegan_emotion_voice_converter_v2.ipynb  # Main notebook
│
├── 📁 data/                   # RAVDESS .wav files (not included in repo)
│   └── Actor_*/
│
├── 📁 outputs/                # Generated audio samples
│   ├── converted_neutral_to_angry_*.wav
│   └── reconstructed_cycle_*.wav
│
├── 📁 models/                 # Saved model checkpoints
│   └── cyclegan_checkpoint.pth
│
└── 📄 README.md
```

**Saved checkpoint contains:**
- `G_AB`, `G_BA` — generator state dicts
- `D_A`, `D_B` — discriminator state dicts
- `emotion_A`, `emotion_B` — emotion pair labels
- `epoch`, `best_cycle_loss` — training metadata

---

## Getting Started

### Prerequisites

```bash
pip install numpy torch librosa soundfile matplotlib
```

### Dataset Setup

1. Download [RAVDESS](https://zenodo.org/record/1188976) from Zenodo
2. Extract the actor folders into your `data/` directory
3. Update `DATA_PATH` and `OUTPUT_PATH` in the config section of the notebook

### Running the Notebook

The notebook is organized into 11 sequential cells:

| Cell | Description |
|---|---|
| 1 | Imports & configuration |
| 2 | Audio preprocessing & mel-spectrogram functions |
| 3 | Dataset class (`EmotionPairDataset`) |
| 4 | U-Net Generator architecture |
| 5 | PatchGAN Discriminator architecture |
| 6 | Loss functions (LSGAN, Cycle, Identity, MCD) |
| 7 | Model initialization & optimizers |
| 8 | Training loop with early stopping |
| 9 | Training curve visualization |
| 10 | Conversion demo & audio export |
| 11 | Model save |

### Inference — Convert a Single File

```python
# Load trained model and convert a .wav file
convert_emotion(
    input_file='path/to/neutral_speech.wav',
    direction='A_to_B'   # 'A_to_B' = neutral→angry, 'B_to_A' = angry→neutral
)
```

### Changing the Emotion Pair

Edit the config at the top of Cell 1:

```python
EMOTION_A = 'neutral'   # Source emotion
EMOTION_B = 'sad'       # Target emotion (any RAVDESS label)
```

The system will automatically filter the correct RAVDESS files using the emotion-to-code mapping:

```python
EMOTION_CODES = {
    'neutral': '01', 'calm': '02', 'happy': '03', 'sad': '04',
    'angry': '05', 'fearful': '06', 'disgust': '07', 'surprised': '08'
}
```

---

## References

1. **Luo, Z., Chen, J., Takiguchi, T., & Ariki, Y. (2017).** Emotional voice conversion using neural networks with arbitrary scales F0 based on wavelet transform. *EURASIP Journal on Audio, Speech, and Music Processing*, 2017(1), 18.

2. **Luo, Z., Chen, J., Takiguchi, T., & Ariki, Y. (2019).** Neutral-to-emotional voice conversion with cross-wavelet transform F0 using generative adversarial networks. *Signal Processing and Information Processing (SIP)*, 8, e10.

3. **Zhou, K., Sisman, B., & Li, H. (2020).** Transforming spectrum and prosody for emotional voice conversion with non-parallel training data. *Odyssey 2020*, 230–237.

4. **Zhu, J.-Y., Park, T., Isola, P., & Efros, A. A. (2017).** Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks. *ICCV 2017*.

5. **Livingstone, S. R., & Russo, F. A. (2018).** The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS). *PLOS ONE*, 13(5), e0196391.

---

*Project completed as part of a Generative AI course.*
