# 🔄 CycleGAN Emotional Voice Conversion (EVC)

This repository contains the implementation of an **Emotional Voice Conversion (EVC)** system using **CycleGAN**. The project focuses on transforming the emotional tone of human speech (e.g., from Neutral to Angry) while preserving the speaker's original identity and the linguistic content of the audio.

## 📖 Overview
The primary objective of this project is to apply Generative AI to modify vocal emotions. By utilizing the **CycleGAN** architecture, the system learns from **unpaired (non-parallel) data**, eliminating the need for identical phrases recorded in different emotions.

### Key Features
* **Architecture:** CycleGAN with U-Net Generators and PatchGAN Discriminators.
* **Emotion Mapping:** Currently configured for **Neutral ↔ Angry** conversion.
* **Data Processing:** Audio is processed into 80-band Mel-spectrograms for high-quality feature transformation.
* **Dataset:** Trained on the **RAVDESS** dataset (24 professional actors, 8 emotions).

## 🛠️ Technical Specifications
The model includes several configurations to ensure training stability and audio fidelity:
* **LSGAN Loss:** Employed for more stable adversarial training.
* **Experience Replay Buffer:** A buffer size of 50 is used to reduce model oscillation.
* **Loss Weighting:** Identity and Cycle consistency losses are weighted ($\lambda_{cycle} = 10, \lambda_{id} = 5$) to maintain speech structure.
* **Audio Specs:** 22,050 Hz sampling rate.

## 🧐 Getting Started

### Prerequisites
Install the necessary Python libraries:
```bash
pip install numpy torch librosa soundfile matplotlib
```
## 🚀 Usage

1. **Preprocessing:** Convert `.wav` files into normalized Mel-spectrograms using the provided `audio_to_mel()` functions.
2. **Training:** Run the training loop; the `EmotionPairDataset` class will handle the unpaired audio samples.
3. **Inference:** Use the trained Generator to convert voice samples and `mel_to_audio()` to reconstruct the speech.

## 📊 Evaluation

The system is evaluated using both objective and subjective metrics:

* **MCD (Mel Cepstral Distortion):** Calculated periodically to measure the acoustic distance between converted and target audio.
* **MOS (Mean Opinion Score):** Subjective evaluation based on human listeners to assess voice quality and the effectiveness of the emotional shift.

## 👥 Project Team

* **Authors:** Lilit Mnatsakanyan & Ararat Davtyan
* **Project Mentor:** Varazdat Avetisyan, Ph.D.