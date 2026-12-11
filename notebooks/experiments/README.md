# Experiments

Variants tried while developing the emotional voice conversion model. They are kept as a record of the process; the version presented in the main README is `../cyclegan_emotion_voice_conversion.ipynb`.

All notebooks use RAVDESS, neutral and angry speech, 22,050 Hz audio and 80-band mel-spectrograms unless noted. Paths are relative to this folder (`../../data/ravdess`, `../../outputs`).

"Spectral change" is the value the notebooks print as MCD: the distance between the input and the converted mel-spectrogram in dB. It measures how much the generator alters its input, not how close the result is to a target recording.

## Bidirectional CycleGAN (neutral ↔ angry)

| Notebook | What it tries | Recorded outcome |
|---|---|---|
| `cyclegan_emotion_voice_converter.ipynb` | Baseline: U-Net generators, PatchGAN discriminators, λ_cycle = 10, λ_id = 5, no replay buffer | Trained for the full 100 epochs |
| `cyclegan_emotion_voice_converter_v3.ipynb` | Adds LSGAN loss, replay buffer, early stopping and the spectral-change metric | Spectral change 23.90 (N → A), 54.06 (A → N) |
| `cyclegan_emotion_voice_converter_v4.ipynb` | Same configuration, another run | Spectral change 24.63 (N → A), 48.95 (A → N) |
| `cyclegan_emotion_voice_converter_v5.ipynb` | Weaker constraints: λ_cycle = 7, λ_id = 0.5 | Spectral change 43.84 (N → A), 63.11 (A → N) |
| `cyclegan_emotion_voice_converter_fixed.ipynb` | 128 mel bands, InstanceNorm, residual blocks, spectral normalization, 200 epochs | Trained for the full 200 epochs |
| `cyclegan_emotion_voice_converter_v2_new.ipynb` | Deeper generator with reflection padding, data augmentation, λ_cycle = 15, 300 epochs | Reports its own normalized distances: 0.604 ± 0.092 (reconstruction), 0.709 ± 0.072 (conversion) |
| `cyclegan_emotion_voice_converter_v3_new.ipynb` | Weakened skip connections, multi-scale discriminator, λ_cycle = 5, λ_id = 0.5, prosody post-processing at inference | Trained for 300 epochs |

## One-directional GAN (neutral → angry)

| Notebook | What it tries | Recorded outcome |
|---|---|---|
| `cyclegan_neutral_to_angry_v6.ipynb` | Conversion in one direction only, λ_cycle = 7, 150 epochs | Spectral change between 42 and 49 late in training |
| `cyclegan_neutral_to_angry_v7.ipynb` | Adds a feature loss (λ_feat = 2), λ_cycle = 3 | Spectral change rose to 76–113; output drifted away from the input |
| `cyclegan_neutral_to_angry_v8.ipynb` | λ_cycle = 5, λ_feat = 2 | Spectral change 66–105 |
| `cyclegan_neutral_to_angry_v9.ipynb` | λ_cycle = 5, λ_feat = 2, further adjustments | Spectral change around 19–21 |

## Other approaches

| Notebook | What it tries | Recorded outcome |
|---|---|---|
| `supervised_neutral_to_angry.ipynb` | Paired training: U-Net generator with L1 (λ = 50) and adversarial (λ = 1) losses on matched neutral and angry utterances | Trained for the full 200 epochs |
| `new.ipynb` | Draft of a ResNet-based generator | Not executed |
