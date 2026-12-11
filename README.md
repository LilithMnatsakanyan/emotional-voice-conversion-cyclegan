# Emotional voice conversion with CycleGAN
Converting spoken utterances between neutral and angry with a CycleGAN on mel-spectrograms, while keeping the speaker and the words unchanged.

![Neutral to angry conversion](assets/conversion_neutral_to_angry.png)

## Problem
Emotional voice conversion changes how something is said without changing what is said or who says it. It is useful for expressive text-to-speech and voice editing. The hard part is data: recordings of the same sentence by the same speaker in different emotions are rare. This project uses a CycleGAN, which learns from **non-parallel** data, so it never needs matched neutral/angry pairs.

## Data
- [RAVDESS](https://zenodo.org/record/1188976) speech: 24 professional actors, two fixed sentences.
- Used: **96 neutral and 192 angry** utterances.
- Split: the first 80% of each emotion's files (in actor order) for training, the rest for testing: 76 neutral + 153 angry for training, 20 neutral + 39 angry for testing. The test files come from actors 20–24, so test speakers are almost entirely unseen in training (one angry file of actor 20 falls on the training side of the split).
- Preprocessing: resample to 22,050 Hz, trim leading and trailing silence, compute an 80-band mel-spectrogram (`n_fft = 1024`, `hop = 256`), convert to dB, scale each spectrogram to [-1, 1], and cut or pad it to 128 frames (about 1.5 seconds).

## Approach
- **CycleGAN** with two generators (neutral → angry, angry → neutral) and two discriminators (one per emotion).
- **Generator:** U-Net, 4 strided-convolution blocks down (64 → 512 channels), a bottleneck, and 4 transposed-convolution blocks up with skip connections; 8.66 M parameters. Skip connections carry fine spectral detail past the bottleneck, which helps keep the words intact.
- **Discriminator:** PatchGAN, 2.76 M parameters. It scores 8×14 local patches of the spectrogram instead of the whole input, so it pushes the generator towards realistic local spectral texture.
- **Losses:**
  ```
  L_G = L_adv(G_AB) + L_adv(G_BA) + 10 · L_cycle + 5 · L_identity
  ```
  LSGAN adversarial loss (MSE) for more stable training than binary cross-entropy; L1 cycle-consistency loss (A → B → A must give back A), which preserves content; L1 identity loss (a generator given audio already in its target emotion should leave it unchanged).
- **Training:** Adam (`lr = 2e-4`, β = (0.5, 0.999)), batch size 8, linear learning-rate decay over the second half, a replay buffer of 50 generated samples for the discriminators, early stopping on the cycle loss with patience 15. Trained on a CUDA GPU.
- **Back to audio:** Griffin-Lim reconstructs the waveform from the converted spectrogram.

## Results
Training stopped early at epoch 50 of 100. The best checkpoint is from epoch 35 (cycle loss 0.1464).

![Training curves](assets/training_curves.png)

| Direction | Mean spectral change (5 test utterances) |
|---|---|
| Neutral → angry | 16.93 |
| Angry → neutral | 49.08 |

**How to read this metric.** The notebook calls it MCD, but it is computed on dB mel-spectrograms between the *input* and the *converted* output, not on mel-cepstral coefficients against a target recording. It measures how much the generator changes its input and is not comparable with MCD values in the literature. With non-parallel data there is no ground-truth target to compare against.

**Listening check.** Both authors listened to the converted test utterances and compared them with the originals. The scores were not recorded, so no MOS numbers are reported here.

**Listen.** One test utterance from the project: the [neutral input](assets/audio/sample1_neutral_input.wav) and the model's [conversion to angry](assets/audio/sample1_converted_angry.wav) (about 1.5 seconds each; GitHub opens them in its file viewer).

**Experiments.** [`notebooks/experiments/`](notebooks/experiments/) holds 13 other variants tried along the way: a baseline without a replay buffer, weaker or stronger cycle constraints, a one-directional GAN, a feature-matching loss, a supervised paired U-Net, and deeper generators with multi-scale discriminators. Their recorded outcomes are summarized in [`notebooks/experiments/README.md`](notebooks/experiments/README.md).

## Related work
The project report compared three earlier emotional voice conversion methods:

| | Luo et al. 2017 [7] | Luo et al. 2019 [8] | Zhou et al. 2020 [9] | This project |
|---|---|---|---|---|
| Model | DBN + NN | VA-GAN (VAE + GAN) | CycleGAN | CycleGAN |
| Features | MCC + wavelet F0 (AS-CWT) | CWT-F0 + XWT-F0 | MCEP + CWT-F0 | Mel-spectrogram |
| Parallel data needed | Yes | Yes | No | No |
| Vocoder | STRAIGHT | STRAIGHT | WORLD | Griffin-Lim |
| Data | Japanese | Japanese | English | RAVDESS (English) |

The closest is Zhou et al. (2020), which also trains a CycleGAN on non-parallel data but models F0 explicitly with a wavelet transform and converts spectrum and prosody separately. This project works on mel-spectrograms end to end, which keeps the pipeline simple but leaves F0 implicit.

## Running it
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; use source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```
Install a CUDA build of PyTorch first to train on a GPU (see [pytorch.org](https://pytorch.org/get-started/locally/)).

1. Download the RAVDESS speech audio (`Audio_Speech_Actors_01-24.zip`) and extract it to `data/ravdess/`, so the `Actor_01` … `Actor_24` folders sit directly inside it.
2. Open `notebooks/cyclegan_emotion_voice_conversion.ipynb` and run the cells in order. Checkpoints go to `models/`, converted audio to `outputs/`.
3. To try another emotion pair, change `EMOTION_A` and `EMOTION_B` in the first code cell; any two of the eight RAVDESS emotions work.

The dataset and trained weights are not included in this repository; the only audio included is the sample above.

## Next steps
- Replace Griffin-Lim with a neural vocoder such as HiFi-GAN for cleaner, less robotic audio.
- Normalize spectrograms with global statistics instead of per utterance, so loudness, one of the main cues of anger, reaches the model.
- Run a formal listening test with recorded MOS scores, and add a target-based metric on the parallel RAVDESS sentences.

## References
1. Zhu, J.-Y. et al. *Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks.* ICCV, 2017.
2. Kaneko, T., Kameoka, H. *CycleGAN-VC: Non-parallel Voice Conversion Using Cycle-Consistent Adversarial Networks.* EUSIPCO, 2018.
3. Mao, X. et al. *Least Squares Generative Adversarial Networks.* ICCV, 2017.
4. Isola, P. et al. *Image-to-Image Translation with Conditional Adversarial Networks.* CVPR, 2017.
5. Griffin, D., Lim, J. *Signal Estimation from Modified Short-Time Fourier Transform.* IEEE TASSP, 1984.
6. Livingstone, S. R., Russo, F. A. *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS).* PLoS ONE 13(5), 2018.
7. Luo, Z., Chen, J., Takiguchi, T., Ariki, Y. *Emotional voice conversion using neural networks with arbitrary scales F0 based on wavelet transform.* EURASIP Journal on Audio, Speech, and Music Processing, 2017.
8. Luo, Z., Chen, J., Takiguchi, T., Ariki, Y. *Neutral-to-emotional voice conversion with cross-wavelet transform F0 using generative adversarial networks.* Signal and Information Processing (SIP) 8, e10, 2019.
9. Zhou, K., Sisman, B., Li, H. *Transforming spectrum and prosody for emotional voice conversion with non-parallel training data.* Odyssey, 2020.

## Dataset license
RAVDESS is released under the Creative Commons BY-NC-SA 4.0 license. The spectrogram figures in this repository are derived from RAVDESS recordings and are shown for non-commercial, educational purposes.

## Team
- **Authors:** Lilit Mnatsakanyan and Ararat Davtyan
- **Mentor:** Varazdat Avetisyan, Ph.D.
