# Lab roadmap

## 1. Initial setup

- [x] Use `tqdm` for epoch display.
- [x] Log metrics to W&B.
- [x] Add parallelism with workers.

## 2. Pre-processing

- [x] Crop images to region of interest.
- [x] Scale PET intensities.
- [x] Scale CT intensities.

## 3. Training settings

- [x] Use the announcement's data split.
- [ ] Batch size.
- [ ] Loss function.
- [ ] Early stopping.
- [ ] Learning-rate decay.

## 4. Model

- [ ] Add CT data to the inputs.
- [ ] Decide how to use 10% and 25% PET dosage data.

## 5. Submission slides

- [ ] Preprocessing
- [ ] CT Integration
- [ ] Qualitative: ¹⁸F FDG
- [ ] Qualitative: ¹⁸F PSMA
- [ ] Quantitative: ¹⁸F FDG
- [ ] Quantitative: ¹⁸F PSMA
