# CCSN Single-Detector Classification with MLP

This repository contains the dataset and analysis notebook associated with a machine-learning study of single-detector searches for gravitational waves from core-collapse supernovae (CCSNe).

The analysis uses a Multi-Layer Perceptron (MLP) to classify triggers reconstructed by the coherent WaveBurst (cWB) pipeline as either simulated CCSN signals or glitch-like detector background using information from a single LIGO interferometer.

## Repository contents

- `CCSN_on_Single_Detector_MLP.ipynb` — Jupyter notebook containing data preparation, MLP training, evaluation, and false-negative analysis.
- `raw_dataset_O3_new.csv` — labeled cWB trigger dataset used for model development.

## Dataset

The labeled dataset contains 100,000 cWB triggers:

- 50,000 background triggers;
- 50,000 simulated CCSN signal triggers.

The dataset was constructed using LIGO Livingston (L1) data from the third observing run (O3). Simulated CCSN waveforms were injected into detector data assuming the sky location of SN 2023ixf and subsequently reconstructed with cWB.

Each trigger is represented by event-level cWB summary parameters. After removing bookkeeping and auxiliary fields, the classifier uses the following 10 numerical features:

- `duration`
- `strain`
- `frequency`
- `low`
- `high`
- `bandwidth`
- `netcc`
- `neted`
- `rho`
- `snr`

The binary target variable is `label`, where:

- `0` = detector background;
- `1` = simulated CCSN signal.

## Analysis workflow

The notebook implements the following steps:

1. Load and clean the labeled cWB trigger dataset.
2. Apply the feature transformations used in the analysis.
3. Apply an SNR threshold to the simulated signal population while retaining the full background sample.
4. Split the dataset into training, validation, and test subsets.
5. Standardize the input features using a `StandardScaler` fitted exclusively on the training subset.
6. Train a fully connected MLP classifier.
7. Evaluate the classifier using standard binary-classification diagnostics.
8. Inspect false-negative events in the held-out test set.

The default notebook configuration uses a signal threshold of

```python
snr >= 10
```

The threshold can be modified directly in the corresponding notebook cell to reproduce alternative SNR selections.

## Neural-network architecture

The classifier is a fully connected neural network with the following architecture:

```text
10 input features
      |
Dense(64, ReLU)
      |
Dense(32, ReLU)
      |
Dense(16, ReLU)
      |
Dense(1, Sigmoid)
```

Training uses binary cross-entropy loss and the Adam optimizer with an initial learning rate of `1e-3`.

Early stopping and learning-rate reduction are used to control training:

- maximum of 150 epochs;
- batch size of 256;
- early-stopping patience of 10 epochs;
- learning-rate reduction factor of 0.2 after 5 epochs without validation-loss improvement;
- minimum learning rate of `1e-6`.

## Requirements

The notebook requires Python and the following main packages:

```text
numpy
pandas
matplotlib
scikit-learn
tensorflow
joblib
```

The analysis was developed and tested in a Google Colab environment.

## Running the analysis

Download or clone this repository and make sure that

```text
CCSN_on_Single_Detector_MLP.ipynb
raw_dataset_O3_new.csv
```

are located in the same directory.

Then open the notebook and execute the cells sequentially.

The dataset path used by default is:

```python
DATA_PATH = Path("raw_dataset_O3_new.csv")
```

The notebook sets NumPy and TensorFlow random seeds to `42` and uses `random_state=42` for the train/validation/test partitioning to improve reproducibility.

## Important note

The classifier is trained and evaluated using simulated CCSN signals and detector-background triggers. Its performance therefore characterizes discrimination within the dataset and waveform population considered in this analysis and should not be interpreted as a demonstrated detection efficiency for previously unseen astrophysical CCSN signals.

The neural-network output is used as a signal-likeness score for trigger classification and should not be interpreted as a calibrated astrophysical probability.

## Associated work

This repository supports the analysis presented in:

**G. M. R. Barbosa et al., _MLP Classification of cWB Triggers for Core-Collapse Supernovae
Searches with a Single LIGO Detector_.**

Manuscript in preparation.

## Contact

**Gabriel Marcos Rodrigues Barbosa**  
Instituto Nacional de Pesquisas Espaciais (INPE)  
São José dos Campos, Brazil
