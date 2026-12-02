# GRU Temperature Forecasting

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

Univariate **temperature time-series forecasting** with a **Gated Recurrent Unit (GRU)** network, implemented in TensorFlow/Keras. The project covers the full workflow of a sequence-modelling task: windowing, chronological splitting, normalization, training, evaluation against a naive baseline, and error analysis.

> **Author:** Nourelhouda Louhichi, Software Engineering student, ISSAT Sousse (Tunisia)

---

## Table of Contents

1. [Objectives](#1-objectives)
2. [Method](#2-method)
3. [Model](#3-model)
4. [Evaluation Protocol](#4-evaluation-protocol)
5. [Results](#5-results)
6. [Hyperparameters](#6-hyperparameters)
7. [GRU in Context](#7-gru-in-context)
8. [Repository Structure](#8-repository-structure)
9. [Getting Started (Terminal)](#9-getting-started-terminal)
10. [Limitations and Future Work](#10-limitations-and-future-work)

---

## 1. Objectives

- Understand how a recurrent network processes sequential data through a hidden state.
- Implement a GRU forecaster end to end, from raw series to evaluated predictions.
- Quantify the model's value by comparing it to a naive baseline, not only by reporting absolute errors.

**Task.** Given the last *W* = 30 observations of temperature, predict the next value:

```text
(y[t-29], ..., y[t-1], y[t])  ->  y[t+1]
```

---

## 2. Method

### 2.1 Supervised framing with a sliding window

The series is converted into supervised samples with a sliding window of size 30:

```text
[t1, t2, t3, ..., t30] -> t31
[t2, t3, t4, ..., t31] -> t32
[t3, t4, t5, ..., t32] -> t33
```

Each input has shape `(window_size, n_features)` = `(30, 1)`.

### 2.2 Chronological split

The data is split **in time order** (earlier data for training, later data for testing). A random split is not used: it would let the model see future values during training and inflate the test score.

### 2.3 Normalization

Features are scaled with `MinMaxScaler`. The scaler must be **fitted on the training set only** and then applied to the test set, otherwise test statistics leak into training. Predictions are inverse-transformed before computing errors so that metrics are expressed in the original unit (°C).

---

## 3. Model

```text
Input (30, 1)
     |
  GRU(32)
     |
  Dense(1)
     |
Temperature prediction
```

| Component    | Value        | Role                                        |
| ------------ | ------------ | ------------------------------------------- |
| GRU units    | 32           | Dimension of the hidden state               |
| Window size  | 30           | Number of past time steps given as input    |
| Output layer | Dense(1)     | One-step-ahead regression                   |
| Optimizer    | Adam         | Adaptive gradient-based optimization        |
| Loss         | MSE          | Training objective                          |
| Metric       | MAE          | Monitored during training                   |
| Scaling      | MinMaxScaler | Normalization of inputs and targets         |

For a univariate input and the default Keras implementation (`reset_after=True`), the model has **3,393 trainable parameters**: 3,360 in the GRU layer and 33 in the Dense layer. Verify with `model.summary()`.

### GRU cell

At each time step *t*, the cell updates its hidden state *h* with two gates (biases omitted, Keras convention):

$$z_t = \sigma(W_z x_t + U_z h_{t-1}) \quad \text{(update gate)}$$

$$r_t = \sigma(W_r x_t + U_r h_{t-1}) \quad \text{(reset gate)}$$

$$\tilde{h}_t = \tanh\big(W_h x_t + r_t \odot (U_h h_{t-1})\big) \quad \text{(candidate state)}$$

$$h_t = z_t \odot h_{t-1} + (1 - z_t) \odot \tilde{h}_t$$

- **Update gate** *z*: how much of the previous state is kept.
- **Reset gate** *r*: how much of the past is used to build the candidate.
- Some references swap the role of *z* and *1 - z*; the two forms are equivalent.

The additive path through `z ⊙ h_{t-1}` lets gradients flow across many steps, which mitigates the vanishing-gradient problem of simple RNNs (it does not eliminate it).

---

## 4. Evaluation Protocol

Metrics are computed on the **test set**, in the original unit:

| Metric | Definition                                | Interpretation                              |
| ------ | ----------------------------------------- | ------------------------------------------- |
| MAE    | `mean(abs(y_true - y_pred))`              | Average error in °C, robust to outliers     |
| MSE    | `mean((y_true - y_pred)^2)`               | Penalizes large errors                      |
| RMSE   | `sqrt(MSE)`                               | Error in °C, sensitive to large deviations  |

**Baseline.** A naive forecaster (for example persistence, `y_hat[t+1] = y[t]`) is evaluated on the same test set. A forecasting model is only useful if it clearly beats this reference, so every GRU result is reported relative to it.

**Visual check.** Actual vs. predicted temperature is plotted over the test period to inspect whether the model follows trends and where it fails (typically on abrupt changes).

---

## 5. Results

Run the notebook and report the values here.

| Model              | MAE (°C) | RMSE (°C) |
| ------------------ | -------: | --------: |
| Naive baseline     |        - |         - |
| GRU (32 units)     |        - |         - |

Expected behaviour: the predicted curve follows the main trend and the daily/seasonal pattern, with larger errors during sudden changes. Performance depends on the window size, the number of units, the learning rate, the number of epochs, and the quantity and quality of the data.

---

## 6. Hyperparameters

| Parameter       | Current | Effect                                                                                   |
| --------------- | ------- | ---------------------------------------------------------------------------------------- |
| `units`         | 32      | Capacity of the hidden state. Too small: underfitting. Too large: overfitting, more compute. |
| `window_size`   | 30      | Amount of history. Larger gives more context but a longer sequence to model.             |
| `learning_rate` | Adam default | Too high: unstable training. Too low: slow convergence.                             |
| `epochs`        | -       | Number of passes over the training set. Use early stopping to avoid overfitting.         |
| `batch_size`    | -       | Samples per weight update. Trades gradient noise against speed and memory.               |

---

## 7. GRU in Context

### GRU vs. simple RNN

| Feature                | Simple RNN       | GRU             |
| ---------------------- | ---------------- | --------------- |
| Hidden state           | Yes              | Yes             |
| Gates                  | No               | Update, reset   |
| Long-term dependencies | Hard to learn    | Better handled  |
| Complexity             | Lower            | Moderate        |

### GRU vs. LSTM

| Feature          | GRU                     | LSTM                              |
| ---------------- | ----------------------- | --------------------------------- |
| Gates            | 2 (update, reset)       | 3 (input, forget, output)         |
| Cell state       | No                      | Yes                               |
| Parameters       | Fewer (about 25% less)  | More                              |
| Training speed   | Often faster            | Often slower                      |

The GRU is a good default when a lighter recurrent model is wanted and the sequences are not extremely long.

---

## 8. Repository Structure

```text
GRU-Deep-Learning/
├── GRU_debutant_notebook.ipynb     # Main notebook: data, training, evaluation
├── gru_explique.py                 # Script explaining the GRU step by step
├── README.md
└── presentation/
    ├── Presentation_GRU_10_minutes.pptx
    └── Script_oral_GRU.md
```

---

## 9. Getting Started (Terminal)

**Requirements:** Python 3.10 to 3.12 recommended (check the TensorFlow compatibility matrix for your version), `pip`, `git`.

### 9.1 Clone

```bash
git clone https://github.com/NOUR479/GRU-Deep-Learning.git
cd GRU-Deep-Learning
```

### 9.2 Create and activate a virtual environment

```bash
python -m venv .venv
```

| Shell                  | Activation command                  |
| ---------------------- | ----------------------------------- |
| Windows PowerShell     | `.venv\Scripts\Activate.ps1`        |
| Windows CMD            | `.venv\Scripts\activate.bat`        |
| Git Bash               | `source .venv/Scripts/activate`     |
| Linux / macOS          | `source .venv/bin/activate`         |

### 9.3 Install dependencies

```bash
python -m pip install --upgrade pip
pip install tensorflow numpy pandas matplotlib scikit-learn jupyter ipykernel
```

To make the environment reproducible, pin the versions once everything works:

```bash
pip freeze > requirements.txt
pip install -r requirements.txt   # on another machine
```

### 9.4 Run

Interactive:

```bash
jupyter notebook GRU_debutant_notebook.ipynb
```

Non-interactive (execute the notebook from the terminal and save the output):

```bash
jupyter nbconvert --to notebook --execute GRU_debutant_notebook.ipynb --output executed.ipynb
```

Explanatory script:

```bash
python gru_explique.py
```

The notebook can also be opened in **Visual Studio Code** by selecting the `.venv` interpreter as the kernel.

---

## 10. Limitations and Future Work

**Limitations**

- Univariate input: only past temperature is used, no pressure, humidity, wind or calendar features.
- One-step-ahead prediction: the horizon is a single time step.
- Point forecasts only: no uncertainty estimate.

**Possible extensions**

- Multivariate inputs (humidity, pressure, wind, time-of-day and seasonal encodings).
- Multi-step forecasting (several hours or days ahead).
- Comparison with LSTM and simple RNN under identical conditions.
- Hyperparameter search (window size, units, learning rate) with a validation set.
- Regularization: dropout, stacked GRU layers, early stopping.
- A real-world weather dataset and a deployment as a web service.

---

## Technologies

Python, TensorFlow/Keras, NumPy, Pandas, Scikit-learn, Matplotlib, Jupyter.

## Contact

**Nourelhouda Louhichi**, Software Engineering student, ISSAT Sousse (Tunisia).
Interests: Artificial Intelligence, Deep Learning, LLM applications, RAG, Full-Stack Development.
