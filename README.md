#  GRU Temperature Forecasting

A Deep Learning project for **temperature time-series forecasting using a Gated Recurrent Unit (GRU)** network with TensorFlow/Keras.

The goal of this project is to understand how recurrent neural networks process sequential data and how a GRU can learn temporal patterns to predict future temperature values.

---

## Project Overview

Temperature is a time-dependent variable: the current value can depend on previous observations.

In this project, a **GRU neural network** is trained to predict the next temperature value based on a fixed number of previous observations.

The project covers:

- Time-series preprocessing
- Sliding-window creation
- Data normalization
- GRU architecture
- Model training with Adam
- Prediction and evaluation
- Comparison with a simple baseline
- Visualization of predictions

---

## Why GRU?

A standard neural network does not naturally handle sequential dependencies.

A GRU is a type of **Recurrent Neural Network (RNN)** designed to process sequences while maintaining a hidden state.

The GRU uses two main gates:

- **Update gate**: controls how much previous information should be kept.
- **Reset gate**: controls how much previous information should be used when creating new information.

This allows the model to retain useful temporal information while avoiding some of the limitations of traditional RNNs, such as vanishing gradients.

---

## Model Architecture

The main model uses a simple architecture:

```text
Input Sequence
      ↓
   GRU(32)
      ↓
   Dense(1)
      ↓
Temperature Prediction
```

### Main configuration

| Parameter    |        Value | Description                                 |
| ------------ | -----------: | ------------------------------------------- |
| GRU units    |           32 | Size of the hidden representation           |
| Window size  |           30 | Number of previous time steps used as input |
| Output units |            1 | One temperature prediction                  |
| Optimizer    |         Adam | Optimization algorithm                      |
| Loss         |          MSE | Mean Squared Error                          |
| Metric       |          MAE | Mean Absolute Error                         |
| Scaling      | MinMaxScaler | Normalization of the data                   |

---

## Data Preparation

The time series is transformed into supervised learning samples using a **sliding window**.

For example, with a window size of 30:

```text
[t1, t2, t3, ..., t30] → t31
[t2, t3, t4, ..., t31] → t32
[t3, t4, t5, ..., t32] → t33
```

The model therefore receives the previous 30 observations and learns to predict the next one.

The dataset is split chronologically into training and testing sets to respect the temporal structure of the data.

---

## Training

The model is trained using the **Adam optimizer**.

Adam updates the network weights based on the gradients calculated from the loss function.

The loss function used in this project is **Mean Squared Error (MSE)**:

```text
MSE = average((y_true - y_pred)²)
```

The **Mean Absolute Error (MAE)** is also used as an evaluation metric:

```text
MAE = average(|y_true - y_pred|)
```

---

## Evaluation

The model predictions are evaluated using:

- **MSE** — measures the average squared prediction error.
- **MAE** — measures the average absolute prediction error.
- **RMSE** — gives the error in the same unit as the temperature.
- **Baseline comparison** — compares the GRU against a simple prediction strategy.

A visualization is also used to compare:

```text
Actual Temperature
        vs
Predicted Temperature
```

This makes it possible to visually assess whether the GRU successfully follows the temporal evolution of the temperature.

---

## Expected Results

A successful model should be able to reproduce the main trends and variations of the temperature time series.

The prediction curve should generally follow the actual temperature curve, although some differences may appear, especially during sudden changes.

The model's performance depends on factors such as:

- Window size
- Number of GRU units
- Learning rate
- Number of training epochs
- Data quality
- Amount of training data

---

## Important Hyperparameters

Several hyperparameters can influence the performance of a GRU model.

### `hidden_size / units`

Controls the size of the GRU's internal representation.

```python
GRU(32)
```

A value that is too small may limit the model's capacity, while a very large value can increase computation and overfitting risk.

### `window_size`

Controls how much historical information is provided to the model.

```python
window_size = 30
```

A larger window provides more historical context but also increases the complexity of the input sequence.

### `learning_rate`

Controls the size of the weight updates during training.

A learning rate that is too high can make training unstable, while a very small learning rate can make training slow.

### `epochs`

Defines how many times the model processes the training dataset.

### `batch_size`

Defines how many training samples are processed before updating the model parameters.

---

## GRU vs Traditional RNN

| Feature                | Simple RNN     | GRU            |
| ---------------------- | -------------- | -------------- |
| Hidden state           | ✅             | ✅             |
| Gates                  | ❌             | ✅             |
| Update gate            | ❌             | ✅             |
| Reset gate             | ❌             | ✅             |
| Long-term dependencies | More difficult | Better handled |
| Complexity             | Lower          | Moderate       |

---

## GRU vs LSTM

GRU and LSTM are both gated recurrent architectures.

| Feature          | GRU                  | LSTM                          |
| ---------------- | -------------------- | ----------------------------- |
| Update mechanism | Update + Reset gates | Input + Forget + Output gates |
| Cell state       | ❌                   | ✅                            |
| Hidden state     | ✅                   | ✅                            |
| Number of gates  | 2                    | 3                             |
| Complexity       | Lower                | Higher                        |
| Training speed   | Often faster         | Often slower                  |

GRU is therefore an interesting choice when we want a recurrent model that is simpler than LSTM while still being able to capture temporal dependencies.

---

## Technologies

- **Python**
- **TensorFlow / Keras**
- **NumPy**
- **Pandas**
- **Scikit-learn**
- **Matplotlib**
- **Jupyter Notebook**

---

## Project Structure

```text
GRU-Deep-Learning/
│
├── GRU_debutant_notebook.ipynb
├── gru_explique.py
├── README.md
│
└── presentation/
    ├── Presentation_GRU_10_minutes.pptx
    └── Script_oral_GRU.md
```

---

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/NOUR479/GRU-Deep-Learning.git
cd GRU-Deep-Learning
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

On Windows:

```bash
source .venv/Scripts/activate
```

### 4. Install dependencies

```bash
pip install tensorflow numpy pandas matplotlib scikit-learn jupyter ipykernel
```

### 5. Launch Jupyter

```bash
jupyter notebook
```

Then open:

```text
GRU_debutant_notebook.ipynb
```

You can also open the notebook directly in **Visual Studio Code** and select the `.venv` Python environment as the kernel.

---

##  Key Concepts Learned

Through this project, I explored:

- Recurrent Neural Networks
- GRU architecture
- Hidden states
- Update and reset gates
- Time-series forecasting
- Sliding windows
- Data normalization
- Adam optimization
- MSE, MAE and RMSE
- Overfitting
- Hyperparameter tuning
- Model evaluation

---

##  Future Improvements

Possible extensions include:

- Experimenting with different window sizes
- Comparing GRU with LSTM and Simple RNN
- Hyperparameter optimization
- Adding dropout
- Testing multiple GRU layers
- Using a real-world weather dataset
- Multi-step temperature forecasting
- Forecasting several hours or days ahead
- Deploying the model as a web application

---

##  Author

**Nourelhouda Louhichi**

Software Engineering Student — ISSAT Sousse, Tunisia

Interested in:

- Artificial Intelligence
- Deep Learning
- LLM Applications
- RAG
- Software Engineering
- Full-Stack Development

---

##  Project Goal

This project was developed as a practical introduction to **Deep Learning for time-series forecasting**, with a particular focus on understanding how **GRU networks learn temporal dependencies and use historical observations to predict future values**.
