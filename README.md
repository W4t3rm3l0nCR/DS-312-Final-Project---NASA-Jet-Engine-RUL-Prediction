# NASA Jet Engine Remaining Useful Life (RUL) Prediction

**Author:** Cody Rubendall  
**Course:** Machine Learning  
**University:** Embry-Riddle Aeronautical University

## Project Overview

This project focuses on predicting the Remaining Useful Life (RUL) of aircraft jet engines using the NASA Commercial Modular Aero-Propulsion System Simulation (CMAPSS) dataset.

The objective is to investigate how neural networks can use historical engine sensor measurements to estimate how many operational cycles remain before an engine reaches failure.

Two neural network architectures were implemented and compared:
- **Feedforward Neural Network:** Uses fully connected layers to identify patterns in engine sensor measurements.
- **Long Short-Term Memory (LSTM):** Uses recurrent neural network architecture to learn patterns from sequential sensor data.

## Dataset

The project uses the NASA CMAPSS FD001 dataset.

The dataset contains simulated turbofan engine degradation data, including:
- 100 training engines
- 100 test engines
- 21 sensor measurements
- 3 operational settings
- Engine operating cycles
- Actual RUL values for the test engines

The original dataset can be downloaded from the [NASA CMAPSS dataset repository](https://data.nasa.gov/dataset/c-mapss-aircraft-engine-simulator-data).

**Note:** The dataset is not included in this repository. Download and extract the dataset before running the notebook.

## Methodology

The project follows these main steps:

1. **Data Exploration:** Examined dataset structure, sensor measurements, and descriptive statistics.
2. **RUL Calculation:** Generated RUL target values for the training dataset using the maximum operating cycle of each engine.
3. **Preprocessing:** Removed constant features and normalized the remaining measurements using MinMaxScaler.
4. **Sequence Generation:** Created overlapping sequences of 30 consecutive operating cycles for the LSTM model.
5. **Model Development:** Implemented and trained a feedforward neural network and an LSTM model.
6. **Evaluation:** Compared model performance using Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).

## Experimental Results

The models were evaluated using the NASA FD001 test dataset.

| Model | Test MAE | Test RMSE |
|---|---:|---:|
| Feedforward Neural Network | 19.0364 | 26.8104 |
| LSTM | 20.1588 | 28.4521 |

The feedforward neural network achieved better performance than the original LSTM configuration on both evaluation metrics.

## Technologies and Libraries

The project was developed using Python and Jupyter Notebook.

Libraries used:
- NumPy
- pandas
- Matplotlib
- TensorFlow /
