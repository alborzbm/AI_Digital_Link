# AI-Powered Digital Communication Link (End-to-End Autoencoder)

This repository contains a Python implementation of an end-to-end digital communication link using a deep autoencoder. This approach replaces the traditional, hand-crafted blocks of a physical layer (e.g., modulator, channel coder) with a single, optimized neural network.

The autoencoder learns to jointly optimize the transmitter (Encoder) and receiver (Decoder) to minimize the end-to-end Bit Error Rate (BER) over a simulated channel. This simulation includes both **Additive White Gaussian Noise (AWGN)** and **Rayleigh Fading**, modeling a realistic wireless environment.

<div align="center">
  <img src="ber_plot.png" alt="BER Performance Plot" width="600"/>
</div>

---

## System Architecture

The entire communication chain is modeled as a single Keras model:

1. **Encoder (Transmitter):** A neural network that takes a one-hot encoded message (representing $k$ bits) and maps it to $n$ complex symbols (represented as $2n$ real values). A normalization layer ensures the average transmission power is constrained.

2. **Channel (Simulation Layer):** A custom, non-trainable Keras layer that simulates the physical channel. For each batch, it:
   * Selects a random $E_b/N_0$ value from a predefined training range.
   * Generates a complex **Rayleigh fading** coefficient, $h$.
   * Calculates and adds the corresponding **AWGN**, $w$.
   * Applies the channel model: $y = h \cdot x + w$.

3. **Decoder (Receiver):** A neural network that receives the corrupted signal $y$ and the Channel State Information (CSI), $h$. It then acts as a classifier to predict which of the $M$ possible messages was originally sent.

---

## Key Parameters

The system is configured with the following parameters:

* **$k$**: 4 (Number of information bits per message)  
* **$M$**: 16 (Total unique messages, $M = 2^k$)  
* **$n$**: 2 (Number of complex symbols or "channel uses" per message)  
* **$R$**: 2.0 (Code rate, $R = k/n$)

---

## Tech Stack

<div align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Keras-D0001B?style=for-the-badge&logo=keras&logoColor=white" alt="Keras"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/Matplotlib-3175A2?style=for-the-badge&logo=matplotlib&logoColor=white" alt="Matplotlib"/>
</div>

---

## Getting Started

Follow these steps to get the project running on your local machine.

### 1. Prerequisites

- Python 3.10 or higher  
- `pip` and `venv`

### 2. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/AI_Digital_Link.git
cd AI_Digital_Link
```

### 3. Create and Activate a Virtual Environment

**For macOS / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

**For Windows**
```powershell
python -m venv venv
.\venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Train the Model

Run the training script. This will build the autoencoder, train it, and save the weights.

```bash
python3 train.py
```
(This will create `encoder_weights.weights.h5` and `decoder_weights.weights.h5`)

### 6. Evaluate Performance

Run the evaluation script to generate the performance plots using the trained weights.

```bash
python3 evaluate.py
```
(This will generate `ber_plot.png` and `constellation.png`)

---

## Project Structure

```
AI_Digital_Link/
├── .venv/                        # Python virtual environment
├── autoencoder_model.py          # Defines Encoder, Decoder, and ChannelLayer
├── train.py                      # Script to train the autoencoder
├── evaluate.py                   # Script to run BER simulation and plot results
├── encoder_weights.weights.h5    # (Generated) Weights for the transmitter
├── decoder_weights.weights.h5    # (Generated) Weights for the receiver
├── ber_plot.png                  # (Generated) Final BER performance plot
├── constellation.png             # (Generated) Final constellation plot
├── .gitignore                    # Git ignore file
├── README.md                     # This file
└── requirements.txt              # Project dependencies
```

---

## Results and Analysis

The evaluation script produces two plots that visualize the project's success.

### BER Performance (`ber_plot.png`)
This plot shows the Bit Error Rate (BER) versus $E_b/N_0$. The downward-sloping curve demonstrates that the model has learned a robust communication strategy. As the signal-to-noise ratio increases, the bit error rate decreases, proving the effectiveness of the end-to-end learning.

### Learned Constellation (`constellation.png`)
<div align="center">
  <img src="constellation.png" alt="Learned Constellation Plot" width="600"/>
</div>

Because we set $k=4$ bits and $n=2$ symbols, the network learned to spread the information of 16 messages across two separate symbol transmissions (Symbol 1 and 2). This is a form of channel coding automatically discovered by the AI. Instead of a standard modulation like 16-QAM (which places all 16 points on a single symbol), this two-symbol approach provides greater robustness against the Rayleigh fading channel it was trained on.

---

## Author

Alborz Babazadeh  
[LinkedIn](https://www.linkedin.com/in/alborzbabazadeh/) • [GitHub](https://github.com/alborzbm)
