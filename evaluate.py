import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from autoencoder_model import build_encoder, build_decoder
import sys

# System Parameters
k = 4
M = 2**k
n = 2
R = k / n

# Simulation parameters
EBN0_DB_RANGE = np.arange(0.0, 13.0, 1.0)
N_TEST_SAMPLES = 200_000

def create_bit_lookup_table(k):
    M = 2**k
    lut = np.zeros((M, k), dtype=int)
    for i in range(M):
        bits = bin(i)[2:].zfill(k)
        lut[i] = [int(b) for b in bits]
    return lut

def calculate_ber(y_true, y_pred, lut):
    true_bits = lut[y_true]
    pred_bits = lut[y_pred]
    errors = np.sum(true_bits != pred_bits, axis=1)
    return np.sum(errors)

print("Loading trained models...")
encoder = build_encoder(M, n)
decoder = build_decoder(M, n)

try:
    encoder.load_weights("encoder_weights.weights.h5")
    decoder.load_weights("decoder_weights.weights.h5")
    print("Weights loaded successfully.")
except:
    print("Error: Model weights not found. Run 'train.py' first.")
    sys.exit()

print(f"Starting BER simulation for {len(EBN0_DB_RANGE)} Eb/N0 points...")
ber_results = []
bit_lookup_table = create_bit_lookup_table(k)

for ebn0_db in EBN0_DB_RANGE:
    ebn0_linear = 10.0**(ebn0_db / 10.0)
    noise_variance = 1.0 / (2.0 * R * ebn0_linear)
    sigma = np.sqrt(noise_variance)
    
    test_messages = np.random.randint(0, M, size=N_TEST_SAMPLES)
    one_hot_messages = tf.keras.utils.to_categorical(test_messages, num_classes=M)
    
    tx_signals = encoder.predict(one_hot_messages, batch_size=1024)
    
    tx_complex = tx_signals[:, :n] + 1j * tx_signals[:, n:]
    
    h_real = np.random.normal(0, np.sqrt(1/2), size=(N_TEST_SAMPLES, 1))
    h_imag = np.random.normal(0, np.sqrt(1/2), size=(N_TEST_SAMPLES, 1))
    h_complex = h_real + 1j * h_imag
    
    noise_real = np.random.normal(0, sigma, size=tx_complex.shape)
    noise_imag = np.random.normal(0, sigma, size=tx_complex.shape)
    noise_complex = noise_real + 1j * noise_imag
    
    rx_complex = (h_complex * tx_complex) + noise_complex
    
    rx_signals = np.concatenate([np.real(rx_complex), np.imag(rx_complex)], axis=1)
    h_for_decoder = np.concatenate([h_real, h_imag], axis=1)
    
    pred_softmax = decoder.predict([rx_signals, h_for_decoder], batch_size=1024)
    pred_messages = np.argmax(pred_softmax, axis=1)
    
    total_bit_errors = calculate_ber(test_messages, pred_messages, bit_lookup_table)
    total_bits_sent = N_TEST_SAMPLES * k
    ber = total_bit_errors / total_bits_sent
    
    ber_results.append(ber)
    print(f"  Eb/N0: {ebn0_db:4.1f} dB  |  BER: {ber:1.2e}")

print("Simulation complete. Plotting results...")

plt.figure(figsize=(10, 6))
plt.semilogy(EBN0_DB_RANGE, ber_results, 'r-o', label=f'AI Autoencoder (k={k}, n={n}) - Rayleigh')
plt.xlabel('Eb/N0 (dB)')
plt.ylabel('Bit Error Rate (BER)')
plt.title('End-to-End Autoencoder Performance')
plt.legend()
plt.grid(True, which="both", ls="--")
plt.ylim(1e-5, 1.0)
plt.savefig('ber_plot.png')
print("BER plot saved as 'ber_plot.png'")

identity_matrix = tf.keras.utils.to_categorical(np.arange(0, M), num_classes=M)
constellation_points = encoder.predict(identity_matrix)

plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.scatter(constellation_points[:, 0], constellation_points[:, 1])
for i in range(M):
    plt.text(constellation_points[i, 0], constellation_points[i, 1] + 0.02, f'{i}')
plt.title(f'Learned Constellation - Symbol 1')
plt.xlabel('I-Component')
plt.ylabel('Q-Component')
plt.grid(True)
plt.axis('square')

plt.subplot(1, 2, 2)
plt.scatter(constellation_points[:, 2], constellation_points[:, 3], c='r')
for i in range(M):
    plt.text(constellation_points[i, 2], constellation_points[i, 3] + 0.02, f'{i}')
plt.title(f'Learned Constellation - Symbol 2')
plt.xlabel('I-Component')
plt.ylabel('Q-Component')
plt.grid(True)
plt.axis('square')

plt.tight_layout()
plt.savefig('constellation.png')
print("Constellation plot saved as 'constellation.png'")