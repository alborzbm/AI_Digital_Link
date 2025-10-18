import numpy as np
import tensorflow as tf
from autoencoder_model import build_encoder, build_decoder, ChannelLayer, build_autoencoder

# System Parameters
k = 4
M = 2**k
n = 2
R = k / n

# Training parameters
N_SAMPLES = 500_000
BATCH_SIZE = 256
EPOCHS = 50
VALIDATION_SPLIT = 0.1
EBN0_DB_MIN = 0.0
EBN0_DB_MAX = 10.0

print(f"System Parameters: k={k}, M={M}, n={n}, R={R}")

# Generate Training Data
print("Generating training data...")
train_messages = np.random.randint(0, M, size=N_SAMPLES)
X_train = tf.keras.utils.to_categorical(train_messages, num_classes=M)
Y_train = X_train

# Build Models
print("Building models...")
encoder = build_encoder(M, n)
decoder = build_decoder(M, n)
channel = ChannelLayer(k=k, n=n, ebn0_db_min=EBN0_DB_MIN, ebn0_db_max=EBN0_DB_MAX)

autoencoder = build_autoencoder(encoder, decoder, channel)

autoencoder.compile(optimizer='adam', 
                    loss='categorical_crossentropy', 
                    metrics=['accuracy'])

autoencoder.summary()

# Train the Model
print("Starting training...")
history = autoencoder.fit(
    X_train,
    Y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=VALIDATION_SPLIT,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    ]
)

print("Training complete.")

# Save Model Weights
print("Saving model weights...")
encoder.save_weights("encoder_weights.weights.h5")
decoder.save_weights("decoder_weights.weights.h5")

print("Project training finished. Weights saved.")