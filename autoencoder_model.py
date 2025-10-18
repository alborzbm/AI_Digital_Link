import tensorflow as tf
from tensorflow.keras.layers import Layer, Input, Dense, Lambda, Concatenate
from tensorflow.keras.models import Model
import numpy as np

class ChannelLayer(Layer):
    def __init__(self, k, n, ebn0_db_min=0.0, ebn0_db_max=10.0, **kwargs):
        super(ChannelLayer, self).__init__(**kwargs)
        self.k = k
        self.n = n
        self.R = self.k / self.n
        self.ebn0_db_min = ebn0_db_min
        self.ebn0_db_max = ebn0_db_max
        self.trainable = False

    def call(self, x):
        batch_size = tf.shape(x)[0]
        
        ebn0_min_linear = 10**(self.ebn0_db_min / 10.0)
        ebn0_max_linear = 10**(self.ebn0_db_max / 10.0)
        
        ebn0_linear = tf.random.uniform(shape=[batch_size, 1], 
                                        minval=ebn0_min_linear, 
                                        maxval=ebn0_max_linear)
        
        noise_variance = 1.0 / (2.0 * self.R * ebn0_linear)
        sigma = tf.sqrt(noise_variance)
        
        x_complex = tf.complex(x[:, :self.n], x[:, self.n:])
        
        h_real = tf.random.normal(shape=[batch_size, 1], stddev=tf.sqrt(1.0/2.0))
        h_imag = tf.random.normal(shape=[batch_size, 1], stddev=tf.sqrt(1.0/2.0))
        h_complex = tf.complex(h_real, h_imag)
        
        noise_real = tf.random.normal(shape=tf.shape(x_complex), stddev=sigma)
        noise_imag = tf.random.normal(shape=tf.shape(x_complex), stddev=sigma)
        noise_complex = tf.complex(noise_real, noise_imag)
        
        y_complex = h_complex * x_complex + noise_complex
        y_real = tf.concat([tf.math.real(y_complex), tf.math.imag(y_complex)], axis=1)
        h_for_decoder = tf.concat([h_real, h_imag], axis=1)
        
        return [y_real, h_for_decoder]

def build_encoder(M, n):
    encoder_input = Input(shape=(M,), name="Encoder_Input")
    x = Dense(M, activation='relu', name="Encoder_Hidden_1")(encoder_input)
    x = Dense(2 * n, activation='linear', name="Encoder_Output_Raw")(x)
    
    # Power constraint
    encoder_output = Lambda(lambda z: tf.keras.backend.l2_normalize(z, axis=1), 
                            name="Encoder_Output_Normalized")(x)
    
    model = Model(encoder_input, encoder_output, name="Encoder")
    return model

def build_decoder(M, n):
    decoder_input_y = Input(shape=(2 * n,), name="Decoder_Input_y")
    decoder_input_h = Input(shape=(2,), name="Decoder_Input_h")
    
    merged_input = Concatenate(name="Decoder_Merged_Input")([decoder_input_y, decoder_input_h])
    
    x = Dense(M, activation='relu', name="Decoder_Hidden_1")(merged_input)
    x = Dense(M, activation='relu', name="Decoder_Hidden_2")(x)
    
    decoder_output = Dense(M, activation='softmax', name="Decoder_Output_Softmax")(x)
    
    model = Model(inputs=[decoder_input_y, decoder_input_h], outputs=decoder_output, name="Decoder")
    return model

def build_autoencoder(encoder, decoder, channel_layer):
    autoencoder_input = Input(shape=(encoder.input_shape[1],), name="Autoencoder_Input")
    encoded_signal = encoder(autoencoder_input)
    received_signal, channel_state = channel_layer(encoded_signal)
    decoded_message = decoder([received_signal, channel_state])
    
    model = Model(autoencoder_input, decoded_message, name="End_to_End_Autoencoder")
    return model