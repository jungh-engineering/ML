import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import scipy.io as sio # Added import for scipy.io

np.random.seed(42)
tf.random.set_seed(42)

# ============================================================================
# DATA PREPROCESSING
# ============================================================================

class EEGDataProcessor:
    """Process EEG data from MATLAB struct format to training-ready tensors"""

    def __init__(self, sequence_length=1000):
        """
        Args:
            sequence_length: Number of time steps per trial (adjust based on your data)
        """
        self.sequence_length = sequence_length
        self.scaler = StandardScaler()

    def prepare_data(self, subject_data):
        """
        Prepare data from MATLAB struct format

        Args:
            subject_data: List of subject dicts with keys 'L', 'R', 'Re'

        Returns:
            X: Feature array of shape (n_trials, sequence_length, n_channels)
            y: Label array of shape (n_trials,)
        """
        all_trials = []
        all_labels = []

        for subject in subject_data:
            # Extract trials for each class
            left_trials = subject['L']
            right_trials = subject['R']
            rest_trials = subject['Re']

            # Process left hand trials (label=0)
            for trial in left_trials:
                processed_trial = self._process_trial(trial)
                if processed_trial is not None:
                    all_trials.append(processed_trial)
                    all_labels.append(0)

            # Process right hand trials (label=1)
            for trial in right_trials:
                processed_trial = self._process_trial(trial)
                if processed_trial is not None:
                    all_trials.append(processed_trial)
                    all_labels.append(1)

            # Process rest trials (label=2)
            for trial in rest_trials:
                processed_trial = self._process_trial(trial)
                if processed_trial is not None:
                    all_trials.append(processed_trial)
                    all_labels.append(2)

        X = np.array(all_trials)
        y = np.array(all_labels)

        return X, y

    def _process_trial(self, trial):
        """
        Process a single trial

        Args:
            trial: 2D array (time_steps, channels)

        Returns:
            Processed trial of shape (sequence_length, channels)
        """
        if len(trial.shape) != 2:
            return None

        n_samples, n_channels = trial.shape

        # Resample or pad to fixed sequence length
        if n_samples > self.sequence_length:
            # Downsample
            indices = np.linspace(0, n_samples-1, self.sequence_length, dtype=int)
            trial = trial[indices, :]
        elif n_samples < self.sequence_length:
            # Pad with zeros
            padding = np.zeros((self.sequence_length - n_samples, n_channels))
            trial = np.vstack([trial, padding])

        return trial

    def normalize_data(self, X_train, X_val, X_test):
        """
        Normalize data across time and channels

        Args:
            X_train: Training data (n_trials, sequence_length, n_channels)
            X_val: Validation data (n_trials, sequence_length, n_channels)
            X_test: Test data (n_trials, sequence_length, n_channels)

        Returns:
            Normalized X_train, X_val, and X_test
        """
        # Reshape for scaling
        n_train, seq_len, n_channels = X_train.shape
        n_val = X_val.shape[0]
        n_test = X_test.shape[0]

        X_train_reshaped = X_train.reshape(-1, n_channels)
        X_val_reshaped = X_val.reshape(-1, n_channels)
        X_test_reshaped = X_test.reshape(-1, n_channels)

        # Fit on training data and transform all splits
        self.scaler.fit(X_train_reshaped)
        X_train_normalized = self.scaler.transform(X_train_reshaped)
        X_val_normalized = self.scaler.transform(X_val_reshaped)
        X_test_normalized = self.scaler.transform(X_test_reshaped)

        # Reshape back
        X_train_normalized = X_train_normalized.reshape(n_train, seq_len, n_channels)
        X_val_normalized = X_val_normalized.reshape(n_val, seq_len, n_channels)
        X_test_normalized = X_test_normalized.reshape(n_test, seq_len, n_channels)

        return X_train_normalized, X_val_normalized, X_test_normalized


# ============================================================================
# CNN MODEL
# ============================================================================

class EEGNet_CNN:
    """
    CNN Architecture for EEG Motor Imagery Classification
    Based on EEGNet principles with temporal and spatial convolutions
    """

    def __init__(self, input_shape, n_classes=3):
        """
        Args:
            input_shape: (sequence_length, n_channels)
            n_classes: Number of output classes
        """
        self.input_shape = input_shape
        self.n_classes = n_classes

    def build_model(self):
        """Build the CNN architecture"""

        inputs = layers.Input(shape=self.input_shape)

        # Block 1: Temporal Convolution
        x = layers.Conv1D(filters=64, kernel_size=25, padding='same',
                         name='temporal_conv1')(inputs)
        x = layers.BatchNormalization(name='bn1')(x)
        x = layers.Activation('elu')(x)
        x = layers.Dropout(0.3)(x)

        # Global Average Pooling
        x = layers.GlobalAveragePooling1D()(x)

        # Minimal dense layer
        x = layers.Dense(32, activation='elu', name='dense1')(x)
        x = layers.Dropout(0.3)(x)

        # Output layer
        outputs = layers.Dense(self.n_classes, activation='softmax',
                              name='output')(x)

        model = models.Model(inputs=inputs, outputs=outputs, name='EEGNet_CNN')

        return model


# ============================================================================
# TRANSFORMER MODEL
# ============================================================================

class TransformerBlock(layers.Layer):
    """Transformer block with multi-head attention"""

    def __init__(self, embed_dim, num_heads, ff_dim, dropout_rate=0.1):
        super(TransformerBlock, self).__init__()
        self.att = layers.MultiHeadAttention(num_heads=num_heads,
                                             key_dim=embed_dim)
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation='relu'),
            layers.Dense(embed_dim)
        ])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(dropout_rate)
        self.dropout2 = layers.Dropout(dropout_rate)

    def call(self, inputs, training=False):
        # Multi-head attention
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)

        # Feed-forward network
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        out2 = self.layernorm2(out1 + ffn_output)

        return out2


class PositionalEncoding(layers.Layer):
    """Positional encoding for transformer"""

    def __init__(self, sequence_length, embed_dim):
        super(PositionalEncoding, self).__init__()
        self.pos_encoding = self.positional_encoding(sequence_length, embed_dim)

    def get_angles(self, pos, i, embed_dim):
        angle_rates = 1 / np.power(10000, (2 * (i//2)) / np.float32(embed_dim))
        return pos * angle_rates

    def positional_encoding(self, sequence_length, embed_dim):
        angle_rads = self.get_angles(
            np.arange(sequence_length)[:, np.newaxis],
            np.arange(embed_dim)[np.newaxis, :],
            embed_dim
        )

        # Apply sin to even indices
        angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
        # Apply cos to odd indices
        angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])

        pos_encoding = angle_rads[np.newaxis, ...]
        return tf.cast(pos_encoding, dtype=tf.float32)

    def call(self, x):
        return x + self.pos_encoding[:, :tf.shape(x)[1], :]


class EEGTransformer:
    """
    Transformer Architecture for EEG Motor Imagery Classification
    Uses multi-head attention to capture temporal dependencies
    """

    def __init__(self, input_shape, n_classes=3,
                 embed_dim=32, num_heads=2, ff_dim=64,
                 num_transformer_blocks=1):
        """
        Args:
            input_shape: (sequence_length, n_channels)
            n_classes: Number of output classes
            embed_dim: Embedding dimension (reduced from 128 to 64)
            num_heads: Number of attention heads (reduced from 8 to 4)
            ff_dim: Feed-forward dimension (reduced from 256 to 128)
            num_transformer_blocks: Number of transformer blocks (reduced from 4 to 2)
        """
        self.input_shape = input_shape
        self.n_classes = n_classes
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.num_transformer_blocks = num_transformer_blocks

    def build_model(self):
        """Build the Transformer architecture"""

        sequence_length, n_channels = self.input_shape

        inputs = layers.Input(shape=self.input_shape)

        # Project input channels to embedding dimension
        x = layers.Dense(self.embed_dim, name='input_projection')(inputs)

        # Add positional encoding
        x = PositionalEncoding(sequence_length, self.embed_dim)(x)

        # Stack transformer blocks
        for i in range(self.num_transformer_blocks):
            x = TransformerBlock(
                embed_dim=self.embed_dim,
                num_heads=self.num_heads,
                ff_dim=self.ff_dim,
                dropout_rate=0.1
            )(x)

        # Global average pooling
        x = layers.GlobalAveragePooling1D()(x)

        # Dense layers
        x = layers.Dense(128, activation='relu', name='dense1')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(64, activation='relu', name='dense2')(x)
        x = layers.Dropout(0.5)(x)

        # Output layer
        outputs = layers.Dense(self.n_classes, activation='softmax',
                              name='output')(x)

        model = models.Model(inputs=inputs, outputs=outputs,
                           name='EEG_Transformer')

        return model


# ============================================================================
# TRAINING AND EVALUATION
# ============================================================================

class ModelTrainer:
    """Train and evaluate models"""

    def __init__(self, model, model_name='Model'):
        self.model = model
        self.model_name = model_name
        self.history = None

    def compile_model(self, learning_rate=0.001):
        """Compile the model"""
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

    def train(self, X_train, y_train, X_val, y_val,
              epochs=10, batch_size=32, verbose=1):
        """
        Train the model

        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            epochs: Number of training epochs (reduced to 10 for faster execution)
            batch_size: Batch size
            verbose: Verbosity mode

        Returns:
            Training history
        """
        # Callbacks
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,  # Reduced patience for faster training
            restore_best_weights=True,
            verbose=1
        )

        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,  # Reduced patience
            min_lr=1e-7,
            verbose=1
        )

        # Train
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping, reduce_lr],
            verbose=verbose
        )

        return self.history

    def save(self, filepath=None):
        """
        Save the trained model to file

        Args:
            filepath: Path to save the model. If None, uses default naming
        """
        if filepath is None:
            filepath = f'{self.model_name.lower()}_model.h5'

        self.model.save(filepath)
        print(f"✓ Model saved to {filepath}")
        return self


# ============================================================================
# DUMMY DATA GENERATION
# ============================================================================

def generate_dummy_data(n_trials_per_class=50, sequence_length=1000, n_channels=22):
    """
    Generate dummy EEG data for testing

    Args:
        n_trials_per_class: Number of trials per class
        sequence_length: Number of time steps
        n_channels: Number of EEG channels

    Returns:
        subject_data: List with dummy subject data
    """
    np.random.seed(42)

    # Generate dummy trials for each class
    def generate_class_trials(n_trials, base_freq):
        trials = []
        for _ in range(n_trials):
            # Generate sinusoidal signals with some noise
            t = np.linspace(0, 10, sequence_length)
            trial = np.zeros((sequence_length, n_channels))

            for ch in range(n_channels):
                # Sinusoidal component
                signal = np.sin(2 * np.pi * base_freq * t + ch * np.pi / n_channels)

                # Add some noise
                noise = np.random.normal(0, 0.5, sequence_length)

                # Combine signal and noise
                trial[:, ch] = signal + noise

            trials.append(trial)
        return trials

    # Generate trials for left, right, and rest
    left_trials = generate_class_trials(n_trials_per_class, 8.0)  # Alpha rhythm
    right_trials = generate_class_trials(n_trials_per_class, 10.0)  # Beta rhythm
    rest_trials = generate_class_trials(n_trials_per_class, 12.0)  # Mu rhythm

    # Create subject data dict
    subject_data = [{
        'L': left_trials,
        'R': right_trials,
        'Re': rest_trials
    }]

    return subject_data


# ============================================================================
# MAIN EXECUTION EXAMPLE
# ============================================================================

if __name__ == "__main__":
    print("Motor-Imagery EEG Classification Test: CNN vs Transformer (Dummy Data)")
    print("="*70)

    # Generate dummy data instead of loading from file
    print("Generating dummy EEG data...")
    subject_data = generate_dummy_data(n_trials_per_class=50, sequence_length=1000, n_channels=22)

    # Determine sequence_length and n_channels
    sequence_length = 1000
    n_channels = 22

    # 1. Process data using the EEGDataProcessor
    processor = EEGDataProcessor(sequence_length=sequence_length)
    X, y = processor.prepare_data(subject_data)

    print(f"\nShape of processed X (features): {X.shape}")
    print(f"Shape of processed y (labels): {y.shape}")

    # 2. Split data into training, validation, and testing sets
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

    print(f"\nShape of X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"Shape of X_val: {X_val.shape}, y_val: {y_val.shape}")
    print(f"Shape of X_test: {X_test.shape}, y_test: {y_test.shape}")

    # 3. Normalize data
    X_train_normalized, X_val_normalized, X_test_normalized = processor.normalize_data(X_train, X_val, X_test)

    print(f"\nShape of X_train_normalized: {X_train_normalized.shape}")

    # 4. Build and train CNN model
    print("\n" + "="*70)
    print("TRAINING CNN MODEL")
    print("="*70)
    cnn_builder = EEGNet_CNN(input_shape=(sequence_length, n_channels), n_classes=3)
    cnn_model = cnn_builder.build_model()
    cnn_trainer = ModelTrainer(cnn_model, 'CNN')
    cnn_trainer.compile_model(learning_rate=0.001)
    cnn_trainer.train(X_train_normalized, y_train, X_val_normalized, y_val, epochs=10, batch_size=32)
    cnn_trainer.save()

    # 5. Build and train Transformer model
    print("\n" + "="*70)
    print("TRAINING TRANSFORMER MODEL")
    print("="*70)
    trans_builder = EEGTransformer(input_shape=(sequence_length, n_channels), n_classes=3)
    trans_model = trans_builder.build_model()
    trans_trainer = ModelTrainer(trans_model, 'Transformer')
    trans_trainer.compile_model(learning_rate=0.001)
    trans_trainer.train(X_train_normalized, y_train, X_val_normalized, y_val, epochs=10, batch_size=16)
    trans_trainer.save()

    print("\nMotor-Imagery EEG Classification test pipeline complete.")
    print("Model weights saved as 'cnn_model.keras' and 'transformer_model.keras'")

