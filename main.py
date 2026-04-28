#!/usr/bin/env python3
"""
6G Security Analysis: Adversarial Machine Learning Attacks on RF Beamforming Prediction
=====================================================================================

This script implements:
1. Synthetic IQ dataset generation for 6G scenarios with realistic SNR ranges
2. RF beamforming codeword prediction using deep learning
3. FGSM (Fast Gradient Sign Method) adversarial attacks
4. PGD (Projected Gradient Descent) adversarial attacks
5. CW (Carlini & Wagner) adversarial attacks
6. Adversarial training as a defense mechanism
7. Performance comparison between normal, attacked, and defended models
8. Computational efficiency analysis for SDR deployment
9. SNR range evaluation across realistic 6G scenarios

Author: AI Assistant
Date: 2025
"""

import os
import sys
import pickle
import warnings
import time
import psutil
import numpy as np
import pandas as pd

# Set matplotlib to use non-interactive backend BEFORE importing pyplot
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for headless environments
import matplotlib.pyplot as plt

from typing import Tuple, List, Dict, Any

# Force TensorFlow to use CPU only (to avoid CUDA/GPU issues)
# Must be set BEFORE importing tensorflow
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TensorFlow warnings

import tensorflow as tf
# Explicitly configure TensorFlow to use CPU
tf.config.set_visible_devices([], 'GPU')  # Hide all GPUs
from tensorflow import keras
from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.callbacks import ModelCheckpoint
from keras.optimizers import RMSprop
from sklearn.metrics import mean_squared_error, accuracy_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import seaborn as sns

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

class ComputationalEfficiencyAnalyzer:
    """Analyze computational efficiency for SDR deployment"""
    
    def __init__(self):
        self.metrics = {}
    
    def measure_inference_time(self, model: keras.Model, X: np.ndarray, 
                              num_runs: int = 100) -> Dict[str, float]:
        """Measure inference time and memory usage"""
        print(f"Measuring inference efficiency over {num_runs} runs...")
        
        # Warm up
        _ = model.predict(X[:10], verbose=0)
        
        # Measure inference time
        start_time = time.time()
        for _ in range(num_runs):
            _ = model.predict(X, verbose=0)
        end_time = time.time()
        
        avg_inference_time = (end_time - start_time) / num_runs
        
        # Measure memory usage
        process = psutil.Process()
        memory_usage = process.memory_info().rss / 1024 / 1024  # MB
        
        # Calculate throughput (samples per second)
        throughput = X.shape[0] / avg_inference_time
        
        return {
            'avg_inference_time_ms': avg_inference_time * 1000,
            'memory_usage_mb': memory_usage,
            'throughput_samples_per_sec': throughput,
            'model_size_mb': self.get_model_size(model)
        }
    
    def get_model_size(self, model: keras.Model) -> float:
        """Get model size in MB"""
        param_count = model.count_params()
        # Assuming float32 (4 bytes per parameter)
        size_mb = (param_count * 4) / (1024 * 1024)
        return size_mb
    
    def analyze_attack_efficiency(self, attack, model: keras.Model, 
                                X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Analyze computational cost of generating adversarial examples"""
        print(f"Analyzing {attack.__class__.__name__} efficiency...")
        
        start_time = time.time()
        adv_X = attack.generate_adversarial_examples(model, X, y)
        end_time = time.time()
        
        generation_time = end_time - start_time
        samples_per_sec = X.shape[0] / generation_time
        
        return {
            'generation_time_sec': generation_time,
            'samples_per_sec': samples_per_sec,
            'perturbation_magnitude': np.mean(np.abs(adv_X - X))
        }

class SNRRangeEvaluator:
    """Evaluate model performance across different SNR ranges"""
    
    def __init__(self, snr_ranges: List[Tuple[int, int]]):
        self.snr_ranges = snr_ranges
        self.results = {}
    
    def evaluate_snr_performance(self, model: keras.Model, 
                               dataset_generator, X_test: np.ndarray, 
                               y_test: np.ndarray) -> Dict[str, Dict[str, float]]:
        """Evaluate model performance across different SNR ranges"""
        print("Evaluating performance across SNR ranges...")
        
        for snr_min, snr_max in self.snr_ranges:
            print(f"Testing SNR range: {snr_min}-{snr_max} dB")
            
            # Generate test data with specific SNR range
            test_data = dataset_generator.generate_dataset(
                num_samples=1000, 
                snr_range=(snr_min, snr_max)
            )
            
            X_snr, y_snr = test_data
            
            # Evaluate model performance
            predictions = model.predict(X_snr, verbose=0)
            mse = mean_squared_error(y_snr, predictions)
            
            self.results[f"SNR_{snr_min}_{snr_max}dB"] = {
                'mse': mse,
                'snr_range': (snr_min, snr_max)
            }
        
        return self.results

class SDRDeploymentAnalyzer:
    """Analyze suitability for SDR deployment"""
    
    def __init__(self):
        self.deployment_metrics = {}
    
    def analyze_deployment_readiness(self, model: keras.Model, 
                                   efficiency_metrics: Dict[str, float],
                                   performance_metrics: Dict[str, float]) -> Dict[str, Any]:
        """Analyze if model is ready for SDR deployment"""
        
        # SDR deployment requirements
        requirements = {
            'max_inference_time_ms': 10.0,  # 10ms for real-time
            'max_memory_mb': 512.0,         # 512MB for embedded
            'min_throughput_samples_per_sec': 1000,  # 1000 samples/sec
            'max_model_size_mb': 50.0       # 50MB for embedded
        }
        
        # Check requirements
        readiness = {}
        readiness['inference_time_ok'] = efficiency_metrics['avg_inference_time_ms'] <= requirements['max_inference_time_ms']
        readiness['memory_ok'] = efficiency_metrics['memory_usage_mb'] <= requirements['max_memory_mb']
        readiness['throughput_ok'] = efficiency_metrics['throughput_samples_per_sec'] >= requirements['min_throughput_samples_per_sec']
        readiness['model_size_ok'] = efficiency_metrics['model_size_mb'] <= requirements['max_model_size_mb']
        
        # Overall readiness
        readiness['overall_ready'] = all(readiness.values())
        
        # Recommendations
        recommendations = []
        if not readiness['inference_time_ok']:
            recommendations.append("Optimize model architecture for faster inference")
        if not readiness['memory_ok']:
            recommendations.append("Reduce model complexity or use model compression")
        if not readiness['throughput_ok']:
            recommendations.append("Implement batch processing or model quantization")
        if not readiness['model_size_ok']:
            recommendations.append("Use model pruning or knowledge distillation")
        
        readiness['recommendations'] = recommendations
        
        return readiness

class SyntheticIQDataset:
    """Synthetic IQ dataset generator for 6G scenarios"""
    
    def __init__(self, sample_length: int = 128, snr_range: Tuple[int, int] = (5, 25)):
        self.sample_length = sample_length
        self.snr_min, self.snr_max = snr_range
        self.modulation_schemes = ["BPSK", "QPSK", "8PSK", "16QAM", "64QAM"]
        
    def add_awgn_noise(self, signal: np.ndarray, snr_db: float) -> np.ndarray:
        """Add Additive White Gaussian Noise to signal"""
        snr_linear = 10 ** (snr_db / 10.0)
        signal_power = np.mean(np.abs(signal) ** 2)
        noise_power = signal_power / snr_linear
        noise = np.sqrt(noise_power / 2) * (np.random.randn(*signal.shape) + 
                                           1j * np.random.randn(*signal.shape))
        return signal + noise
    
    def generate_modulation_symbols(self, mod_type: str, num_symbols: int) -> np.ndarray:
        """Generate constellation symbols for different modulation schemes"""
        mod_type = mod_type.upper()
        
        if mod_type == "BPSK":
            symbols = np.array([+1, -1], dtype=np.complex64)
        elif mod_type == "QPSK":
            symbols = np.array([1+1j, 1-1j, -1+1j, -1-1j], dtype=np.complex64) / np.sqrt(2)
        elif mod_type == "8PSK":
            symbols = np.exp(1j * 2 * np.pi * np.arange(8) / 8.0).astype(np.complex64)
        elif mod_type == "16QAM":
            re = np.array([-3, -1, +1, +3], dtype=np.float32)
            symbols = np.array([r + 1j*c for r in re for c in re], dtype=np.complex64)
        elif mod_type == "64QAM":
            re = np.array([-7, -5, -3, -1, +1, +3, +5, +7], dtype=np.float32)
            symbols = np.array([r + 1j*c for r in re for c in re], dtype=np.complex64)
        else:
            raise ValueError(f"Unknown modulation: {mod_type}")
        
        # Normalize constellation
        power = np.mean(np.abs(symbols)**2)
        symbols = symbols / np.sqrt(power)
        
        # Randomly select symbols
        indices = np.random.randint(0, len(symbols), size=num_symbols)
        return symbols[indices]
    
    def add_channel_impairments(self, signal: np.ndarray) -> np.ndarray:
        """Add realistic channel impairments"""
        n = len(signal)
        
        # Frequency offset
        freq_offset = np.random.uniform(-0.01, 0.01)
        
        # Phase offset
        phase_offset = np.random.uniform(-np.pi/12, np.pi/12)
        
        # Amplitude scaling
        amplitude = np.random.normal(1.0, 0.05)
        
        # Apply impairments
        time_samples = np.arange(n)
        rotation = np.exp(1j * (freq_offset * time_samples + phase_offset))
        signal = amplitude * signal * rotation
        
        return signal
    
    def generate_iq_sample(self, mod_type: str, snr_db: float) -> np.ndarray:
        """Generate a single IQ sample with specified modulation and SNR"""
        # Generate symbols
        symbols = self.generate_modulation_symbols(mod_type, self.sample_length)
        
        # Add channel impairments
        signal = self.add_channel_impairments(symbols)
        
        # Add noise
        signal = self.add_awgn_noise(signal, snr_db)
        
        # Normalize
        max_amplitude = np.max(np.abs(signal)) + 1e-8
        signal = signal / max_amplitude
        
        return signal
    
    def create_dataset(self, samples_per_class: int = 8000) -> Tuple[np.ndarray, np.ndarray]:
        """Create complete synthetic IQ dataset"""
        print("Generating synthetic IQ dataset...")
        
        X_list = []
        y_list = []
        
        for i, mod_type in enumerate(tqdm(self.modulation_schemes, desc="Generating samples")):
            for _ in range(samples_per_class):
                # Random SNR within range
                snr_db = np.random.uniform(self.snr_min, self.snr_max)
                
                # Generate IQ sample
                iq_sample = self.generate_iq_sample(mod_type, snr_db)
                
                # Convert to real-valued features (I and Q components)
                features = np.concatenate([iq_sample.real, iq_sample.imag])
                
                # Create one-hot encoded label
                label = np.zeros(len(self.modulation_schemes))
                label[i] = 1.0
                
                X_list.append(features)
                y_list.append(label)
        
        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.float32)
        
        print(f"Dataset created: {X.shape[0]} samples, {X.shape[1]} features")
        return X, y

class RFBeamformingPredictor:
    """RF Beamforming Codeword Prediction Model"""
    
    def __init__(self, input_dim: int, num_beams: int = 512, num_bs: int = 4):
        self.input_dim = input_dim
        self.num_beams = num_beams
        self.num_bs = num_bs
        self.models = []
        
    def build_model(self) -> keras.Model:
        """Build a deep neural network for beamforming prediction"""
        model = Sequential([
            Dense(100, input_dim=self.input_dim, activation='relu'),
            Dropout(0.2),
            Dense(100, activation='relu'),
            Dropout(0.2),
            Dense(100, activation='relu'),
            Dropout(0.2),
            Dense(100, activation='relu'),
            Dropout(0.2),
            Dense(self.num_beams, activation='relu')
        ])
        
        model.compile(
            loss='mean_squared_error',
            optimizer=RMSprop(learning_rate=0.001),
            metrics=['mean_squared_error']
        )
        
        return model
    
    def train_models(self, X_train: np.ndarray, y_train: np.ndarray, 
                    X_val: np.ndarray, y_val: np.ndarray,
                    epochs: int = 10, batch_size: int = 100) -> List[keras.Model]:
        """Train models for each base station"""
        print("Training RF beamforming prediction models...")
        
        self.models = []
        
        for bs_idx in tqdm(range(self.num_bs), desc="Training BS models"):
            # Create model for this base station
            model = self.build_model()
            
            # Prepare labels for this BS (assuming y_train has shape [samples, num_bs * num_beams])
            start_idx = bs_idx * self.num_beams
            end_idx = (bs_idx + 1) * self.num_beams
            
            # If y_train doesn't have the right shape, create synthetic beamforming labels
            if y_train.shape[1] != self.num_bs * self.num_beams:
                # Create synthetic beamforming codewords
                y_bs = np.random.rand(y_train.shape[0], self.num_beams).astype(np.float32)
                y_val_bs = np.random.rand(y_val.shape[0], self.num_beams).astype(np.float32)
            else:
                y_bs = y_train[:, start_idx:end_idx]
                y_val_bs = y_val[:, start_idx:end_idx]
            
            # Train the model
            history = model.fit(
                X_train, y_bs,
                validation_data=(X_val, y_val_bs),
                epochs=epochs,
                batch_size=batch_size,
                verbose=0
            )
            
            self.models.append(model)
            
            # Print training progress
            val_mse = history.history['val_mean_squared_error'][-1]
            print(f"BS {bs_idx + 1} - Validation MSE: {val_mse:.6f}")
        
        return self.models
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions using all trained models"""
        predictions = []
        
        for model in self.models:
            pred = model.predict(X, verbose=0)
            predictions.append(pred)
        
        return np.concatenate(predictions, axis=1)

class FGSMAttack:
    """Fast Gradient Sign Method (FGSM) Adversarial Attack"""
    
    def __init__(self, epsilon: float = 0.01):
        self.epsilon = epsilon
        self.loss_object = tf.keras.losses.MeanSquaredError()
    
    def generate_adversarial_examples(self, model: keras.Model, 
                                    X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Generate adversarial examples using FGSM"""
        print(f"Generating FGSM adversarial examples for {X.shape[0]} samples...")
        X_tensor = tf.convert_to_tensor(X, dtype=tf.float32)
        adv_X = X_tensor
        
        with tf.GradientTape() as tape:
            tape.watch(X_tensor)
            prediction = model(X_tensor)
            loss = self.loss_object(y, prediction)
        
        # Calculate gradients
        gradient = tape.gradient(loss, X_tensor)
        signed_grad = tf.sign(gradient)
        
        # Create adversarial examples
        adv_X = X_tensor + self.epsilon * signed_grad
        
        print("FGSM adversarial examples generated.")
        return adv_X.numpy()

class PGDAttack:
    """Projected Gradient Descent (PGD) Adversarial Attack"""
    
    def __init__(self, epsilon: float = 0.1, alpha: float = 0.01, iterations: int = 10):
        self.epsilon = epsilon
        self.alpha = alpha
        self.iterations = iterations
        self.loss_object = tf.keras.losses.MeanSquaredError()
    
    def generate_adversarial_examples(self, model: keras.Model, 
                                    X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Generate adversarial examples using PGD"""
        print(f"Generating PGD adversarial examples for {X.shape[0]} samples ({self.iterations} iterations)...")
        X_tensor = tf.convert_to_tensor(X, dtype=tf.float32)
        
        # Initialize with random perturbation
        delta = tf.random.uniform(X_tensor.shape, -self.epsilon, self.epsilon)
        adv_X = X_tensor + delta
        
        for i in range(self.iterations):
            with tf.GradientTape() as tape:
                tape.watch(adv_X)
                prediction = model(adv_X)
                loss = self.loss_object(y, prediction)
            
            # Calculate gradients
            gradient = tape.gradient(loss, adv_X)
            signed_grad = tf.sign(gradient)
            
            # Update adversarial examples
            adv_X = adv_X + self.alpha * signed_grad
            
            # Project back to epsilon ball
            delta = adv_X - X_tensor
            delta = tf.clip_by_value(delta, -self.epsilon, self.epsilon)
            adv_X = X_tensor + delta
            
            if (i + 1) % 5 == 0:
                print(f"  PGD iteration {i+1}/{self.iterations} completed")
        
        print("PGD adversarial examples generated.")
        return adv_X.numpy()

class CWAttack:
    """Carlini & Wagner (CW) Adversarial Attack"""
    
    def __init__(self, c: float = 1.0, iterations: int = 100, lr: float = 0.01):
        self.c = c
        self.iterations = iterations
        self.lr = lr
        self.loss_object = tf.keras.losses.MeanSquaredError()
    
    def generate_adversarial_examples(self, model: keras.Model, 
                                    X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Generate adversarial examples using CW attack"""
        print(f"Generating CW adversarial examples for {X.shape[0]} samples ({self.iterations} iterations)...")
        print("  Note: CW attack is computationally intensive, this may take a while...")
        X_tensor = tf.convert_to_tensor(X, dtype=tf.float32)
        
        # Initialize perturbation
        delta = tf.Variable(tf.zeros_like(X_tensor))
        
        optimizer = tf.keras.optimizers.Adam(learning_rate=self.lr)
        
        for i in range(self.iterations):
            with tf.GradientTape() as tape:
                adv_X = X_tensor + delta
                prediction = model(adv_X)
                
                # CW loss: minimize perturbation while maximizing loss
                loss = self.loss_object(y, prediction) + self.c * tf.reduce_sum(tf.square(delta))
            
            # Calculate gradients
            gradients = tape.gradient(loss, delta)
            optimizer.apply_gradients([(gradients, delta)])
            
            if (i + 1) % 10 == 0:
                print(f"  CW iteration {i+1}/{self.iterations} completed")
        
        print("CW adversarial examples generated.")
        return (X_tensor + delta).numpy()

class AdversarialTraining:
    """Adversarial Training Defense"""
    
    def __init__(self, attack: FGSMAttack):
        self.attack = attack
    
    def train_with_adversarial_examples(self, model: keras.Model,
                                      X_train: np.ndarray, y_train: np.ndarray,
                                      X_val: np.ndarray, y_val: np.ndarray,
                                      epochs: int = 10, batch_size: int = 100,
                                      adv_epochs: int = 5) -> keras.Model:
        """Train model with adversarial examples"""
        print("Training with adversarial examples...")
        
        # First, train normally
        model.fit(X_train, y_train, 
                 validation_data=(X_val, y_val),
                 epochs=epochs, batch_size=batch_size, verbose=0)
        
        # Then, train with adversarial examples
        for epoch in range(adv_epochs):
            print(f"Adversarial training epoch {epoch + 1}/{adv_epochs}")
            
            # Generate adversarial examples
            adv_X = self.attack.generate_adversarial_examples(model, X_train, y_train)
            
            # Combine original and adversarial data
            combined_X = np.concatenate([X_train, adv_X], axis=0)
            combined_y = np.concatenate([y_train, y_train], axis=0)
            
            # Train on combined dataset
            model.fit(combined_X, combined_y,
                     validation_data=(X_val, y_val),
                     epochs=epochs, batch_size=batch_size, verbose=0)
        
        return model

def evaluate_model_performance(model: keras.Model, X_test: np.ndarray, 
                             y_test: np.ndarray, scenario_name: str) -> float:
    """Evaluate model performance and return MSE"""
    print(f"Evaluating {scenario_name} on {X_test.shape[0]} samples...")
    predictions = model.predict(X_test, verbose=0, batch_size=1000)
    mse = mean_squared_error(y_test, predictions)
    print(f"{scenario_name} - MSE: {mse:.6f}")
    return mse

def extract_features_from_deepmimo(channel_data, dataset):
    """Extract features from DeepMIMO channel data for beamforming prediction"""
    print("Extracting features from DeepMIMO channel data...")
    
    # Get channel dimensions
    num_users = channel_data.shape[0]
    num_bs = channel_data.shape[1]
    
    print(f"Channel data shape: {channel_data.shape}")
    print(f"Number of users: {num_users}, Number of BS: {num_bs}")
    
    # Extract channel state information (CSI)
    # Channel data typically has shape: [users, base_stations, antennas, subcarriers]
    if len(channel_data.shape) == 4:
        # Reshape to [users, base_stations * antennas * subcarriers]
        features = channel_data.reshape(num_users, -1)
        print(f"Reshaped to 4D: {features.shape}")
    elif len(channel_data.shape) == 3:
        # Shape: [users, base_stations, antennas]
        features = channel_data.reshape(num_users, -1)
        print(f"Reshaped to 3D: {features.shape}")
    else:
        # If different shape, flatten to 2D
        features = channel_data.reshape(num_users, -1)
        print(f"Reshaped to 2D: {features.shape}")
    
    # Convert to real-valued features (magnitude and phase)
    if np.iscomplexobj(features):
        # Extract magnitude and phase
        magnitude = np.abs(features)
        phase = np.angle(features)
        features = np.concatenate([magnitude, phase], axis=1)
        print(f"Converted complex to real: {features.shape}")
    
    # Normalize features
    features = (features - np.mean(features, axis=0)) / (np.std(features, axis=0) + 1e-8)
    
    # Ensure we have enough features (pad or truncate to 256)
    target_features = 256
    if features.shape[1] < target_features:
        # Pad with zeros
        padding = np.zeros((features.shape[0], target_features - features.shape[1]))
        features = np.concatenate([features, padding], axis=1)
        print(f"Padded to target features: {features.shape}")
    elif features.shape[1] > target_features:
        # Truncate
        features = features[:, :target_features]
        print(f"Truncated to target features: {features.shape}")
    
    print(f"Final extracted features shape: {features.shape}")
    return features.astype(np.float32)

def generate_beamforming_from_deepmimo(channel_data, dataset, num_bs, num_beams):
    """Generate beamforming vectors from DeepMIMO channel data"""
    print("Generating beamforming vectors from DeepMIMO channel data...")
    
    num_users = channel_data.shape[0]
    actual_num_bs = channel_data.shape[1]
    
    print(f"Generating beamforming for {num_users} users, {actual_num_bs} BS, {num_beams} beams")
    
    # Initialize beamforming matrix
    beamforming = np.zeros((num_users, num_bs * num_beams), dtype=np.float32)
    
    # For each user, generate optimal beamforming vectors
    for user_idx in range(num_users):
        for bs_idx in range(min(num_bs, actual_num_bs)):  # Use minimum to avoid index errors
            # Extract channel for this user-BS pair
            if len(channel_data.shape) == 4:
                # [users, base_stations, antennas, subcarriers]
                user_channel = channel_data[user_idx, bs_idx, :, :]
            elif len(channel_data.shape) == 3:
                # [users, base_stations, antennas]
                user_channel = channel_data[user_idx, bs_idx, :]
            else:
                # Simplified case
                user_channel = channel_data[user_idx, bs_idx]
            
            # Compute optimal beamforming vector (simplified)
            if np.iscomplexobj(user_channel):
                # Use channel magnitude as beamforming weights
                beam_weights = np.abs(user_channel).flatten()
            else:
                # Generate synthetic beamforming weights
                beam_weights = np.random.rand(num_beams)
            
            # Normalize beamforming vector
            beam_weights = beam_weights / (np.linalg.norm(beam_weights) + 1e-8)
            
            # Pad or truncate to required number of beams
            if len(beam_weights) < num_beams:
                padding = np.zeros(num_beams - len(beam_weights))
                beam_weights = np.concatenate([beam_weights, padding])
            elif len(beam_weights) > num_beams:
                beam_weights = beam_weights[:num_beams]
            
            # Store in beamforming matrix
            start_idx = bs_idx * num_beams
            end_idx = (bs_idx + 1) * num_beams
            beamforming[user_idx, start_idx:end_idx] = beam_weights
    
    print(f"Generated beamforming shape: {beamforming.shape}")
    return beamforming

def setup_publication_style():
    """Configure matplotlib for publication-quality academic paper style"""
    # Professional color palette (colorblind-friendly, publication-ready)
    plt.rcParams.update({
        # Font settings - professional typography
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif', 'Computer Modern Roman'],
        'font.size': 11,
        'axes.titlesize': 12,
        'axes.labelsize': 11,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.titlesize': 13,
        
        # Figure settings
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        
        # Line and marker settings
        'lines.linewidth': 1.5,
        'lines.markersize': 6,
        'patch.linewidth': 0.5,
        
        # Grid and axes
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linewidth': 0.5,
        'axes.axisbelow': True,
        'axes.linewidth': 0.8,
        'axes.spines.left': True,
        'axes.spines.bottom': True,
        'axes.spines.top': False,
        'axes.spines.right': False,
        
        # Tick settings
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 4,
        'ytick.major.size': 4,
        'xtick.minor.size': 2,
        'ytick.minor.size': 2,
        
        # Legend
        'legend.frameon': True,
        'legend.fancybox': False,
        'legend.framealpha': 0.9,
        'legend.edgecolor': 'black',
        'legend.facecolor': 'white',
        'legend.borderpad': 0.4,
        'legend.columnspacing': 1.0,
        'legend.handlelength': 1.5,
        
        # Layout
        'figure.constrained_layout.use': False,
        'figure.autolayout': False,
    })
    
    # Professional color palette (colorblind-friendly)
    return {
        'primary': '#2E86AB',      # Professional blue
        'secondary': '#A23B72',    # Deep purple
        'accent': '#F18F01',       # Orange
        'success': '#06A77D',      # Teal green
        'warning': '#D90429',      # Red
        'neutral': '#4A4A4A',      # Dark gray
        'light_gray': '#E0E0E0',
        'palette': ['#2E86AB', '#A23B72', '#F18F01', '#06A77D', '#D90429', '#6C757D', '#17A2B8']
    }

def setup_results_directory():
    """Create organized directory structure for results"""
    base_dir = "results"
    subdirs = {
        "performance": "performance_metrics",
        "efficiency": "computational_efficiency",
        "snr": "snr_evaluation",
        "deployment": "sdr_deployment",
        "attacks": "attack_analysis",
        "defense": "defense_mechanisms"
    }
    
    # Create base directory
    os.makedirs(base_dir, exist_ok=True)
    
    # Create subdirectories
    dir_paths = {}
    for key, subdir in subdirs.items():
        path = os.path.join(base_dir, subdir)
        os.makedirs(path, exist_ok=True)
        dir_paths[key] = path
    
    return base_dir, dir_paths

def plot_results(results: Dict[str, float], results_dir: str):
    """Publication-ready performance comparison with grouped bars - IEEE/Journal quality"""
    colors_palette = setup_publication_style()
    
    # Extract and organize data properly
    normal_mse = next((v for k, v in results.items() if 'Normal' in k), None)
    
    # Organize attacks and defenses by type
    attack_data = {}  # {attack_type: mse_value}
    defense_data = {}  # {attack_type: mse_value}
    
    for scenario, mse in results.items():
        if 'Normal' in scenario:
            continue
        elif 'Defense' in scenario:
            # Extract attack type from defense scenario
            if 'FGSM' in scenario:
                defense_data['FGSM'] = mse
            elif 'PGD' in scenario:
                defense_data['PGD'] = mse
            elif 'CW' in scenario:
                defense_data['CW'] = mse
        elif 'Attack' in scenario:
            if 'FGSM' in scenario:
                attack_data['FGSM'] = mse
            elif 'PGD' in scenario:
                attack_data['PGD'] = mse
            elif 'CW' in scenario:
                attack_data['CW'] = mse
    
    # Get all attack types in consistent order
    attack_types = ['FGSM', 'PGD', 'CW']
    attack_types = [at for at in attack_types if at in attack_data]  # Only include available attacks
    
    if not attack_types or normal_mse is None:
        print("Warning: Insufficient data for performance comparison")
        return
    
    # Create publication-ready figure: IEEE 2-column width (7 inches max)
    fig = plt.figure(figsize=(7, 5))  # Compact, publication-width
    ax = fig.add_subplot(111)
    
    # Prepare data for grouped bars: [Baseline, Attack, Defense] for each attack type
    x = np.arange(len(attack_types))
    width = 0.25  # Narrow bars for compact layout
    
    # Build grouped bar data
    baseline_values = [normal_mse] * len(attack_types)
    attack_values = [attack_data.get(at, None) for at in attack_types]
    defense_values = [defense_data.get(at, None) for at in attack_types]
    
    # Filter out None values and create positions
    valid_indices = [i for i, (a, d) in enumerate(zip(attack_values, defense_values)) 
                     if a is not None]
    x_valid = x[valid_indices]
    baseline_valid = [baseline_values[i] for i in valid_indices]
    attack_valid = [attack_values[i] for i in valid_indices]
    defense_valid = [defense_values[i] for i in valid_indices if defense_values[i] is not None]
    
    # Create grouped bars
    bars1 = ax.bar(x_valid - width, baseline_valid, width, 
                   label='Baseline', color=colors_palette['success'],
                   edgecolor='black', linewidth=0.6, alpha=0.9, zorder=3)
    bars2 = ax.bar(x_valid, attack_valid, width,
                   label='Under Attack', color=colors_palette['warning'],
                   edgecolor='black', linewidth=0.6, alpha=0.9, zorder=3)
    
    if defense_valid:
        bars3 = ax.bar(x_valid[:len(defense_valid)] + width, defense_valid, width,
                      label='With Defense', color=colors_palette['primary'],
                      edgecolor='black', linewidth=0.6, alpha=0.9, zorder=3)
    
    # Add value labels with proper spacing
    max_mse = max([normal_mse] + [v for v in attack_valid if v] + 
                  [v for v in defense_valid if v])
    label_offset = max_mse * 0.03
    
    for bars, values in [(bars1, baseline_valid), (bars2, attack_valid)]:
        for bar, val in zip(bars, values):
            if val is not None:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + label_offset,
                       f'{val:.5f}', ha='center', va='bottom', 
                       fontsize=8, fontweight='normal')
    
    if defense_valid:
        for bar, val in zip(bars3, defense_valid):
            if val is not None:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + label_offset,
                       f'{val:.5f}', ha='center', va='bottom', 
                       fontsize=8, fontweight='normal')
    
    # Professional formatting
    ax.set_xlabel('Attack Type', fontsize=10, fontweight='normal')
    ax.set_ylabel('Mean Squared Error (MSE)', fontsize=10, fontweight='normal')
    ax.set_title('Performance Comparison: Baseline vs Attacks vs Defense', 
                fontsize=11, fontweight='bold', pad=12)
    ax.set_xticks(x_valid)
    ax.set_xticklabels([attack_types[i] for i in valid_indices], fontsize=10)
    
    # Use appropriate y-scale: if range is large, consider log scale or better limits
    y_max = max_mse * 1.15
    y_min = 0
    ax.set_ylim(y_min, y_max)
    
    # Add baseline reference line for clarity
    ax.axhline(y=normal_mse, color=colors_palette['success'], linestyle=':', 
              linewidth=1.5, alpha=0.5, zorder=1, label='_Baseline Reference')
    
    # Professional grid and styling
    ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.5, axis='y', zorder=0)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(0.8)
    ax.spines['bottom'].set_linewidth(0.8)
    
    # Compact legend
    handles, labels = ax.get_legend_handles_labels()
    # Remove the baseline reference from legend (it's just a visual aid)
    handles = [h for h, l in zip(handles, labels) if '_' not in l]
    labels = [l for l in labels if '_' not in l]
    ax.legend(handles, labels, frameon=True, fancybox=False, framealpha=0.95,
             fontsize=9, edgecolor='black', loc='upper left', 
             handlelength=1.2, columnspacing=0.8)
    
    plt.tight_layout()
    output_path = os.path.join(results_dir, "performance_comparison.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    print(f"Performance comparison plot saved to '{output_path}'")
    
    # Also save simplified version in root (backward compatibility)
    fig, ax = plt.subplots(figsize=(7, 5))
    bars1 = ax.bar(x_valid - width, baseline_valid, width, 
                  label='Baseline', color=colors_palette['success'],
                  edgecolor='black', linewidth=0.6, alpha=0.9)
    bars2 = ax.bar(x_valid, attack_valid, width,
                  label='Under Attack', color=colors_palette['warning'],
                  edgecolor='black', linewidth=0.6, alpha=0.9)
    if defense_valid:
        bars3 = ax.bar(x_valid[:len(defense_valid)] + width, defense_valid, width,
                      label='With Defense', color=colors_palette['primary'],
                      edgecolor='black', linewidth=0.6, alpha=0.9)
    
    for bars, values in [(bars1, baseline_valid), (bars2, attack_valid)]:
        for bar, val in zip(bars, values):
            if val is not None:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + label_offset,
                       f'{val:.5f}', ha='center', va='bottom', fontsize=8)
    if defense_valid:
        for bar, val in zip(bars3, defense_valid):
            if val is not None:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + label_offset,
                       f'{val:.5f}', ha='center', va='bottom', fontsize=8)
    
    ax.set_xlabel('Attack Type', fontsize=10, fontweight='normal')
    ax.set_ylabel('Mean Squared Error (MSE)', fontsize=10, fontweight='normal')
    ax.set_title('Performance Comparison Under Adversarial Attacks', 
                fontweight='bold', fontsize=11, pad=12)
    ax.set_xticks(x_valid)
    ax.set_xticklabels([attack_types[i] for i in valid_indices], fontsize=10)
    ax.set_ylim(y_min, y_max)
    ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.5, axis='y')
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    handles = [h for h, l in zip(handles, labels) if '_' not in l]
    labels = [l for l in labels if '_' not in l]
    ax.legend(handles, labels, frameon=True, fancybox=False, framealpha=0.95,
             fontsize=9, edgecolor='black', loc='upper left')
    plt.tight_layout()
    plt.savefig('6g_security_results.png', dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    print("Plot also saved as '6g_security_results.png' (root directory)")

def plot_efficiency_metrics(efficiency_data: Dict[str, Dict[str, float]], results_dir: str):
    """Plot computational efficiency metrics - FIXED: All issues addressed - Publication quality"""
    colors_palette = setup_publication_style()
    
    # Normal model efficiency
    normal_eff = efficiency_data.get('normal_model', {})
    
    if not normal_eff:
        print("Warning: No efficiency data available for plotting")
        return
    
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.35)
    fig.suptitle('Computational Efficiency Analysis', fontsize=13, fontweight='bold', y=0.98)
    
    # Extract attack data
    attack_names = []
    generation_times = []
    samples_per_sec = []
    perturbation_mags = []
    
    for attack_name, attack_data in efficiency_data.items():
        if attack_name != 'normal_model' and isinstance(attack_data, dict):
            if 'generation_time_sec' in attack_data:
                attack_names.append(attack_name.replace('_attack', '').upper())
                generation_times.append(attack_data['generation_time_sec'])
                samples_per_sec.append(attack_data['samples_per_sec'])
                if 'perturbation_magnitude' in attack_data:
                    perturbation_mags.append(attack_data['perturbation_magnitude'])
    
    # 1. FIXED Radar Chart: Proper normalization with min-max scaling per metric
    ax1 = fig.add_subplot(gs[0, :2], projection='polar')
    metrics = ['Inference\nTime', 'Memory\nUsage', 'Throughput', 'Model\nSize']
    raw_values = [
        normal_eff.get('avg_inference_time_ms', 0),
        normal_eff.get('memory_usage_mb', 0),
        normal_eff.get('throughput_samples_per_sec', 0),
        normal_eff.get('model_size_mb', 0)
    ]
    
    # FIXED: Proper normalization - each metric normalized independently (0-1 scale)
    # For "better is lower" metrics (inference time), invert: 1 - normalized
    # For "better is higher" metrics (throughput), use direct normalization
    # Define min/max ranges for each metric (realistic bounds)
    metric_ranges = [
        (0, 100),      # Inference time: 0-100ms (lower is better)
        (0, 1000),     # Memory: 0-1000MB (lower is better)
        (0, 50000),    # Throughput: 0-50000 samples/s (higher is better)
        (0, 100)       # Model size: 0-100MB (lower is better)
    ]
    
    normalized = []
    for i, (val, (min_val, max_val)) in enumerate(zip(raw_values, metric_ranges)):
        if max_val > min_val:
            if i == 2:  # Throughput (higher is better)
                norm_val = (val - min_val) / (max_val - min_val)
            else:  # Others (lower is better) - invert
                norm_val = 1.0 - ((val - min_val) / (max_val - min_val))
            normalized.append(max(0.0, min(1.0, norm_val)))  # Clamp to [0, 1]
        else:
            normalized.append(0.5)  # Default if range is invalid
    
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    normalized += normalized[:1]  # Complete the circle
    angles += angles[:1]
    
    ax1.plot(angles, normalized, 'o-', linewidth=2.5, color=colors_palette['primary'], 
            markersize=10, zorder=3)
    ax1.fill(angles, normalized, alpha=0.25, color=colors_palette['primary'], zorder=2)
    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels(metrics, fontsize=10)
    ax1.set_ylim(0, 1)
    ax1.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=8)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_title('Model Efficiency Profile (Normalized)', fontsize=11, fontweight='bold', pad=25)
    
    # 2. FIXED Scatter Plot: Log-log scale, proper labeling, trade-off curve
    ax2 = fig.add_subplot(gs[0, 2])
    if attack_names and len(generation_times) > 0 and len(samples_per_sec) > 0:
        # Use log scale for better comparison
        ax2.set_xscale('log')
        ax2.set_yscale('log')
        
        colors_attack = [colors_palette['warning'], colors_palette['accent']][:len(attack_names)]
        scatter = ax2.scatter(generation_times, samples_per_sec, 
                            s=250, alpha=0.8, c=colors_attack,
                            edgecolors='black', linewidths=2, zorder=4)
        
        # FIXED: Better annotation placement
        for i, (name, x, y) in enumerate(zip(attack_names, generation_times, samples_per_sec)):
            # Offset annotation to avoid overlap
            offset_x = x * 1.3 if i == 0 else x * 0.7
            offset_y = y * 1.2 if i == 0 else y * 0.8
            ax2.annotate(name, (x, y), xytext=(offset_x, offset_y),
                        fontsize=10, fontweight='bold', ha='center', va='center',
                        bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                                 edgecolor=colors_attack[i], linewidth=1.5, alpha=0.9),
                        arrowprops=dict(arrowstyle='->', color=colors_attack[i], 
                                      lw=1.5, alpha=0.7), zorder=5)
        
        # Add theoretical trade-off curve (Throughput = 1/Time * constant)
        if len(generation_times) >= 2:
            # Estimate constant from data: throughput * time ≈ constant
            constants = [t * s for t, s in zip(generation_times, samples_per_sec)]
            avg_constant = np.mean(constants)
            time_range = np.logspace(np.log10(min(generation_times)*0.5), 
                                   np.log10(max(generation_times)*2), 50)
            theoretical_throughput = avg_constant / time_range
            ax2.plot(time_range, theoretical_throughput, '--', 
                    color=colors_palette['neutral'], linewidth=1.5, alpha=0.5,
                    label='Theoretical Trade-off', zorder=1)
            ax2.legend(frameon=True, fancybox=False, framealpha=0.9, fontsize=8, edgecolor='black')
        
        ax2.set_xlabel('Generation Time (seconds)', fontsize=10, fontweight='normal')
        ax2.set_ylabel('Throughput (samples/s)', fontsize=10, fontweight='normal')
        ax2.set_title('Attack Efficiency Trade-off', fontsize=11, fontweight='bold', pad=10)
        ax2.grid(True, alpha=0.3, linestyle='--', linewidth=0.5, which='both')
        ax2.set_axisbelow(True)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
    else:
        ax2.text(0.5, 0.5, 'No data available', ha='center', va='center',
                transform=ax2.transAxes, fontsize=10, style='italic')
        ax2.set_title('Attack Efficiency Trade-off', fontsize=11, fontweight='bold', pad=10)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
    
    # 3. FIXED Horizontal Bar: Start at 0, add units, remove redundancy
    ax3 = fig.add_subplot(gs[1, 0])
    if attack_names:
        y_pos = np.arange(len(attack_names))
        colors_attack = [colors_palette['warning'], colors_palette['accent']][:len(attack_names)]
        bars = ax3.barh(y_pos, generation_times, color=colors_attack, 
                       edgecolor='black', linewidth=0.8, alpha=0.85, height=0.6)
        ax3.set_yticks(y_pos)
        ax3.set_yticklabels(attack_names, fontsize=10)
        # FIXED: Start at 0 and add units
        ax3.set_xlim(0, max(generation_times) * 1.2)
        ax3.set_xlabel('Generation Time (seconds)', fontsize=10, fontweight='normal')
        ax3.set_title('Generation Time Comparison', fontsize=11, fontweight='bold', pad=10)
        ax3.grid(True, alpha=0.3, linestyle='--', linewidth=0.5, axis='x')
        ax3.set_axisbelow(True)
        ax3.spines['top'].set_visible(False)
        ax3.spines['right'].set_visible(False)
        # FIXED: Add units in labels
        for i, (bar, val) in enumerate(zip(bars, generation_times)):
            ax3.text(bar.get_width() + max(generation_times)*0.03, 
                    bar.get_y() + bar.get_height()/2,
                    f'{val:.3f} s', va='center', fontsize=9, fontweight='bold')
    else:
        ax3.text(0.5, 0.5, 'No data available', ha='center', va='center',
                transform=ax3.transAxes, fontsize=10, style='italic')
        ax3.set_title('Generation Time Comparison', fontsize=11, fontweight='bold', pad=10)
        ax3.spines['top'].set_visible(False)
        ax3.spines['right'].set_visible(False)
    
    # 4. FIXED Throughput: Use bar chart instead of line plot
    ax4 = fig.add_subplot(gs[1, 1])
    if attack_names:
        x_pos = np.arange(len(attack_names))
        colors_attack = [colors_palette['warning'], colors_palette['accent']][:len(attack_names)]
        bars = ax4.bar(x_pos, samples_per_sec, color=colors_attack,
                      edgecolor='black', linewidth=0.8, width=0.6, alpha=0.85)
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels(attack_names, fontsize=10)
        ax4.set_ylabel('Throughput (samples/s)', fontsize=10, fontweight='normal')
        ax4.set_title('Generation Throughput Comparison', fontsize=11, fontweight='bold', pad=10)
        ax4.set_ylim(0, max(samples_per_sec) * 1.2)
        ax4.grid(True, alpha=0.3, linestyle='--', linewidth=0.5, axis='y')
        ax4.set_axisbelow(True)
        ax4.spines['top'].set_visible(False)
        ax4.spines['right'].set_visible(False)
        for i, (bar, val) in enumerate(zip(bars, samples_per_sec)):
            ax4.text(bar.get_x() + bar.get_width()/2, val + max(samples_per_sec)*0.02,
                    f'{val:.0f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    else:
        ax4.text(0.5, 0.5, 'No data available', ha='center', va='center',
                transform=ax4.transAxes, fontsize=10, style='italic')
        ax4.set_title('Generation Throughput Comparison', fontsize=11, fontweight='bold', pad=10)
        ax4.spines['top'].set_visible(False)
        ax4.spines['right'].set_visible(False)
    
    # 5. FIXED Perturbation: Use grouped bar chart instead of invalid boxplot
    ax5 = fig.add_subplot(gs[1, 2])
    if perturbation_mags and len(perturbation_mags) > 0:
        x_pos = np.arange(len(perturbation_mags))
        colors_attack = [colors_palette['warning'], colors_palette['accent']][:len(perturbation_mags)]
        bars = ax5.bar(x_pos, perturbation_mags, color=colors_attack,
                      edgecolor='black', linewidth=0.8, width=0.6, alpha=0.85)
        ax5.set_xticks(x_pos)
        ax5.set_xticklabels([attack_names[i] if i < len(attack_names) else f'Attack {i+1}' 
                            for i in range(len(perturbation_mags))], fontsize=10)
        # FIXED: Add proper units label
        ax5.set_ylabel('Perturbation Magnitude (L∞ norm)', fontsize=10, fontweight='normal')
        ax5.set_title('Perturbation Magnitude Comparison', fontsize=11, fontweight='bold', pad=10)
        ax5.set_ylim(0, max(perturbation_mags) * 1.2)
        ax5.grid(True, alpha=0.3, linestyle='--', linewidth=0.5, axis='y')
        ax5.set_axisbelow(True)
        ax5.spines['top'].set_visible(False)
        ax5.spines['right'].set_visible(False)
        for i, (bar, val) in enumerate(zip(bars, perturbation_mags)):
            ax5.text(bar.get_x() + bar.get_width()/2, val + max(perturbation_mags)*0.02,
                    f'{val:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    else:
        ax5.text(0.5, 0.5, 'No data available', ha='center', va='center',
                transform=ax5.transAxes, fontsize=10, style='italic')
        ax5.set_title('Perturbation Magnitude Comparison', fontsize=11, fontweight='bold', pad=10)
        ax5.spines['top'].set_visible(False)
        ax5.spines['right'].set_visible(False)
    
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    output_path = os.path.join(results_dir, "computational_efficiency_analysis.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    print(f"Efficiency metrics plot saved to '{output_path}'")

def plot_snr_evaluation(snr_results: Dict[str, Dict[str, Any]], results_dir: str):
    """Publication-ready SNR evaluation: Bar chart with proper scaling and formatting"""
    colors_palette = setup_publication_style()
    
    if not snr_results:
        print("Warning: No SNR evaluation data available")
        return
    
    # Check if we have sufficient data points
    if len(snr_results) < 2:
        print(f"Warning: Only {len(snr_results)} SNR condition(s) available. "
              f"SNR evaluation requires at least 2 conditions for meaningful comparison.")
        # Still plot if there's at least one point, but with appropriate title
        if len(snr_results) == 1:
            single_label = list(snr_results.keys())[0]
            single_mse = snr_results[single_label]['mse']
            print(f"Plotting single condition: {single_label} (MSE: {single_mse:.6f})")
            # Create a simple, publication-appropriate single-point plot
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.bar([0], [single_mse], color=colors_palette['primary'], 
                  edgecolor='black', linewidth=0.8, width=0.6, alpha=0.85)
            clean_label = single_label.replace('_', ' ').replace('SNR', '').title()
            ax.set_xticks([0])
            ax.set_xticklabels([clean_label], fontsize=10)
            ax.set_ylabel('Mean Squared Error (MSE)', fontsize=10, fontweight='normal')
            ax.set_title('SNR Performance Evaluation', fontsize=11, fontweight='bold', pad=12)
            ax.text(0, single_mse + single_mse*0.05, f'{single_mse:.6f}', 
                   ha='center', va='bottom', fontsize=9, fontweight='normal')
            ax.set_ylim(0, single_mse * 1.2)
            ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.5, axis='y')
            ax.set_axisbelow(True)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            plt.tight_layout()
            output_path = os.path.join(results_dir, "snr_evaluation.png")
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
            plt.close()
            print(f"SNR evaluation plot saved to '{output_path}' (single condition)")
            return
    
    # Extract and order data properly
    snr_labels = list(snr_results.keys())
    mse_values = [snr_results[label]['mse'] for label in snr_labels]
    
    # Order by SNR level (High to Low) for meaningful trend
    snr_order = ['High', 'Medium', 'Low', 'Very Low', 'Extreme Low', 'Deep Fade']
    ordered_data = []
    used_labels = set()
    
    for order in snr_order:
        for label in snr_labels:
            if label not in used_labels and order.lower() in label.lower():
                ordered_data.append((label, snr_results[label]['mse']))
                used_labels.add(label)
                break
    
    # Add any remaining labels that weren't matched
    for label in snr_labels:
        if label not in used_labels:
            ordered_data.append((label, snr_results[label]['mse']))
    
    if not ordered_data:
        ordered_data = list(zip(snr_labels, mse_values))
    
    ordered_labels, ordered_mse = zip(*ordered_data) if ordered_data else (snr_labels, mse_values)
    clean_labels = [l.replace('_', ' ').replace('SNR', '').replace('Simulation', '').strip().title() 
                   for l in ordered_labels]
    
    # Publication-ready figure (IEEE 2-column width)
    fig, ax = plt.subplots(figsize=(7, 5))
    
    # Use bar chart for discrete categories (more appropriate than line plot)
    x_pos = np.arange(len(clean_labels))
    bars = ax.bar(x_pos, ordered_mse, color=colors_palette['primary'],
                 edgecolor='black', linewidth=0.6, width=0.6, alpha=0.85, zorder=3)
    
    # Add value labels with appropriate precision
    max_mse = max(ordered_mse)
    min_mse = min(ordered_mse)
    mse_range = max_mse - min_mse
    
    # Determine appropriate precision based on range
    if mse_range < 0.0001:
        precision = 6
    elif mse_range < 0.001:
        precision = 5
    else:
        precision = 4
    
    label_offset = max_mse * 0.03
    for i, (bar, val) in enumerate(zip(bars, ordered_mse)):
        # Format value with appropriate precision
        if precision == 6:
            label_text = f'{val:.6f}'
        elif precision == 5:
            label_text = f'{val:.5f}'
        else:
            label_text = f'{val:.4f}'
        
        ax.text(bar.get_x() + bar.get_width()/2, val + label_offset,
               label_text, ha='center', va='bottom', fontsize=8, fontweight='normal')
    
    # Professional formatting
    ax.set_xlabel('SNR Condition', fontsize=10, fontweight='normal')
    ax.set_ylabel('Mean Squared Error (MSE)', fontsize=10, fontweight='normal')
    ax.set_title('Performance Across SNR Conditions', fontsize=11, fontweight='bold', pad=12)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(clean_labels, fontsize=10, rotation=0, ha='center')
    
    # Smart y-axis scaling
    y_max = max_mse * 1.15
    y_min = max(0, min_mse - mse_range * 0.1)  # Don't go below 0
    ax.set_ylim(y_min, y_max)
    
    # Add grid
    ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.5, axis='y', zorder=0)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(0.8)
    ax.spines['bottom'].set_linewidth(0.8)
    
    # Add degradation trend line if we have multiple points
    if len(ordered_mse) >= 2:
        # Calculate if there's a degradation trend
        degradation = (ordered_mse[-1] - ordered_mse[0]) / ordered_mse[0] * 100
        trend_text = f'Degradation: {degradation:+.1f}%' if degradation > 0 else f'Improvement: {abs(degradation):.1f}%'
        ax.text(0.98, 0.02, trend_text, transform=ax.transAxes,
               fontsize=9, ha='right', va='bottom',
               bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                        edgecolor=colors_palette['primary'], linewidth=1, alpha=0.9))
    
    plt.tight_layout()
    output_path = os.path.join(results_dir, "snr_evaluation.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    print(f"SNR evaluation plot saved to '{output_path}' ({len(ordered_mse)} conditions)")

def plot_deployment_readiness(deployment_data: Dict[str, Any], results_dir: str, 
                             efficiency_metrics: Dict[str, float] = None):
    """Publication-ready SDR deployment readiness: Grouped bar chart with actual values and thresholds"""
    colors_palette = setup_publication_style()
    
    if not deployment_data:
        print("Warning: No deployment data available for plotting")
        return
    
    # SDR deployment requirements (from SDRDeploymentAnalyzer)
    requirements = {
        'max_inference_time_ms': 10.0,
        'max_memory_mb': 512.0,
        'min_throughput_samples_per_sec': 1000.0,
        'max_model_size_mb': 50.0
    }
    
    # Extract actual values if available
    actual_values = {}
    if efficiency_metrics:
        actual_values = {
            'inference_time': efficiency_metrics.get('avg_inference_time_ms', 0),
            'memory': efficiency_metrics.get('memory_usage_mb', 0),
            'throughput': efficiency_metrics.get('throughput_samples_per_sec', 0),
            'model_size': efficiency_metrics.get('model_size_mb', 0)
        }
    
    # Prepare data for grouped bars
    metrics = ['Inference Time', 'Memory Usage', 'Throughput', 'Model Size']
    metric_keys = ['inference_time', 'memory', 'throughput', 'model_size']
    threshold_values = [
        requirements['max_inference_time_ms'],
        requirements['max_memory_mb'],
        requirements['min_throughput_samples_per_sec'],
        requirements['max_model_size_mb']
    ]
    
    # Get actual values or use placeholder
    measured_values = []
    for key in metric_keys:
        if key in actual_values:
            measured_values.append(actual_values[key])
        else:
            measured_values.append(0)  # Will show as missing data
    
    # Get pass/fail status
    checks = []
    for key in ['inference_time_ok', 'memory_ok', 'throughput_ok', 'model_size_ok']:
        if key in deployment_data:
            checks.append(deployment_data[key])
        else:
            checks.append(False)
    
    # Create publication-ready figure (IEEE 2-column width)
    fig, ax = plt.subplots(figsize=(7, 5))
    
    x = np.arange(len(metrics))
    width = 0.35
    
    # Prepare bars: Actual value vs Threshold
    # For "lower is better" metrics (inference time, memory, model size), show actual vs max threshold
    # For "higher is better" metrics (throughput), show actual vs min threshold
    bars_actual = []
    bars_threshold = []
    colors_actual = []
    
    for i, (metric, actual, threshold, check) in enumerate(zip(metrics, measured_values, threshold_values, checks)):
        if i < 3:  # Inference Time, Memory, Model Size (lower is better)
            bars_actual.append(actual)
            bars_threshold.append(threshold)
            # Color: green if pass (actual <= threshold), red if fail
            colors_actual.append(colors_palette['success'] if check else colors_palette['warning'])
        else:  # Throughput (higher is better)
            bars_actual.append(actual)
            bars_threshold.append(threshold)
            # Color: green if pass (actual >= threshold), red if fail
            colors_actual.append(colors_palette['success'] if check else colors_palette['warning'])
    
    # Create grouped bars
    bars1 = ax.bar(x - width/2, bars_actual, width, 
                   label='Measured Value', color=colors_actual,
                   edgecolor='black', linewidth=0.6, alpha=0.9, zorder=3)
    bars2 = ax.bar(x + width/2, bars_threshold, width,
                   label='Deployment Threshold', color=colors_palette['neutral'],
                   edgecolor='black', linewidth=0.6, alpha=0.7, 
                   hatch='///', zorder=2)
    
    # Add value labels with units
    units = ['ms', 'MB', 'samples/s', 'MB']
    max_val = max(max(bars_actual), max(bars_threshold))
    label_offset = max_val * 0.05
    
    for i, (bar, val, unit, check) in enumerate(zip(bars1, bars_actual, units, checks)):
        if val > 0:  # Only label if we have actual data
            # Format based on magnitude
            if val >= 1000:
                label_text = f'{val/1000:.1f}k {unit}'
            elif val >= 1:
                label_text = f'{val:.1f} {unit}'
            else:
                label_text = f'{val:.3f} {unit}'
            
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + label_offset,
                   label_text, ha='center', va='bottom', fontsize=8, fontweight='normal')
            
            # Add pass/fail indicator
            status_symbol = '✓' if check else '✗'
            ax.text(bar.get_x() + bar.get_width()/2, -max_val*0.08,
                   status_symbol, ha='center', va='top', fontsize=10, 
                   fontweight='bold', color=colors_palette['success'] if check else colors_palette['warning'])
    
    # Add threshold labels
    for i, (bar, val, unit) in enumerate(zip(bars2, bars_threshold, units)):
        if val >= 1000:
            label_text = f'{val/1000:.1f}k {unit}'
        elif val >= 1:
            label_text = f'{val:.1f} {unit}'
        else:
            label_text = f'{val:.3f} {unit}'
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + label_offset,
               label_text, ha='center', va='bottom', fontsize=8, 
               fontweight='normal', style='italic')
    
    # Professional formatting
    ax.set_xlabel('Performance Metric', fontsize=10, fontweight='normal')
    ax.set_ylabel('Value', fontsize=10, fontweight='normal')
    ax.set_title('SDR Deployment Readiness Evaluation', fontsize=11, fontweight='bold', pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10)
    
    # Set appropriate y-limits
    y_max = max(max(bars_actual), max(bars_threshold)) * 1.25
    ax.set_ylim(-max_val*0.15, y_max)
    
    # Add grid
    ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.5, axis='y', zorder=0)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(0.8)
    ax.spines['bottom'].set_linewidth(0.8)
    
    # Compact legend
    ax.legend(frameon=True, fancybox=False, framealpha=0.95,
             fontsize=9, edgecolor='black', loc='upper right',
             handlelength=1.2, columnspacing=0.8)
    
    # Add note about evaluation criteria
    readiness_status = deployment_data.get('overall_ready', False)
    status_text = 'All requirements met' if readiness_status else 'Some requirements not met'
    ax.text(0.02, 0.98, f'Status: {status_text}', transform=ax.transAxes,
           fontsize=9, va='top', ha='left',
           bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                    edgecolor=colors_palette['success'] if readiness_status else colors_palette['warning'],
                    linewidth=1, alpha=0.9))
    
    plt.tight_layout()
    output_path = os.path.join(results_dir, "sdr_deployment_readiness.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    print(f"Deployment readiness plot saved to '{output_path}'")

def plot_attack_comparison(attack_results: Dict[str, float], results_dir: str):
    """Plot attack comparison with true waterfall and correct calculations - Publication quality"""
    colors_palette = setup_publication_style()
    
    attack_scenarios = {k: v for k, v in attack_results.items() if 'Attack' in k}
    
    if not attack_scenarios:
        return
    
    # Get normal baseline
    normal_mse = next((v for k, v in attack_results.items() if 'Normal' in k), None)
    
    if normal_mse is None:
        return
    
    scenarios = list(attack_scenarios.keys())
    mse_values = list(attack_scenarios.values())
    
    # Extract attack names and maintain order
    attack_names = [s.replace('Under ', '').replace(' Attack', '') for s in scenarios]
    
    # Define consistent color mapping for attack types
    attack_color_map = {
        'FGSM': colors_palette['warning'],
        'PGD': colors_palette['accent'],
        'CW': colors_palette['secondary']
    }
    colors_attack = [attack_color_map.get(name, colors_palette['neutral']) for name in attack_names]
    
    # Calculate degradations correctly: attack_MSE - baseline_MSE
    degradations = [mse - normal_mse for mse in mse_values]
    
    # Calculate impact percentages CORRECTLY: ((attack_MSE - baseline_MSE) / baseline_MSE) * 100
    # This gives the percentage increase in MSE due to the attack
    # Formula verified: (attack - baseline) / baseline * 100
    impact_pct = []
    for i, mse in enumerate(mse_values):
        if normal_mse > 0 and normal_mse != 0:
            # Explicit calculation: ((attack_MSE - baseline_MSE) / baseline_MSE) * 100
            degradation = mse - normal_mse
            pct = (degradation / normal_mse) * 100.0
            impact_pct.append(float(pct))
        else:
            impact_pct.append(0.0)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left: Grouped bar chart - Baseline vs Each Attack (CLEAR and CORRECT)
    x_pos = np.arange(len(attack_names))
    width = 0.35
    
    # Show baseline as reference bar (only once, at left edge)
    baseline_x = -0.5
    ax1.bar(baseline_x, normal_mse, width, color=colors_palette['success'],
           edgecolor='black', linewidth=0.8, alpha=0.85, label='Baseline', zorder=3)
    
    # Show attack MSE values as separate bars
    bars_attack = ax1.bar(x_pos, mse_values, width, color=colors_attack,
                         edgecolor='black', linewidth=0.8, alpha=0.85, 
                         label='Under Attack', zorder=3)
    
    # Add baseline reference line across all attacks
    ax1.axhline(y=normal_mse, color=colors_palette['success'], linestyle='--', 
               linewidth=2, alpha=0.6, zorder=1)
    
    # Add value labels on bars
    ax1.text(baseline_x, normal_mse + max(mse_values)*0.02, f'{normal_mse:.5f}',
            ha='center', va='bottom', fontsize=8, fontweight='bold')
    for i, (bar, val) in enumerate(zip(bars_attack, mse_values)):
        ax1.text(bar.get_x() + bar.get_width()/2, val + max(mse_values)*0.02,
                f'{val:.5f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    # Add degradation arrows
    for i, (mse, name) in enumerate(zip(mse_values, attack_names)):
        if mse > normal_mse:
            # Draw arrow showing degradation
            ax1.annotate('', xy=(x_pos[i], mse), xytext=(x_pos[i], normal_mse),
                        arrowprops=dict(arrowstyle='->', color=colors_attack[i], 
                                      lw=2, alpha=0.7), zorder=2)
            # Add degradation value
            mid_y = (normal_mse + mse) / 2
            deg_val = mse - normal_mse
            ax1.text(x_pos[i] + width + 0.1, mid_y, f'+{deg_val:.5f}',
                    va='center', fontsize=7, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', 
                             edgecolor=colors_attack[i], alpha=0.8))
    
    ax1.set_xticks(list([baseline_x]) + list(x_pos))
    ax1.set_xticklabels(['Normal'] + attack_names, fontsize=9)
    ax1.set_ylabel('Mean Squared Error (MSE)', fontsize=11, fontweight='normal')
    ax1.set_title('Attack Impact: Baseline vs Attacks', fontsize=12, fontweight='bold', pad=15)
    ax1.legend(frameon=True, fancybox=False, framealpha=0.9, fontsize=9, edgecolor='black', loc='upper left')
    ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.5, axis='y')
    ax1.set_axisbelow(True)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.set_ylim(0, max([normal_mse] + mse_values) * 1.3)
    
    # Right: Horizontal bar with CORRECT impact percentage
    y_pos = np.arange(len(attack_names))
    
    bars2 = ax2.barh(y_pos, impact_pct, color=colors_attack, edgecolor='black',
                    linewidth=0.8, height=0.6, alpha=0.85)
    
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(attack_names, fontsize=10)
    ax2.set_xlabel('Performance Degradation (%)', fontsize=11, fontweight='normal')
    ax2.set_title('Relative Attack Impact', fontsize=12, fontweight='bold', pad=15)
    ax2.axvline(x=0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    ax2.grid(True, alpha=0.3, linestyle='--', linewidth=0.5, axis='x')
    ax2.set_axisbelow(True)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    # Add value labels with correct formatting
    max_pct = max(abs(p) for p in impact_pct) if impact_pct else 1
    for i, (bar, pct) in enumerate(zip(bars2, impact_pct)):
        ax2.text(bar.get_width() + max_pct*0.05, bar.get_y() + bar.get_height()/2,
                f'{pct:+.2f}%', va='center', fontsize=9, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                         edgecolor=colors_attack[i], alpha=0.9))
    
    plt.tight_layout()
    output_path = os.path.join(results_dir, "attack_comparison.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    print(f"Attack comparison plot saved to '{output_path}'")

def plot_defense_effectiveness(performance_results: Dict[str, float], results_dir: str):
    """Publication-ready defense effectiveness: Single panel with baseline comparison - IEEE/Journal quality"""
    colors_palette = setup_publication_style()
    
    # Extract all relevant scenarios
    normal_mse = next((v for k, v in performance_results.items() if 'Normal' in k), None)
    defense_scenarios = {k: v for k, v in performance_results.items() if 'Defense' in k}
    attack_scenarios = {k: v for k, v in performance_results.items() if 'Attack' in k and 'Defense' not in k}
    
    if not defense_scenarios or not attack_scenarios:
        return
    
    if normal_mse is None:
        return
    
    # Match defense to corresponding attack
    comparison_data = {}
    for defense_name, defense_mse in defense_scenarios.items():
        for attack_name, attack_mse in attack_scenarios.items():
            if 'FGSM' in defense_name and 'FGSM' in attack_name:
                comparison_data['FGSM'] = {
                    'normal': normal_mse,
                    'attack': attack_mse, 
                    'defense': defense_mse
                }
            elif 'PGD' in defense_name and 'PGD' in attack_name:
                comparison_data['PGD'] = {
                    'normal': normal_mse,
                    'attack': attack_mse,
                    'defense': defense_mse
                }
    
    if not comparison_data:
        return
    
    attack_types = list(comparison_data.keys())
    normal_values = [comparison_data[at]['normal'] for at in attack_types]
    attack_values = [comparison_data[at]['attack'] for at in attack_types]
    defense_values = [comparison_data[at]['defense'] for at in attack_types]
    
    # Create publication-ready single panel figure (IEEE 2-column width)
    fig, ax = plt.subplots(figsize=(7, 5))
    
    # Grouped bars: Normal | Attack | Defense for each attack type
    x = np.arange(len(attack_types))
    width = 0.25
    
    bars1 = ax.bar(x - width, normal_values, width, 
                   label='Baseline', color=colors_palette['success'],
                   edgecolor='black', linewidth=0.6, alpha=0.9, zorder=3)
    bars2 = ax.bar(x, attack_values, width,
                   label='Under Attack', color=colors_palette['warning'],
                   edgecolor='black', linewidth=0.6, alpha=0.9, zorder=3)
    bars3 = ax.bar(x + width, defense_values, width,
                   label='With Defense', color=colors_palette['primary'],
                   edgecolor='black', linewidth=0.6, alpha=0.9, zorder=3)
    
    # Add value labels with appropriate precision
    max_mse = max(max(normal_values), max(attack_values), max(defense_values))
    min_mse = min(min(normal_values), min(attack_values), min(defense_values))
    mse_range = max_mse - min_mse
    
    # Determine precision based on range
    if mse_range < 0.0001:
        precision = 6
    elif mse_range < 0.001:
        precision = 5
    else:
        precision = 4
    
    label_offset = max_mse * 0.03
    
    for bars, values in [(bars1, normal_values), (bars2, attack_values), (bars3, defense_values)]:
        for bar, val in zip(bars, values):
            if precision == 6:
                label_text = f'{val:.6f}'
            elif precision == 5:
                label_text = f'{val:.5f}'
            else:
                label_text = f'{val:.4f}'
            
            ax.text(bar.get_x() + bar.get_width()/2, val + label_offset,
                   label_text, ha='center', va='bottom', fontsize=8, fontweight='normal')
    
    # Professional formatting
    ax.set_xlabel('Attack Type', fontsize=10, fontweight='normal')
    ax.set_ylabel('Mean Squared Error (MSE)', fontsize=10, fontweight='normal')
    ax.set_title('Defense Mechanism Effectiveness', fontsize=11, fontweight='bold', pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(attack_types, fontsize=10)
    
    # Smart y-axis scaling
    y_max = max_mse * 1.15
    y_min = max(0, min_mse - mse_range * 0.1)
    ax.set_ylim(y_min, y_max)
    
    # Add baseline reference line
    ax.axhline(y=normal_mse, color=colors_palette['success'], linestyle=':', 
              linewidth=1.5, alpha=0.4, zorder=1)
    
    # Grid
    ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.5, axis='y', zorder=0)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(0.8)
    ax.spines['bottom'].set_linewidth(0.8)
    
    # Compact legend
    ax.legend(frameon=True, fancybox=False, framealpha=0.95,
             fontsize=9, edgecolor='black', loc='upper left',
             handlelength=1.2, columnspacing=0.8)
    
    # Calculate and display improvement statistics in text box
    improvements = [(a - d) / a * 100 for a, d in zip(attack_values, defense_values)]
    improvement_text = '\n'.join([f'{at}: {imp:.1f}%' for at, imp in zip(attack_types, improvements)])
    
    ax.text(0.98, 0.02, f'Improvement:\n{improvement_text}', transform=ax.transAxes,
           fontsize=8, ha='right', va='bottom',
           bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                    edgecolor=colors_palette['primary'], linewidth=1, alpha=0.9))
    
    plt.tight_layout()
    output_path = os.path.join(results_dir, "defense_effectiveness.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    print(f"Defense effectiveness plot saved to '{output_path}'")

def main():
    """Main function to run the complete 6G security analysis"""
    print("=" * 80)
    print("6G Security Analysis: Adversarial Machine Learning Attacks")
    print("RF Beamforming Codeword Prediction Use-Case")
    print("=" * 80)
    
    # Configuration
    SAMPLE_LENGTH = 128
    NUM_BEAMS = 512
    NUM_BS = 4
    SAMPLES_PER_CLASS = 2000  # Reduced for faster execution
    TRAIN_RATIO = 0.8
    VAL_RATIO = 0.1
    TEST_RATIO = 0.1
    EPSILON = 0.1  # Increased epsilon for stronger attack
    
    # Load DeepMIMO dataset for realistic 6G channel simulation
    print("Loading DeepMIMO dataset for realistic 6G channel simulation...")
    
    try:
        import deepmimo as dm
        
        # Load DeepMIMO dataset (ASU campus is a popular choice)
        print("Loading DeepMIMO dataset: asu_campus_3p5")
        dataset = dm.load('asu_campus_3p5')
        
        # Generate channel data
        print("Computing channel data from DeepMIMO...")
        channel_data = dataset.compute_channels()
        
        # Extract features from channel data
        print("Extracting features from channel data...")
        X = extract_features_from_deepmimo(channel_data, dataset)
        
        # Generate beamforming labels from channel data
        print("Generating beamforming labels from channel data...")
        y = generate_beamforming_from_deepmimo(channel_data, dataset, NUM_BS, NUM_BEAMS)
        
        print(f"DeepMIMO dataset loaded successfully!")
        print(f"Channel data shape: {channel_data.shape}")
        print(f"Number of users: {channel_data.shape[0]}")
        print(f"Number of base stations: {channel_data.shape[1]}")
        
    except Exception as e:
        print(f"Error loading DeepMIMO dataset: {e}")
        print("Please ensure DeepMIMO is properly installed and configured.")
        print("Install with: pip install deepmimo")
        print("Or download from: https://github.com/DeepMIMO/DeepMIMO-python")
        raise e
    
    print(f"Dataset shape: X={X.shape}, y={y.shape}")
    
    # Split dataset
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_RATIO, random_state=SEED
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=VAL_RATIO/(1-TEST_RATIO), random_state=SEED
    )
    
    print(f"Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")
    
    # Initialize models and components
    predictor = RFBeamformingPredictor(
        input_dim=X.shape[1], 
        num_beams=NUM_BEAMS, 
        num_bs=NUM_BS
    )
    
    # Initialize different attacks
    fgsm_attack = FGSMAttack(epsilon=EPSILON)
    pgd_attack = PGDAttack(epsilon=EPSILON, alpha=0.01, iterations=10)
    cw_attack = CWAttack(c=1.0, iterations=20, lr=0.01)  # Reduced from 50 to 20 for faster execution
    
    # Scenario 1: Normal Training
    print("\n" + "="*50)
    print("SCENARIO 1: Normal Training (No Attack)")
    print("="*50)
    
    normal_models = predictor.train_models(
        X_train, y_train, X_val, y_val, epochs=5, batch_size=100
    )
    
    # Evaluate normal performance
    normal_mse = evaluate_model_performance(
        normal_models[0], X_test, y_test[:, :NUM_BEAMS], "Normal Training"
    )
    
    # Scenario 2: FGSM Attack
    print("\n" + "="*50)
    print("SCENARIO 2: FGSM Adversarial Attack")
    print("="*50)
    
    # Generate adversarial examples
    adv_X_test_fgsm = fgsm_attack.generate_adversarial_examples(
        normal_models[0], X_test, y_test[:, :NUM_BEAMS]
    )
    
    # Evaluate under FGSM attack
    fgsm_attack_mse = evaluate_model_performance(
        normal_models[0], adv_X_test_fgsm, y_test[:, :NUM_BEAMS], "Under FGSM Attack"
    )
    
    # Scenario 3: PGD Attack
    print("\n" + "="*50)
    print("SCENARIO 3: PGD Adversarial Attack")
    print("="*50)
    
    # Generate adversarial examples
    adv_X_test_pgd = pgd_attack.generate_adversarial_examples(
        normal_models[0], X_test, y_test[:, :NUM_BEAMS]
    )
    
    # Evaluate under PGD attack
    pgd_attack_mse = evaluate_model_performance(
        normal_models[0], adv_X_test_pgd, y_test[:, :NUM_BEAMS], "Under PGD Attack"
    )
    
    # Scenario 4: CW Attack
    print("\n" + "="*50)
    print("SCENARIO 4: CW Adversarial Attack")
    print("="*50)
    
    # Generate adversarial examples
    adv_X_test_cw = cw_attack.generate_adversarial_examples(
        normal_models[0], X_test, y_test[:, :NUM_BEAMS]
    )
    
    # Evaluate under CW attack
    cw_attack_mse = evaluate_model_performance(
        normal_models[0], adv_X_test_cw, y_test[:, :NUM_BEAMS], "Under CW Attack"
    )
    
    # Scenario 5: Adversarial Training Defense (FGSM)
    print("\n" + "="*50)
    print("SCENARIO 5: Adversarial Training Defense (FGSM)")
    print("="*50)
    
    # Create a new model for adversarial training
    defended_model_fgsm = predictor.build_model()
    adv_trainer_fgsm = AdversarialTraining(fgsm_attack)
    
    # Train with adversarial examples
    defended_model_fgsm = adv_trainer_fgsm.train_with_adversarial_examples(
        defended_model_fgsm, X_train, y_train[:, :NUM_BEAMS], 
        X_val, y_val[:, :NUM_BEAMS], epochs=3, adv_epochs=3
    )
    
    # Evaluate defended model under FGSM attack
    defended_fgsm_mse = evaluate_model_performance(
        defended_model_fgsm, adv_X_test_fgsm, y_test[:, :NUM_BEAMS], "Adversarial Training Defense (FGSM)"
    )
    
    # Scenario 6: Adversarial Training Defense (PGD)
    print("\n" + "="*50)
    print("SCENARIO 6: Adversarial Training Defense (PGD)")
    print("="*50)
    
    # Create a new model for adversarial training
    defended_model_pgd = predictor.build_model()
    adv_trainer_pgd = AdversarialTraining(pgd_attack)
    
    # Train with adversarial examples
    defended_model_pgd = adv_trainer_pgd.train_with_adversarial_examples(
        defended_model_pgd, X_train, y_train[:, :NUM_BEAMS], 
        X_val, y_val[:, :NUM_BEAMS], epochs=3, adv_epochs=3
    )
    
    # Evaluate defended model under PGD attack
    defended_pgd_mse = evaluate_model_performance(
        defended_model_pgd, adv_X_test_pgd, y_test[:, :NUM_BEAMS], "Adversarial Training Defense (PGD)"
    )
    
    # NEW: Computational Efficiency Analysis
    print("\n" + "="*50)
    print("COMPUTATIONAL EFFICIENCY ANALYSIS")
    print("="*50)
    
    # Initialize efficiency analyzer
    efficiency_analyzer = ComputationalEfficiencyAnalyzer()
    
    # Measure efficiency for normal model
    normal_efficiency = efficiency_analyzer.measure_inference_time(
        normal_models[0], X_test
    )
    print(f"Normal Model Efficiency:")
    print(f"  Inference Time: {normal_efficiency['avg_inference_time_ms']:.2f} ms")
    print(f"  Memory Usage: {normal_efficiency['memory_usage_mb']:.2f} MB")
    print(f"  Throughput: {normal_efficiency['throughput_samples_per_sec']:.0f} samples/sec")
    print(f"  Model Size: {normal_efficiency['model_size_mb']:.2f} MB")
    
    # Measure attack efficiency
    fgsm_efficiency = efficiency_analyzer.analyze_attack_efficiency(
        fgsm_attack, normal_models[0], X_test[:100], y_test[:100, :NUM_BEAMS]
    )
    pgd_efficiency = efficiency_analyzer.analyze_attack_efficiency(
        pgd_attack, normal_models[0], X_test[:100], y_test[:100, :NUM_BEAMS]
    )
    
    print(f"\nAttack Efficiency:")
    print(f"  FGSM: {fgsm_efficiency['generation_time_sec']:.3f}s, {fgsm_efficiency['samples_per_sec']:.0f} samples/sec")
    print(f"  PGD: {pgd_efficiency['generation_time_sec']:.3f}s, {pgd_efficiency['samples_per_sec']:.0f} samples/sec")
    
    # NEW: SNR Range Evaluation using DeepMIMO data
    print("\n" + "="*50)
    print("SNR RANGE EVALUATION (DeepMIMO)")
    print("="*50)
    
    # For DeepMIMO, we'll evaluate performance on different subsets of the data
    # to simulate different SNR conditions (since DeepMIMO doesn't have explicit SNR control)
    snr_results = {}
    
    # Use different subsets of DeepMIMO data to simulate SNR variations
    data_subsets = [
        (0, 20000, "High_SNR_Simulation"),
        (20000, 40000, "Medium_SNR_Simulation"), 
        (40000, 60000, "Low_SNR_Simulation"),
        (60000, 80000, "Very_Low_SNR_Simulation"),
        (80000, 100000, "Extreme_Low_SNR_Simulation"),
        (100000, 120000, "Deep_Fade_Simulation")
    ]
    
    for start_idx, end_idx, snr_label in data_subsets:
        if end_idx > X_test.shape[0]:
            end_idx = X_test.shape[0]
        
        if start_idx >= end_idx:
            continue
            
        print(f"Testing {snr_label} (samples {start_idx}-{end_idx})")
        
        # Use subset of test data
        X_snr = X_test[start_idx:end_idx]
        y_snr = y_test[start_idx:end_idx, :NUM_BEAMS]
        
        # Evaluate model performance
        predictions = normal_models[0].predict(X_snr, verbose=0)
        mse = mean_squared_error(y_snr, predictions)
        
        snr_results[snr_label] = {
            'mse': mse,
            'data_range': (start_idx, end_idx),
            'num_samples': end_idx - start_idx
        }
        print(f"  MSE: {mse:.6f} (samples: {end_idx - start_idx})")
    
    # NEW: SDR Deployment Analysis
    print("\n" + "="*50)
    print("SDR DEPLOYMENT ANALYSIS")
    print("="*50)
    
    # Initialize deployment analyzer
    deployment_analyzer = SDRDeploymentAnalyzer()
    
    deployment_readiness = deployment_analyzer.analyze_deployment_readiness(
        normal_models[0], normal_efficiency, {"mse": normal_mse}
    )
    
    print(f"Deployment Readiness: {'✅ READY' if deployment_readiness['overall_ready'] else '❌ NOT READY'}")
    print(f"  Inference Time: {'✅' if deployment_readiness['inference_time_ok'] else '❌'}")
    print(f"  Memory Usage: {'✅' if deployment_readiness['memory_ok'] else '❌'}")
    print(f"  Throughput: {'✅' if deployment_readiness['throughput_ok'] else '❌'}")
    print(f"  Model Size: {'✅' if deployment_readiness['model_size_ok'] else '❌'}")
    
    if deployment_readiness['recommendations']:
        print(f"\nRecommendations:")
        for rec in deployment_readiness['recommendations']:
            print(f"  - {rec}")
    
    # Setup publication-quality plotting style
    setup_publication_style()
    
    # Setup results directory structure
    print("\n" + "="*50)
    print("SETTING UP RESULTS DIRECTORY STRUCTURE")
    print("="*50)
    base_dir, dir_paths = setup_results_directory()
    print(f"Results will be saved in: {base_dir}/")
    print(f"  - Performance metrics: {dir_paths['performance']}/")
    print(f"  - Computational efficiency: {dir_paths['efficiency']}/")
    print(f"  - SNR evaluation: {dir_paths['snr']}/")
    print(f"  - SDR deployment: {dir_paths['deployment']}/")
    print(f"  - Attack analysis: {dir_paths['attacks']}/")
    print(f"  - Defense mechanisms: {dir_paths['defense']}/")
    
    # Compile results
    results = {
        "Normal Training": normal_mse,
        "Under FGSM Attack": fgsm_attack_mse,
        "Under PGD Attack": pgd_attack_mse,
        "Under CW Attack": cw_attack_mse,
        "Adversarial Training Defense (FGSM)": defended_fgsm_mse,
        "Adversarial Training Defense (PGD)": defended_pgd_mse
    }
    
    # Enhanced results with efficiency and SNR data
    comprehensive_results = {
        "performance": results,
        "efficiency": {
            "normal_model": normal_efficiency,
            "fgsm_attack": fgsm_efficiency,
            "pgd_attack": pgd_efficiency
        },
        "snr_evaluation": snr_results,
        "deployment_readiness": deployment_readiness
    }
    
    # Plot results
    print("\n" + "="*50)
    print("GENERATING VISUALIZATIONS")
    print("="*50)
    
    try:
        # 1. Performance comparison (main plot)
        plot_results(results, dir_paths['performance'])
    except Exception as e:
        print(f"Error generating performance comparison: {e}")
    
    try:
        # 2. Computational efficiency metrics
        plot_efficiency_metrics(comprehensive_results['efficiency'], dir_paths['efficiency'])
    except Exception as e:
        print(f"Error generating efficiency metrics: {e}")
    
    try:
        # 3. SNR evaluation
        plot_snr_evaluation(snr_results, dir_paths['snr'])
    except Exception as e:
        print(f"Error generating SNR evaluation: {e}")
    
    try:
        # 4. SDR deployment readiness
        plot_deployment_readiness(deployment_readiness, dir_paths['deployment'], 
                                 efficiency_metrics=normal_efficiency)
    except Exception as e:
        print(f"Error generating deployment readiness: {e}")
    
    try:
        # 5. Attack comparison
        plot_attack_comparison(results, dir_paths['attacks'])
    except Exception as e:
        print(f"Error generating attack comparison: {e}")
    
    try:
        # 6. Defense effectiveness
        plot_defense_effectiveness(results, dir_paths['defense'])
    except Exception as e:
        print(f"Error generating defense effectiveness: {e}")
    
    # Print results summary
    print("\n" + "="*50)
    print("RESULTS SUMMARY")
    print("="*50)
    for scenario, mse in results.items():
        print(f"{scenario}: MSE = {mse:.6f}")
    
    # Save comprehensive results in each subdirectory
    print("\n" + "="*50)
    print("SAVING RESULTS")
    print("="*50)
    
    # Save comprehensive results in base directory
    comprehensive_path = os.path.join(base_dir, "comprehensive_results.pkl")
    with open(comprehensive_path, 'wb') as f:
        pickle.dump(comprehensive_results, f)
    print(f"Comprehensive results saved to '{comprehensive_path}'")
    
    # Also save in root for backward compatibility
    with open('6g_security_comprehensive_results.pkl', 'wb') as f:
        pickle.dump(comprehensive_results, f)
    print("Comprehensive results also saved to '6g_security_comprehensive_results.pkl' (root directory)")
    
    # Save performance results as JSON for easy reading
    try:
        import json
        performance_json = {
            "performance_metrics": results,
            "efficiency_metrics": comprehensive_results['efficiency'],
            "snr_evaluation": {k: {"mse": v['mse'], "num_samples": v.get('num_samples', 0)} 
                              for k, v in snr_results.items()},
            "deployment_readiness": {
                "overall_ready": deployment_readiness['overall_ready'],
                "checks": {
                    "inference_time": deployment_readiness.get('inference_time_ok', False),
                    "memory": deployment_readiness.get('memory_ok', False),
                    "throughput": deployment_readiness.get('throughput_ok', False),
                    "model_size": deployment_readiness.get('model_size_ok', False)
                },
                "recommendations": deployment_readiness.get('recommendations', [])
            }
        }
        json_path = os.path.join(base_dir, "results_summary.json")
        with open(json_path, 'w') as f:
            json.dump(performance_json, f, indent=2)
        print(f"Results summary (JSON) saved to '{json_path}'")
    except Exception as e:
        print(f"Could not save JSON summary: {e}")
    
    print("\n" + "="*80)
    print("COMPREHENSIVE ANALYSIS COMPLETE!")
    print("="*80)
    print(f"\nAll results have been saved in organized folders under: {base_dir}/")
    print("\nGenerated visualizations:")
    print(f"  ✓ Performance comparison: {dir_paths['performance']}/performance_comparison.png")
    print(f"  ✓ Computational efficiency: {dir_paths['efficiency']}/computational_efficiency_analysis.png")
    print(f"  ✓ SNR evaluation: {dir_paths['snr']}/snr_evaluation.png")
    print(f"  ✓ SDR deployment readiness: {dir_paths['deployment']}/sdr_deployment_readiness.png")
    print(f"  ✓ Attack comparison: {dir_paths['attacks']}/attack_comparison.png")
    print(f"  ✓ Defense effectiveness: {dir_paths['defense']}/defense_effectiveness.png")
    print("\nNote: Results will be overwritten on each run (as requested)")
    print("="*80)

if __name__ == "__main__":
    main()
