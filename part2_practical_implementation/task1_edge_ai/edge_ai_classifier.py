# part2_practical_implementation/task1_edge_ai/edge_ai_classifier.py

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os
import cv2
from sklearn.model_selection import train_test_split
import json

class EdgeAIClassifier:
    def __init__(self, input_shape=(128, 128, 3), num_classes=4):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.class_names = ['plastic', 'paper', 'glass', 'metal']
        
    def create_model(self):
        """Create lightweight CNN model for edge deployment"""
        model = tf.keras.Sequential([
            # Feature extraction layers
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu', 
                                 input_shape=self.input_shape),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.BatchNormalization(),
            
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.BatchNormalization(),
            
            tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.BatchNormalization(),
            
            # Classification layers
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(self.num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def prepare_dataset(self, data_dir=None):
        """
        Prepare synthetic dataset for recyclable items classification
        In real scenario, this would load from actual image directory
        """
        # For demonstration, creating synthetic data
        # In practice, you would load images from directories
        num_samples = 1000
        
        # Generate synthetic images (replace with real data loading)
        X_train = np.random.rand(num_samples, *self.input_shape).astype(np.float32)
        y_train = tf.keras.utils.to_categorical(
            np.random.randint(0, self.num_classes, num_samples), 
            self.num_classes
        )
        
        return train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    def train_model(self, X_train, y_train, X_val, y_val, epochs=50):
        """Train the model with callbacks for optimization"""
        callbacks = [
            tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5)
        ]
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=32,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def convert_to_tflite(self, quantization='float16'):
        """Convert model to TensorFlow Lite with optimization"""
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        
        # Optimization options
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        if quantization == 'float16':
            converter.target_spec.supported_types = [tf.float16]
        elif quantization == 'int8':
            converter.representative_dataset = self._representative_dataset
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.uint8
            converter.inference_output_type = tf.uint8
        
        tflite_model = converter.convert()
        
        # Save the model
        with open('models/recyclable_classifier.tflite', 'wb') as f:
            f.write(tflite_model)
        
        return tflite_model
    
    def _representative_dataset(self):
        """Representative dataset for quantization"""
        for _ in range(100):
            data = np.random.rand(1, *self.input_shape).astype(np.float32)
            yield [data]
    
    def evaluate_tflite_model(self, X_test, y_test):
        """Evaluate TensorFlow Lite model performance"""
        # Load TFLite model and allocate tensors
        interpreter = tf.lite.Interpreter(model_path='models/recyclable_classifier.tflite')
        interpreter.allocate_tensors()
        
        # Get input and output tensors
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        # Run predictions
        predictions = []
        for i in range(len(X_test)):
            interpreter.set_tensor(input_details[0]['index'], X_test[i:i+1])
            interpreter.invoke()
            output = interpreter.get_tensor(output_details[0]['index'])
            predictions.append(output[0])
        
        predictions = np.array(predictions)
        accuracy = np.mean(np.argmax(predictions, axis=1) == np.argmax(y_test, axis=1))
        
        return accuracy, predictions
    
    def benchmark_performance(self):
        """Benchmark model performance on edge device"""
        # This would be run on actual edge hardware
        interpreter = tf.lite.Interpreter(model_path='models/recyclable_classifier.tflite')
        interpreter.allocate_tensors()
        
        # Warm up
        input_details = interpreter.get_input_details()
        test_input = np.random.rand(1, *self.input_shape).astype(np.float32)
        
        import time
        times = []
        for _ in range(100):
            start_time = time.time()
            interpreter.set_tensor(input_details[0]['index'], test_input)
            interpreter.invoke()
            times.append(time.time() - start_time)
        
        avg_inference_time = np.mean(times) * 1000  # Convert to milliseconds
        model_size = os.path.getsize('models/recyclable_classifier.tflite') / (1024 * 1024)  # MB
        
        performance_metrics = {
            'avg_inference_time_ms': avg_inference_time,
            'model_size_mb': model_size,
            'throughput_fps': 1000 / avg_inference_time
        }
        
        return performance_metrics

def main():
    # Initialize classifier
    classifier = EdgeAIClassifier()
    
    # Create and display model
    model = classifier.create_model()
    print("Model Architecture:")
    model.summary()
    
    # Prepare dataset
    X_train, X_test, y_train, y_test = classifier.prepare_dataset()
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Train model
    print("Training model...")
    history = classifier.train_model(X_train, y_train, X_test, y_test, epochs=30)
    
    # Convert to TensorFlow Lite
    print("Converting to TensorFlow Lite...")
    tflite_model = classifier.convert_to_tflite()
    
    # Evaluate performance
    accuracy, predictions = classifier.evaluate_tflite_model(X_test, y_test)
    performance = classifier.benchmark_performance()
    
    print("\n=== Edge AI Performance Results ===")
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Average Inference Time: {performance['avg_inference_time_ms']:.2f} ms")
    print(f"Model Size: {performance['model_size_mb']:.2f} MB")
    print(f"Throughput: {performance['throughput_fps']:.2f} FPS")
    
    # Save results
    results = {
        'accuracy': float(accuracy),
        'performance_metrics': performance,
        'model_size_bytes': int(os.path.getsize('models/recyclable_classifier.tflite'))
    }
    
    with open('results/edge_ai_results.json', 'w') as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()