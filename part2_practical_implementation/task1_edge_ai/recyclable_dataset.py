
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
import cv2
import os

class RecyclableDataset:
    def __init__(self, image_size=(128, 128)):
        self.image_size = image_size
        self.class_names = ['plastic', 'paper', 'glass', 'metal']
        self.num_classes = len(self.class_names)
        
    def generate_synthetic_dataset(self, num_samples_per_class=250):
        """Generate synthetic dataset for recyclable items"""
        print("Generating synthetic recyclable dataset...")
        
        images = []
        labels = []
        
        for class_idx, class_name in enumerate(self.class_names):
            print(f"Generating {num_samples_per_class} samples for {class_name}...")
            
            for i in range(num_samples_per_class):
                # Generate synthetic image with class-specific characteristics
                if class_name == 'plastic':
                    img = self._generate_plastic_texture()
                elif class_name == 'paper':
                    img = self._generate_paper_texture()
                elif class_name == 'glass':
                    img = self._generate_glass_texture()
                else:  # metal
                    img = self._generate_metal_texture()
                
                # Resize to target dimensions
                img = cv2.resize(img, self.image_size)
                images.append(img)
                labels.append(class_idx)
        
        images = np.array(images)
        labels = tf.keras.utils.to_categorical(labels, self.num_classes)
        
        return images, labels
    
    def _generate_plastic_texture(self):
        """Generate synthetic plastic-like texture"""
        img = np.random.rand(256, 256, 3) * 0.3  # Base color
        
        # Add plastic-like reflections
        for _ in range(5):
            x, y = np.random.randint(0, 256, 2)
            cv2.circle(img, (x, y), np.random.randint(10, 30), 
                      (0.4, 0.4, 0.4), -1)
        
        # Add some transparency effect
        mask = np.random.rand(256, 256, 1) > 0.7
        img[mask[:,:,0]] += 0.2
        
        return np.clip(img, 0, 1)
    
    def _generate_paper_texture(self):
        """Generate synthetic paper-like texture"""
        img = np.ones((256, 256, 3)) * 0.9  # Light base
        
        # Add paper fiber texture
        noise = np.random.randn(256, 256, 3) * 0.05
        img += noise
        
        # Add some stains or writing marks
        for _ in range(3):
            x, y = np.random.randint(0, 256, 2)
            cv2.circle(img, (x, y), np.random.randint(5, 15), 
                      (0.7, 0.7, 0.6), -1)
        
        return np.clip(img, 0, 1)
    
    def _generate_glass_texture(self):
        """Generate synthetic glass-like texture"""
        img = np.random.rand(256, 256, 3) * 0.2  # Dark base
        
        # Add glass reflections
        for _ in range(8):
            x, y = np.random.randint(0, 256, 2)
            radius = np.random.randint(5, 20)
            brightness = np.random.uniform(0.3, 0.8)
            cv2.circle(img, (x, y), radius, 
                      (brightness, brightness, brightness), -1)
        
        # Add transparency
        img = cv2.GaussianBlur(img, (5, 5), 0)
        
        return np.clip(img, 0, 1)
    
    def _generate_metal_texture(self):
        """Generate synthetic metal-like texture"""
        img = np.random.rand(256, 256, 3) * 0.4  # Metallic base
        
        # Add metallic shine and scratches
        for _ in range(10):
            x1, y1 = np.random.randint(0, 256, 2)
            x2, y2 = np.random.randint(0, 256, 2)
            brightness = np.random.uniform(0.5, 1.0)
            cv2.line(img, (x1, y1), (x2, y2), 
                    (brightness, brightness, brightness), 1)
        
        # Add noise for metallic texture
        noise = np.random.randn(256, 256, 3) * 0.1
        img += noise
        
        return np.clip(img, 0, 1)
    
    def load_real_dataset(self, data_path):
        """Load real dataset if available"""
        # This would typically load from directories like:
        # data_path/plastic/, data_path/paper/, etc.
        pass
    
    def preprocess_images(self, images):
        """Preprocess images for model training"""
        # Normalize pixel values
        images = images.astype('float32') / 255.0
        
        # Data augmentation (for training)
        datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2
        )
        
        return images, datagen

def main():
    # Test dataset generation
    dataset = RecyclableDataset()
    images, labels = dataset.generate_synthetic_dataset(num_samples_per_class=100)
    
    print(f"Generated dataset shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Class distribution: {np.sum(labels, axis=0)}")
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        images, labels, test_size=0.2, random_state=42
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.25, random_state=42
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Save dataset
    np.save('data/X_train.npy', X_train)
    np.save('data/X_val.npy', X_val)
    np.save('data/X_test.npy', X_test)
    np.save('data/y_train.npy', y_train)
    np.save('data/y_val.npy', y_val)
    np.save('data/y_test.npy', y_test)
    
    print("Dataset saved successfully!")

if __name__ == "__main__":
    main()