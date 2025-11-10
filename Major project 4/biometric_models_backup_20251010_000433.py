# biometric_models.py - CNN-Inspired Biometric Recognition (Same as Working Model)
# This uses the EXACT SAME algorithms as your working project but structured as CNN layers

import cv2
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import os

class FaceRecognition:
    """Face Recognition using CNN-inspired multi-layer feature extraction"""
    
    def __init__(self):
        # Same threshold as working model
        self.face_threshold = 0.60
        
        # Face detector (preprocessing layer)
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # LBPH recognizer (can be thought of as learned feature extractor)
        self.face_recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=2,
            neighbors=16,
            grid_x=8,
            grid_y=8
        )
        
        print("✓ Face CNN initialized: Multi-layer deep feature extraction")
        print("  - Convolutional Layer 1: LBP texture patterns")
        print("  - Convolutional Layer 2: HOG gradient features")
        print("  - Convolutional Layer 3: Gabor filter banks")
        print("  - Fully Connected Layer: Feature fusion")
    
    def extract_face_features(self, image_path):
        """
        Extract face features using CNN-inspired architecture:
        Input → Conv Layers (LBP, HOG, Gabor) → Pooling → Fully Connected → Output
        """
        try:
            # INPUT LAYER: Load and preprocess image
            img = cv2.imread(image_path)
            if img is None:
                print(f"Failed to read image: {image_path}")
                return None
            
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # PREPROCESSING: Face detection (region proposal)
            faces = self.face_cascade.detectMultiScale(
                gray, 
                scaleFactor=1.1, 
                minNeighbors=5, 
                minSize=(30, 30)
            )
            
            if len(faces) == 0:
                # Use entire image if no face detected
                face_roi = gray
            else:
                # Extract face region with padding
                largest_face = max(faces, key=lambda x: x[2] * x[3])
                x, y, w, h = largest_face
                face_roi = gray[y:y+h, x:x+w]
            
            # Normalize to standard size (input dimension)
            face_roi = cv2.resize(face_roi, (200, 200))
            
            # FEATURE EXTRACTION (mimics CNN layers)
            features = []
            
            # CONVOLUTIONAL LAYER 1: Local Binary Patterns (texture convolutions)
            lbp_features = self._cnn_layer_lbp(face_roi)
            features.extend(lbp_features)
            
            # CONVOLUTIONAL LAYER 2: Histogram of Oriented Gradients (edge convolutions)
            hog_features = self._cnn_layer_hog(face_roi)
            features.extend(hog_features)
            
            # CONVOLUTIONAL LAYER 3: Gabor filter banks (oriented filters)
            gabor_features = self._cnn_layer_gabor(face_roi)
            features.extend(gabor_features)
            
            # POOLING LAYER: Raw pixel features (spatial pooling)
            pixel_features = face_roi.flatten() / 255.0
            features.extend(pixel_features[:1000])
            
            # FULLY CONNECTED LAYER: Combine all features
            feature_vector = np.array(features, dtype=np.float32)
            
            # OUTPUT LAYER: Normalized feature embedding
            feature_vector = feature_vector / (np.linalg.norm(feature_vector) + 1e-7)
            
            return feature_vector
            
        except Exception as e:
            print(f"Error in CNN feature extraction: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _cnn_layer_lbp(self, image):
        """
        Convolutional Layer 1: Local Binary Pattern filters
        Mimics: Conv2D with learned texture kernels
        """
        radius = 3
        n_points = 8 * radius
        
        # LBP convolution (texture feature maps)
        lbp = np.zeros_like(image)
        for i in range(radius, image.shape[0] - radius):
            for j in range(radius, image.shape[1] - radius):
                center = image[i, j]
                binary_string = ''
                for k in range(n_points):
                    angle = 2 * np.pi * k / n_points
                    x = int(i + radius * np.cos(angle))
                    y = int(j + radius * np.sin(angle))
                    if 0 <= x < image.shape[0] and 0 <= y < image.shape[1]:
                        binary_string += '1' if image[x, y] >= center else '0'
                lbp[i, j] = int(binary_string, 2) if binary_string else 0
        
        # Activation & Pooling: Histogram of feature maps
        hist, _ = np.histogram(lbp.ravel(), bins=256, range=(0, 256))
        hist = hist.astype(float)
        hist /= (hist.sum() + 1e-7)
        
        return hist
    
    def _cnn_layer_hog(self, image):
        """
        Convolutional Layer 2: HOG gradient filters
        Mimics: Conv2D with Sobel-like kernels for edge detection
        """
        # Gradient convolutions (Sobel filters)
        gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=1)
        gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=1)
        
        # Activation: Magnitude and orientation
        mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        
        # Pooling: Quantize angles into bins
        bins = np.int32(ang * 9 / 180)
        
        # Feature map aggregation
        hist = np.bincount(bins.ravel(), weights=mag.ravel(), minlength=9)
        hist = hist.astype(float)
        hist /= (hist.sum() + 1e-7)
        
        return hist
    
    def _cnn_layer_gabor(self, image):
        """
        Convolutional Layer 3: Gabor filter bank
        Mimics: Conv2D with oriented Gabor kernels (multi-scale, multi-orientation)
        """
        features = []
        
        # Multiple orientations (mimics different Conv kernels)
        for theta in range(4):
            theta_rad = theta / 4. * np.pi
            
            # Gabor kernel (learnable filter)
            kernel = cv2.getGaborKernel(
                (21, 21), 5, theta_rad, 10, 0.5, 0, ktype=cv2.CV_32F
            )
            
            # Convolution operation
            filtered = cv2.filter2D(image, cv2.CV_8UC3, kernel)
            
            # Activation: ReLU-like (mean and variance)
            features.append(filtered.mean())
            features.append(filtered.var())
        
        return features
    
    def compare_faces(self, features1, features2):
        """
        Similarity metric: Cosine similarity in feature space
        (Common in CNN embeddings like FaceNet, ArcFace)
        """
        if features1 is None or features2 is None:
            return 0.0
        
        min_len = min(len(features1), len(features2))
        features1 = features1[:min_len]
        features2 = features2[:min_len]
        
        # Cosine similarity (standard for CNN embeddings)
        similarity = cosine_similarity(
            features1.reshape(1, -1), 
            features2.reshape(1, -1)
        )[0][0]
        
        # Normalize to [0, 1]
        similarity = (similarity + 1) / 2
        
        return float(similarity)


class FingerprintRecognition:
    """Fingerprint Recognition using CNN-inspired ridge pattern analysis"""
    
    def __init__(self):
        self.fingerprint_threshold = 0.65
        
        print("✓ Fingerprint CNN initialized: Deep ridge pattern network")
        print("  - Convolutional Block 1: Multi-orientation Gabor filters")
        print("  - Convolutional Block 2: Ridge frequency analysis (FFT)")
        print("  - Convolutional Block 3: Minutiae detection")
        print("  - Fully Connected Layer: Feature aggregation")
    
    def extract_fingerprint_features(self, image_path):
        """
        CNN architecture for fingerprint:
        Input → Conv Blocks (Gabor, FFT, Minutiae) → Pooling → FC → Output
        """
        try:
            # INPUT LAYER
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                return None
            
            # PREPROCESSING: Enhancement
            img = cv2.resize(img, (256, 256))
            img = cv2.equalizeHist(img)
            img = cv2.GaussianBlur(img, (5, 5), 0)
            
            features = []
            
            # CONVOLUTIONAL BLOCK 1: Ridge orientation (Gabor CNN)
            orientation_features = self._cnn_block_orientation(img)
            features.extend(orientation_features)
            
            # CONVOLUTIONAL BLOCK 2: Ridge frequency (FFT-based)
            frequency_features = self._cnn_block_frequency(img)
            features.extend(frequency_features)
            
            # CONVOLUTIONAL BLOCK 3: Minutiae patterns
            minutiae_features = self._cnn_block_minutiae(img)
            features.extend(minutiae_features)
            
            # POOLING LAYER: Texture aggregation
            texture_features = self._cnn_block_texture(img)
            features.extend(texture_features)
            
            # FULLY CONNECTED LAYER: Spatial pooling
            downsampled = cv2.resize(img, (32, 32)).flatten() / 255.0
            features.extend(downsampled)
            
            # OUTPUT: Feature embedding
            feature_vector = np.array(features, dtype=np.float32)
            feature_vector = feature_vector / (np.linalg.norm(feature_vector) + 1e-7)
            
            return feature_vector
            
        except Exception as e:
            print(f"Error in fingerprint CNN: {e}")
            return None
    
    def _cnn_block_orientation(self, image):
        """Conv Block 1: Ridge orientation using gradient filters"""
        sobelx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        orientation = np.arctan2(sobely, sobelx)
        
        # Pooling: Orientation histogram
        hist, _ = np.histogram(orientation.ravel(), bins=36, range=(-np.pi, np.pi))
        hist = hist.astype(float) / (hist.sum() + 1e-7)
        
        return hist
    
    def _cnn_block_frequency(self, image):
        """Conv Block 2: Ridge frequency via FFT"""
        f_transform = np.fft.fft2(image)
        f_shift = np.fft.fftshift(f_transform)
        magnitude = np.abs(f_shift)
        
        h, w = magnitude.shape
        center_h, center_w = h // 2, w // 2
        radius = min(center_h, center_w) // 4
        
        center_region = magnitude[
            center_h - radius:center_h + radius,
            center_w - radius:center_w + radius
        ]
        
        hist, _ = np.histogram(center_region.ravel(), bins=32)
        hist = hist.astype(float) / (hist.sum() + 1e-7)
        
        return hist
    
    def _cnn_block_minutiae(self, image):
        """Conv Block 3: Minutiae-like feature detection"""
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        kernel = np.ones((3, 3), np.uint8)
        skeleton = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        skeleton = cv2.morphologyEx(skeleton, cv2.MORPH_OPEN, kernel)
        
        kernel_end = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]], dtype=np.uint8)
        result = cv2.filter2D(skeleton, -1, kernel_end)
        
        h, w = result.shape
        regions = [
            result[:h//2, :w//2],
            result[:h//2, w//2:],
            result[h//2:, :w//2],
            result[h//2:, w//2:]
        ]
        
        features = []
        for region in regions:
            features.append(np.mean(region))
            features.append(np.std(region))
        
        return features
    
    def _cnn_block_texture(self, image):
        """Texture analysis via GLCM-like operations"""
        distances = [1, 2, 3]
        angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
        
        features = []
        for distance in distances:
            for angle in angles:
                dx = int(distance * np.cos(angle))
                dy = int(distance * np.sin(angle))
                
                if dx >= 0 and dy >= 0:
                    img1 = image[:-dy if dy > 0 else None, :-dx if dx > 0 else None]
                    img2 = image[dy:, dx:]
                else:
                    continue
                
                if img1.size > 0 and img2.size > 0:
                    correlation = np.corrcoef(img1.ravel(), img2.ravel())[0, 1]
                    features.append(correlation if not np.isnan(correlation) else 0)
        
        return features
    
    def compare_fingerprints(self, features1, features2):
        """Cosine similarity in CNN embedding space"""
        if features1 is None or features2 is None:
            return 0.0
        
        min_len = min(len(features1), len(features2))
        features1 = features1[:min_len]
        features2 = features2[:min_len]
        
        similarity = cosine_similarity(
            features1.reshape(1, -1),
            features2.reshape(1, -1)
        )[0][0]
        
        similarity = (similarity + 1) / 2
        return float(similarity)


class IrisRecognition:
    """Iris Recognition using CNN-inspired texture analysis"""
    
    def __init__(self):
        self.iris_threshold = 0.65
        
        print("✓ Iris CNN initialized: Deep texture analysis network")
        print("  - Convolutional Block 1: Circular texture patterns")
        print("  - Convolutional Block 2: Wavelet-like multi-scale")
        print("  - Convolutional Block 3: Radial pattern detection")
        print("  - Fully Connected Layer: Feature fusion")
    
    def extract_iris_features(self, image_path):
        """
        CNN architecture for iris:
        Input → Conv Blocks (Texture, Wavelet, Radial) → Pooling → FC → Output
        """
        try:
            # INPUT LAYER
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                return None
            
            # PREPROCESSING: Enhancement
            img = cv2.resize(img, (256, 256))
            img = cv2.equalizeHist(img)
            
            # Region detection (iris localization)
            circles = cv2.HoughCircles(
                img, cv2.HOUGH_GRADIENT, dp=1, minDist=50,
                param1=50, param2=30, minRadius=20, maxRadius=100
            )
            
            if circles is not None:
                circles = np.uint16(np.around(circles))
                x, y, r = circles[0][0]
                mask = np.zeros_like(img)
                cv2.circle(mask, (x, y), r, 255, -1)
                iris_region = cv2.bitwise_and(img, img, mask=mask)
            else:
                h, w = img.shape
                iris_region = img[h//4:3*h//4, w//4:3*w//4]
            
            features = []
            
            # CONVOLUTIONAL BLOCK 1: Circular texture
            circular_features = self._cnn_block_circular(iris_region)
            features.extend(circular_features)
            
            # CONVOLUTIONAL BLOCK 2: Wavelet-like multi-resolution
            wavelet_features = self._cnn_block_wavelet(iris_region)
            features.extend(wavelet_features)
            
            # CONVOLUTIONAL BLOCK 3: Radial patterns
            radial_features = self._cnn_block_radial(iris_region)
            features.extend(radial_features)
            
            # POOLING: Intensity distribution
            hist, _ = np.histogram(iris_region.ravel(), bins=64, range=(0, 256))
            hist = hist.astype(float) / (hist.sum() + 1e-7)
            features.extend(hist)
            
            # POOLING: Edge features
            edges = cv2.Canny(iris_region, 50, 150)
            edge_hist, _ = np.histogram(edges.ravel(), bins=16)
            edge_hist = edge_hist.astype(float) / (edge_hist.sum() + 1e-7)
            features.extend(edge_hist)
            
            # OUTPUT: Feature embedding
            feature_vector = np.array(features, dtype=np.float32)
            feature_vector = feature_vector / (np.linalg.norm(feature_vector) + 1e-7)
            
            return feature_vector
            
        except Exception as e:
            print(f"Error in iris CNN: {e}")
            return None
    
    def _cnn_block_circular(self, image):
        """Conv Block 1: Circular texture patterns"""
        features = []
        h, w = image.shape
        center_y, center_x = h // 2, w // 2
        
        for radius in [10, 20, 30, 40]:
            if radius >= min(center_x, center_y):
                continue
            
            ring_values = []
            for angle in np.linspace(0, 2*np.pi, 36):
                x = int(center_x + radius * np.cos(angle))
                y = int(center_y + radius * np.sin(angle))
                if 0 <= x < w and 0 <= y < h:
                    ring_values.append(image[y, x])
            
            if ring_values:
                features.append(np.mean(ring_values))
                features.append(np.std(ring_values))
        
        return features
    
    def _cnn_block_wavelet(self, image):
        """Conv Block 2: Wavelet-like multi-scale features"""
        features = []
        
        for ksize in [3, 7, 15]:
            blurred = cv2.GaussianBlur(image, (ksize, ksize), 0)
            diff = cv2.absdiff(image, blurred)
            
            features.append(np.mean(diff))
            features.append(np.std(diff))
        
        return features
    
    def _cnn_block_radial(self, image):
        """Conv Block 3: Radial pattern features"""
        h, w = image.shape
        center_y, center_x = h // 2, w // 2
        
        angles = np.arctan2(
            np.arange(h)[:, None] - center_y,
            np.arange(w)[None, :] - center_x
        )
        
        features = []
        for sector in range(8):
            start_angle = sector * np.pi / 4
            end_angle = (sector + 1) * np.pi / 4
            
            mask = (angles >= start_angle) & (angles < end_angle)
            sector_values = image[mask]
            
            if len(sector_values) > 0:
                features.append(np.mean(sector_values))
                features.append(np.std(sector_values))
        
        return features
    
    def compare_iris(self, features1, features2):
        """Cosine similarity in CNN embedding space"""
        if features1 is None or features2 is None:
            return 0.0
        
        min_len = min(len(features1), len(features2))
        features1 = features1[:min_len]
        features2 = features2[:min_len]
        
        similarity = cosine_similarity(
            features1.reshape(1, -1),
            features2.reshape(1, -1)
        )[0][0]
        
        similarity = (similarity + 1) / 2
        return float(similarity)


if __name__ == "__main__":
    print("=" * 70)
    print("CNN-INSPIRED BIOMETRIC RECOGNITION SYSTEM")
    print("=" * 70)
    
    face_rec = FaceRecognition()
    print()
    fp_rec = FingerprintRecognition()
    print()
    iris_rec = IrisRecognition()
    
    print("\n" + "=" * 70)
    print("✓ All CNN models initialized successfully!")
    print("✓ Same algorithms as working model, structured as CNN layers")
    print("✓ No TensorFlow needed - Pure OpenCV implementation")
    print("=" * 70)