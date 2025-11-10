# webcam_capture.py - Fixed for Flask/Web Server Environment
import cv2
import os
from datetime import datetime
import time

class WebcamCapture:
    """Capture face image from webcam for authentication (Flask-compatible)"""
    
    def __init__(self, save_folder='uploads'):
        self.save_folder = save_folder
        os.makedirs(save_folder, exist_ok=True)
        
        # Load face detector for real-time detection
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
    
    def capture_face(self, auto_capture=True, countdown=3, max_attempts=30):
        """
        Capture face from webcam (NO GUI - Flask compatible)
        
        Args:
            auto_capture: If True, auto-captures when face detected
            countdown: Seconds to wait before capture
            max_attempts: Maximum number of frames to try
            
        Returns:
            str: Path to saved face image, or None if failed
        """
        print("Opening webcam...")
        cap = None
        
        try:
            # Try different camera indices
            for camera_index in [0, 1, -1]:
                cap = cv2.VideoCapture(camera_index)
                if cap.isOpened():
                    print(f"✓ Webcam opened successfully (index: {camera_index})")
                    break
                cap.release()
            
            if not cap.isOpened():
                print("Error: Could not open webcam")
                return None
            
            # Set camera properties for better quality
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            # Warm up camera (discard first few frames)
            print("Warming up camera...")
            for _ in range(5):
                cap.read()
                time.sleep(0.1)
            
            face_detected = False
            frames_with_face = 0
            required_frames = 3  # Need face in 3 consecutive frames
            best_face_frame = None
            best_face_size = 0
            
            print("\n" + "="*50)
            print("WEBCAM FACE CAPTURE (Server Mode)")
            print("="*50)
            print(f"Looking for face... (max {max_attempts} attempts)")
            print("="*50 + "\n")
            
            attempt = 0
            countdown_frames = countdown * 10  # ~10 FPS
            frames_since_detection = 0
            
            while attempt < max_attempts:
                ret, frame = cap.read()
                attempt += 1
                
                if not ret:
                    print(f"Warning: Failed to grab frame (attempt {attempt})")
                    time.sleep(0.1)
                    continue
                
                # Flip frame horizontally (mirror effect)
                frame = cv2.flip(frame, 1)
                
                # Convert to grayscale for face detection
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                # Detect faces
                faces = self.face_cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(100, 100)
                )
                
                if len(faces) > 0:
                    # Get largest face
                    largest_face = max(faces, key=lambda x: x[2] * x[3])
                    x, y, w, h = largest_face
                    face_size = w * h
                    
                    frames_with_face += 1
                    frames_since_detection += 1
                    
                    # Keep track of best face
                    if face_size > best_face_size:
                        best_face_size = face_size
                        best_face_frame = frame.copy()
                    
                    if frames_with_face == 1:
                        print(f"✓ Face detected! (size: {w}x{h})")
                    
                    # Auto-capture after enough consecutive frames
                    if frames_with_face >= required_frames:
                        if frames_since_detection >= countdown_frames:
                            print(f"✓ Capturing best face image...")
                            cap.release()
                            return self._save_image(best_face_frame)
                        elif frames_since_detection % 10 == 0:
                            remaining = (countdown_frames - frames_since_detection) / 10
                            print(f"  Capturing in {int(remaining)}s...")
                
                else:
                    if frames_with_face > 0:
                        print(f"  Face lost after {frames_with_face} frames")
                    frames_with_face = 0
                    frames_since_detection = 0
                
                # Small delay to prevent CPU overload
                time.sleep(0.05)
            
            # If we have any face detected, use the best one
            if best_face_frame is not None:
                print(f"✓ Using best detected face (attempts: {attempt})")
                cap.release()
                return self._save_image(best_face_frame)
            
            print(f"✗ No face detected after {attempt} attempts")
            cap.release()
            return None
            
        except Exception as e:
            print(f"Error during capture: {e}")
            import traceback
            traceback.print_exc()
            if cap is not None:
                cap.release()
            return None
    
    def _save_image(self, image):
        """Save captured image to disk"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"webcam_face_{timestamp}.jpg"
            filepath = os.path.join(self.save_folder, filename)
            
            # Ensure good quality
            cv2.imwrite(filepath, image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            
            print(f"✓ Face image saved: {filepath}")
            return filepath
            
        except Exception as e:
            print(f"Error saving image: {e}")
            return None
    
    def capture_multiple_angles(self, num_captures=3, delay=2):
        """
        Capture multiple face images (for registration)
        
        Args:
            num_captures: Number of images to capture
            delay: Delay between captures in seconds
            
        Returns:
            list: Paths to saved images
        """
        captured_images = []
        
        print(f"\nCapturing {num_captures} face images...")
        print("Please move your head slightly between captures\n")
        
        for i in range(num_captures):
            print(f"Capture {i+1}/{num_captures}...")
            
            face_path = self.capture_face(auto_capture=True, countdown=delay)
            
            if face_path:
                captured_images.append(face_path)
                print(f"✓ Capture {i+1} successful!")
            else:
                print(f"✗ Capture {i+1} failed")
            
            if i < num_captures - 1:
                print(f"Next capture in {delay} seconds...\n")
                time.sleep(delay)
        
        print(f"\n✓ Captured {len(captured_images)}/{num_captures} images")
        return captured_images
    
    def test_camera(self):
        """Test if camera is accessible"""
        print("Testing camera access...")
        
        for camera_index in [0, 1, -1]:
            cap = cv2.VideoCapture(camera_index)
            
            if cap.isOpened():
                ret, frame = cap.read()
                cap.release()
                
                if ret:
                    print(f"✓ Camera {camera_index} is working")
                    return True
                else:
                    print(f"✗ Camera {camera_index} opened but cannot read frames")
            else:
                print(f"✗ Camera {camera_index} cannot be opened")
        
        print("✗ No working camera found")
        return False


# Test function
if __name__ == "__main__":
    print("Testing Webcam Face Capture (Server Mode)...\n")
    
    webcam = WebcamCapture()
    
    # Test camera
    if not webcam.test_camera():
        print("\n✗ Camera test failed!")
        exit(1)
    
    print("\n" + "="*50)
    input("Press ENTER to start face capture...")
    print()
    
    # Capture face
    face_path = webcam.capture_face(auto_capture=True, countdown=3)
    
    if face_path:
        print(f"\n✓ SUCCESS! Face captured and saved to: {face_path}")
    else:
        print("\n✗ FAILED: Could not capture face")