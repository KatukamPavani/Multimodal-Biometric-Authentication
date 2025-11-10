# app.py - Flask App with Person Identification Based Authentication
from flask import Flask, render_template, request, jsonify
import os
import sqlite3
from datetime import datetime
import hashlib
from setupp import SimpleImageMatcher
from webcam_capture import WebcamCapture
import base64


app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['DATASET_FOLDER'] = 'dataset'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['DATABASE_PATH'] = 'biometric_system.db'

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['DATASET_FOLDER'], exist_ok=True)

# Global matcher instance
image_matcher = None

def init_database():
    """Initialize the database with required tables"""
    conn = sqlite3.connect(app.config['DATABASE_PATH'])
    cursor = conn.cursor()
    
    # Users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER UNIQUE NOT NULL,
            name TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            active BOOLEAN DEFAULT TRUE
        )
    ''')
    
    # Authentication logs table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS auth_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER,
            authenticated BOOLEAN,
            confidence REAL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            ip_address TEXT,
            method TEXT DEFAULT 'person_identification',
            details TEXT,
            face_person INTEGER,
            fingerprint_person INTEGER,
            iris_person INTEGER,
            FOREIGN KEY (person_id) REFERENCES users (person_id)
        )
    ''')
    
    # Biometric data table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS biometric_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER,
            modality TEXT, -- face, fingerprint, iris
            file_path TEXT,
            file_hash TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (person_id) REFERENCES users (person_id)
        )
    ''')
    
    conn.commit()
    conn.close()

def load_image_matcher():
    """Initialize the advanced image matcher"""
    global image_matcher
    try:
        image_matcher = SimpleImageMatcher(app.config['DATASET_FOLDER'])
        
        # Extract features if database is empty
        stats = image_matcher.feature_db.get_statistics()
        if stats['total_features'] == 0:
            print("\nNo features found in database. Extracting features from dataset...")
            print("(This is a one-time process and may take a few minutes)")
            image_matcher.extract_and_store_features()
        else:
            print(f"\nFeature database loaded: {stats['total_features']} templates for {stats['total_persons']} persons")
        
        print("Advanced biometric authentication system initialized successfully")
        print("System can now recognize the same person with different images!")
        return True
    except Exception as e:
        print(f"Error initializing image matcher: {e}")
        import traceback
        traceback.print_exc()
        return False


def allowed_file(filename):
    """Check if file extension is allowed"""
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def log_authentication(person_id, authenticated, confidence, ip_address, details, face_person=None, fingerprint_person=None, iris_person=None, method='person_identification'):
    """Log authentication attempt to database with detailed person identification info"""
    try:
        conn = sqlite3.connect(app.config['DATABASE_PATH'])
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO auth_logs (person_id, authenticated, confidence, ip_address, method, details, face_person, fingerprint_person, iris_person)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (person_id, authenticated, confidence, ip_address, method, details, face_person, fingerprint_person, iris_person))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Error logging authentication: {e}")
@app.route('/extract_features', methods=['POST'])
def extract_features_route():
    """Re-extract features from dataset"""
    global image_matcher
    
    if image_matcher is None:
        return jsonify({'error': 'Image matcher not initialized'}), 500
    
    try:
        print("\nRe-extracting features from dataset...")
        image_matcher.extract_and_store_features()
        
        stats = image_matcher.feature_db.get_statistics()
        
        return jsonify({
            'message': 'Feature extraction complete',
            'total_features': stats['total_features'],
            'total_persons': stats['total_persons'],
            'modality_counts': stats['modality_counts']
        })
    
    except Exception as e:
        print(f"Feature extraction error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/')
def index():
    """Main page with enhanced validation"""
    html_content = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Authentication - Biometric System</title>
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
    <style>
        /* Enhanced CSS with Dialog Styles */
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
        }

        .navbar {
            background: rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
            padding: 1rem 0;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        }

        .nav-container {
            max-width: 1200px;
            margin: 0 auto;
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0 2rem;
        }

        .nav-title {
            color: white;
            font-size: 1.5rem;
            font-weight: 600;
        }

        .nav-menu {
            display: flex;
            list-style: none;
            gap: 2rem;
        }

        .nav-link {
            color: white;
            text-decoration: none;
            padding: 0.5rem 1rem;
            border-radius: 8px;
            transition: background 0.3s;
        }

        .nav-link:hover {
            background: rgba(255, 255, 255, 0.1);
        }

        .main-content {
            flex: 1;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 2rem;
        }

        .container {
            width: 100%;
            max-width: 800px;
        }

        .auth-card {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(20px);
            border-radius: 20px;
            padding: 3rem;
            box-shadow: 0 20px 40px rgba(0, 0, 0, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.2);
        }

        .card-header {
            text-align: center;
            margin-bottom: 2rem;
        }

        .card-header h2 {
            color: #333;
            font-size: 2rem;
            margin-bottom: 0.5rem;
        }

        .card-header p {
            color: #666;
            font-size: 1.1rem;
        }

        .upload-section {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 2rem;
            margin-bottom: 2rem;
        }

        .upload-group {
            text-align: center;
            position: relative;
        }

        .upload-label {
            display: block;
            background: linear-gradient(135deg, #667eea, #764ba2);
            color: white;
            padding: 2rem 1rem;
            border-radius: 12px;
            cursor: pointer;
            transition: all 0.3s;
            border: 2px solid transparent;
        }

        .upload-label:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(0, 0, 0, 0.1);
        }

        .upload-label i {
            font-size: 2rem;
            margin-bottom: 0.5rem;
            display: block;
        }

        .upload-label span {
            font-size: 1.1rem;
            font-weight: 500;
        }

        input[type="file"] {
            display: none;
        }

        .file-preview {
            margin-top: 0.5rem;
            font-size: 0.9rem;
            color: #666;
            min-height: 1.2rem;
        }

        .auth-btn {
            width: 100%;
            background: linear-gradient(135deg, #667eea, #764ba2);
            color: white;
            border: none;
            padding: 1rem 2rem;
            font-size: 1.2rem;
            border-radius: 12px;
            cursor: pointer;
            transition: all 0.3s;
            font-weight: 600;
        }

        .auth-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(102, 126, 234, 0.4);
        }

        .auth-btn:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }

        .loading {
            text-align: center;
            padding: 2rem;
        }

        .spinner {
            width: 50px;
            height: 50px;
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin: 0 auto 1rem;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        .result {
            margin-top: 2rem;
            padding: 2rem;
            border-radius: 12px;
            text-align: center;
        }

        .result.success {
            background: linear-gradient(135deg, #4CAF50, #45a049);
            color: white;
        }

        .result.error {
            background: linear-gradient(135deg, #f44336, #da190b);
            color: white;
        }

        .footer {
            background: rgba(0, 0, 0, 0.1);
            color: white;
            text-align: center;
            padding: 1rem;
            margin-top: auto;
        }

        /* Dialog/Modal Styles */
        .modal-overlay {
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(0, 0, 0, 0.5);
            display: flex;
            justify-content: center;
            align-items: center;
            z-index: 1000;
            opacity: 0;
            visibility: hidden;
            transition: all 0.3s ease;
        }

        .modal-overlay.show {
            opacity: 1;
            visibility: visible;
        }

        .modal-dialog {
            background: white;
            border-radius: 15px;
            padding: 2rem;
            max-width: 500px;
            width: 90%;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
            transform: translateY(-20px);
            transition: transform 0.3s ease;
        }

        .modal-overlay.show .modal-dialog {
            transform: translateY(0);
        }

        .modal-header {
            display: flex;
            align-items: center;
            margin-bottom: 1rem;
        }

        .modal-header i {
            font-size: 2rem;
            color: #f44336;
            margin-right: 1rem;
        }

        .modal-header h3 {
            color: #333;
            font-size: 1.5rem;
        }

        .modal-body {
            color: #666;
            font-size: 1.1rem;
            line-height: 1.6;
            margin-bottom: 2rem;
        }

        .modal-footer {
            display: flex;
            gap: 1rem;
            justify-content: flex-end;
        }

        .modal-btn {
            padding: 0.75rem 1.5rem;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-size: 1rem;
            font-weight: 500;
            transition: all 0.3s;
        }

        .modal-btn.primary {
            background: linear-gradient(135deg, #667eea, #764ba2);
            color: white;
        }

        .modal-btn.primary:hover {
            transform: translateY(-1px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.3);
        }

        .upload-group.missing .upload-label {
            border: 2px solid #f44336;
            animation: shake 0.5s ease-in-out;
        }

        @keyframes shake {
            0%, 100% { transform: translateX(0); }
            25% { transform: translateX(-5px); }
            75% { transform: translateX(5px); }
        }

        .upload-group.completed .upload-label {
            border: 2px solid #4CAF50;
            background: linear-gradient(135deg, #4CAF50, #45a049);
        }

        .upload-group.completed .upload-label::after {
            content: 'âœ“';
            position: absolute;
            top: 10px;
            right: 10px;
            background: white;
            color: #4CAF50;
            border-radius: 50%;
            width: 25px;
            height: 25px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: bold;
        }

        #missingFiles {
            margin-top: 1rem;
            padding: 1rem;
            background: #ffebee;
            border-radius: 8px;
            border-left: 4px solid #f44336;
        }
    </style>
</head>
<body>
    <nav class="navbar">
        <div class="nav-container">
            <h1 class="nav-title">
                <i class="fas fa-shield-alt"></i>
                Biometric Auth System
            </h1>
            <ul class="nav-menu">
                <li><a href="/" class="nav-link">
                    <i class="fas fa-home"></i> Home
                </a></li>
                <li><a href="/add_person" class="nav-link">
                    <i class="fas fa-user-plus"></i> Add Person
                </a></li>
            </ul>
        </div>
    </nav>

    <main class="main-content">
        <div class="container">
            <div class="auth-card">
                <div class="card-header">
                    <h2><i class="fas fa-fingerprint"></i> Biometric Authentication</h2>
                    <p>Upload your face, fingerprint, and iris images for authentication</p>
                </div>
                
                <form id="authForm" class="auth-form" enctype="multipart/form-data">
                    <div class="upload-section">
                        <!-- Add this to your index.html inside the face upload section -->

                        <div class="upload-group" id="face-group">
                            <label for="face" class="upload-label">
                                <i class="fas fa-user"></i>
                                <span>Face Image</span>
                            </label>
                            <input type="file" id="face" name="face" accept="image/*">
                            <div class="file-preview" id="face-preview">No file selected</div>
                            
                            <!-- NEW: Webcam Capture Button -->
                            <button type="button" class="webcam-btn" id="webcamCaptureBtn">
                                <i class="fas fa-camera"></i>
                                Use Webcam
                            </button>
                        </div>

                        <style>
                        /* Add this CSS */
                        .webcam-btn {
                            margin-top: 0.5rem;
                            padding: 0.5rem 1rem;
                            background: linear-gradient(135deg, #4CAF50, #45a049);
                            color: white;
                            border: none;
                            border-radius: 8px;
                            cursor: pointer;
                            font-size: 0.9rem;
                            transition: all 0.3s;
                            width: 100%;
                        }

                        .webcam-btn:hover {
                            transform: translateY(-2px);
                            box-shadow: 0 5px 15px rgba(76, 175, 80, 0.3);
                        }

                        .webcam-btn i {
                            margin-right: 0.5rem;
                        }

                        .webcam-preview {
                            margin-top: 1rem;
                            text-align: center;
                        }

                        .webcam-preview img {
                            max-width: 100%;
                            border-radius: 8px;
                            border: 2px solid #4CAF50;
                        }
                        </style>

                        <script>
                        // Add this JavaScript
                        document.addEventListener('DOMContentLoaded', function() {
                            const webcamBtn = document.getElementById('webcamCaptureBtn');
                            const faceGroup = document.getElementById('face-group');
                            const facePreview = document.getElementById('face-preview');
                            
                            let capturedFacePath = null;
                            
                            webcamBtn.addEventListener('click', async function() {
                                // Disable button during capture
                                webcamBtn.disabled = true;
                                webcamBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Opening Webcam...';
                                
                                try {
                                    const response = await fetch('/capture_webcam_face', {
                                        method: 'POST'
                                    });
                                    
                                    const data = await response.json();
                                    
                                    if (data.success) {
                                        // Store the captured face path
                                        capturedFacePath = data.face_path;
                                        
                                        // Show preview
                                        facePreview.innerHTML = `
                                            <div class="webcam-preview">
                                                <img src="${data.face_preview}" alt="Captured Face">
                                                <p style="color: #4CAF50; margin-top: 0.5rem;">
                                                    <i class="fas fa-check-circle"></i> Face captured!
                                                </p>
                                            </div>
                                        `;
                                        
                                        // Mark as completed
                                        faceGroup.classList.add('completed');
                                        faceGroup.classList.remove('missing');
                                        
                                        // Update button
                                        webcamBtn.innerHTML = '<i class="fas fa-redo"></i> Recapture';
                                        
                                    } else {
                                        alert('Failed to capture face: ' + data.message);
                                        webcamBtn.innerHTML = '<i class="fas fa-camera"></i> Use Webcam';
                                    }
                                    
                                } catch (error) {
                                    console.error('Webcam capture error:', error);
                                    alert('Error capturing from webcam. Please try again.');
                                    webcamBtn.innerHTML = '<i class="fas fa-camera"></i> Use Webcam';
                                } finally {
                                    webcamBtn.disabled = false;
                                }
                            });
                            
                            // Modified form submission to handle webcam capture
                            const originalSubmit = authForm.onsubmit;
                            authForm.addEventListener('submit', function(e) {
                                e.preventDefault();
                                
                                // Check if webcam was used for face
                                if (capturedFacePath) {
                                    // Use special webcam authentication endpoint
                                    authenticateWithWebcam();
                                } else {
                                    // Use normal authentication
                                    submitAuthentication();
                                }
                            });
                            
                            async function authenticateWithWebcam() {
                                const formData = new FormData();
                                const authBtn = document.getElementById('authBtn');
                                const loading = document.getElementById('loading');
                                const result = document.getElementById('result');
                                
                                // Add fingerprint and iris
                                const fingerprintFile = document.getElementById('fingerprint').files[0];
                                const irisFile = document.getElementById('iris').files[0];
                                
                                if (!fingerprintFile || !irisFile) {
                                    alert('Please upload fingerprint and iris images!');
                                    return;
                                }
                                
                                formData.append('fingerprint', fingerprintFile);
                                formData.append('iris', irisFile);
                                
                                // Show loading
                                authBtn.disabled = true;
                                authBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Authenticating...';
                                loading.style.display = 'block';
                                result.style.display = 'none';
                                
                                try {
                                    const response = await fetch('/authenticate_with_webcam', {
                                        method: 'POST',
                                        body: formData
                                    });
                                    
                                    const data = await response.json();
                                    
                                    loading.style.display = 'none';
                                    authBtn.disabled = false;
                                    authBtn.innerHTML = '<i class="fas fa-shield-alt"></i> Authenticate';
                                    
                                    const resultContent = document.getElementById('result-content');
                                    result.style.display = 'block';
                                    
                                    if (data.authenticated) {
                                        result.className = 'result success';
                                        resultContent.innerHTML = `
                                            <i class="fas fa-check-circle" style="font-size: 3rem; margin-bottom: 1rem;"></i>
                                            <h3>${data.message}</h3>
                                            <p><strong>Person ID:</strong> ${data.person_id}</p>
                                            <p><strong>User:</strong> ${data.user_name}</p>
                                            <p><strong>Confidence:</strong> ${(data.confidence * 100).toFixed(1)}%</p>
                                            <p><strong>Method:</strong> ${data.method}</p>
                                            <p style="color: #2e7d32; margin-top: 1rem;">
                                                <i class="fas fa-camera"></i> Face captured via webcam
                                            </p>
                                        `;
                                    } else {
                                        result.className = 'result error';
                                        resultContent.innerHTML = `
                                            <i class="fas fa-times-circle" style="font-size: 3rem; margin-bottom: 1rem;"></i>
                                            <h3>${data.message}</h3>
                                            <p><strong>Details:</strong> ${data.details.explanation}</p>
                                        `;
                                    }
                                    
                                } catch (error) {
                                    console.error('Authentication error:', error);
                                    loading.style.display = 'none';
                                    authBtn.disabled = false;
                                    authBtn.innerHTML = '<i class="fas fa-shield-alt"></i> Authenticate';
                                    result.style.display = 'block';
                                    result.className = 'result error';
                                    
                                    document.getElementById('result-content').innerHTML = `
                                        <i class="fas fa-exclamation-triangle" style="font-size: 3rem; margin-bottom: 1rem;"></i>
                                        <h3>Authentication Error</h3>
                                        <p>An error occurred. Please try again.</p>
                                    `;
                                }
                            }
                        });
                        </script>
                        
                        <div class="upload-group" id="fingerprint-group">
                            <label for="fingerprint" class="upload-label">
                                <i class="fas fa-fingerprint"></i>
                                <span>Fingerprint</span>
                            </label>
                            <input type="file" id="fingerprint" name="fingerprint" accept="image/*">
                            <div class="file-preview" id="fingerprint-preview">No file selected</div>
                        </div>
                        
                        <div class="upload-group" id="iris-group">
                            <label for="iris" class="upload-label">
                                <i class="fas fa-eye"></i>
                                <span>Iris Image</span>
                            </label>
                            <input type="file" id="iris" name="iris" accept="image/*">
                            <div class="file-preview" id="iris-preview">No file selected</div>
                        </div>
                    </div>
                    
                    <button type="submit" class="auth-btn" id="authBtn">
                        <i class="fas fa-shield-alt"></i>
                        Authenticate
                    </button>
                </form>
                
                <div id="loading" class="loading" style="display: none;">
                    <div class="spinner"></div>
                    <p>Processing authentication...</p>
                </div>
                
                <div id="result" class="result" style="display: none;">
                    <div id="result-content"></div>
                </div>
            </div>
        </div>
    </main>

    <!-- Validation Modal -->
    <div id="validationModal" class="modal-overlay">
        <div class="modal-dialog">
            <div class="modal-header">
                <i class="fas fa-exclamation-triangle"></i>
                <h3>Missing Biometric Files</h3>
            </div>
            <div class="modal-body">
                <p>All three biometric files (Face, Fingerprint, and Iris) are required for authentication.</p>
                <p>Please upload the missing files to proceed.</p>
                <div id="missingFiles"></div>
            </div>
            <div class="modal-footer">
                <button class="modal-btn primary" onclick="closeValidationModal()">
                    <i class="fas fa-check"></i> Understood
                </button>
            </div>
        </div>
    </div>

    <footer class="footer">
        <p>&copy; 2025 Biometric Authentication System. All rights reserved.</p>
    </footer>

    <script>

        document.addEventListener('DOMContentLoaded', function() {
            const authForm = document.getElementById('authForm');
            const fileInputs = {
                fingerprint: document.getElementById('fingerprint'),
                iris: document.getElementById('iris')
            };
            
            const filePreviews = {
                fingerprint: document.getElementById('fingerprint-preview'),
                iris: document.getElementById('iris-preview')
            };

            const uploadGroups = {
                fingerprint: document.getElementById('fingerprint-group'),
                iris: document.getElementById('iris-group')
            };

            // Track if webcam was used for face
            let webcamFaceUsed = false;
            let capturedFacePath = null;

            // File change handlers (only for fingerprint and iris)
            Object.keys(fileInputs).forEach(type => {
                fileInputs[type].addEventListener('change', function(e) {
                    if (e.target.files && e.target.files[0]) {
                        const fileName = e.target.files[0].name;
                        filePreviews[type].textContent = fileName;
                        uploadGroups[type].classList.add('completed');
                        uploadGroups[type].classList.remove('missing');
                    } else {
                        filePreviews[type].textContent = 'No file selected';
                        uploadGroups[type].classList.remove('completed');
                    }
                });
            });

            // Webcam capture button handler
            const webcamBtn = document.getElementById('webcamCaptureBtn');
            const faceGroup = document.getElementById('face-group');
            const facePreview = document.getElementById('face-preview');
            
            webcamBtn.addEventListener('click', async function() {
                // Disable button during capture
                webcamBtn.disabled = true;
                webcamBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Opening Webcam...';
                
                try {
                    const response = await fetch('/capture_webcam_face', {
                        method: 'POST'
                    });
                    
                    const data = await response.json();
                    
                    if (data.success) {
                        // Store the captured face path
                        capturedFacePath = data.face_path;
                        webcamFaceUsed = true;
                        
                        // Show preview
                        facePreview.innerHTML = `
                            <div class="webcam-preview">
                                <img src="${data.face_preview}" alt="Captured Face">
                                <p style="color: #4CAF50; margin-top: 0.5rem;">
                                    <i class="fas fa-check-circle"></i> Face captured!
                                </p>
                            </div>
                        `;
                        
                        // Mark as completed
                        faceGroup.classList.add('completed');
                        faceGroup.classList.remove('missing');
                        
                        // Update button
                        webcamBtn.innerHTML = '<i class="fas fa-redo"></i> Recapture';
                        
                    } else {
                        alert('Failed to capture face: ' + data.message);
                        webcamBtn.innerHTML = '<i class="fas fa-camera"></i> Use Webcam';
                    }
                    
                } catch (error) {
                    console.error('Webcam capture error:', error);
                    alert('Error capturing from webcam. Please try again.');
                    webcamBtn.innerHTML = '<i class="fas fa-camera"></i> Use Webcam';
                } finally {
                    webcamBtn.disabled = false;
                }
            });

            // Form validation and submission
            authForm.addEventListener('submit', function(e) {
                e.preventDefault();
                
                // Check which files are missing
                const missingFiles = [];
                
                // Check face: either webcam used or file uploaded
                if (!webcamFaceUsed) {
                    missingFiles.push('Face');
                    faceGroup.classList.add('missing');
                } else {
                    faceGroup.classList.remove('missing');
                }
                
                // Check fingerprint
                if (!fileInputs.fingerprint.files || !fileInputs.fingerprint.files[0]) {
                    missingFiles.push('Fingerprint');
                    uploadGroups.fingerprint.classList.add('missing');
                } else {
                    uploadGroups.fingerprint.classList.remove('missing');
                }
                
                // Check iris
                if (!fileInputs.iris.files || !fileInputs.iris.files[0]) {
                    missingFiles.push('Iris');
                    uploadGroups.iris.classList.add('missing');
                } else {
                    uploadGroups.iris.classList.remove('missing');
                }

                // If files are missing, show validation modal
                if (missingFiles.length > 0) {
                    showValidationModal(missingFiles);
                    return;
                }

                // All files present - proceed with authentication using webcam face
                authenticateWithWebcam();
            });

            function showValidationModal(missingFiles) {
                const modal = document.getElementById('validationModal');
                const missingFilesDiv = document.getElementById('missingFiles');
                
                missingFilesDiv.innerHTML = '<strong>Missing files:</strong> ' + missingFiles.join(', ');
                modal.classList.add('show');
                
                // Close modal when clicking outside
                modal.addEventListener('click', function(e) {
                    if (e.target === modal) {
                        closeValidationModal();
                    }
                });
            }

            async function authenticateWithWebcam() {
                const formData = new FormData();
                const authBtn = document.getElementById('authBtn');
                const loading = document.getElementById('loading');
                const result = document.getElementById('result');
                
                // Add fingerprint and iris files
                const fingerprintFile = fileInputs.fingerprint.files[0];
                const irisFile = fileInputs.iris.files[0];
                
                formData.append('fingerprint', fingerprintFile);
                formData.append('iris', irisFile);
                formData.append('webcam_face_path', capturedFacePath); // Send captured face path
                
                // Show loading
                authBtn.disabled = true;
                authBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Authenticating...';
                loading.style.display = 'block';
                result.style.display = 'none';
                
                try {
                    const response = await fetch('/authenticate_with_webcam', {
                        method: 'POST',
                        body: formData
                    });
                    
                    const data = await response.json();
                    
                    loading.style.display = 'none';
                    authBtn.disabled = false;
                    authBtn.innerHTML = '<i class="fas fa-shield-alt"></i> Authenticate';
                    
                    const resultContent = document.getElementById('result-content');
                    result.style.display = 'block';
                    
                    if (data.authenticated) {
                        result.className = 'result success';
                        resultContent.innerHTML = `
                            <i class="fas fa-check-circle" style="font-size: 3rem; margin-bottom: 1rem;"></i>
                            <h3>${data.message}</h3>
                            <p><strong>Person ID:</strong> ${data.person_id}</p>
                            <p><strong>User:</strong> ${data.user_name}</p>
                            <p><strong>Confidence:</strong> ${(data.confidence * 100).toFixed(1)}%</p>
                            <p><strong>Method:</strong> ${data.method}</p>
                            <p style="color: #2e7d32; margin-top: 1rem;">
                                <i class="fas fa-camera"></i> Face captured via webcam
                            </p>
                        `;
                    } else {
                        result.className = 'result error';
                        resultContent.innerHTML = `
                            <i class="fas fa-times-circle" style="font-size: 3rem; margin-bottom: 1rem;"></i>
                            <h3>${data.message}</h3>
                            <p><strong>Details:</strong> ${data.details.explanation}</p>
                        `;
                    }
                    
                } catch (error) {
                    console.error('Authentication error:', error);
                    loading.style.display = 'none';
                    authBtn.disabled = false;
                    authBtn.innerHTML = '<i class="fas fa-shield-alt"></i> Authenticate';
                    result.style.display = 'block';
                    result.className = 'result error';
                    
                    document.getElementById('result-content').innerHTML = `
                        <i class="fas fa-exclamation-triangle" style="font-size: 3rem; margin-bottom: 1rem;"></i>
                        <h3>Authentication Error</h3>
                        <p>An error occurred. Please try again.</p>
                    `;
                }
            }
        });

        function closeValidationModal() {
            const modal = document.getElementById('validationModal');
            modal.classList.remove('show');
        }

        // Close modal with Escape key
        document.addEventListener('keydown', function(e) {
            if (e.key === 'Escape') {
                closeValidationModal();
            }
        });
    </script>
</body>
</html>
    '''
    return html_content

@app.route('/authenticate', methods=['POST'])
def authenticate():
    """Handle authentication request using person identification"""
    global image_matcher
    
    if image_matcher is None:
        return jsonify({'error': 'Image matcher not initialized.'}), 500
    
    try:
        # Check if all required files are uploaded
        required_files = ['face', 'fingerprint', 'iris']
        uploaded_files = {}
        
        for file_type in required_files:
            if file_type not in request.files:
                return jsonify({'error': f'No {file_type} file uploaded'}), 400
            
            file = request.files[file_type]
            if file.filename == '':
                return jsonify({'error': f'No {file_type} file selected'}), 400
            
            if not allowed_file(file.filename):
                return jsonify({'error': f'Invalid file type for {file_type}'}), 400
            
            # Save uploaded file with unique name
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{file_type}_{timestamp}_{file.filename}"
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            uploaded_files[file_type] = file_path
        
        print(f"Files uploaded successfully: {list(uploaded_files.keys())}")
        
        # Use person identification-based authentication
        result = image_matcher.strict_authenticate(
            uploaded_files['face'],
            uploaded_files['fingerprint'], 
            uploaded_files['iris']
        )
        
        authenticated = result['authenticated']
        person_id = result['person_id']
        confidence = result['confidence']
        details = result['details']
        
        # Get individual person identifications for logging
        face_person, _, _ = image_matcher.identify_person_for_biometric(uploaded_files['face'], 'face')
        fingerprint_person, _, _ = image_matcher.identify_person_for_biometric(uploaded_files['fingerprint'], 'fingerprint')
        iris_person, _, _ = image_matcher.identify_person_for_biometric(uploaded_files['iris'], 'iris')
        
        print(f"Authentication result: {authenticated}")
        print(f"Identified persons - Face: {face_person}, Fingerprint: {fingerprint_person}, Iris: {iris_person}")
        
        # Log authentication attempt with detailed info
        log_authentication(person_id if authenticated else None, 
                         authenticated, float(confidence), request.remote_addr, details,
                         face_person, fingerprint_person, iris_person)
        
        # Clean up uploaded files
        for file_path in uploaded_files.values():
            if os.path.exists(file_path):
                os.remove(file_path)
        
        # Get user info if authenticated
        user_info = None
        if authenticated and person_id:
            conn = sqlite3.connect(app.config['DATABASE_PATH'])
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM users WHERE person_id = ? AND active = TRUE", 
                         (person_id,))
            result_db = cursor.fetchone()
            user_info = result_db[0] if result_db else f"Person {person_id}"
            conn.close()
        
        # Create detailed response message
        if authenticated:
            message = f"AUTHENTICATION SUCCESSFUL! Welcome {user_info}!"
            status = "SUCCESS"
        else:
            if face_person != fingerprint_person or face_person != iris_person or fingerprint_person != iris_person:
                message = "AUTHENTICATION FAILED: Mixed biometrics from different people detected."
                status = "MIXED_BIOMETRICS"
            else:
                message = "AUTHENTICATION FAILED: Biometrics could not be identified or don't match any registered person."
                status = "NO_MATCH"
        
        return jsonify({
            'authenticated': authenticated,
            'person_id': person_id if authenticated else None,
            'user_name': user_info if authenticated else None,
            'confidence': float(confidence),
            'method': 'Person Identification Based Authentication',
            'message': message,
            'status': status,
            'details': {
                'face_identified_as': face_person,
                'fingerprint_identified_as': fingerprint_person,
                'iris_identified_as': iris_person,
                'explanation': details
            }
        })
    
    except Exception as e:
        print(f"Authentication error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Authentication error: {str(e)}'}), 500

@app.route('/add_person', methods=['GET', 'POST'])
def add_person():
    """Add new person to the system"""
    if request.method == 'GET':
        return render_template('add_person.html')
    
    try:
        person_id = request.form.get('person_id')
        name = request.form.get('name', f'Person {person_id}')
        
        if not person_id:
            return jsonify({'error': 'Person ID is required'}), 400
        
        person_id = int(person_id)
        
        # Check if person already exists
        conn = sqlite3.connect(app.config['DATABASE_PATH'])
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM users WHERE person_id = ?", (person_id,))
        if cursor.fetchone():
            conn.close()
            return jsonify({'error': f'Person {person_id} already exists'}), 400
        
        # Create directory structure
        person_dir = os.path.join(app.config['DATASET_FOLDER'], f'person_{person_id}')
        os.makedirs(person_dir, exist_ok=True)
        
        for modality in ['face', 'fingerprint', 'iris']:
            os.makedirs(os.path.join(person_dir, modality), exist_ok=True)
        
        # Save uploaded files
        required_files = ['face', 'fingerprint', 'iris']
        saved_files = []
        
        for file_type in required_files:
            if file_type in request.files:
                files = request.files.getlist(file_type)
                if not files or not files[0].filename:
                    return jsonify({'error': f'{file_type.capitalize()} images are required'}), 400
                
                for i, file in enumerate(files):
                    if file and allowed_file(file.filename):
                        # Generate unique filename
                        file_hash = hashlib.md5(file.read()).hexdigest()[:8]
                        file.seek(0)  # Reset file pointer
                        
                        filename = f"{file_type}_{i+1}_{file_hash}.{file.filename.split('.')[-1]}"
                        file_path = os.path.join(person_dir, file_type, filename)
                        file.save(file_path)
                        
                        # Store file info in database
                        cursor.execute('''
                            INSERT INTO biometric_data (person_id, modality, file_path, file_hash)
                            VALUES (?, ?, ?, ?)
                        ''', (person_id, file_type, file_path, file_hash))
                        
                        saved_files.append(file_path)
        if image_matcher:
            print(f"\nExtracting features for Person {person_id}...")
            try:
                # Extract features for each modality
                for modality in ['face', 'fingerprint', 'iris']:
                    modality_path = os.path.join(person_dir, modality)
                    if os.path.exists(modality_path):
                        image_files = [f for f in os.listdir(modality_path) 
                                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                        
                        for img_file in image_files:
                            img_path = os.path.join(modality_path, img_file)
                            
                            # Extract features
                            if modality == 'face':
                                features = image_matcher.face_recognizer.extract_face_features(img_path)
                            elif modality == 'fingerprint':
                                features = image_matcher.fingerprint_recognizer.extract_fingerprint_features(img_path)
                            elif modality == 'iris':
                                features = image_matcher.iris_recognizer.extract_iris_features(img_path)
                            
                            if features is not None:
                                image_matcher.feature_db.store_features(person_id, modality, features, img_path)
                
                print(f"✓ Features extracted and stored for Person {person_id}")
            
            except Exception as e:
                print(f"Warning: Could not extract features: {e}")

    
                            
                            
                    
        # Add user to database
        cursor.execute('''
            INSERT INTO users (person_id, name)
            VALUES (?, ?)
        ''', (person_id, name))
        
        conn.commit()
        conn.close()
        
        return jsonify({
            'message': f'Person {person_id} ({name}) added successfully with {len(saved_files)} images',
            'files_saved': len(saved_files),
            'features_extracted': True,
            'note': 'Advanced biometric recognition enabled - system can now recognize this person with different images'
        })
    
    except Exception as e:
        print(f"Add person error: {str(e)}")
        return jsonify({'error': f'Add person error: {str(e)}'}), 500

@app.route('/test_identification', methods=['POST'])
def test_identification():
    """Test endpoint to check person identification for each biometric"""
    global image_matcher
    
    if image_matcher is None:
        return jsonify({'error': 'Image matcher not initialized.'}), 500
    
    try:
        # Get uploaded files
        required_files = ['face', 'fingerprint', 'iris']
        uploaded_files = {}
        
        for file_type in required_files:
            if file_type not in request.files:
                return jsonify({'error': f'No {file_type} file uploaded'}), 400
            
            file = request.files[file_type]
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"test_{file_type}_{timestamp}_{file.filename}"
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            uploaded_files[file_type] = file_path
        
        # Identify person for each biometric
        identification_results = {}
        
        for biometric_type, file_path in uploaded_files.items():
            person_id, confidence, match_file = image_matcher.identify_person_for_biometric(file_path, biometric_type)
            
            # Get user name if person identified
            user_name = None
            if person_id:
                conn = sqlite3.connect(app.config['DATABASE_PATH'])
                cursor = conn.cursor()
                cursor.execute("SELECT name FROM users WHERE person_id = ?", (person_id,))
                result = cursor.fetchone()
                user_name = result[0] if result else f"Person {person_id}"
                conn.close()
            
            identification_results[biometric_type] = {
                'identified_person': person_id,
                'user_name': user_name,
                'confidence': round(confidence, 3),
                'threshold': image_matcher.similarity_threshold,
                'status': 'IDENTIFIED' if person_id else 'NOT_IDENTIFIED',
                'match_file': os.path.basename(match_file) if match_file else None
            }
        
        # Check if all belong to same person
        identified_persons = [result['identified_person'] for result in identification_results.values() if result['identified_person']]
        same_person = len(set(identified_persons)) == 1 and len(identified_persons) == 3
        
        # Clean up uploaded files
        for file_path in uploaded_files.values():
            if os.path.exists(file_path):
                os.remove(file_path)
        
        return jsonify({
            'identification_results': identification_results,
            'same_person_check': {
                'all_same_person': same_person,
                'would_authenticate': same_person,
                'identified_persons': identified_persons,
                'unique_persons': list(set(identified_persons)) if identified_persons else []
            },
            'authentication_rule': 'ALL three biometrics must belong to the SAME person',
            'threshold_used': image_matcher.similarity_threshold
        })
        
    except Exception as e:
        print(f"Test identification error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/stats')
def get_stats():
    """Get system statistics including feature database info"""
    try:
        conn = sqlite3.connect(app.config['DATABASE_PATH'])
        cursor = conn.cursor()
        
        # Get user count
        cursor.execute("SELECT COUNT(*) FROM users WHERE active = TRUE")
        user_count = cursor.fetchone()[0]
        
        # Get recent authentication attempts
        cursor.execute("""
            SELECT COUNT(*) as total,
                   SUM(CASE WHEN authenticated = 1 THEN 1 ELSE 0 END) as successful
            FROM auth_logs 
            WHERE timestamp >= datetime('now', '-24 hours')
        """)
        auth_stats = cursor.fetchone()
        
        # Get mixed biometrics attempts
        cursor.execute("""
            SELECT COUNT(*) as mixed_attempts
            FROM auth_logs 
            WHERE timestamp >= datetime('now', '-24 hours')
            AND authenticated = 0
            AND (face_person != fingerprint_person OR face_person != iris_person OR fingerprint_person != iris_person)
            AND face_person IS NOT NULL AND fingerprint_person IS NOT NULL AND iris_person IS NOT NULL
        """)
        mixed_stats = cursor.fetchone()
        
        conn.close()
        
        # Get feature database statistics
        feature_stats = {}
        if image_matcher:
            feature_stats = image_matcher.feature_db.get_statistics()
        
        return jsonify({
            'total_users': user_count,
            'auth_attempts_24h': auth_stats[0],
            'successful_auths_24h': auth_stats[1],
            'mixed_biometric_attempts_24h': mixed_stats[0],
            'success_rate': (auth_stats[1] / auth_stats[0] * 100) if auth_stats[0] > 0 else 0,
            'matching_method': 'Advanced Feature-Based Biometric Recognition',
            'recognition_technology': {
                'face': 'Deep Feature Extraction (LBP + HOG + Gabor + Eigenface)',
                'fingerprint': 'Minutiae-based Pattern Recognition',
                'iris': 'Texture Analysis with Circular Patterns'
            },
            'feature_database': feature_stats,
            'can_recognize_different_images': True,
            'note': 'System uses advanced biometric recognition - can identify same person with different images'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500
@app.route('/capture_webcam_face', methods=['POST'])
def capture_webcam_face():
    """Capture face from webcam for authentication"""
    try:
        webcam = WebcamCapture(app.config['UPLOAD_FOLDER'])
        
        # Capture face
        face_path = webcam.capture_face(auto_capture=True, countdown=3)
        
        if face_path:
            # Read the image and convert to base64 for preview
            with open(face_path, 'rb') as f:
                img_data = f.read()
                img_base64 = base64.b64encode(img_data).decode('utf-8')
            
            return jsonify({
                'success': True,
                'message': 'Face captured successfully!',
                'face_path': face_path,
                'face_preview': f'data:image/jpeg;base64,{img_base64}'
            })
        else:
            return jsonify({
                'success': False,
                'message': 'Failed to capture face. Please try again.'
            }), 400
    
    except Exception as e:
        print(f"Webcam capture error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': f'Error: {str(e)}'
        }), 500


@app.route('/authenticate_with_webcam', methods=['POST'])
def authenticate_with_webcam():
    """
    Authenticate using webcam for face + uploaded fingerprint and iris
    """
    global image_matcher
    
    if image_matcher is None:
        return jsonify({'error': 'Image matcher not initialized'}), 500
    
    try:
        # Check for fingerprint and iris uploads
        if 'fingerprint' not in request.files or 'iris' not in request.files:
            return jsonify({'error': 'Fingerprint and iris images required'}), 400
        
        # Capture face from webcam
        webcam = WebcamCapture(app.config['UPLOAD_FOLDER'])
        face_path = webcam.capture_face(auto_capture=True, countdown=3)
        
        if not face_path:
            return jsonify({'error': 'Failed to capture face from webcam'}), 400
        
        # Save fingerprint and iris
        uploaded_files = {'face': face_path}
        
        for file_type in ['fingerprint', 'iris']:
            file = request.files[file_type]
            if file.filename == '':
                return jsonify({'error': f'No {file_type} file selected'}), 400
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{file_type}_{timestamp}_{file.filename}"
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            uploaded_files[file_type] = file_path
        
        # Authenticate
        result = image_matcher.strict_authenticate(
            uploaded_files['face'],
            uploaded_files['fingerprint'],
            uploaded_files['iris']
        )
        
        authenticated = result['authenticated']
        person_id = result['person_id']
        confidence = result['confidence']
        
        # Get individual identifications
        face_person, _, _ = image_matcher.identify_person_for_biometric(uploaded_files['face'], 'face')
        fingerprint_person, _, _ = image_matcher.identify_person_for_biometric(uploaded_files['fingerprint'], 'fingerprint')
        iris_person, _, _ = image_matcher.identify_person_for_biometric(uploaded_files['iris'], 'iris')
        
        # Log authentication
        log_authentication(
            person_id if authenticated else None,
            authenticated,
            float(confidence),
            request.remote_addr,
            result['details'],
            face_person,
            fingerprint_person,
            iris_person,
            method='webcam_face_authentication'
        )
        
        # Clean up files
        for file_path in uploaded_files.values():
            if os.path.exists(file_path):
                os.remove(file_path)
        
        # Get user info
        user_info = None
        if authenticated and person_id:
            conn = sqlite3.connect(app.config['DATABASE_PATH'])
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM users WHERE person_id = ? AND active = TRUE", (person_id,))
            result_db = cursor.fetchone()
            user_info = result_db[0] if result_db else f"Person {person_id}"
            conn.close()
        
        return jsonify({
            'authenticated': authenticated,
            'person_id': person_id if authenticated else None,
            'user_name': user_info if authenticated else None,
            'confidence': float(confidence),
            'method': 'Webcam Face + Biometric Authentication',
            'message': f"AUTHENTICATION {'SUCCESS' if authenticated else 'FAILED'}!",
            'details': {
                'face_identified_as': face_person,
                'fingerprint_identified_as': fingerprint_person,
                'iris_identified_as': iris_person,
                'explanation': result['details']
            }
        })
    
    except Exception as e:
        print(f"Webcam authentication error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Initialize database
    init_database()
    print("Database initialized successfully")
    
    # Initialize image matcher
    if load_image_matcher():
        print("Person identification-based authentication system ready")
        print("Authentication requires ALL three biometrics to belong to the SAME person")
        print("Mixed biometrics from different people will be REJECTED")
    else:
        print("Warning: Could not initialize image matcher")
    
    app.run(debug=True, host='0.0.0.0', port=5002)