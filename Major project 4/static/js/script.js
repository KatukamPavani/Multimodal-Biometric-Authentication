// static/js/script.js
document.addEventListener('DOMContentLoaded', function() {
    // File preview functionality
    const fileInputs = document.querySelectorAll('input[type="file"]');
    
    fileInputs.forEach(input => {
        input.addEventListener('change', function(e) {
            const files = e.target.files;
            const previewId = e.target.id + '-preview';
            const preview = document.getElementById(previewId);
            
            if (preview && files.length > 0) {
                if (files.length === 1) {
                    preview.textContent = `Selected: ${files[0].name}`;
                } else {
                    preview.textContent = `Selected: ${files.length} files`;
                }
                preview.classList.add('has-file');
            }
        });
    });

    // Authentication form handling
    const authForm = document.getElementById('authForm');
    if (authForm) {
        authForm.addEventListener('submit', handleAuthentication);
    }

    // Add person form handling
    const addPersonForm = document.getElementById('addPersonForm');
    if (addPersonForm) {
        addPersonForm.addEventListener('submit', handleAddPerson);
    }

    // Retrain button handling
    const retrainBtn = document.getElementById('retrainBtn');
    if (retrainBtn) {
        retrainBtn.addEventListener('click', handleRetrain);
    }
});

async function handleAuthentication(e) {
    e.preventDefault();
    
    const form = e.target;
    const formData = new FormData(form);
    const authBtn = document.getElementById('authBtn');
    const loading = document.getElementById('loading');
    const result = document.getElementById('result');
    const resultContent = document.getElementById('result-content');
    
    // Validate that all files are selected
    const requiredFiles = ['face', 'fingerprint', 'iris'];
    let allFilesSelected = true;
    
    for (let fileType of requiredFiles) {
        const fileInput = document.getElementById(fileType);
        if (!fileInput.files.length) {
            showResult('Please select all required files (face, fingerprint, and iris).', 'warning');
            return;
        }
    }
    
    // Show loading state
    authBtn.disabled = true;
    authBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Processing...';
    loading.style.display = 'block';
    result.style.display = 'none';
    
    try {
        const response = await fetch('/authenticate', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (response.ok) {
            if (data.authenticated) {
                showResult(
                    `✅ Authentication Successful!<br>
                    <strong>Person ID:</strong> ${data.person_id}<br>
                    <strong>Confidence:</strong> ${(data.confidence * 100).toFixed(1)}%<br>
                    <strong>Status:</strong> Verified User`,
                    'success'
                );
            } else {
                showResult(
                    `❌ Authentication Failed<br>
                    <strong>Reason:</strong> ${data.message}<br>
                    <strong>Confidence:</strong> ${(data.confidence * 100).toFixed(1)}%<br>
                    <strong>Status:</strong> Access Denied`,
                    'failure'
                );
            }
        } else {
            showResult(`Error: ${data.error}`, 'failure');
        }
    } catch (error) {
        showResult(`Network Error: ${error.message}`, 'failure');
    } finally {
        // Reset button state
        authBtn.disabled = false;
        authBtn.innerHTML = '<i class="fas fa-shield-alt"></i> Authenticate';
        loading.style.display = 'none';
    }
}

async function handleAddPerson(e) {
    e.preventDefault();
    
    const form = e.target;
    const formData = new FormData(form);
    const result = document.getElementById('addPersonResult');
    const resultContent = document.getElementById('addPersonResultContent');
    
    // Show loading
    const submitBtn = form.querySelector('button[type="submit"]');
    submitBtn.disabled = true;
    submitBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Adding Person...';
    
    try {
        const response = await fetch('/add_person', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (response.ok) {
            resultContent.innerHTML = `
                <div class="result success">
                    ✅ ${data.message}<br>
                    <small>You can now retrain the model to include this person.</small>
                </div>
            `;
            form.reset(); // Clear the form
            
            // Reset file previews
            const previews = document.querySelectorAll('.file-preview');
            previews.forEach(preview => {
                preview.textContent = 'No file selected';
                preview.classList.remove('has-file');
            });
        } else {
            resultContent.innerHTML = `
                <div class="result failure">
                    ❌ Error: ${data.error}
                </div>
            `;
        }
        
        result.style.display = 'block';
        
    } catch (error) {
        resultContent.innerHTML = `
            <div class="result failure">
                ❌ Network Error: ${error.message}
            </div>
        `;
        result.style.display = 'block';
    } finally {
        submitBtn.disabled = false;
        submitBtn.innerHTML = '<i class="fas fa-plus"></i> Add Person';
    }
}

async function handleRetrain() {
    const retrainBtn = document.getElementById('retrainBtn');
    const result = document.getElementById('addPersonResult');
    const resultContent = document.getElementById('addPersonResultContent');
    
    // Show loading
    retrainBtn.disabled = true;
    retrainBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Retraining...';
    
    try {
        const response = await fetch('/retrain', {
            method: 'POST'
        });
        
        const data = await response.json();
        
        if (response.ok) {
            resultContent.innerHTML = `
                <div class="result success">
                    ✅ ${data.message}<br>
                    <small>The model has been retrained with the new data.</small>
                </div>
            `;
        } else {
            resultContent.innerHTML = `
                <div class="result failure">
                    ❌ Error: ${data.error}
                </div>
            `;
        }
        
        result.style.display = 'block';
        
    } catch (error) {
        resultContent.innerHTML = `
            <div class="result failure">
                ❌ Network Error: ${error.message}
            </div>
        `;
        result.style.display = 'block';
    } finally {
        retrainBtn.disabled = false;
        retrainBtn.innerHTML = '<i class="fas fa-cog"></i> Retrain Model';
    }
}

function showResult(message, type) {
    const result = document.getElementById('result');
    const resultContent = document.getElementById('result-content');
    
    if (result && resultContent) {
        resultContent.innerHTML = message;
        result.className = `result ${type}`;
        result.style.display = 'block';
        
        // Scroll to result
        result.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
}

// Drag and drop functionality for file inputs
document.addEventListener('DOMContentLoaded', function() {
    const uploadLabels = document.querySelectorAll('.upload-label');
    
    uploadLabels.forEach(label => {
        const input = label.querySelector('input[type="file"]');
        
        label.addEventListener('dragover', function(e) {
            e.preventDefault();
            e.stopPropagation();
            label.style.borderColor = '#667eea';
            label.style.background = 'linear-gradient(145deg, #667eea, #764ba2)';
            label.style.color = 'white';
        });
        
        label.addEventListener('dragleave', function(e) {
            e.preventDefault();
            e.stopPropagation();
            label.style.borderColor = '#d1d5db';
            label.style.background = 'linear-gradient(145deg, #f8f9fa, #e9ecef)';
            label.style.color = '';
        });
        
        label.addEventListener('drop', function(e) {
            e.preventDefault();
            e.stopPropagation();
            
            label.style.borderColor = '#d1d5db';
            label.style.background = 'linear-gradient(145deg, #f8f9fa, #e9ecef)';
            label.style.color = '';
            
            const files = e.dataTransfer.files;
            if (files.length > 0 && input) {
                input.files = files;
                
                // Trigger change event
                const event = new Event('change', { bubbles: true });
                input.dispatchEvent(event);
            }
        });
    });
});

// Form validation
function validateImageFile(file) {
    const validTypes = ['image/jpeg', 'image/jpg', 'image/png'];
    const maxSize = 5 * 1024 * 1024; // 5MB
    
    if (!validTypes.includes(file.type)) {
        return { valid: false, message: 'Please select a valid image file (JPEG, JPG, or PNG)' };
    }
    
    if (file.size > maxSize) {
        return { valid: false, message: 'File size must be less than 5MB' };
    }
    
    return { valid: true };
}

// Enhanced file input change handler with validation
document.addEventListener('change', function(e) {
    if (e.target.type === 'file') {
        const files = Array.from(e.target.files);
        let allValid = true;
        let errorMessage = '';
        
        for (let file of files) {
            const validation = validateImageFile(file);
            if (!validation.valid) {
                allValid = false;
                errorMessage = validation.message;
                break;
            }
        }
        
        if (!allValid) {
            e.target.value = ''; // Clear the input
            alert(errorMessage);
            
            // Clear preview
            const previewId = e.target.id + '-preview';
            const preview = document.getElementById(previewId);
            if (preview) {
                preview.textContent = 'No file selected';
                preview.classList.remove('has-file');
            }
        }
    }
});