#!/usr/bin/env python3
"""
dashboard_app.py - Flask backend serving the Plant Disease Detection Domain Adaptation dashboard.
"""

import os
import sys
import io
import base64
import sqlite3
from functools import wraps
import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image
from flask import Flask, request, jsonify, render_template, redirect, url_for, session, flash, g
from werkzeug.security import generate_password_hash, check_password_hash

# Setup paths to import from src
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = SCRIPT_DIR
sys.path.append(PROJECT_DIR)

from src.train import initialize_model
from src.experiments import HybridTransformerModel
from src.gradcam import GradCAM
from src.preprocessing import get_transforms

app = Flask(__name__, template_folder=os.path.join(SCRIPT_DIR, "templates"))
app.secret_key = 'super-secret-key-for-plant-disease-dashboard' # Enable sessions

DATABASE = os.path.join(SCRIPT_DIR, 'users.db')

def get_db():
    db = getattr(g, '_database', None)
    if db is None:
        db = g._database = sqlite3.connect(DATABASE)
        db.row_factory = sqlite3.Row
        # Robust schema initialization on every new connection
        cursor = db.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                password TEXT NOT NULL
            )
        ''')
        db.commit()
    return db

@app.teardown_appcontext
def close_connection(exception):
    db = getattr(g, '_database', None)
    if db is not None:
        db.close()

def init_db():
    with app.app_context():
        db = get_db()
        # Already initialized in get_db
        pass

# Initialize the user database
init_db()

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'username' not in session:
            if request.path.startswith('/api/'):
                return jsonify({'error': 'Unauthorized'}), 401
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

CLASS_NAMES = [
    'Corn_Common_Rust',
    'Corn_Leaf_Blight',
    'Potato_Early_Blight',
    'Potato_Late_Blight',
    'Tomato_Early_Blight',
    'Tomato_Healthy',
    'Tomato_Late_Blight',
    'Tomato_Septoria_Spot'
]

# Model definitions and paths
MODEL_METADATA = {
    'baseline': {
        'name': 'Baseline Model (MobileNetV2)',
        'path': os.path.join(PROJECT_DIR, 'models/baseline/baseline_model.pth'),
        'description': 'MobileNetV2 pretrained head trained solely on the clean lab Source Domain (PlantVillage). Has high domain shift drop in the field.',
        'target_accuracy': '68.00%',
        'latency': '4.84 ms/img'
    },
    'augmentation': {
        'name': 'Data Augmentation Model',
        'path': os.path.join(PROJECT_DIR, 'models/augmentation/augmentation_model.pth'),
        'description': 'Baseline trained with domain-specific augmentations (color jitter, gaussian blur, rotation) to withstand target noise.',
        'target_accuracy': '38.78%',
        'latency': '4.68 ms/img'
    },
    'finetune': {
        'name': 'Fine-Tuning Model',
        'path': os.path.join(PROJECT_DIR, 'models/finetune/finetune_model.pth'),
        'description': 'Baseline classifier head fine-tuned on a small 20% subset of target field images.',
        'target_accuracy': '41.61%',
        'latency': '4.56 ms/img'
    },
    'recomposition': {
        'name': 'Background Recomposition Model',
        'path': os.path.join(PROJECT_DIR, 'models/recomposition/recomposition_model.pth'),
        'description': 'Trained on synthesized samples combining segmented foreground lab leaves with random target field backgrounds.',
        'target_accuracy': '21.09%',
        'latency': '4.49 ms/img'
    },
    'fmda': {
        'name': 'Few-Shot Metric DA (FMDA)',
        'path': os.path.join(PROJECT_DIR, 'models/fmda/fmda_model.pth'),
        'description': 'Optimized using metric triplet loss to build domain-invariant cluster representations with 10-20 target samples per class.',
        'target_accuracy': '48.19%',
        'latency': '4.66 ms/img'
    },
    'msun': {
        'name': 'Multi-Representation Subdomain Adaptation (MSUN)',
        'path': os.path.join(PROJECT_DIR, 'models/msun/msun_model.pth'),
        'description': 'Performs joint class-by-class subdomain feature alignment using Local Maximum Mean Discrepancy (LMMD). Best performer.',
        'target_accuracy': '56.01%',
        'latency': '4.43 ms/img'
    },
    'hybrid': {
        'name': 'Hybrid CNN-MViT + Wasserstein DA',
        'path': os.path.join(PROJECT_DIR, 'models/hybrid/hybrid_model.pth'),
        'description': 'SOTA hybrid model combining MobileNetV2 spatial features with a Multi-Scale Vision Transformer block and adversarial Wasserstein DA loss.',
        'target_accuracy': '46.83%',
        'latency': '5.76 ms/img'
    }
}

# In-memory model cache
loaded_models = {}

def get_device():
    # Force CPU for stable multi-threaded inference on the web server
    return torch.device("cpu")

def get_loaded_model(model_key, device):
    """
    Loads and caches model weights dynamically.
    """
    if model_key in loaded_models:
        return loaded_models[model_key]

    meta = MODEL_METADATA.get(model_key)
    if not meta:
        raise ValueError(f"Unknown model key: {model_key}")

    path = meta['path']
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model weight checkpoint not found at: {path}")

    # Initialize correct architecture
    if model_key == 'hybrid':
        backbone = initialize_model(num_classes=8, freeze_features=True)
        model = HybridTransformerModel(backbone)
    else:
        model = initialize_model(num_classes=8, freeze_features=True)

    # Load weights
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()

    loaded_models[model_key] = model
    return model

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if 'username' in session:
        return redirect(url_for('home'))
        
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')
        
        if not username or not password:
            flash('All fields are required.', 'danger')
            return render_template('signup.html')
            
        if password != confirm_password:
            flash('Passwords do not match.', 'danger')
            return render_template('signup.html')
            
        db = get_db()
        try:
            hashed_pw = generate_password_hash(password)
            db.execute('INSERT INTO users (username, password) VALUES (?, ?)', (username, hashed_pw))
            db.commit()
            flash('Signup successful! Please log in.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username already exists. Please choose a different one.', 'danger')
            return render_template('signup.html')
            
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'username' in session:
        return redirect(url_for('home'))
        
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        
        if not username or not password:
            flash('Username and password are required.', 'danger')
            return render_template('login.html')
            
        db = get_db()
        user = db.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
        
        if user and check_password_hash(user['password'], password):
            session['username'] = user['username']
            return redirect(url_for('home'))
        else:
            flash('Invalid username or password.', 'danger')
            return render_template('login.html')
            
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

@app.route('/')
@login_required
def home():
    return render_template('index.html')

@app.route('/api/models', methods=['GET'])
@login_required
def get_models():
    """
    Returns list of available models and metadata.
    """
    response_data = []
    for key, meta in MODEL_METADATA.items():
        response_data.append({
            'key': key,
            'name': meta['name'],
            'description': meta['description'],
            'target_accuracy': meta['target_accuracy'],
            'latency': meta['latency'],
            'available': os.path.exists(meta['path'])
        })
    return jsonify(response_data)

@app.route('/api/sample/<disease_type>', methods=['GET'])
@login_required
def get_sample_image(disease_type):
    """
    Returns a sample preset leaf image from PlantDoc test set.
    """
    sample_map = {
        'tomato': 'datasets/PlantDoc/test/Tomato_Early_Blight/test_Tomato Early blight leaf_1.jpg',
        'corn': 'datasets/PlantDoc/test/Corn_Common_Rust/test_Corn rust leaf_1.jpg',
        'potato': 'datasets/PlantDoc/test/Potato_Early_Blight/test_Potato Early blight leaf_1.jpg'
    }
    rel_path = sample_map.get(disease_type)
    if not rel_path:
        return jsonify({'error': 'Sample type not found'}), 404
        
    abs_path = os.path.join(PROJECT_DIR, rel_path)
    if not os.path.exists(abs_path):
        return jsonify({'error': f'Sample file missing at {abs_path}'}), 404
        
    from flask import send_file
    return send_file(abs_path, mimetype='image/jpeg')

@app.route('/api/predict', methods=['POST'])
@login_required
def predict():
    """
    Receives an image, runs inference through selected model, generates prediction confidences,
    and computes the Grad-CAM heatmap overlay.
    """
    if 'image' not in request.files:
        return jsonify({'error': 'No image file uploaded'}), 400

    image_file = request.files['image']
    model_key = request.form.get('model', 'msun')

    if model_key not in MODEL_METADATA:
        return jsonify({'error': f"Invalid model selection: {model_key}"}), 400

    try:
        device = get_device()
        model = get_loaded_model(model_key, device)
    except Exception as e:
        return jsonify({'error': f"Error loading model: {str(e)}"}), 500

    try:
        # Load and transform image
        img_bytes = image_file.read()
        pil_image = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        
        # Keep copy of raw image resized to 224x224 for overlay
        raw_resized = pil_image.resize((224, 224))
        raw_resized_np = np.array(raw_resized)

        # Standard transformation
        standard_transform, _ = get_transforms()
        input_tensor = standard_transform(pil_image).unsqueeze(0).to(device)

        # Run prediction
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            pred_idx = int(np.argmax(probabilities))
            confidence = float(probabilities[pred_idx])

        # Prepare class confidence breakdown
        class_confidences = [
            {'class_name': name, 'confidence': float(prob)}
            for name, prob in zip(CLASS_NAMES, probabilities)
        ]
        # Sort by confidence descending
        class_confidences = sorted(class_confidences, key=lambda x: x['confidence'], reverse=True)

        # Generate Grad-CAM Heatmap
        # Target last convolution layer of MobileNetV2 backbone
        if model_key == 'hybrid':
            target_layer = model.features[-1]
        else:
            target_layer = model.features[-1]

        # Initialize Grad-CAM helper
        cam_extractor = GradCAM(model, target_layer)
        try:
            heatmap = cam_extractor.generate_heatmap(input_tensor, class_idx=pred_idx)
        finally:
            cam_extractor.remove_hooks()

        # Superimpose heatmap onto the raw image
        heatmap_255 = np.uint8(255 * heatmap)
        # Apply colormap (JET) and convert BGR -> RGB
        heatmap_color = cv2.applyColorMap(heatmap_255, cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        # Overlay blend: 60% original leaf image, 40% JET heatmap
        overlay = cv2.addWeighted(raw_resized_np, 0.6, heatmap_color, 0.4, 0)

        # Convert raw and overlay back to base64 for display
        def to_base64(img_np):
            pil_img = Image.fromarray(img_np)
            buffered = io.BytesIO()
            pil_img.save(buffered, format="JPEG")
            return base64.b64encode(buffered.getvalue()).decode('utf-8')

        original_b64 = to_base64(raw_resized_np)
        overlay_b64 = to_base64(overlay)

        return jsonify({
            'success': True,
            'prediction': CLASS_NAMES[pred_idx],
            'confidence': confidence,
            'model_info': MODEL_METADATA[model_key]['name'],
            'class_breakdown': class_confidences,
            'original_image': f"data:image/jpeg;base64,{original_b64}",
            'gradcam_image': f"data:image/jpeg;base64,{overlay_b64}"
        })

    except Exception as e:
        return jsonify({'error': f"Error during prediction: {str(e)}"}), 500

if __name__ == '__main__':
    # Listen on port 5001 to prevent conflicts with default systems
    app.run(host='0.0.0.0', port=5001, debug=True)
