from flask import Flask, request, jsonify, session, redirect, url_for, render_template, send_from_directory
from flask_cors import CORS
from PIL import Image
import torch
import torchvision.transforms as transforms
import os
from datetime import datetime, timedelta
import sqlite3
import random
import jwt
import bcrypt
from functools import wraps
import logging
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
import openai
import numpy as np
from model_training import (
    CNNModel, transform_type, damage_type_labels, 
    severity_labels, estimate_repair_cost, read_model_pointer
)

# Load environment variables
load_dotenv()
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
openai.api_key = OPENAI_API_KEY

app = Flask(__name__)
CORS(app, supports_credentials=True)
app.secret_key = os.urandom(24)  # For session management

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configure upload folder
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Create uploads folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load the trained models
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Resolve model paths via pointer file (fallback to defaults)
_model_pointer = read_model_pointer() or {}
_damage_model_path = _model_pointer.get('damage_type_model', 'damage_type_model.pth')
_severity_model_path = _model_pointer.get('severity_model', 'severity_model.pth')

# Load damage type model
model_type = CNNModel(num_classes=6).to(device)
model_type.load_state_dict(torch.load(_damage_model_path, map_location=device))
model_type.eval()

# Load severity model (using the same architecture but with 3 classes)
model_severity = CNNModel(num_classes=3).to(device)
model_severity.load_state_dict(torch.load(_severity_model_path, map_location=device))
model_severity.eval()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Initialize database with user table
def init_db():
    conn = sqlite3.connect('insurance.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS chats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            message TEXT,
            image_path TEXT,
            damage_level TEXT,
            claim_amount INTEGER,
            premium_amount INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    conn.commit()
    conn.close()

# Initialize database on startup
init_db()

# Authentication decorator
def token_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        token = request.headers.get('Authorization')
        if not token:
            return jsonify({'message': 'Token is missing!'}), 401
        try:
            token = token.split(' ')[1]  # Remove 'Bearer ' prefix
            data = jwt.decode(token, app.secret_key, algorithms=["HS256"])
            current_user = data['username']
        except:
            return jsonify({'message': 'Token is invalid!'}), 401
        return f(current_user, *args, **kwargs)
    return decorated

# Serve the main page
@app.route('/')
def index():
    return render_template('index.html')

# User registration
@app.route('/register', methods=['POST'])
def register():
    data = request.get_json()
    username = data.get('username')
    password = data.get('password')
    email = data.get('email')
    
    if not all([username, password, email]):
        return jsonify({'message': 'Missing required fields'}), 400
    
    # Hash password
    hashed_password = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())
    
    try:
        conn = sqlite3.connect('insurance.db')
        c = conn.cursor()
        c.execute('INSERT INTO users (username, password, email) VALUES (?, ?, ?)',
                 (username, hashed_password, email))
        conn.commit()
        conn.close()
        return jsonify({'message': 'User registered successfully'}), 201
    except sqlite3.IntegrityError:
        return jsonify({'message': 'Username or email already exists'}), 400

# User login
@app.route('/login', methods=['POST'])
def login():
    data = request.get_json()
    username = data.get('username')
    password = data.get('password')
    
    conn = sqlite3.connect('insurance.db')
    c = conn.cursor()
    c.execute('SELECT * FROM users WHERE username = ?', (username,))
    user = c.fetchone()
    conn.close()
    
    if user and bcrypt.checkpw(password.encode('utf-8'), user[2]):
        token = jwt.encode({
            'username': username,
            'exp': datetime.utcnow() + timedelta(hours=24)
        }, app.secret_key)
        return jsonify({'token': token})
    
    return jsonify({'message': 'Invalid credentials'}), 401

# Get user info
@app.route('/user-info')
@token_required
def user_info(current_user):
    return jsonify({'username': current_user})

# Get user history
@app.route('/history')
@token_required
def history(current_user):
    conn = sqlite3.connect('insurance.db')
    c = conn.cursor()
    c.execute('''
        SELECT * FROM chats 
        WHERE user_id = (SELECT id FROM users WHERE username = ?)
        ORDER BY created_at DESC
    ''', (current_user,))
    history = c.fetchall()
    conn.close()
    
    return jsonify({
        'history': [{
            'created_at': item[7],
            'damage_level': item[4],
            'claim_amount': item[5],
            'premium_amount': item[6]
        } for item in history]
    })

# Mock damage assessment (replace with actual ML model later)
DAMAGE_LEVELS = ['minor', 'moderate', 'severe']
DAMAGE_CLAIM = {
    'minor': 5000,
    'moderate': 15000,
    'severe': 30000
}

# Enhanced damage assessment with ML model
def analyze_damage(image):
    try:
        model = load_model()
        damage_level, confidence = predict_damage_and_cost(image, model)
        
        # Adjust claim amount based on confidence
        base_claim = DAMAGE_CLAIM[damage_level]
        confidence_factor = 0.8 + (confidence * 0.4)  # 0.8 to 1.2 range
        claim_amount = int(base_claim * confidence_factor)
        
        return damage_level, claim_amount, confidence
    except Exception as e:
        logger.error(f"Error in damage analysis: {str(e)}")
        # Fallback to random assessment
        damage = random.choice(DAMAGE_LEVELS)
        return damage, DAMAGE_CLAIM[damage], 0.5

def calculate_premium(vehicle_type, year, damage_level=None, user_history=None):
    base_premium = 3000
    
    # Vehicle type adjustment
    if vehicle_type.lower() == 'car':
        base_premium += 2000
    elif vehicle_type.lower() == 'bike':
        base_premium += 1000
    
    # Age factor
    current_year = datetime.now().year
    age_factor = max(0, current_year - int(year))
    base_premium += age_factor * 500
    
    # Damage level adjustment
    if damage_level:
        if damage_level == 'severe':
            base_premium *= 1.5
        elif damage_level == 'moderate':
            base_premium *= 1.3
        elif damage_level == 'minor':
            base_premium *= 1.1
    
    # User history adjustment
    if user_history and user_history > 0:
        base_premium *= (1 - (min(user_history, 5) * 0.05))  # 5% discount per year, max 25%
    
    return int(base_premium)

@app.route('/chat', methods=['POST'])
def chat():
    data = request.get_json()
    message = data.get('message', '').lower()
    
    # Simple response logic for text chat
    if 'hello' in message or 'hi' in message:
        reply = "Hello! I can help you with car damage assessment. You can either chat with me or upload an image of the damage."
    elif 'help' in message:
        reply = "I can help you with:\n1. Analyzing car damage from images\n2. Estimating repair costs\n3. Providing information about insurance claims"
    elif 'damage' in message:
        if 'minor' in message:
            reply = "Minor damage typically involves small dents or scratches. It usually costs around ₹5,000 to repair."
        elif 'moderate' in message:
            reply = "Moderate damage might include larger dents or some structural issues. It usually costs around ₹15,000 to repair."
        elif 'severe' in message:
            reply = "Severe damage often involves significant structural issues or extensive repairs. It usually costs around ₹30,000 to repair."
        else:
            reply = "I can help you assess the damage level. Please specify if it's minor, moderate, or severe."
    elif 'age' in message or 'old' in message:
        # Extract car age from message if possible
        import re
        age_match = re.search(r'(\d+)', message)
        if age_match:
            car_age = age_match.group(1)
            reply = f"Your car is {car_age} months old. This can affect the repair costs and insurance premiums."
        else:
            reply = "Please specify the age of your car in months for a more accurate assessment."
    else:
        reply = "I'm primarily designed to analyze car damage from images. Please upload an image of the damage for a detailed assessment."
    
    return jsonify({'reply': reply})

@app.route('/analyze', methods=['POST'])
def analyze_image():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    try:
        # Save the uploaded image temporarily
        image_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(image_path)
        
        # Get car age from request
        car_age_months = float(request.form.get('car_age', 0))
        
        # --- Prepare input for damage type model ---
        image_type = Image.open(image_path).convert('RGB')
        image_type = transform_type(image_type).unsqueeze(0).to(device)
        
        # Damage Type Prediction
        with torch.no_grad():
            outputs_type = model_type(image_type)
            _, predicted_type = torch.max(outputs_type, 1)
            damage_type = damage_type_labels[predicted_type.item()]
            type_confidence = torch.softmax(outputs_type, dim=1)[0][predicted_type].item()
        
        # --- Prepare input for severity model ---
        image_severity = Image.open(image_path).convert('RGB')
        image_severity = transform_type(image_severity).unsqueeze(0).to(device)
        
        # Severity Prediction
        with torch.no_grad():
            outputs_severity = model_severity(image_severity)
            _, predicted_severity = torch.max(outputs_severity, 1)
            severity = severity_labels[predicted_severity.item()]
            severity_confidence = torch.softmax(outputs_severity, dim=1)[0][predicted_severity].item()
        
        # Calculate estimated cost
        car_age_years = car_age_months / 12
        estimated_cost = estimate_repair_cost(damage_type, severity, car_age_years)
        
        # Adjust cost based on car age
        if car_age_months < 12:
            estimated_cost *= 1.2  # 20% higher for cars less than a year old
        elif car_age_months > 60:
            estimated_cost *= 0.8  # 20% lower for cars more than 5 years old
        
        # Determine damage level based on severity
        if severity == 'minor':
            damage_level = 'minor'
        elif severity == 'moderate':
            damage_level = 'moderate'
        else:
            damage_level = 'severe'
        
        # Clean up the temporary file
        os.remove(image_path)
        
        return jsonify({
            'damage_type': damage_type,
            'severity': severity,
            'damage_level': damage_level,
            'estimated_cost': estimated_cost,
            'car_age_months': car_age_months,
            'confidence': float((type_confidence + severity_confidence) / 2)
        })
        
    except Exception as e:
        logger.error(f"Error in image analysis: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/calculate_premium', methods=['POST'])
def calculate_premium():
    try:
        data = request.get_json()
        if not data or 'vehicle_year' not in data:
            return jsonify({'error': 'Vehicle year is required'}), 400
        
        vehicle_year = int(data['vehicle_year'])
        current_year = datetime.now().year
        
        if vehicle_year > current_year:
            return jsonify({'error': 'Vehicle year cannot be in the future'}), 400
        
        if vehicle_year < 1900:
            return jsonify({'error': 'Please enter a valid vehicle year'}), 400
        
        vehicle_age = current_year - vehicle_year
        
        # Base premium calculation
        base_premium = 5000  # Base premium in INR
        
        # Adjust premium based on vehicle age
        if vehicle_age <= 2:
            premium = base_premium * 1.2  # 20% higher for new vehicles
        elif vehicle_age <= 5:
            premium = base_premium
        else:
            premium = base_premium * 0.8  # 20% lower for older vehicles
        
        response = {
            'premium': round(premium),
            'vehicle_age': vehicle_age,
            'message': f'Premium calculated for a {vehicle_age}-year-old vehicle.'
        }
        
        logger.info(f"Premium calculation completed: {response}")
        return jsonify(response)
        
    except ValueError:
        logger.error("Invalid vehicle year format")
        return jsonify({'error': 'Please enter a valid vehicle year'}), 400
    except Exception as e:
        logger.error(f"Unexpected error in calculate_premium: {str(e)}")
        return jsonify({'error': 'An unexpected error occurred. Please try again.'}), 500

if __name__ == '__main__':
    app.run(debug=True) 