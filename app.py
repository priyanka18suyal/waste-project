import os
import numpy as np
from datetime import datetime, timedelta
from flask import Flask, render_template, request, jsonify, redirect, session
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from PIL import Image
import random

app = Flask(__name__)
app.secret_key = "EcoMind2025_Final"
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(minutes=30)

@app.after_request
def no_cache(response):
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

db = SQLAlchemy(app)
CORS(app, supports_credentials=True)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

@login_manager.unauthorized_handler
def unauthorized():
    return jsonify({"error": "Login required. Please login first."}), 401

# ==================== DATABASE MODELS ====================
class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    phone = db.Column(db.String(20), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True)
    password = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), default='user')
    points = db.Column(db.Integer, default=0)

class Scan(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    waste_type = db.Column(db.String(50), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

class Bin(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    bin_id = db.Column(db.String(20), unique=True, nullable=False)
    location = db.Column(db.String(100))
    fill = db.Column(db.Integer, default=0)
    waste_type = db.Column(db.String(20), default='Mixed')
    status = db.Column(db.String(30), default='Good Capacity')
    last_collection = db.Column(db.String(50), default='N/A')

with app.app_context():
    db.create_all()
    if Bin.query.count() == 0:
        seed_bins = [
            ('BIN-001', 'Connaught Place', 85, 'Plastic'),
            ('BIN-002', 'Karol Bagh', 20, 'Biological'),
            ('BIN-003', 'Noida Sec 18', 60, 'Paper'),
            ('BIN-004', 'Lajpat Nagar', 92, 'Battery'),
            ('BIN-005', 'Rohini Sec 3', 35, 'Glass'),
            ('BIN-006', 'Janpath', 74, 'Metal'),
            ('BIN-007', 'Saket', 10, 'Cardboard'),
            ('BIN-008', 'Dwarka Sec 9', 68, 'Trash'),
            ('BIN-009', 'Mayur Vihar', 45, 'Clothes'),
        ]
        for bid, loc, fill, wtype in seed_bins:
            s = 'URGENT' if fill >= 90 else 'Nearly Full' if fill >= 80 else 'Monitor' if fill >= 50 else 'Good Capacity' if fill > 15 else 'Empty'
            db.session.add(Bin(bin_id=bid, location=loc, fill=fill, waste_type=wtype, status=s, last_collection='Today 08:00 AM'))
        db.session.commit()

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# ==================== PURE CNN MODEL SETUP ====================
model = None

def load_ai_model():
    global model
    path = os.path.join(os.path.dirname(__file__), 'waste_model_10class_cnn.keras')
    if os.path.exists(path):
        model = load_model(path)
        print("10-class Pure CNN Model loaded successfully!")
    else:
        print("Model not found - running in demo mode")

load_ai_model()

def prepare_image(img):
    img = img.convert("RGB").resize((150, 150))
    arr = img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0)

# ==================== 10 CLASSES CONFIG ====================
CLASS_LABELS = ['battery', 'biological', 'cardboard', 'clothes', 'glass',
                'metal', 'paper', 'plastic', 'shoes', 'trash']

ACTIONS = {
    'battery': 'E-Waste / Hazardous Bin',
    'biological': 'Green Compost Bin',
    'cardboard': 'Paper Recycling Bin (Blue)',
    'clothes': 'Donation Box / Textile Bin',
    'glass': 'Glass Recycling Bin (Green)',
    'metal': 'Metal Recycling Bin (Red)',
    'paper': 'Paper Recycling Bin (Blue)',
    'plastic': 'Plastic Recycling Bin (Yellow)',
    'shoes': 'Donation Box / Textile Bin',
    'trash': 'Black General Waste Bin',
}

SAFETY_GUIDE = {
    'battery': {'safety': 'Respirator + Thick Gloves + Goggles', 'tools': 'Tongs + Sealed Box'},
    'biological': {'safety': 'N95 Mask + Rubber Gloves + Boots', 'tools': 'Double Bag + Compost Bin'},
    'cardboard': {'safety': 'Light Gloves', 'tools': 'Flatten + Recycling Bag'},
    'clothes': {'safety': 'No special gear needed', 'tools': 'Carry Bag'},
    'glass': {'safety': 'Cut-Proof Gloves', 'tools': 'Broom + Dustpan'},
    'metal': {'safety': 'Thick Gloves', 'tools': 'Magnet Stick + Bag'},
    'paper': {'safety': 'Light Gloves + Dust Mask', 'tools': 'Recycling Bag'},
    'plastic': {'safety': 'Gloves + Dust Mask', 'tools': 'Recycling Bag'},
    'shoes': {'safety': 'No special gear needed', 'tools': 'Carry Bag'},
    'trash': {'safety': 'Mask + Gloves', 'tools': 'Black Bag'},
}

ECO_FACTS = {
    'battery': 'Batteries contain toxic heavy metals. Never throw them in normal trash!',
    'biological': 'Composting organic waste reduces landfill methane emissions by up to 50%!',
    'cardboard': 'Recycling 1 ton of cardboard saves 46 gallons of oil!',
    'clothes': 'The fashion industry causes 10% of global carbon emissions. Donate instead!',
    'glass': 'Glass takes 4000 years to decompose. Recycle it - it can be reused forever!',
    'metal': 'Aluminum can be recycled forever without losing quality!',
    'paper': 'Recycling 1 ton of paper saves 17 trees and 7000 gallons of water!',
    'plastic': 'Recycling one plastic bottle saves enough energy to power a bulb for 6 hours!',
    'shoes': 'Donating old shoes keeps 300 million pairs out of landfills every year!',
    'trash': 'Reduce single-use items. Every piece of trash in landfill stays for decades!',
}

DEMO_RESULTS = [
    {'class': 'plastic', 'action': ACTIONS['plastic'], 'conf': '91.4', 'safety': SAFETY_GUIDE['plastic']['safety'], 'tools': SAFETY_GUIDE['plastic']['tools'], 'fact': ECO_FACTS['plastic'], 'label': 'plastic'},
    {'class': 'biological', 'action': ACTIONS['biological'], 'conf': '88.7', 'safety': SAFETY_GUIDE['biological']['safety'], 'tools': SAFETY_GUIDE['biological']['tools'], 'fact': ECO_FACTS['biological'], 'label': 'biological'},
    {'class': 'cardboard', 'action': ACTIONS['cardboard'], 'conf': '84.2', 'safety': SAFETY_GUIDE['cardboard']['safety'], 'tools': SAFETY_GUIDE['cardboard']['tools'], 'fact': ECO_FACTS['cardboard'], 'label': 'cardboard'},
    {'class': 'battery', 'action': ACTIONS['battery'], 'conf': '79.1', 'safety': SAFETY_GUIDE['battery']['safety'], 'tools': SAFETY_GUIDE['battery']['tools'], 'fact': ECO_FACTS['battery'], 'label': 'battery'},
    {'class': 'glass', 'action': ACTIONS['glass'], 'conf': '86.3', 'safety': SAFETY_GUIDE['glass']['safety'], 'tools': SAFETY_GUIDE['glass']['tools'], 'fact': ECO_FACTS['glass'], 'label': 'glass'},
    {'class': 'metal', 'action': ACTIONS['metal'], 'conf': '82.5', 'safety': SAFETY_GUIDE['metal']['safety'], 'tools': SAFETY_GUIDE['metal']['tools'], 'fact': ECO_FACTS['metal'], 'label': 'metal'},
]

# ==================== ROUTES ====================
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        phone = request.form.get('phone', '').strip()
        password = request.form.get('password', '')
        user = User.query.filter_by(phone=phone).first()
        if user and check_password_hash(user.password, password):
            session.permanent = True
            login_user(user)
            return redirect('/')
        return render_template('login.html', error="Wrong phone or password.")
    return render_template('login.html', error=None)

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        phone = request.form.get('phone', '').strip()
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        role = request.form.get('role', 'user')

        if User.query.filter_by(phone=phone).first():
            return render_template('register.html', error="Phone already registered!")
        if email and User.query.filter_by(email=email).first():
            return render_template('register.html', error="Email already registered!")

        user = User(phone=phone, email=email if email else None,
                    password=generate_password_hash(password), role=role)
        db.session.add(user)
        db.session.commit()
        login_user(user)
        return redirect('/')
    return render_template('register.html', error=None)

@app.route('/logout')
def logout():
    logout_user()
    session.clear()
    return redirect('/')

# ==================== CLASSIFY API ====================
@app.route('/api/classify', methods=['POST'])
@login_required
def classify():
    if 'image' not in request.files:
        return jsonify({"error": "No image found."}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "Empty file."}), 400

    if model is None:
        demo = random.choice(DEMO_RESULTS)
        try:
            current_user.points += 10
            db.session.add(current_user)
            db.session.add(Scan(user_id=current_user.id, waste_type=demo['label'], confidence=float(demo['conf'])/100))
            db.session.commit()
        except:
            db.session.rollback()
        return jsonify({**demo, "points": current_user.points, "demo": True})

    try:
        from io import BytesIO
        img = Image.open(BytesIO(file.read()))
        processed = prepare_image(img)

        pred = model.predict(processed)[0]
        idx = int(np.argmax(pred))
        conf = float(pred[idx])
        label = CLASS_LABELS[idx]

        if conf < 0.40:
            return jsonify({"class": "Unknown", "action": "Try clearer photo", "conf": f"{conf*100:.1f}", "safety": "N/A", "tools": "N/A", "fact": "AI unsure. Try better lighting.", "points": current_user.points})

        current_user.points += 10
        db.session.add(current_user)
        db.session.add(Scan(user_id=current_user.id, waste_type=label, confidence=conf))
        db.session.commit()

        guide = SAFETY_GUIDE.get(label, {'safety': 'Wear Gloves', 'tools': 'Bag'})

        return jsonify({
            "class": label.title(),
            "action": ACTIONS.get(label, "General Bin"),
            "conf": f"{conf*100:.1f}",
            "safety": guide['safety'],
            "tools": guide['tools'],
            "fact": ECO_FACTS.get(label, "Every recycled item helps!"),
            "points": current_user.points
        })

    except Exception as e:
        print(f"Classify error: {e}")
        return jsonify({"error": str(e)}), 500

# ==================== OTHER APIs ====================
@app.route('/api/request_pickup', methods=['POST'])
@login_required
def request_pickup():
    try:
        current_user.points += 20
        db.session.commit()
        return jsonify({"success": True, "message": "Pickup rider assigned! +20 points", "points": current_user.points})
    except:
        db.session.rollback()
        return jsonify({"error": "Failed"}), 500

@app.route('/api/points')
@login_required
def points():
    return jsonify({"points": current_user.points})

@app.route('/api/live_bins')
def live_bins():
    bins = Bin.query.all()
    for b in bins:
        b.fill = max(0, min(100, b.fill + random.randint(-3, 4)))
        if b.fill >= 90: b.status = 'URGENT'
        elif b.fill >= 80: b.status = 'Nearly Full'
        elif b.fill >= 50: b.status = 'Monitor'
        elif b.fill <= 15: b.status = 'Empty'
        else: b.status = 'Good Capacity'
    db.session.commit()
    data = [{"id": b.bin_id, "location": b.location, "fill": b.fill, "type": b.waste_type,
             "status": b.status, "color": 'red' if b.fill >= 80 else 'yellow' if b.fill >= 50 else 'green',
             "last_collection": b.last_collection} for b in bins]
    return jsonify({"bins": data})

@app.route('/api/bins')
def get_bins():
    bins = Bin.query.all()
    data = []
    for b in bins:
        lat, lng = (28.63, 77.21)  # default if not mapped
        data.append({
            "id": b.bin_id,
            "location": b.location,
            "fill": b.fill,
            "type": b.waste_type,
            "status": b.status,
            "lat": lat,
            "lng": lng
        })
    return jsonify({"bins": data})

@app.route('/api/schedule_collection', methods=['POST'])
@login_required
def schedule_collection():
    try:
        data = request.get_json()
        bin_id = data.get('bin_id')
        b = Bin.query.filter_by(bin_id=bin_id).first()
        if not b:
            return jsonify({"error": "Bin not found"}), 404

        b.fill = max(0, b.fill - random.randint(60, 90))
        b.status = 'Empty'
        b.last_collection = datetime.now().strftime("%d/%m %I:%M %p")
        current_user.points += 20
        db.session.commit()

        return jsonify({"success": True, "message": f"Collection scheduled for {bin_id}! +20 pts", "points": current_user.points})
    except Exception as e:
        db.session.rollback()
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)