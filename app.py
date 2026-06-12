import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash, Response, send_file
from PIL import Image
import io
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.security import generate_password_hash, check_password_hash
import functools
from fpdf import FPDF
import csv

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'your_secret_key_here_usually_random' # Needed for sessions and flash messages

# Database Configuration
DATABASE = 'users.db'

def init_db():
    conn = sqlite3.connect(DATABASE)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    ''')
    
    # Create Reports Table
    c.execute('''
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            filename TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence TEXT NOT NULL,
            risk_level TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            stored_filename TEXT,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    # Check if stored_filename column exists (migration for existing DB)
    try:
        c.execute('SELECT stored_filename FROM reports LIMIT 1')
    except sqlite3.OperationalError:
        print("Migrating database: Adding stored_filename column to reports table.")
        c.execute('ALTER TABLE reports ADD COLUMN stored_filename TEXT')
    
    conn.commit()
    conn.close()

init_db()

# Configuration
MODEL_PATH = 'tb_model_fp16.pth'
CLASSES = ['Normal', 'Tuberculosis']

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Running inference on: {device}")

# Load Model
def load_model():
    model = models.resnet18(pretrained=False)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(CLASSES))
    
    if os.path.exists(MODEL_PATH):
        try:
            state_dict = torch.load(MODEL_PATH, map_location=device)
            model.load_state_dict(state_dict)
            print(f"Model loaded successfully from {MODEL_PATH}")
        except Exception as e:
            print(f"Error loading model: {e}")
    else:
        print(f"Warning: Model file not found at {MODEL_PATH}. Using untrained model (random weights).")

    model = model.to(device)
    model.eval()
    return model

model = load_model()

# Preprocessing transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def get_risk_level(prob_tb):
    if prob_tb > 0.85:
        return "High"
    elif prob_tb > 0.5:
        return "Medium"
    else:
        return "Low"

# Authentication Decorator
def login_required(f):
    @functools.wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# Routes
@app.route('/')
def index():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        conn = sqlite3.connect(DATABASE)
        c = conn.cursor()
        c.execute('SELECT * FROM users WHERE username = ?', (username,))
        user = c.fetchone()
        conn.close()
        
        if user and check_password_hash(user[2], password):
            session['user_id'] = user[0]
            session['username'] = user[1]
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password', 'error')
            
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        hashed_password = generate_password_hash(password)
        
        conn = sqlite3.connect(DATABASE)
        c = conn.cursor()
        try:
            c.execute('INSERT INTO users (username, password) VALUES (?, ?)', (username, hashed_password))
            conn.commit()
            flash('Account created successfully! Please log in.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username already exists.', 'error')
        except Exception as e:
            flash(f'An error occurred: {e}', 'error')
        finally:
            conn.close()
            
    return render_template('signup.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html', 
                         username=session.get('username'),
                         last_analysis=session.get('last_analysis'))

@app.route('/reports')
@login_required
def reports():
    try:
        conn = sqlite3.connect(DATABASE, timeout=10)
        c = conn.cursor()
        print(f"Fetching reports for User ID: {session.get('user_id')}")
        c.execute('SELECT * FROM reports WHERE user_id = ? ORDER BY timestamp DESC', (session['user_id'],))
        reports_data = c.fetchall()
        print(f"Found {len(reports_data)} reports")
        conn.close()
        return render_template('reports.html', username=session.get('username'), reports=reports_data, debug_user_id=session.get('user_id'))
    except Exception as e:
        print(f"Error fetching reports: {e}")
        return render_template('reports.html', username=session.get('username'), reports=[], error=str(e))

@app.route('/about')
@login_required
def about():
    return render_template('about.html', username=session.get('username'))

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    try:
        # Generate unique filename for saving
        import uuid
        unique_filename = str(uuid.uuid4())
        original_img_name = f"{unique_filename}_orig.jpg"
        heatmap_img_name = f"{unique_filename}_heatmap.jpg"
        
        # Ensure directories exist
        gradcam_dir = os.path.join(app.static_folder, 'gradcam')
        os.makedirs(gradcam_dir, exist_ok=True)
        
        # Read and preprocess image
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Save original image for display/overlay
        original_img_path = os.path.join(gradcam_dir, original_img_name)
        image.save(original_img_path)
        
        # Apply transforms
        input_tensor = transform(image).unsqueeze(0).to(device) # Add batch dimension

        # Initialize GradCAM
        from gradcam import GradCAM, save_heatmap
        cam_obj = GradCAM(model, model.layer4)

        # Inference Pass 1: Probabilities
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            
            # Get probabilities
            prob_normal = probabilities[0][0].item()
            prob_tb = probabilities[0][1].item()
            
            # Determine class and risk
            predicted_class_idx = torch.argmax(probabilities, dim=1).item()
            predicted_label = CLASSES[predicted_class_idx]
            
            confidence = prob_tb if predicted_class_idx == 1 else prob_normal
            risk_level = get_risk_level(prob_tb)
            if predicted_label == 'Normal':
                risk_level = "Low"

        # Generate Recommendations
        recommendations = []
        if risk_level == "High":
            recommendations = [
                "Immediate sputum test required",
                "Chest CT scan recommended",
                "Isolation & pulmonologist consultation"
            ]
        elif risk_level == "Medium":
            recommendations = [
                "Repeat X-ray in 2 weeks",
                "Clinical symptom monitoring",
                "Physician consultation advised"
            ]
        elif risk_level == "Low" or predicted_label == "Normal":
            recommendations = [
                "Routine annual screening",
                "Maintain healthy lifestyle"
            ]

        # Pass 2: Grad-CAM
        grayscale_cam = cam_obj.generate_cam(input_tensor, target_class=predicted_class_idx)
        
        # Save Heatmap
        heatmap_path = os.path.join(gradcam_dir, heatmap_img_name)
        save_heatmap(grayscale_cam, original_img_path, heatmap_path)

        # Clean up hooks
        cam_obj.remove_hooks()
        
        # Construct URLs
        original_url = f"/static/gradcam/{original_img_name}"
        heatmap_url = f"/static/gradcam/{heatmap_img_name}"

        # Save Report to Database
        try:
            conn = sqlite3.connect(DATABASE, timeout=10) # 10s timeout for locking
            c = conn.cursor()
            c.execute('''
                INSERT INTO reports (user_id, filename, prediction, confidence, risk_level, stored_filename)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (session['user_id'], file.filename, predicted_label, f"{confidence * 100:.2f}%", risk_level, unique_filename))
            conn.commit()
            conn.close()
            print(f"Report saved successfully for {file.filename}")
        except Exception as db_err:
            print(f"Database Error saving report: {db_err}")

        result = {
            'prediction': predicted_label,
            'confidence': f"{confidence * 100:.2f}%",
            'risk_level': risk_level,
            'prob_tb': f"{prob_tb:.4f}",
            'prob_normal': f"{prob_normal:.4f}",
            'original_image': original_url,
            'heatmap_image': heatmap_url,
            'recommendations': recommendations
        }
        
        # Persist state in session
        session['last_analysis'] = result
        session.modified = True
        
        return jsonify(result)

    except Exception as e:
        print(e)
        return jsonify({'error': str(e)}), 500

@app.route('/download_report/<int:report_id>')
@login_required
def download_report(report_id):
    try:
        print(f"DEBUG: Request to download report {report_id} by user {session['user_id']}")
        conn = sqlite3.connect(DATABASE)
        c = conn.cursor()
        c.execute('SELECT * FROM reports WHERE id = ? AND user_id = ?', (report_id, session['user_id']))
        report = c.fetchone()
        conn.close()
        
        if not report:
            print("DEBUG: Report not found in DB")
            flash('Report not found or access denied.', 'error')
            return redirect(url_for('reports'))

        # Data extraction
        report_id_val = report[0]
        filename_val = report[2]
        prediction_val = report[3]
        confidence_val = report[4]
        risk_val = report[5]
        timestamp_val = report[6]
        
        stored_filename = None
        if len(report) > 7:
            stored_filename = report[7]

        # Ensure reports directory exists
        reports_dir = os.path.join(app.static_folder, 'reports')
        os.makedirs(reports_dir, exist_ok=True)
        report_pdf_path = os.path.join(reports_dir, f"report_{report_id}.pdf")

        # FPDF Generation
        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)
        
        # --- Header Section (Blue Banner) ---
        # Dark Blue Background (matching website #1E3A8A)
        pdf.set_fill_color(30, 58, 138) 
        pdf.rect(0, 0, 210, 40, 'F')
        
        # Configure Title Font
        pdf.set_font("Arial", 'B', 26) # "Little more big"
        title_text = "TB Detection AI"
        title_w = pdf.get_string_width(title_text)
        
        # Logo Settings
        logo_path = os.path.join(app.static_folder, 'logo.png')
        logo_w = 15
        gap = 5
        
        # Calculate Starting X to Center the Group [Title + Logo]
        page_w = 210
        
        if os.path.exists(logo_path):
            total_w = title_w + gap + logo_w
            start_x = (page_w - total_w) / 2
            
            # Draw Title
            pdf.set_text_color(255, 255, 255)
            pdf.set_xy(start_x, 12)
            pdf.cell(title_w, 10, title_text, ln=0)
            
            # Draw Logo (Right of text)
            pdf.image(logo_path, x=start_x + title_w + gap, y=10, w=logo_w)
        else:
            # Just center the title
            pdf.set_text_color(255, 255, 255)
            pdf.set_y(12)
            pdf.cell(0, 10, title_text, ln=0, align='C')
            
        # Subtitle (Centered)
        pdf.set_xy(0, 24)
        pdf.set_font("Arial", '', 12)
        pdf.cell(0, 5, "AI-Powered Clinical Decision Support System", ln=True, align='C')
        
        # Reset colors and position for body
        pdf.set_text_color(0, 0, 0)
        pdf.set_y(50)
        
        # Report Title
        pdf.set_font("Arial", 'B', 16)
        pdf.cell(0, 10, "Clinical Analysis Report", ln=True, align='C')
        pdf.line(10, 62, 200, 62)
        pdf.ln(10)
        
        # 1. Report Information
        pdf.set_font("Arial", 'B', 12)
        pdf.set_fill_color(240, 240, 240)
        pdf.cell(0, 8, "1. Patient & Report Information", ln=True, fill=True)
        pdf.ln(2)
        pdf.set_font("Arial", '', 10)
        pdf.cell(0, 6, f"Report ID: #{report_id_val}", ln=True)
        pdf.cell(0, 6, f"Date: {timestamp_val}", ln=True)
        pdf.cell(0, 6, f"Physician/User: {session.get('username')}", ln=True)
        pdf.ln(5)
        
        # 2. Image Information
        pdf.set_font("Arial", 'B', 12)
        pdf.cell(0, 8, "2. Scan Information", ln=True, fill=True)
        pdf.ln(2)
        pdf.set_font("Arial", '', 10)
        pdf.cell(0, 6, f"Filename: {filename_val}", ln=True)
        pdf.cell(0, 6, "Modality: Chest X-Ray", ln=True)
        pdf.ln(5)

        # 3. AI Analysis Result
        pdf.set_font("Arial", 'B', 12)
        pdf.cell(0, 8, "3. Diagnostic Analysis Results", ln=True, fill=True)
        pdf.ln(2)
        pdf.set_font("Arial", '', 10)
        
        # Color code prediction text
        pdf.write(6, "Prediction: ")
        if prediction_val == 'Tuberculosis':
            pdf.set_text_color(220, 38, 38) # Red
        else:
            pdf.set_text_color(22, 163, 74) # Green
        pdf.set_font("Arial", 'B', 10)
        pdf.write(6, prediction_val)
        pdf.set_text_color(0, 0, 0)
        pdf.set_font("Arial", '', 10)
        pdf.ln()

        pdf.cell(0, 6, f"Confidence Score: {confidence_val}", ln=True)
        pdf.cell(0, 6, f"Risk Level: {risk_val}", ln=True)
        pdf.ln(5)

        # 4. Visual Explanation
        pdf.set_font("Arial", 'B', 12)
        pdf.cell(0, 8, "4. Visual Evidence (Grad-CAM Analysis)", ln=True, fill=True)
        pdf.ln(4)
        
        if stored_filename:
            gradcam_dir = os.path.join(app.static_folder, 'gradcam')
            orig_img_path = os.path.join(gradcam_dir, f"{stored_filename}_orig.jpg")
            heatmap_img_path = os.path.join(gradcam_dir, f"{stored_filename}_heatmap.jpg")
            
            if os.path.exists(orig_img_path) and os.path.exists(heatmap_img_path):
                y_img = pdf.get_y()
                # Draw boxes for images
                pdf.image(orig_img_path, x=20, y=y_img, w=75)
                pdf.image(heatmap_img_path, x=115, y=y_img, w=75)
                
                pdf.set_xy(20, y_img + 80)
                pdf.set_font("Arial", 'I', 9)
                pdf.cell(75, 5, "Original X-Ray", align='C')
                pdf.set_xy(115, y_img + 80)
                pdf.cell(75, 5, "AI Heatmap Focus", align='C')
                pdf.ln(15) 
            else:
                 pdf.cell(0, 10, "Visualization images unavailable.", ln=True)
        else:
             pdf.cell(0, 10, "Legacy report - visuals unavailable.", ln=True)
        
        pdf.ln(5)

        # 5. Interpretation
        pdf.set_font("Arial", 'B', 12)
        pdf.cell(0, 8, "5. Clinical Interpretation", ln=True, fill=True)
        pdf.ln(2)
        pdf.set_font("Arial", '', 10)
        if prediction_val == 'Normal':
             pdf.multi_cell(0, 6, "The AI model detected no significant abnormalities associated with Tuberculosis. The lung fields appear clear based on the training data patterns.")
        else:
             pdf.multi_cell(0, 6, "The AI model detected patterns consistent with Tuberculosis. The heatmap indicates high-activations in specific lung regions which should be clinically correlated.")
        pdf.ln(5)

        # 6. Clinical Recommendations (NEW)
        pdf.set_font("Arial", 'B', 12)
        pdf.cell(0, 8, "6. Recommended Clinical Actions", ln=True, fill=True)
        pdf.ln(2)
        pdf.set_font("Arial", '', 10)
        
        # Generate recommendations logic
        recs = []
        if risk_val == "High":
            recs = [
                "Immediate sputum smear microscopy or GeneXpert test.",
                "Chest CT scan to evaluate extent of infection.",
                "Patient isolation and consultation with a pulmonologist."
            ]
        elif risk_val == "Medium":
             recs = [
                "Follow-up Chest X-ray in 2 weeks.",
                "Monitor for clinical symptoms (cough, fever, weight loss).",
                "Consultation with a physician is advised."
            ]
        else:
             recs = [
                "Routine annual health screening.",
                "Maintain healthy lifestyle and hygiene.",
                "Report if symptoms develop."
            ]
            
        for rec in recs:
            pdf.cell(5) # Indent
            pdf.cell(0, 6, f"- {rec}", ln=True)
        
        pdf.ln(10)
        
        # Footer / Disclaimer
        pdf.set_y(-40)
        pdf.set_font("Arial", 'I', 8)
        pdf.set_text_color(100, 100, 100)
        pdf.multi_cell(0, 5, "DISCLAIMER: This report is generated by an AI system (ResNet-18) and is intended for clinical decision support usage only. It does not constitute a final diagnosis. All results must be verified by a qualified radiologist or medical professional.", align='C')

        # 7. Disclaimer
        pdf.set_font("Arial", 'B', 10)
        pdf.cell(0, 10, "7. Disclaimer", ln=True)
        pdf.set_font("Arial", 'I', 8)
        pdf.multi_cell(0, 5, "This report is generated by an AI system and is for screening assistance only. It does NOT constitute a medical diagnosis. Please consult a radiologist for verification.")

        # Save to file
        pdf.output(report_pdf_path)
        print(f"DEBUG: PDF saved to {report_pdf_path}")
        
        return send_file(
            report_pdf_path,
            as_attachment=True,
            download_name=f"report_{report_id}.pdf",
            mimetype="application/pdf"
        )

    except Exception as e:
        print(f"Error downloading report: {e}")
        import traceback
        traceback.print_exc()
        flash(f'Error downloading report: {str(e)}', 'error')
        return redirect(url_for('reports'))

@app.route('/export_csv')
@login_required
def export_csv():
    try:
        conn = sqlite3.connect(DATABASE)
        c = conn.cursor()
        c.execute('SELECT * FROM reports WHERE user_id = ? ORDER BY timestamp DESC', (session['user_id'],))
        reports = c.fetchall()
        conn.close()

        # Generate CSV
        output = io.StringIO()
        writer = csv.writer(output)
        
        # Header
        writer.writerow(['Report ID', 'Date', 'Image Name', 'Prediction', 'Confidence', 'Risk Level'])
        
        # Data
        for report in reports:
            # report indices: 0:id, 1:user_id, 2:filename, 3:pred, 4:conf, 5:risk, 6:time
             writer.writerow([report[0], report[6], report[2], report[3], report[4], report[5]])
        
        output.seek(0)
        
        return Response(
            output,
            mimetype="text/csv",
            headers={"Content-disposition": "attachment; filename=patient_reports.csv"}
        )
    except Exception as e:
        print(f"Error exporting CSV: {e}")
        flash('Error exporting CSV.', 'error')
        return redirect(url_for('reports'))

@app.route('/recommendations')
@login_required
def recommendations():
    # Fetch last analysis from session if available
    last_analysis = session.get('last_analysis')
    return render_template('recommendations.html', username=session.get('username'), data=last_analysis)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
