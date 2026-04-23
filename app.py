from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify, send_file
import sqlite3, os, io, json
from werkzeug.utils import secure_filename
from datetime import datetime
import hashlib
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_CENTER

from ml_inference import predict_diabetes, predict_sugar

app = Flask(__name__)
app.secret_key = 'diabetai_secret_2024'
UPLOAD_FOLDER      = 'static/uploads'
ALLOWED_EXTENSIONS = {'png','jpg','jpeg','bmp','tiff'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def get_db():
    db = sqlite3.connect('diabetes.db')
    db.row_factory = sqlite3.Row
    return db

def init_db():
    db = get_db()
    db.executescript('''
        CREATE TABLE IF NOT EXISTS users (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            username   TEXT UNIQUE NOT NULL,
            email      TEXT UNIQUE NOT NULL,
            password   TEXT NOT NULL,
            age        INTEGER,
            gender     TEXT,
            role       TEXT DEFAULT 'patient',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS predictions (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id           INTEGER NOT NULL,
            fingerprint_path  TEXT,
            ridge_count       INTEGER,
            ridge_type        TEXT,
            drdi_score        REAL,
            risk_level        TEXT,
            age               INTEGER,
            bmi               REAL,
            family_history    INTEGER,
            cnn_prob          REAL,
            vit_prob          REAL,
            drdi_prob         REAL,
            inference_mode    TEXT DEFAULT 'simulation',
            doctor_reviewed   INTEGER DEFAULT 0,
            doctor_id         INTEGER,
            doctor_notes      TEXT,
            suggested_tests   TEXT,
            final_diagnosis   TEXT,
            medication_advice TEXT,
            review_date       TIMESTAMP,
            sugar_level_id    INTEGER,
            notification_sent INTEGER DEFAULT 0,
            created_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS sugar_levels (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id          INTEGER NOT NULL,
            prediction_id    INTEGER,
            fingerprint_path TEXT,
            sugar_level      REAL,
            glucose_level    REAL,
            cnn_prob         REAL,
            inference_mode   TEXT DEFAULT 'simulation',
            confirmed        INTEGER DEFAULT 0,
            created_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS notifications (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id       INTEGER NOT NULL,
            prediction_id INTEGER,
            type          TEXT,
            message       TEXT,
            sent_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            email_status  TEXT DEFAULT 'pending'
        );
    ''')
    for table, col in [
        ("users",        "role TEXT DEFAULT 'patient'"),
        ("predictions",  "doctor_reviewed INTEGER DEFAULT 0"),
        ("predictions",  "doctor_id INTEGER"),
        ("predictions",  "doctor_notes TEXT"),
        ("predictions",  "suggested_tests TEXT"),
        ("predictions",  "final_diagnosis TEXT"),
        ("predictions",  "medication_advice TEXT"),
        ("predictions",  "review_date TIMESTAMP"),
        ("predictions",  "sugar_level_id INTEGER"),
        ("predictions",  "notification_sent INTEGER DEFAULT 0"),
        ("sugar_levels", "prediction_id INTEGER"),
        ("sugar_levels", "confirmed INTEGER DEFAULT 0"),
    ]:
        try: db.execute(f"ALTER TABLE {table} ADD COLUMN {col}")
        except: pass
    try:
        db.execute(
            "INSERT INTO users (username,email,password,age,gender,role) VALUES (?,?,?,?,?,?)",
            ('doctor','doctor@diabetai.com',hashlib.sha256(b'doctor123').hexdigest(),40,'Other','doctor')
        )
    except: pass
    db.commit()
    db.close()

init_db()

def allowed_file(f):
    return '.' in f and f.rsplit('.',1)[1].lower() in ALLOWED_EXTENSIONS

def hash_pw(p):
    return hashlib.sha256(p.encode()).hexdigest()

def get_dietary(risk):
    plans = {
        'Low Risk': {
            'foods':     ['Whole grains','Leafy greens','Berries','Legumes','Nuts','Fish'],
            'avoid':     ['Processed sugars','Sugary drinks','Trans fats'],
            'lifestyle': ['30 min daily walk','Stay hydrated','Regular health checkups'],
            'exercise':  ['Brisk walking 30 min/day','Cycling 3x/week','Yoga or stretching']
        },
        'Medium Risk': {
            'foods':     ['Brown rice','Broccoli','Avocados','Eggs','Greek yogurt','Flaxseeds'],
            'avoid':     ['White bread','Fried foods','Alcohol','Sugary desserts'],
            'lifestyle': ['45 min cardio 5x/week','Reduce stress','Monitor glucose monthly'],
            'exercise':  ['Aerobics 45 min/day','Strength training 3x/week','Swimming']
        },
        'High Risk': {
            'foods':     ['Non-starchy vegetables','Lean protein','Cinnamon','Bitter gourd','Fenugreek'],
            'avoid':     ['All refined sugars','High-GI foods','Alcohol','Fast food','Fruit juices'],
            'lifestyle': ['Consult endocrinologist','Daily glucose monitoring','60 min exercise','Low-carb diet'],
            'exercise':  ['Low-impact cardio 60 min/day','Resistance band training','Daily walks after meals']
        }
    }
    return plans.get(risk, plans['Low Risk'])

def notify_risk(risk, username, drdi):
    """Flash a pop-up notification based on diabetes risk level."""
    if risk == 'High Risk':
        flash(f'🔴 HIGH RISK detected for {username} (DRDI: {drdi}). A doctor has been notified and will review your case.', 'error')
    elif risk == 'Medium Risk':
        flash(f'🟡 MEDIUM RISK detected for {username} (DRDI: {drdi}). Please monitor your health and follow the recommendations.', 'warning')
    else:
        flash(f'🟢 LOW RISK result for {username} (DRDI: {drdi}). Keep up the healthy habits!', 'success')

def notify_doctor_high_risk(patient_username, drdi, age, bmi):
    """Flash a pop-up alert to the doctor about a high-risk patient."""
    flash(f'🔴 HIGH RISK Patient: {patient_username} — DRDI: {drdi}, Age: {age}, BMI: {bmi}. Please review in the Doctor Dashboard.', 'error')

def notify_doctor_medium_risk(patient_username, drdi, age, bmi):
    """Flash a pop-up alert to the doctor about a medium-risk patient."""
    flash(f'🟡 MEDIUM RISK Patient: {patient_username} — DRDI: {drdi}, Age: {age}, BMI: {bmi}. Please review in the Doctor Dashboard.', 'warning')

def notify_doctor_review_complete(patient_username, final_diagnosis):
    """Flash a pop-up to confirm doctor review was submitted."""
    flash(f'✅ Review submitted for {patient_username}. Diagnosis: {final_diagnosis}. Patient has been notified via dashboard.', 'success')

def generate_pdf(patient, pred, sugar=None, review=None):
    buf    = io.BytesIO()
    doc    = SimpleDocTemplate(buf, pagesize=A4,
                               rightMargin=2*cm, leftMargin=2*cm,
                               topMargin=2*cm,  bottomMargin=2*cm)
    styles = getSampleStyleSheet()
    story  = []

    def sty(name, **kw): return ParagraphStyle(name, parent=styles['Normal'], **kw)
    T  = sty('T', textColor=colors.HexColor('#00d4ff'), fontSize=22, spaceAfter=2, fontName='Helvetica-Bold')
    SB = sty('SB', textColor=colors.HexColor('#888888'), fontSize=9)
    H  = sty('H', textColor=colors.HexColor('#0a0f2e'), fontSize=12, spaceAfter=4, fontName='Helvetica-Bold', spaceBefore=8)
    FT = sty('FT', textColor=colors.HexColor('#999999'), fontSize=8, alignment=TA_CENTER)

    story += [
        Paragraph("DiabetAI — Medical Report", T),
        Paragraph(f"Generated: {datetime.now().strftime('%d %b %Y, %I:%M %p')}", SB),
        HRFlowable(width="100%", thickness=2, color=colors.HexColor('#00d4ff'), spaceAfter=8),
        Spacer(1, 0.2*cm)
    ]

    def make_table(rows, alt='#f0f8ff'):
        t = Table(rows, colWidths=[5*cm, 10*cm])
        t.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(0,-1),colors.HexColor('#0a0f2e')),
            ('TEXTCOLOR', (0,0),(0,-1),colors.HexColor('#00d4ff')),
            ('TEXTCOLOR', (1,0),(1,-1),colors.HexColor('#333333')),
            ('FONTNAME',  (0,0),(-1,-1),'Helvetica'),
            ('FONTSIZE',  (0,0),(-1,-1),10),
            ('ROWBACKGROUNDS',(0,0),(-1,-1),[colors.HexColor(alt),colors.white]),
            ('GRID',     (0,0),(-1,-1),0.5,colors.HexColor('#cccccc')),
            ('PADDING',  (0,0),(-1,-1),8),
            ('VALIGN',   (0,0),(-1,-1),'TOP'),
        ]))
        return t

    story.append(Paragraph("Patient Information", H))
    story.append(make_table([
        ["Patient Name", patient.get('username','—')],
        ["Age",          f"{pred.get('age','—')} years"],
        ["BMI",          str(pred.get('bmi','—'))],
        ["Gender",       patient.get('gender','—')],
        ["Family History","Yes" if pred.get('family_history') else "No"],
        ["Report Date",  datetime.now().strftime('%d %b %Y')],
    ]))
    story.append(Spacer(1, 0.3*cm))

    rl   = pred.get('risk_level','—')
    rclr = {'Low Risk':'#00b47a','Medium Risk':'#d4890a','High Risk':'#cc1c1c'}.get(rl,'#333')
    story.append(Paragraph("AI Prediction Result", H))
    pt = Table([
        ["Risk Level",       rl],
        ["DRDI Score",       str(pred.get('drdi_score','—'))],
        ["CNN Probability",  f"{round(pred.get('cnn_prob',0)*100,1)}%"],
        ["ViT Probability",  f"{round(pred.get('vit_prob',0)*100,1)}%"],
        ["DRDI Probability", f"{round(pred.get('drdi_prob',0)*100,1)}%"],
        ["Ridge Type",       str(pred.get('ridge_type','—'))],
        ["Ridge Count",      str(pred.get('ridge_count','—'))],
        ["Inference Mode",   str(pred.get('inference_mode','simulation'))],
    ], colWidths=[5*cm, 10*cm])
    pt.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(0,-1),colors.HexColor('#0a0f2e')),
        ('TEXTCOLOR', (0,0),(0,-1),colors.HexColor('#00d4ff')),
        ('BACKGROUND',(0,0),(1,0),colors.HexColor(rclr)),
        ('TEXTCOLOR', (0,0),(1,0),colors.white),
        ('FONTNAME',  (0,0),(1,0),'Helvetica-Bold'),
        ('TEXTCOLOR', (1,1),(1,-1),colors.HexColor('#333')),
        ('FONTNAME',  (0,1),(-1,-1),'Helvetica'),
        ('FONTSIZE',  (0,0),(-1,-1),10),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#fff8f0'),colors.white]),
        ('GRID',     (0,0),(-1,-1),0.5,colors.HexColor('#cccccc')),
        ('PADDING',  (0,0),(-1,-1),8),
    ]))
    story += [pt, Spacer(1, 0.3*cm)]

    if sugar:
        story.append(Paragraph("Lab Results — Blood Sugar", H))
        s_stat = 'Normal' if sugar.get('sugar_level',0)<100 else ('Pre-diabetic' if sugar.get('sugar_level',0)<126 else 'Diabetic')
        story.append(make_table([
            ["Blood Sugar",  f"{sugar.get('sugar_level','—')} mg/dL"],
            ["Glucose",      f"{sugar.get('glucose_level','—')} mmol/L"],
            ["Status",       s_stat],
            ["Test Date",    str(sugar.get('created_at','—'))[:10]],
        ],'#f0fff4'))
        story.append(Spacer(1, 0.3*cm))

    
    if review and review.get('doctor_reviewed'):
        story.append(Paragraph("Doctor's Review", H))
        dclr = '#cc1c1c' if 'DIABETIC' in str(review.get('final_diagnosis','')).upper() else '#00b47a'
        dt = Table([
            ["Final Diagnosis",  str(review.get('final_diagnosis','Pending'))],
            ["Doctor Notes",     str(review.get('doctor_notes','—'))],
            ["Suggested Tests",  str(review.get('suggested_tests','—'))],
            ["Medication",       str(review.get('medication_advice','—'))],
            ["Review Date",      str(review.get('review_date','—'))[:10]],
        ], colWidths=[5*cm, 10*cm])
        dt.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(0,-1),colors.HexColor('#0a0f2e')),
            ('TEXTCOLOR', (0,0),(0,-1),colors.HexColor('#00d4ff')),
            ('BACKGROUND',(0,0),(1,0),colors.HexColor(dclr)),
            ('TEXTCOLOR', (0,0),(1,0),colors.white),
            ('FONTNAME',  (0,0),(1,0),'Helvetica-Bold'),
            ('TEXTCOLOR', (1,1),(1,-1),colors.HexColor('#333')),
            ('FONTNAME',  (0,1),(-1,-1),'Helvetica'),
            ('FONTSIZE',  (0,0),(-1,-1),10),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#fff0f0'),colors.white]),
            ('GRID',     (0,0),(-1,-1),0.5,colors.HexColor('#cccccc')),
            ('PADDING',  (0,0),(-1,-1),8),
            ('VALIGN',   (0,0),(-1,-1),'TOP'),
        ]))
        story += [dt, Spacer(1, 0.3*cm)]

    dietary = get_dietary(rl)
    story.append(Paragraph("Personalised Recommendations", H))
    rec = [["Category","Recommendations"],
           ["Diet — Eat",   "\n".join(f"• {f}" for f in dietary['foods'])],
           ["Diet — Avoid", "\n".join(f"• {f}" for f in dietary['avoid'])],
           ["Exercise",     "\n".join(f"• {e}" for e in dietary['exercise'])],
           ["Lifestyle",    "\n".join(f"• {l}" for l in dietary['lifestyle'])]]
    if review and review.get('medication_advice'):
        rec.append(["Medication", review['medication_advice']])
    rt = Table(rec, colWidths=[4*cm, 11*cm])
    rt.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#0a0f2e')),
        ('TEXTCOLOR', (0,0),(-1,0),colors.white),
        ('FONTNAME',  (0,0),(-1,0),'Helvetica-Bold'),
        ('BACKGROUND',(0,1),(0,-1),colors.HexColor('#0a0f2e')),
        ('TEXTCOLOR', (0,1),(0,-1),colors.HexColor('#00d4ff')),
        ('TEXTCOLOR', (1,1),(1,-1),colors.HexColor('#333')),
        ('FONTNAME',  (0,1),(-1,-1),'Helvetica'),
        ('FONTSIZE',  (0,0),(-1,-1),9),
        ('VALIGN',    (0,0),(-1,-1),'TOP'),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#f8f8ff'),colors.white]),
        ('GRID',     (0,0),(-1,-1),0.5,colors.HexColor('#cccccc')),
        ('PADDING',  (0,0),(-1,-1),8),
    ]))
    story += [rt, Spacer(1, 0.8*cm),
              HRFlowable(width="100%",thickness=1,color=colors.HexColor('#cccccc')),
              Paragraph("This report is AI-generated. Consult a qualified medical professional for clinical decisions.", FT)]
    doc.build(story)
    return buf.getvalue()

@app.route('/')
def index():
    return redirect(url_for('login'))

@app.route('/register', methods=['GET','POST'])
def register():
    if request.method == 'POST':
        username = request.form['username'].strip()
        email    = request.form['email'].strip()
        password = hash_pw(request.form['password'])
        age      = request.form.get('age', 25)
        gender   = request.form.get('gender','Other')
        db = get_db()
        try:
            db.execute('INSERT INTO users (username,email,password,age,gender) VALUES (?,?,?,?,?)',
                       (username, email, password, age, gender))
            db.commit()
            flash('Registration successful! Please login.','success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username or email already exists.','error')
        finally:
            db.close()
    return render_template('register.html')

@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = hash_pw(request.form['password'])
        db   = get_db()
        user = db.execute('SELECT * FROM users WHERE username=? AND password=?',(username,password)).fetchone()
        db.close()
        if user:
            session['user_id']  = user['id']
            session['username'] = user['username']
            session['role']     = user['role'] or 'patient'
            if session['role'] == 'doctor':
                return redirect(url_for('doctor_dashboard'))
            return redirect(url_for('dashboard'))
        flash('Invalid credentials.','error')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session: return redirect(url_for('login'))
    db = get_db()
    predictions   = db.execute('SELECT * FROM predictions WHERE user_id=? ORDER BY created_at DESC LIMIT 5',(session['user_id'],)).fetchall()
    sugar_records = db.execute('SELECT * FROM sugar_levels WHERE user_id=? ORDER BY created_at DESC LIMIT 5',(session['user_id'],)).fetchall()
    notifications = db.execute('SELECT * FROM notifications WHERE user_id=? ORDER BY sent_at DESC LIMIT 5',(session['user_id'],)).fetchall()
    sugar_map = {}
    for s in db.execute('SELECT * FROM sugar_levels WHERE user_id=?',(session['user_id'],)).fetchall():
        if s['prediction_id']:
            sugar_map[s['prediction_id']] = dict(s)
    db.close()
    return render_template('dashboard.html', predictions=predictions, sugar_records=sugar_records,
                           notifications=notifications, sugar_map=sugar_map)

@app.route('/about')
def about():
    if 'user_id' not in session: return redirect(url_for('login'))
    return render_template('about.html')

@app.route('/prediction', methods=['GET','POST'])
def prediction():
    if 'user_id' not in session: return redirect(url_for('login'))
    if request.method == 'POST':
        if 'fingerprint' not in request.files:
            flash('No file uploaded','error'); return redirect(request.url)
        file = request.files['fingerprint']
        if not file.filename or not allowed_file(file.filename):
            flash('Invalid file type','error'); return redirect(request.url)

        filename = secure_filename(f"{session['user_id']}_{int(datetime.now().timestamp())}_{file.filename}")
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        age            = int(request.form.get('age', 30))
        bmi            = float(request.form.get('bmi', 22.5))
        family_history = 1 if request.form.get('family_history') == 'yes' else 0

        result         = predict_diabetes(image_path=filepath, age=age, bmi=bmi, family_history=family_history)
        ridge_count    = result['ridge_count']
        ridge_type     = result['ridge_type']
        drdi           = result['drdi_score']
        risk_level     = result['risk_level']
        cnn_prob       = result['cnn_prob']
        vit_prob       = result['vit_prob']
        drdi_prob      = result['drdi_prob']
        inference_mode = result['mode']

        db  = get_db()
        cur = db.execute(
            '''INSERT INTO predictions
               (user_id,fingerprint_path,ridge_count,ridge_type,drdi_score,risk_level,
                age,bmi,family_history,cnn_prob,vit_prob,drdi_prob,inference_mode)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)''',
            (session['user_id'],filename,ridge_count,ridge_type,drdi,risk_level,
             age,bmi,family_history,cnn_prob,vit_prob,drdi_prob,inference_mode)
        )
        
        pred_id = cur.lastrowid
        db.commit()
        user = db.execute('SELECT * FROM users WHERE id=?',(session['user_id'],)).fetchone()

        dietary = get_dietary(risk_level)

        notify_risk(risk_level, session['username'], drdi)

        if risk_level == 'High Risk':
            notify_doctor_high_risk(user['username'], drdi, age, bmi)
        elif risk_level == 'Medium Risk':
            notify_doctor_medium_risk(user['username'], drdi, age, bmi)

        db.execute('INSERT INTO notifications (user_id,prediction_id,type,message,email_status) VALUES (?,?,?,?,?)',
                   (session['user_id'], pred_id, risk_level,
                    f'Risk: {risk_level} (DRDI: {drdi})', 'popup'))
        db.execute('UPDATE predictions SET notification_sent=1 WHERE id=?',(pred_id,))
        db.commit(); db.close()

        return render_template('result.html',
            ridge_count=ridge_count, ridge_type=ridge_type,
            drdi=drdi, risk_level=risk_level,
            age=age, bmi=bmi, family_history=family_history,
            dietary=dietary, fingerprint_path=filename,
            cnn_prob=round(cnn_prob*100,1),
            vit_prob=round(vit_prob*100,1),
            drdi_prob=round(drdi_prob*100,1),
            inference_mode=inference_mode,
            pred_id=pred_id,
        )
    return render_template('prediction.html')

@app.route('/sugar', methods=['GET','POST'])
def sugar():
    if 'user_id' not in session: return redirect(url_for('login'))
    db      = get_db()
    records = db.execute('SELECT * FROM sugar_levels WHERE user_id=? ORDER BY created_at DESC',(session['user_id'],)).fetchall()
    comparison = None
    if len(records) >= 2:
        curr = records[0]['sugar_level']; prev = records[1]['sugar_level']
        diff = round(curr-prev,1)
        comparison = {'current':curr,'previous':prev,'diff':diff,
                      'direction':'increase' if diff>0 else 'decrease'}
    if request.method == 'POST':
        pred_id = request.form.get('prediction_id')
        if 'fingerprint' not in request.files:
            flash('No file uploaded','error'); return redirect(request.url)
        file = request.files['fingerprint']
        if not file.filename or not allowed_file(file.filename):
            flash('Invalid file','error'); return redirect(request.url)
        filename = secure_filename(f"sugar_{session['user_id']}_{int(datetime.now().timestamp())}_{file.filename}")
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        result        = predict_sugar(image_path=filepath)
        sugar_level   = result['sugar_level']
        glucose_level = result['glucose_level']
        cnn_prob      = result['cnn_prob']
        inf_mode      = result['mode']
        cur = db.execute(
            'INSERT INTO sugar_levels (user_id,prediction_id,fingerprint_path,sugar_level,glucose_level,cnn_prob,inference_mode) VALUES (?,?,?,?,?,?,?)',
            (session['user_id'],pred_id,filename,sugar_level,glucose_level,cnn_prob,inf_mode)
        )
        sugar_id = cur.lastrowid
        if pred_id:
            db.execute('UPDATE predictions SET sugar_level_id=? WHERE id=? AND user_id=?',
                       (sugar_id,pred_id,session['user_id']))
        db.commit()
        records = db.execute('SELECT * FROM sugar_levels WHERE user_id=? ORDER BY created_at DESC',(session['user_id'],)).fetchall()
        if len(records) >= 2:
            curr = records[0]['sugar_level']; prev = records[1]['sugar_level']
            diff = round(curr-prev,1)
            comparison = {'current':curr,'previous':prev,'diff':diff,
                          'direction':'increase' if diff>0 else 'decrease'}
        risk    = 'Low Risk' if sugar_level<100 else ('Medium Risk' if sugar_level<126 else 'High Risk')
        dietary = get_dietary(risk)
        db.close()
        return render_template('sugar.html', records=records, comparison=comparison,
            new_sugar=sugar_level, new_glucose=glucose_level,
            dietary=dietary, just_uploaded=True, sugar_risk=risk,
            cnn_prob=round(cnn_prob*100,1), inference_mode=inf_mode, sugar_id=sugar_id)
    db.close()
    return render_template('sugar.html', records=records, comparison=comparison)

@app.route('/sugar/confirm/<int:sugar_id>', methods=['POST'])
def confirm_sugar(sugar_id):
    if 'user_id' not in session: return redirect(url_for('login'))
    db = get_db()
    db.execute('UPDATE sugar_levels SET confirmed=1 WHERE id=? AND user_id=?',(sugar_id,session['user_id']))
    db.commit(); db.close()
    flash('Sugar level diagnosis confirmed!','success')
    return redirect(url_for('sugar'))

@app.route('/doctor')
def doctor_dashboard():
    if 'user_id' not in session or session.get('role') != 'doctor':
        flash('Doctor access only. Login with doctor credentials.','error')
        return redirect(url_for('login'))
    db = get_db()
    pending_high   = db.execute('''SELECT p.*,u.username,u.email,u.gender FROM predictions p
                                   JOIN users u ON p.user_id=u.id
                                   WHERE p.risk_level='High Risk' AND p.doctor_reviewed=0
                                   ORDER BY p.created_at DESC''').fetchall()
    pending_medium = db.execute('''SELECT p.*,u.username,u.email,u.gender FROM predictions p
                                   JOIN users u ON p.user_id=u.id
                                   WHERE p.risk_level='Medium Risk' AND p.doctor_reviewed=0
                                   ORDER BY p.created_at DESC''').fetchall()
    reviewed       = db.execute('''SELECT p.*,u.username,u.email FROM predictions p
                                   JOIN users u ON p.user_id=u.id
                                   WHERE p.doctor_reviewed=1
                                   ORDER BY p.review_date DESC LIMIT 20''').fetchall()
  
    all_preds = list(pending_high) + list(pending_medium) + list(reviewed)
    pred_ids  = [p['id'] for p in all_preds]
    sugar_map = {}
    if pred_ids:
        placeholders = ','.join('?' * len(pred_ids))
        sugars = db.execute(
            f'SELECT * FROM sugar_levels WHERE prediction_id IN ({placeholders})', pred_ids
        ).fetchall()
        for s in sugars:
            sugar_map[s['prediction_id']] = dict(s)
    db.close()
    return render_template('doctor_dashboard.html',
                           pending_high=pending_high,
                           pending_medium=pending_medium,
                           reviewed=reviewed,
                           sugar_map=sugar_map)

@app.route('/doctor/review/<int:pred_id>', methods=['GET','POST'])
def doctor_review(pred_id):
    if 'user_id' not in session or session.get('role') != 'doctor':
        flash('Doctor access only.','error'); return redirect(url_for('login'))
    db   = get_db()
    pred = db.execute('''SELECT p.*,u.username,u.email,u.age as u_age,u.gender
                         FROM predictions p JOIN users u ON p.user_id=u.id
                         WHERE p.id=?''',(pred_id,)).fetchone()
    sugar = None
    if pred and pred['sugar_level_id']:
        sugar = db.execute('SELECT * FROM sugar_levels WHERE id=?',(pred['sugar_level_id'],)).fetchone()
    if not pred:
        flash('Prediction not found.','error'); db.close()
        return redirect(url_for('doctor_dashboard'))

    if request.method == 'POST':
        doctor_notes      = request.form.get('doctor_notes','')
        suggested_tests   = request.form.get('suggested_tests','')
        final_diagnosis   = request.form.get('final_diagnosis','')
        medication_advice = request.form.get('medication_advice','')
        review_date       = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        db.execute('''UPDATE predictions SET
                        doctor_reviewed=1, doctor_id=?, doctor_notes=?,
                        suggested_tests=?, final_diagnosis=?,
                        medication_advice=?, review_date=?
                      WHERE id=?''',
                   (session['user_id'], doctor_notes, suggested_tests,
                    final_diagnosis, medication_advice, review_date, pred_id))

        patient = db.execute('SELECT * FROM users WHERE id=?',(pred['user_id'],)).fetchone()

        db.execute('INSERT INTO notifications (user_id,prediction_id,type,message,email_status) VALUES (?,?,?,?,?)',
                   (pred['user_id'], pred_id, 'Doctor Review',
                    f'Doctor reviewed your case. Diagnosis: {final_diagnosis}', 'popup'))
        db.commit(); db.close()
        notify_doctor_review_complete(patient['username'], final_diagnosis)
        return redirect(url_for('doctor_dashboard'))

    db.close()
    dietary = get_dietary(pred['risk_level'])
    return render_template('doctor_review.html', pred=pred, sugar=sugar, dietary=dietary)

@app.route('/report/<int:pred_id>')
def download_report(pred_id):
    if 'user_id' not in session: return redirect(url_for('login'))
    db = get_db()
    if session.get('role') == 'doctor':
        pred = db.execute('SELECT * FROM predictions WHERE id=?',(pred_id,)).fetchone()
    else:
        pred = db.execute('SELECT * FROM predictions WHERE id=? AND user_id=?',(pred_id,session['user_id'])).fetchone()
    if not pred:
        flash('Report not found.','error'); db.close()
        return redirect(url_for('dashboard'))
    patient = db.execute('SELECT * FROM users WHERE id=?',(pred['user_id'],)).fetchone()
    sugar   = None
    if pred['sugar_level_id']:
        sugar = db.execute('SELECT * FROM sugar_levels WHERE id=?',(pred['sugar_level_id'],)).fetchone()
    db.close()
    pdf = generate_pdf(dict(patient), dict(pred), dict(sugar) if sugar else None, dict(pred))
    return send_file(io.BytesIO(pdf), mimetype='application/pdf', as_attachment=True,
                     download_name=f"DiabetAI_Report_{patient['username']}_{pred_id}.pdf")

@app.route('/api/notifications')
def api_notifications():
    if 'user_id' not in session: return jsonify([])
    db    = get_db()
    notes = db.execute('SELECT * FROM notifications WHERE user_id=? ORDER BY sent_at DESC LIMIT 10',(session['user_id'],)).fetchall()
    db.close()
    return jsonify([dict(n) for n in notes])

if __name__ == '__main__':
    app.run(debug=True)