# DiabetAI — Complete Setup Guide

## Project Structure
```
DiabetAI/
├── app.py                  ← Main Flask app
├── ml_inference.py         ← AI model inference
├── train_cnn.py            ← Train CNN model
├── train_vit.py            ← Train ViT model
├── train_drdi.py           ← Train DRDI fusion model
├── fix_database.py         ← Fix DB if doctor dashboard missing
├── requirements.txt
├── models/                 ← Trained models go here
├── dataset/
│   └── train/
│       ├── diabetes/       ← Put diabetic fingerprint images here
│       └── non_diabetes/   ← Put normal fingerprint images here
├── templates/              ← All HTML pages
└── static/                 ← CSS, JS, uploads
```

## Step 1 — Install Dependencies
```bash
pip install -r requirements.txt
```

## Step 2 — Add Your Dataset
Put your fingerprint images in:
- `dataset/train/diabetes/`       ← diabetic images
- `dataset/train/non_diabetes/`   ← normal images

## Step 3 — Train Models (in order)
```bash
python train_cnn.py     # trains models/cnn_model.h5
python train_vit.py     # trains models/vit_model.keras
python train_drdi.py    # trains models/drdi_model.keras
```

## Step 4 — Configure Email
Open `app.py` and update lines 30-32:
```python
SMTP_USER     = 'yourname@gmail.com'
SMTP_PASSWORD = 'your16charapppassword'
EMAIL_FROM    = 'DiabetAI <yourname@gmail.com>'
```
To get Gmail App Password:
1. myaccount.google.com → Security → 2-Step Verification → ON
2. Security → App Passwords → Generate → Copy 16-char password

## Step 5 — Run the App
```bash
python app.py
```
Open browser: http://127.0.0.1:5000

## Step 6 — Fix Doctor Dashboard (if missing)
```bash
python fix_database.py
```

## Login Accounts
| Role    | Username | Password  |
|---------|----------|-----------|
| Patient | Register | Your own  |
| Doctor  | doctor   | doctor123 |

## Test Email
After login, visit: http://127.0.0.1:5000/test-email

## Risk Values for Testing
| Risk    | Age | BMI | Family History |
|---------|-----|-----|---------------|
| Low     | 25  | 21  | No            |
| Medium  | 38  | 27  | No            |
| High    | 55  | 35  | Yes           |

## Email Notifications
- Low Risk   → patient gets wellness email
- Medium Risk → patient gets monitoring email
- High Risk  → patient gets urgent alert + doctor gets notification
- After doctor review → patient gets diagnosis email
