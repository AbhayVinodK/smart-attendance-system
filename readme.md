# 📸 Smart Attendance System

An AI-powered facial recognition attendance system using OpenCV for face detection and FaceNet for face embeddings.

## ✨ Features

- **Face Detection**: OpenCV Haar Cascades
- **Face Recognition**: FaceNet 128D embeddings
- **Matching**: Cosine similarity with adjustable threshold
- **Database**: SQLite for storing face embeddings and attendance
- **UI**: Clean Streamlit interface
- **Export**: CSV/JSON attendance reports

## 🚀 Quick Start

```bash
# Clone repository
git clone https://github.com/yourusername/smart-attendance.git
cd smart-attendance

# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate
# Activate (Mac/Linux)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py