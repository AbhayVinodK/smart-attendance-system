# face_utils_fixed.py
import cv2
import numpy as np
from keras_facenet import FaceNet

# Use OpenCV's built-in face detector instead of MTCNN
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
embedder = FaceNet()

def get_faces_and_embeddings(frame_bgr):
    """Detect faces using OpenCV and get embeddings"""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    results = []
    for (x, y, w, h) in faces:
        face = frame_bgr[y:y+h, x:x+w]
        if face.size == 0:
            continue
            
        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face_resized = cv2.resize(face_rgb, (160, 160))
        
        emb = embedder.embeddings([face_resized])[0].astype(np.float32)
        results.append({"box": [x, y, w, h], "embedding": emb})
    
    return results

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-9)
    b = b / (np.linalg.norm(b) + 1e-9)
    return float(np.dot(a, b))

def find_match(face_emb: np.ndarray, gallery, threshold=0.60):
    best_name, best_id, best_dept, best_score = "Unknown", None, None, -1.0

    for uid, name, dept, embs in gallery:
        if not embs:
            continue
        score = max(cosine_similarity(face_emb, e) for e in embs)

        if score > best_score:
            best_score = score
            best_name = name
            best_id = uid
            best_dept = dept

    if best_score >= threshold:
        return best_name, best_id, best_dept, best_score

    return "Unknown", None, None, best_score