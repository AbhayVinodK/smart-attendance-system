import sqlite3
import numpy as np

DB_PATH = "attendance.db"

def get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def init_db():
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS students (
        student_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        created_at TEXT DEFAULT (datetime('now'))
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS embeddings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id TEXT NOT NULL,
        embedding BLOB NOT NULL,
        created_at TEXT DEFAULT (datetime('now')),
        FOREIGN KEY(student_id) REFERENCES students(student_id)
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id TEXT NOT NULL,
        date TEXT NOT NULL,
        time TEXT NOT NULL,
        status TEXT DEFAULT 'Present',
        UNIQUE(student_id, date),
        FOREIGN KEY(student_id) REFERENCES students(student_id)
    )
    """)

    conn.commit()
    conn.close()

def upsert_student(student_id: str, name: str):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO students(student_id, name)
        VALUES(?, ?)
        ON CONFLICT(student_id) DO UPDATE SET name=excluded.name
    """, (student_id, name))
    conn.commit()
    conn.close()

def add_embedding(student_id: str, emb: np.ndarray):
    emb = emb.astype(np.float32)
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO embeddings(student_id, embedding)
        VALUES(?, ?)
    """, (student_id, emb.tobytes()))
    conn.commit()
    conn.close()

def load_gallery():
    """
    Returns list of (student_id, name, [emb1, emb2, ...])
    """
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
        SELECT s.student_id, s.name, e.embedding
        FROM students s
        JOIN embeddings e ON e.student_id = s.student_id
    """)
    rows = cur.fetchall()
    conn.close()

    gallery = {}
    for sid, name, blob in rows:
        emb = np.frombuffer(blob, dtype=np.float32)
        if sid not in gallery:
            gallery[sid] = {"name": name, "embs": []}
        gallery[sid]["embs"].append(emb)

    out = []
    for sid, v in gallery.items():
        out.append((sid, v["name"], v["embs"]))
    return out

def mark_attendance(student_id: str, date_str: str, time_str: str):
    conn = get_conn()
    cur = conn.cursor()
    try:
        cur.execute("""
            INSERT INTO attendance(student_id, date, time)
            VALUES(?, ?, ?)
        """, (student_id, date_str, time_str))
        conn.commit()
        conn.close()
        return True, "Attendance marked"
    except sqlite3.IntegrityError:
        conn.close()
        return False, "Already marked today"

def get_attendance(date_str=None):
    conn = get_conn()
    cur = conn.cursor()

    if date_str:
        cur.execute("""
            SELECT a.date, a.time, a.student_id, s.name, a.status
            FROM attendance a
            JOIN students s ON s.student_id = a.student_id
            WHERE a.date=?
            ORDER BY a.time DESC
        """, (date_str,))
    else:
        cur.execute("""
            SELECT a.date, a.time, a.student_id, s.name, a.status
            FROM attendance a
            JOIN students s ON s.student_id = a.student_id
            ORDER BY a.date DESC, a.time DESC
        """)
    rows = cur.fetchall()
    conn.close()
    return rows
