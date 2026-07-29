import os
import cv2
import sqlite3
import base64
import threading
import time
import numpy as np
import face_recognition
from datetime import datetime
from flask import Flask, render_template, Response, request, redirect, url_for, flash, session, send_from_directory

app = Flask(__name__)
app.secret_key = "enterprise_biotrack_secure_hash_string"

DB_PATH = "database.db"
FACES_DIR = os.path.join("static", "registered_faces")
os.makedirs(FACES_DIR, exist_ok=True)

# --- DATABASE SETUP ---
def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            role TEXT NOT NULL,
            identifier TEXT UNIQUE NOT NULL,
            batch TEXT NOT NULL,
            password TEXT NOT NULL
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            timestamp TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    ''')
    
    # Pre-configure Admin & Teacher Accounts
    cursor.execute('''
        INSERT OR IGNORE INTO users (id, name, role, identifier, batch, password)
        VALUES (1, 'College Principal', 'Admin', 'admin', 'Management', 'admin123')
    ''')
    cursor.execute('''
        INSERT OR IGNORE INTO users (id, name, role, identifier, batch, password)
        VALUES (2, 'Classroom Faculty', 'Teacher', 'teacher', 'Faculty Staff', 'teacher123')
    ''')
    
    conn.commit()
    conn.close()

init_db()

# --- MULTI-VARIANT BIOMETRIC CACHE ---
known_face_encodings = []
known_face_ids = []
biometric_lock = threading.Lock() 

def load_face_encodings_cache():
    global known_face_encodings, known_face_ids
    with biometric_lock:
        known_face_encodings = []
        known_face_ids = []
        
        conn = get_db_connection()
        users = conn.execute('SELECT id, identifier, role FROM users').fetchall()
        conn.close()
        
        for user in users:
            filename = f"{user['identifier']}_{user['role']}.jpg"
            filepath = os.path.join(FACES_DIR, filename)
            if os.path.exists(filepath):
                try:
                    img = face_recognition.load_image_file(filepath)
                    encs = face_recognition.face_encodings(img)
                    if encs:
                        known_face_encodings.append(encs[0])
                        known_face_ids.append(user['id'])
                        
                        variant_img = cv2.bilateralFilter(img.copy(), 9, 75, 75)
                        v_encs = face_recognition.face_encodings(variant_img)
                        if v_encs:
                            known_face_encodings.append(v_encs[0])
                            known_face_ids.append(user['id'])
                            
                        h, w, _ = img.shape
                        angle_img = cv2.resize(img, (int(w * 0.85), h))
                        padding = np.zeros((h, w - int(w * 0.85), 3), dtype=np.uint8)
                        angle_img = np.hstack((angle_img, padding))
                        a_encs = face_recognition.face_encodings(angle_img)
                        if a_encs:
                            known_face_encodings.append(a_encs[0])
                            known_face_ids.append(user['id'])
                except Exception as e:
                    print(f"Biometric indexing skip on {filename}: {e}")

load_face_encodings_cache()

# --- ACCELERATED CAMERA RENDERING MATRIX ---
global_video_capture = cv2.VideoCapture(0, cv2.CAP_DSHOW)
global_video_capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
global_video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
global_video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

latest_frame = None
display_frame = None  
thread_lock = threading.Lock()
is_running = True
pause_camera_threads = False

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))

def unified_face_processor_worker():
    global latest_frame, display_frame, pause_camera_threads, is_running
    while is_running:
        if pause_camera_threads:
            time.sleep(0.1)
            continue
            
        frame_copy = None
        with thread_lock:
            if latest_frame is not None:
                frame_copy = latest_frame.copy()
        
        if frame_copy is None:
            time.sleep(0.02)
            continue
            
        lab = cv2.cvtColor(frame_copy, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        cl = clahe.apply(l)
        limg = cv2.merge((cl,a,b))
        enhanced_frame = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        
        small_frame = cv2.resize(enhanced_frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        
        locations = face_recognition.face_locations(rgb_small_frame, model="hog")
        encodings = face_recognition.face_encodings(rgb_small_frame, locations)
        
        canvas_frame = frame_copy.copy()
        conn = get_db_connection()
        
        with biometric_lock:
            local_encs = list(known_face_encodings)
            local_ids = list(known_face_ids)
            
        for (top, right, bottom, left), encoding in zip(locations, encodings):
            matched_user_id = None
            display_text = "Unknown"
            box_color = (117, 117, 117) 
            
            if len(local_encs) > 0:
                matches = face_recognition.compare_faces(local_encs, encoding, tolerance=0.50)
                distances = face_recognition.face_distance(local_encs, encoding)
                
                if len(distances) > 0:
                    best_match_idx = np.argmin(distances)
                    if matches[best_match_idx]:
                        matched_user_id = local_ids[best_match_idx]
            
            if matched_user_id:
                try:
                    user_record = conn.execute('SELECT name, role FROM users WHERE id = ?', (matched_user_id,)).fetchone()
                    if user_record:
                        box_color = (46, 204, 113) 
                        display_text = f"{user_record['name']} ({user_record['role']})"
                        
                        today_date = datetime.now().strftime("%Y-%m-%d")
                        already_logged = conn.execute('''
                            SELECT 1 FROM attendance WHERE user_id = ? AND timestamp LIKE ?
                        ''', (matched_user_id, f"{today_date}%")).fetchone()
                        
                        if not already_logged:
                            conn.execute('INSERT INTO attendance (user_id, timestamp) VALUES (?, ?)', 
                                         (matched_user_id, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
                            conn.commit()
                except Exception:
                    pass
            
            t, r, b, l = top * 4, right * 4, bottom * 4, left * 4
            cv2.rectangle(canvas_frame, (l, t), (r, b), box_color, 2)
            cv2.rectangle(canvas_frame, (l, b - 25), (r, b), box_color, cv2.FILLED)
            cv2.putText(canvas_frame, display_text, (l + 6, b - 8), cv2.FONT_HERSHEY_DUPLEX, 0.45, (255, 255, 255), 1)
            
        conn.close()
        
        with thread_lock:
            display_frame = canvas_frame.copy()
            
        time.sleep(0.033)

threading.Thread(target=unified_face_processor_worker, daemon=True).start()

def generate_video_stream():
    global latest_frame, display_frame, global_video_capture, pause_camera_threads
    while True:
        start_time = time.time()
        if pause_camera_threads:
            time.sleep(0.1)
            continue
            
        if not global_video_capture.isOpened():
            global_video_capture.open(0, cv2.CAP_DSHOW)
            global_video_capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            global_video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            global_video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            time.sleep(0.1)

        success, frame = global_video_capture.read()
        if not success:
            time.sleep(0.01)
            continue
            
        with thread_lock:
            latest_frame = frame.copy()
            render_target = display_frame.copy() if display_frame is not None else frame.copy()
            
        ret, buffer = cv2.imencode('.jpg', render_target, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        
        processing_time = time.time() - start_time
        sleep_duration = max(0.066 - processing_time, 0)
        time.sleep(sleep_duration)

# --- ROUTING & ROLE PERMISSIONS ---
@app.route('/')
def root_redirect():
    if 'user_id' in session:
        if session.get('role') == 'Admin':
            return redirect(url_for('dashboard'))
        return redirect(url_for('detect'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        identifier = request.form.get('identifier').strip()
        password = request.form.get('password').strip()
        role = request.form.get('role')
        
        # Admin Credentials Verification
        if identifier == 'admin' and password == 'admin123' and role == 'Admin':
            session['user_id'] = 1
            session['name'] = 'College Principal'
            session['role'] = 'Admin'
            session['identifier'] = 'admin'
            flash("Welcome Principal. Admin Panel Loaded.", "success")
            return redirect(url_for('dashboard'))

        # Teacher Credentials Verification
        if identifier == 'teacher' and password == 'teacher123' and role == 'Teacher':
            session['user_id'] = 2
            session['name'] = 'Classroom Faculty'
            session['role'] = 'Teacher'
            session['identifier'] = 'teacher'
            flash("Welcome Faculty Member. Classroom Terminal Active.", "success")
            return redirect(url_for('detect'))
            
        conn = get_db_connection()
        user = conn.execute('SELECT * FROM users WHERE identifier = ? AND role = ?', (identifier, role)).fetchone()
        conn.close()
        
        if user and user['password'] == password:
            session['user_id'] = user['id']
            session['name'] = user['name']
            session['role'] = user['role']
            session['identifier'] = user['identifier']
            flash(f"Welcome back, {user['name']}!", "success")
            
            if user['role'] == 'Admin':
                return redirect(url_for('dashboard'))
            else:
                return redirect(url_for('detect'))
        else:
            flash("Invalid credentials or role selection.", "danger")
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash("Session terminated securely.", "success")
    return redirect(url_for('login'))

@app.route('/dashboard')
def dashboard():
    global pause_camera_threads
    if 'user_id' not in session: return redirect(url_for('login'))
    
    if session.get('role') != 'Admin':
        flash("Access Denied: Master Dashboard is restricted to Admin/Principal.", "danger")
        return redirect(url_for('detect'))
        
    pause_camera_threads = False
    
    try:
        conn = get_db_connection()
        total_users_row = conn.execute('SELECT COUNT(*) FROM users').fetchone()
        total_users = total_users_row[0] if total_users_row else 0
        
        total_logs_row = conn.execute('SELECT COUNT(*) FROM attendance').fetchone()
        total_logs = total_logs_row[0] if total_logs_row else 0
        
        recent_logs = conn.execute('''
            SELECT u.name, u.role, u.identifier, a.timestamp 
            FROM attendance a JOIN users u ON a.user_id = u.id 
            ORDER BY a.id DESC LIMIT 5
        ''').fetchall()
        conn.close()
        return render_template('dashboard.html', total_users=total_users, total_logs=total_logs, recent_logs=recent_logs)
    except Exception as e:
        session.clear()
        flash("Session expired. Please sign in again.", "danger")
        return redirect(url_for('login'))

@app.route('/detect')
def detect():
    global pause_camera_threads
    if 'user_id' not in session: return redirect(url_for('login'))
    pause_camera_threads = False
    return render_template('detect.html')

@app.route('/video_feed')
def video_feed():
    if 'user_id' not in session: return Response(status=403)
    return Response(generate_video_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/register', methods=['GET', 'POST'])
def register():
    global pause_camera_threads, global_video_capture
    if 'user_id' not in session: return redirect(url_for('login'))
    
    if session.get('role') != 'Admin':
        flash("Access Denied: Profile registration requires Admin privileges.", "danger")
        return redirect(url_for('detect'))
    
    pause_camera_threads = True
    if global_video_capture.isOpened():
        global_video_capture.release()

    if request.method == 'POST':
        name = request.form.get('name').strip()
        role = request.form.get('role')
        identifier = request.form.get('identifier').strip()
        batch = request.form.get('batch').strip()
        password = request.form.get('password').strip()
        image_data = request.form.get('image_data')
        
        if not (name and identifier and batch and password and image_data):
            flash("All data fields and camera image capture required.", "danger")
            return redirect(url_for('register'))
            
        try:
            header, encoded = image_data.split(",", 1)
            binary_img = base64.b64decode(encoded)
            nparr = np.frombuffer(binary_img, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            conn = get_db_connection()
            conn.execute('INSERT INTO users (name, role, identifier, batch, password) VALUES (?, ?, ?, ?, ?)',
                         (name, role, identifier, batch, password))
            conn.commit()
            conn.close()
            
            filename = f"{identifier}_{role}.jpg"
            cv2.imwrite(os.path.join(FACES_DIR, filename), frame)
            
            threading.Thread(target=load_face_encodings_cache, daemon=True).start()
            
            pause_camera_threads = False
            flash(f"Profile {identifier} successfully registered.", "success")
            return redirect(url_for('members'))
            
        except sqlite3.IntegrityError:
            flash("Identifier ID already exists in system database.", "danger")
        except Exception as e:
            flash(f"Registration failure: {str(e)}", "danger")
            
    return render_template('register.html')

@app.route('/members')
def members():
    global pause_camera_threads
    if 'user_id' not in session: return redirect(url_for('login'))
    pause_camera_threads = False
    
    conn = get_db_connection()
    user_list = conn.execute('SELECT name, role, identifier, batch FROM users ORDER BY id DESC').fetchall()
    conn.close()
    return render_template('members.html', users=user_list)

@app.route('/delete_member/<identifier>/<role>', methods=['POST'])
def delete_member(identifier, role):
    if 'user_id' not in session: return redirect(url_for('login'))
    
    if session.get('role') != 'Admin':
        flash("Access Denied: Only Admin can delete user profiles.", "danger")
        return redirect(url_for('members'))

    try:
        conn = get_db_connection()
        user = conn.execute('SELECT id FROM users WHERE identifier = ? AND role = ?', (identifier, role)).fetchone()
        
        if user:
            user_id = user['id']
            conn.execute('DELETE FROM attendance WHERE user_id = ?', (user_id,))
            conn.execute('DELETE FROM users WHERE id = ?', (user_id,))
            conn.commit()
            
            filename = f"{identifier}_{role}.jpg"
            filepath = os.path.join(FACES_DIR, filename)
            
            if os.path.exists(filepath):
                try:
                    os.remove(filepath)
                except OSError:
                    pass 
                
            load_face_encodings_cache()
            flash(f"Purged profile [{identifier}] from active database.", "success")
        conn.close()
    except Exception as e:
        flash(f"Operation failed: {str(e)}", "danger")
    return redirect(url_for('members'))

@app.route('/registered_faces/<filename>')
def serve_registered_image(filename):
    return send_from_directory(FACES_DIR, filename)

if __name__ == '__main__':
    app.run(host='localhost', debug=True, port=5000, use_reloader=False)