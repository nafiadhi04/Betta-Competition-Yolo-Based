from flask import Flask, render_template, Response, jsonify
import cv2
import time
import csv
import sqlite3
import os
import glob
import math
import torch
from io import StringIO
from datetime import datetime

app = Flask(__name__)

# ================= LOAD YOLOv5 =================
model = torch.hub.load('.', 'custom', path='best_linux.pt', source='local', device='cpu')  # pastikan model berada di direktori yang sama
model.conf = 0.5  # confidence threshold

kamera = None

def get_kamera():
    global kamera
    if kamera is None or not kamera.isOpened():
        kamera = cv2.VideoCapture(0, cv2.CAP_V4L2)
    return kamera

recording_status = False
video_writer = None

if not os.path.exists('rekaman'):
    os.makedirs('rekaman')

# ================= VARIABEL GLOBAL CV =================
# Variabel ini akan diupdate oleh fungsi generate_frames (YOLOv5)
hasil_cv = {
    1: {'panjang': 0.0, 'flaring': "Menunggu Data"},
    2: {'panjang': 0.0, 'flaring': "Menunggu Data"}
}

# ================= KONFIGURASI DATABASE =================
DB_NAME = 'skripsi_data.db'

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS riwayat_pengukuran (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    waktu TEXT,
                    akuarium_id INTEGER,
                    suhu REAL,
                    panjang REAL,
                    flaring TEXT,
                    status_ai TEXT
                )''')
    conn.commit()
    conn.close()

init_db()
last_db_save = time.time()

# ================= KONFIGURASI SENSOR DS18B20 =================
os.system('modprobe w1-gpio')
os.system('modprobe w1-therm')
base_dir = '/sys/bus/w1/devices/'
sensor_folders = glob.glob(base_dir + '28*')

# Konstanta Kalibrasi Regresi Linear (Sesuaikan dengan hasil eksperimen)
KALIBRASI_M = 1.002  
KALIBRASI_C = -0.15  

def baca_suhu_mentah(device_file):
    try:
        f = open(device_file, 'r')
        lines = f.readlines()
        f.close()
        return lines
    except:
        return []

def dapatkan_suhu_ds18b20(akuarium_id):
    if len(sensor_folders) < akuarium_id:
        return 0.0 
    
    device_file = sensor_folders[akuarium_id - 1] + '/w1_slave'
    lines = baca_suhu_mentah(device_file)
    if not lines: return 0.0
    
    while lines[0].strip()[-3:] != 'YES':
        time.sleep(0.2)
        lines = baca_suhu_mentah(device_file)
        
    equals_pos = lines[1].find('t=')
    if equals_pos != -1:
        temp_string = lines[1][equals_pos+2:]
        suhu_mentah_celcius = float(temp_string) / 1000.0
        # Rumus Kalibrasi
        suhu_kalibrasi = (KALIBRASI_M * suhu_mentah_celcius) + KALIBRASI_C
        return round(suhu_kalibrasi, 2)
    return 0.0

# ================= LOGIKA COMPUTER VISION (SESUAI PROPOSAL 3.6.5) =================
def hitung_panjang_ikan(titik_kepala, titik_ekor, W_ref, D_ref):
    """
    W_ref = Lebar/Panjang fisik objek referensi (cm)
    D_ref = Lebar/Panjang objek referensi terukur di layar (piksel)
    """
    # Persamaan 3.1: Euclidean Distance untuk mendapatkan jarak piksel (D_px)
    D_px = math.sqrt((titik_ekor[0] - titik_kepala[0])**2 + (titik_ekor[1] - titik_kepala[1])**2)
    
    # Persamaan 3.2: Konversi Rule of Three untuk mencari Panjang Aktual (L_ikan)
    L_ikan = (W_ref * D_px) / D_ref
    
    return round(L_ikan, 2)

def generate_frames():
    global recording_status, video_writer, hasil_cv
    
    cam = get_kamera()

    W_REF_CM = 5.0
    D_REF_PX = 150.0  

    while True:
        success, frame = cam.read()

        if not success:
            continue

        frame = cv2.resize(frame, (640, 480))

        # YOLO
        results = model(frame)
        detections = results.xyxy[0]

        if len(detections) > 0:
            hasil_cv[1]['flaring'] = "Terdeteksi"
        else:
            hasil_cv[1]['flaring'] = "Tidak"

        for *xyxy, conf, cls in detections:
            x1, y1, x2, y2 = map(int, xyxy)

            label = f"{model.names[int(cls)]} {conf:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(frame, label, (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

            # hitung panjang
            titik_kepala = (x1, y1)
            titik_ekor = (x2, y2)

            panjang = hitung_panjang_ikan(titik_kepala, titik_ekor, W_REF_CM, D_REF_PX)
            hasil_cv[1]['panjang'] = panjang

        # RECORDING
        if recording_status:
            if video_writer is None:
                lebar = int(cam.get(3))
                tinggi = int(cam.get(4))
                waktu_skrg = datetime.now().strftime("%Y%m%d_%H%M%S")
                nama_file = f"rekaman/Sesi_{waktu_skrg}.mp4"
                fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
                video_writer = cv2.VideoWriter(nama_file, fourcc, 20.0, (lebar, tinggi))
            video_writer.write(frame)
        else:
            if video_writer is not None:
                video_writer.release()
                video_writer = None

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        time.sleep(0.03)

# ================= RUTE FLASK (WEB) =================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/toggle_record', methods=['POST'])
def toggle_record():
    global recording_status
    recording_status = not recording_status
    status = "merekam" if recording_status else "berhenti"
    return jsonify({'status': status})

@app.route('/get_data')
def get_data():
    global last_db_save, hasil_cv
    
    def dapatkan_data_kandang(ak_id):
        suhu = dapatkan_suhu_ds18b20(ak_id)
        panjang_riil = hasil_cv[ak_id]['panjang']
        flaring_riil = hasil_cv[ak_id]['flaring']
        
        # IMPLEMENTASI RULE-BASED SYSTEM (SESUAI PROPOSAL 3.9.4.2)
        if suhu == 0.0:
            data = {'suhu': suhu, 'status_ai': "MENUNGGU SENSOR", 'warna': "secondary", 'alert': "Sensor Offline", 'panjang': panjang_riil, 'flaring': flaring_riil}
        
        # Kondisi 1: Filter Suhu Air (Wajib 27°C - 29°C)
        elif suhu < 27.0 or suhu > 29.0:
            data = {'suhu': suhu, 'status_ai': "DITANGGUHKAN", 'warna': "danger", 'alert': "Suhu di Luar 27-29°C", 'panjang': panjang_riil, 'flaring': flaring_riil}
        
        # Kondisi 2: Filter Morfometri (Ikan Wajib >= 3,7 cm)
        elif panjang_riil > 0.0 and panjang_riil < 3.7:
            data = {'suhu': suhu, 'status_ai': "TIDAK SIAP", 'warna': "warning", 'alert': "Belum Matang Fisik (<3.7cm)", 'panjang': panjang_riil, 'flaring': flaring_riil}
        
        # Kondisi 3: Aman (Sistem Aktif Menilai Flaring)
        else:
            data = {'suhu': suhu, 'status_ai': "SISTEM AKTIF", 'warna': "success", 'alert': "Kondisi Ideal", 'panjang': panjang_riil, 'flaring': flaring_riil}

        return data

    data_1 = dapatkan_data_kandang(1)
    data_2 = dapatkan_data_kandang(2)

    # Simpan ke Database Lokal Setiap 5 Detik
    current_time = time.time()
    if current_time - last_db_save >= 5.0:
        waktu_sekarang = datetime.now().strftime("%H:%M:%S")
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        c.execute("INSERT INTO riwayat_pengukuran (waktu, akuarium_id, suhu, panjang, flaring, status_ai) VALUES (?, ?, ?, ?, ?, ?)",
                  (waktu_sekarang, 1, data_1['suhu'], data_1['panjang'], data_1['flaring'], data_1['status_ai']))
        c.execute("INSERT INTO riwayat_pengukuran (waktu, akuarium_id, suhu, panjang, flaring, status_ai) VALUES (?, ?, ?, ?, ?, ?)",
                  (waktu_sekarang, 2, data_2['suhu'], data_2['panjang'], data_2['flaring'], data_2['status_ai']))
        conn.commit()
        conn.close()
        last_db_save = current_time

    return jsonify({'akuarium_1': data_1, 'akuarium_2': data_2})

@app.route('/get_history')
def get_history():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT waktu, akuarium_id, suhu, panjang, flaring, status_ai FROM riwayat_pengukuran ORDER BY id DESC LIMIT 10")
    rows = c.fetchall()
    conn.close()
    return jsonify([{'waktu': r[0], 'akuarium': r[1], 'suhu': r[2], 'panjang': r[3], 'flaring': r[4], 'status_ai': r[5]} for r in rows])

@app.route('/get_chart_data')
def get_chart_data():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT waktu, suhu, panjang FROM riwayat_pengukuran WHERE akuarium_id = 1 ORDER BY id DESC LIMIT 10")
    kandang1 = c.fetchall()[::-1]
    c.execute("SELECT waktu, suhu, panjang FROM riwayat_pengukuran WHERE akuarium_id = 2 ORDER BY id DESC LIMIT 10")
    kandang2 = c.fetchall()[::-1]
    conn.close()
    return jsonify({
        'kandang1': {'labels': [row[0] for row in kandang1], 'suhu': [row[1] for row in kandang1], 'panjang': [row[2] for row in kandang1]},
        'kandang2': {'labels': [row[0] for row in kandang2], 'suhu': [row[1] for row in kandang2], 'panjang': [row[2] for row in kandang2]}
    })

@app.route('/download_metrics')
def download_metrics():
    """Mengunduh Laporan Riwayat Pengambilan Data sebagai CSV untuk Bab 4"""
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT waktu, akuarium_id, suhu, panjang, flaring, status_ai FROM riwayat_pengukuran ORDER BY id ASC")
    rows = c.fetchall()
    conn.close()
    
    def generate_csv():
        data = StringIO()
        writer = csv.writer(data)
        writer.writerow(['LAPORAN RIWAYAT SESI PENGAMBILAN DATA (CV & SENSOR)'])
        writer.writerow(['Tanggal Ekspor:', datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
        writer.writerow([])
        writer.writerow(['Timestamp', 'ID Akuarium', 'Suhu Air (C)', 'Panjang Ikan (cm)', 'Status Flaring', 'Status AI'])
        for row in rows: 
            writer.writerow(row)
        return data.getvalue()
    
    return Response(generate_csv(), mimetype="text/csv", headers={"Content-disposition": "attachment; filename=Riwayat_Sesi_Deteksi.csv"})

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=False)