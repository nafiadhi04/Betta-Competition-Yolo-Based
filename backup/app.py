from flask import Flask, render_template, Response, jsonify, send_file
import cv2
import time
import csv
import threading
import mysql.connector
import os
import glob
import math
import torch
from io import StringIO
from datetime import datetime
import pathlib
import platform
import sys

if platform.system() == 'Linux':
    # Patch standar untuk Python 3.12 ke bawah
    pathlib.WindowsPath = pathlib.PosixPath

    # Patch paksa untuk internal module Python 3.13+
    if sys.version_info >= (3, 13):
        try:
            import pathlib._local
            pathlib._local.WindowsPath = pathlib.PosixPath
        except ImportError:
            pass
app = Flask(__name__)

# ================= PATH ABSOLUT UNTUK REKAMAN =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REKAMAN_DIR = os.path.join(BASE_DIR, 'rekaman')

# Folder rekaman akan selalu dibuat di dalam folder yang sama dengan app.py
if not os.path.exists(REKAMAN_DIR):
    os.makedirs(REKAMAN_DIR)

# ================= KONFIGURASI AKSES DATABASE MYSQL =================
MYSQL_HOST = "localhost"
MYSQL_USER = "pi_user"
MYSQL_PASSWORD = "rahasia123"
MYSQL_DB = "skripsi_cupang"

# ================= LOAD YOLOv5 =================
model = torch.hub.load('.', 'custom', path='best_linux.pt', source='local', device='cpu')  
model.conf = 0.35  # confidence threshold (diturunkan agar deteksi flaring lebih sensitif)

kamera = None

def get_kamera():
    global kamera
    if kamera is None or not kamera.isOpened():
        kamera = cv2.VideoCapture(0, cv2.CAP_V4L2)
    return kamera

# ================= VARIABEL GLOBAL SESI REKAMAN =================
recording_status     = False
pending_start        = False   # generator akan mulai rekaman pada iterasi berikutnya
video_writer         = None
nama_file_sesi_sekarang = ""
show_annotation      = False
recording_start_time = 0.0    # diset OLEH GENERATOR saat frame pertama ditulis
recording_stop_time  = 0.0    # diset OLEH GENERATOR saat frame terakhir ditulis
reenc_status = {'state': 'idle', 'fps': 0.0, 'frames': 0}

metrik_sesi = {
    1: {'suhu_list': [], 'panjang_list': [], 'frame_flaring_count': 0},
    2: {'suhu_list': [], 'panjang_list': [], 'frame_flaring_count': 0},
    'total_frames_aktif': 0,
    'true_fps'          : 1.0,
    'elapsed_detik'     : 0.0,
    'data_rekaman'      : []   # list dict per sampel: {t, suhu1, suhu2, panjang1, panjang2, flaring1, flaring2}
}

# ================= VARIABEL GLOBAL CV =================
hasil_cv = {
    1: {'panjang': 0.0, 'flaring': "Tidak", 'durasi_flaring': 0.0},
    2: {'panjang': 0.0, 'flaring': "Tidak", 'durasi_flaring': 0.0}
}

# ================= BUFFER KONTINUITAS FLARING =================
# Jika YOLO gagal mendeteksi sesaat, flaring masih dianggap aktif
# selama FLARING_TIMEOUT detik sejak deteksi terakhir yang berhasil.
FLARING_TIMEOUT = 2.0  # detik toleransi gap deteksi
last_flaring_time = {1: 0.0, 2: 0.0}   # waktu terakhir YOLO berhasil deteksi flaring
flaring_aktif = {1: False, 2: False}    # apakah episode flaring sedang berjalan

# ================= KONFIGURASI DATABASE MYSQL =================
def get_db_connection():
    return mysql.connector.connect(
        host=MYSQL_HOST,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database=MYSQL_DB
    )

def init_db():
    conn = mysql.connector.connect(host=MYSQL_HOST, user=MYSQL_USER, password=MYSQL_PASSWORD)
    c = conn.cursor()
    c.execute(f"CREATE DATABASE IF NOT EXISTS {MYSQL_DB}")
    c.execute(f"USE {MYSQL_DB}")
    c.execute('''CREATE TABLE IF NOT EXISTS riwayat_pengukuran (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    waktu VARCHAR(20),
                    akuarium_id INT,
                    suhu REAL,
                    panjang REAL,
                    flaring VARCHAR(20),
                    status_ai VARCHAR(50)
                )''')
    conn.commit()
    conn.close()

init_db()
last_db_save = time.time()

# ================= KONFIGURASI SENSOR DS18B20 =================
os.system('modprobe w1-gpio')
os.system('modprobe w1-therm')

def dapatkan_suhu_ds18b20(akuarium_id):
    base_dir = '/sys/bus/w1/devices/'
    sensor_folders = glob.glob(base_dir + '28*')
    sensor_folders.sort()  # Mengunci urutan sensor Kiri & Kanan
    
    if len(sensor_folders) < akuarium_id:
        return 0.0 
    
    device_file = sensor_folders[akuarium_id - 1] + '/w1_slave'
    
    try:
        with open(device_file, 'r') as f:
            lines = f.readlines()
        
        if not lines or lines[0].strip()[-3:] != 'YES':
            return 0.0
            
        equals_pos = lines[1].find('t=')
        if equals_pos != -1:
            temp_string = lines[1][equals_pos+2:]
            temp_raw = float(temp_string) / 1000.0
            
            # --- PENERAPAN RUMUS REGRESI LINEAR (HASIL KALIBRASI TERBARU) ---
            if akuarium_id == 1:
                suhu_terkalibrasi = (1.023 * temp_raw) - 0.622
            else:
                suhu_terkalibrasi = (1.047 * temp_raw) - 1.589
            
            return round(suhu_terkalibrasi, 2)
    except:
        return 0.0
    return 0.0

# ================= SENSOR CACHE (NON-BLOCKING) =================
# DS18B20 butuh ~750ms per pembacaan (konversi ADC).
# Agar generate_frames() TIDAK diblokir, baca sensor di background thread
# dan simpan ke cache. Generator cukup baca sensor_cache (instan).
sensor_cache = {1: 0.0, 2: 0.0}

def _sensor_background_reader():
    """Loop selamanya: baca DS18B20 dan update sensor_cache."""
    while True:
        try:
            sensor_cache[1] = dapatkan_suhu_ds18b20(1)
            sensor_cache[2] = dapatkan_suhu_ds18b20(2)
        except Exception:
            pass
        time.sleep(0.8)   # jeda >=750ms (ADC DS18B20) + margin

threading.Thread(target=_sensor_background_reader, daemon=True).start()


# ================= LOGIKA COMPUTER VISION =================
def hitung_panjang_ikan(titik_kepala, titik_ekor, W_ref, D_ref):
    D_px = math.sqrt((titik_ekor[0] - titik_kepala[0])**2 + (titik_ekor[1] - titik_kepala[1])**2)
    L_ikan = (W_ref * D_px) / D_ref
    return round(L_ikan, 2)

def generate_frames():
    global recording_status, pending_start, video_writer, hasil_cv, metrik_sesi
    global nama_file_sesi_sekarang, last_flaring_time, flaring_aktif, show_annotation
    global recording_start_time, recording_stop_time

    cam = get_kamera()
    W_REF_CM = 2.7
    D_REF_PX = 80

    last_detections = []
    frame_count = 0
    last_frame_time = time.time()
    last_sample_time = -1.0   # waktu sampling terakhir; -1 = belum pernah

    while True:
        success, frame = cam.read()
        if not success:
            continue

        now = time.time()
        dt = now - last_frame_time
        last_frame_time = now

        frame = cv2.resize(frame, (640, 480))

        # ---- FRAME BERSIH: salinan tanpa anotasi, untuk rekaman & evaluasi YOLO ----
        frame_clean = frame.copy()

        frame_count += 1

        img_yolo = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Jalankan YOLO setiap 3 frame, tapi jangan reset status flaring di sini
        yolo_detected_flaring = {1: False, 2: False}
        if frame_count % 3 == 0:
            results = model(img_yolo)
            last_detections = results.xyxy[0]

        for *xyxy, conf, cls in last_detections:
            x1, y1, x2, y2 = map(int, xyxy)
            x_center = (x1 + x2) // 2
            ak_id = 1 if x_center < 320 else 2

            # ---- Gambar anotasi HANYA ke frame anotasi (bukan frame_clean) ----
            label = f"{model.names[int(cls)]} {conf:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            panjang = hitung_panjang_ikan((x1, y1), (x2, y2), W_REF_CM, D_REF_PX)

            if frame_count % 3 == 0:
                hasil_cv[ak_id]['panjang'] = panjang
                last_flaring_time[ak_id] = now
                yolo_detected_flaring[ak_id] = True

        # ======= LOGIKA BUFFER KONTINUITAS FLARING =======
        for ak_id in [1, 2]:
            gap_sejak_deteksi = now - last_flaring_time[ak_id]
            if gap_sejak_deteksi <= FLARING_TIMEOUT:
                hasil_cv[ak_id]['flaring'] = "Terdeteksi"
                flaring_aktif[ak_id] = True
                hasil_cv[ak_id]['durasi_flaring'] += dt
            else:
                hasil_cv[ak_id]['flaring'] = "Tidak"
                flaring_aktif[ak_id] = False

        # Garis pemisah akuarium hanya pada frame anotasi
        cv2.line(frame, (320, 0), (320, 480), (255, 0, 0), 1)

        # ================= LOGIKA PEREKAMAN =================
        # Deteksi pending_start: generator mulai rekaman segera setelah toggle_record START
        if pending_start and not recording_status:
            recording_status     = True
            pending_start        = False
            last_sample_time     = -1.0   # reset agar baris pertama langsung tercatat di detik ke-0
            recording_start_time = time.time()
            lebar, tinggi = 640, 480
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            video_writer = cv2.VideoWriter(
                nama_file_sesi_sekarang + ".avi", fourcc, 25.0, (lebar, tinggi)
            )
            print(f"[INFO] Rekaman DIMULAI oleh generator | start_time={recording_start_time:.3f}")

        if recording_status:
            video_writer.write(frame_clean)
            metrik_sesi['total_frames_aktif'] += 1

            if flaring_aktif[1]: metrik_sesi[1]['frame_flaring_count'] += 1
            if flaring_aktif[2]: metrik_sesi[2]['frame_flaring_count'] += 1

            t_rel = round(now - recording_start_time, 1)
            if t_rel - last_sample_time >= 1.0:   # rekam data setiap 1 detik
                last_sample_time = t_rel
                s1 = sensor_cache[1]   # baca cache — NON-BLOCKING (< 1 mikro detik)
                s2 = sensor_cache[2]   # baca cache — NON-BLOCKING (< 1 mikro detik)
                p1 = hasil_cv[1]['panjang']
                p2 = hasil_cv[2]['panjang']
                f1 = 'Ya' if flaring_aktif[1] else 'Tidak'
                f2 = 'Ya' if flaring_aktif[2] else 'Tidak'

                metrik_sesi[1]['suhu_list'].append(s1)
                metrik_sesi[2]['suhu_list'].append(s2)
                metrik_sesi[1]['panjang_list'].append(p1)
                metrik_sesi[2]['panjang_list'].append(p2)
                metrik_sesi['data_rekaman'].append({
                    't': t_rel,
                    'suhu1': s1,    'suhu2': s2,
                    'panjang1': p1, 'panjang2': p2,
                    'flaring1': f1, 'flaring2': f2
                })
        else:
            if video_writer is not None:
                recording_stop_time = time.time()   # AKURAT: diset saat frame terakhir ditulis
                video_writer.release()
                video_writer = None
                print(f"[INFO] Rekaman BERHENTI oleh generator | stop_time={recording_stop_time:.3f}")
                print(f"[INFO] Durasi akurat generator: {recording_stop_time - recording_start_time:.1f}s")

        # ---- Pilih frame yang dikirim ke browser berdasarkan toggle anotasi ----
        frame_output = frame if show_annotation else frame_clean
        ret, buffer = cv2.imencode('.jpg', frame_output)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ================= RE-ENCODE VIDEO DENGAN FPS BENAR =================
def reenkode_video_fps(path_tanpa_ekstensi, start_time, stop_time):
    """
    Hitung true_fps dari:
      - frame count  : dibaca langsung dari file video (PASTI benar)
      - elapsed      : wall-clock stop_time - start_time (PASTI benar)
    Kemudian re-encode video dengan true_fps tersebut.
    """
    global reenc_status
    input_path = path_tanpa_ekstensi + ".avi"
    temp_path  = path_tanpa_ekstensi + "_reenc.avi"

    # Tunggu video_writer selesai melepas file
    time.sleep(1.0)

    reenc_status = {'state': 'processing', 'fps': 0.0, 'frames': 0}

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"[ERROR] Tidak bisa membuka video: {input_path}")
        reenc_status = {'state': 'error', 'fps': 0.0, 'frames': 0}
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # ---- HITUNG frame count aktual dengan membaca file (bukan counter) ----
    frame_count_file = 0
    while True:
        ret, _ = cap.read()
        if not ret:
            break
        frame_count_file += 1
    cap.release()

    elapsed = stop_time - start_time
    print(f"[INFO] Re-encode | File frames: {frame_count_file} | Elapsed: {elapsed:.1f}s")

    if elapsed <= 0 or frame_count_file <= 0:
        reenc_status = {'state': 'error', 'fps': 0.0, 'frames': frame_count_file}
        print(f"[ERROR] Data tidak valid: elapsed={elapsed}, frames={frame_count_file}")
        return

    # true_fps = jumlah_frame_nyata / durasi_rekaman_nyata — formula PASTI benar
    true_fps = frame_count_file / elapsed
    true_fps = round(max(0.5, min(30.0, true_fps)), 3)
    print(f"[INFO] True FPS = {frame_count_file} / {elapsed:.1f}s = {true_fps:.3f}")

    # ---- Re-encode dengan true_fps ----
    cap2 = cv2.VideoCapture(input_path)
    out  = cv2.VideoWriter(temp_path, cv2.VideoWriter_fourcc(*'XVID'), true_fps, (w, h))

    frame_count_re = 0
    while True:
        ret, frm = cap2.read()
        if not ret:
            break
        out.write(frm)
        frame_count_re += 1

    cap2.release()
    out.release()

    try:
        os.replace(temp_path, input_path)
        reenc_status = {'state': 'done', 'fps': true_fps, 'frames': frame_count_re}
        # Update metrik_sesi agar CSV yang dibuat sesudahnya pakai data AKURAT dari file
        metrik_sesi['true_fps']           = true_fps
        metrik_sesi['total_frames_aktif'] = frame_count_file  # frame nyata dari file
        print(f"[INFO] Re-encode selesai: {frame_count_re} frame @ {true_fps:.3f} fps → durasi ~{frame_count_re/true_fps:.0f}s")
    except Exception as e:
        reenc_status = {'state': 'error', 'fps': true_fps, 'frames': frame_count_re}
        print(f"[ERROR] Gagal mengganti file video: {e}")


def _proses_pasca_rekaman(nama_sesi):
    """
    Background thread setelah stop: tunggu generator selesai → re-encode → CSV.
    Timing diambil langsung dari recording_start_time & recording_stop_time yang
    diset OLEH GENERATOR (bukan route handler), sehingga akurat.
    """
    import copy

    # Tunggu generator benar-benar melepas video_writer dan set recording_stop_time
    # recording_stop_time diset 0.0 saat init; generator akan mengisinya saat selesai
    for _ in range(40):   # tunggu max 8 detik (40 × 0.2s)
        if recording_stop_time > recording_start_time:
            break
        time.sleep(0.2)
    else:
        print("[WARNING] Generator belum set stop_time setelah 8 detik, pakai time.time()")

    start_t = recording_start_time
    stop_t  = recording_stop_time if recording_stop_time > recording_start_time else time.time()
    elapsed = stop_t - start_t

    # Update metrik elapsed SEBELUM snapshot
    metrik_sesi['elapsed_detik'] = round(elapsed, 1)

    metrik_snapshot = copy.deepcopy(metrik_sesi)

    reenkode_video_fps(nama_sesi, start_t, stop_t)   # update reenc_status

    metrik_snapshot['true_fps']           = reenc_status.get('fps', metrik_snapshot.get('true_fps', 1.0))
    metrik_snapshot['total_frames_aktif'] = reenc_status.get('frames', metrik_snapshot['total_frames_aktif'])

    simpan_csv_dari_snapshot(nama_sesi, metrik_snapshot)


def simpan_csv_dari_snapshot(nama_sesi, snap):
    """Buat CSV: data rekaman lengkap per titik sampel + ringkasan di bawah."""
    if not nama_sesi:
        return

    csv_path = nama_sesi + ".csv"
    try:
        def avg(lst):
            valid = [n for n in lst if n > 0.0]
            return round(sum(valid) / len(valid), 2) if valid else 0.0

        true_fps      = snap.get('true_fps', 1.0)
        elapsed_detik = snap.get('elapsed_detik', 0.0)
        total_frames  = snap['total_frames_aktif']
        data_rekaman  = snap.get('data_rekaman', [])

        durasi_flaring_1 = round(snap[1]['frame_flaring_count'] / true_fps, 2) if true_fps > 0 else 0.0
        durasi_flaring_2 = round(snap[2]['frame_flaring_count'] / true_fps, 2) if true_fps > 0 else 0.0

        BATAS = 300.0
        vonis_1 = "SIAP LOMBA" if durasi_flaring_1 >= BATAS else "TIDAK SIAP (<5 Mnt)"
        vonis_2 = "SIAP LOMBA" if durasi_flaring_2 >= BATAS else "TIDAK SIAP (<5 Mnt)"

        dur_mm = int(elapsed_detik // 60)
        dur_ss = int(elapsed_detik % 60)

        with open(csv_path, mode='w', newline='', encoding='utf-8-sig') as file:
            writer = csv.writer(file)

            # ---- HEADER ----
            writer.writerow(['LAPORAN EVALUASI PERFORMA SESI REKAMAN UJI IKAN CUPANG'])
            writer.writerow(['Waktu Mulai Rekam',   snap.get('waktu_mulai', '-')])
            writer.writerow(['Waktu Selesai Rekam', datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
            writer.writerow(['File Video',          os.path.basename(nama_sesi) + ".avi"])
            writer.writerow(['Durasi Rekaman',      f"{elapsed_detik:.1f} detik", f"{dur_mm} mnt {dur_ss} dtk"])
            writer.writerow(['Total Frame',         total_frames, f"@ {true_fps:.3f} fps"])
            writer.writerow(['Jumlah Titik Sampel', len(data_rekaman), '(1 baris per detik)'])
            writer.writerow([])

            # ---- DATA REKAMAN LENGKAP ----
            writer.writerow(['=== DATA REKAMAN LENGKAP ==='])
            writer.writerow([
                'No.',
                'Waktu (detik)', 'Waktu (mm:ss)',
                'Suhu Akuarium 1 (C)', 'Panjang Akuarium 1 (cm)', 'Flaring Akuarium 1',
                'Suhu Akuarium 2 (C)', 'Panjang Akuarium 2 (cm)', 'Flaring Akuarium 2'
            ])
            for i, baris in enumerate(data_rekaman, 1):
                t  = baris['t']
                mm = int(t // 60)
                ss = int(t % 60)
                writer.writerow([
                    i,
                    f"{t:.1f}",
                    f"{mm:02d}:{ss:02d}",
                    baris['suhu1']    if baris['suhu1']    > 0 else '-',
                    baris['panjang1'] if baris['panjang1'] > 0 else '-',
                    baris['flaring1'],
                    baris['suhu2']    if baris['suhu2']    > 0 else '-',
                    baris['panjang2'] if baris['panjang2'] > 0 else '-',
                    baris['flaring2'],
                ])
            writer.writerow([])

            # ---- RINGKASAN ----
            writer.writerow(['=== RINGKASAN SESI ==='])
            writer.writerow(['Parameter', 'Akuarium 1 (Kiri)', 'Akuarium 2 (Kanan)'])
            writer.writerow(['Rata-rata Suhu (C)',    avg(snap[1]['suhu_list']),    avg(snap[2]['suhu_list'])])
            writer.writerow(['Rata-rata Panjang (cm)', avg(snap[1]['panjang_list']), avg(snap[2]['panjang_list'])])
            writer.writerow(['Durasi Flaring (detik)', durasi_flaring_1, durasi_flaring_2])
            writer.writerow(['Durasi Flaring (menit)', round(durasi_flaring_1/60, 2), round(durasi_flaring_2/60, 2)])
            writer.writerow([])
            writer.writerow(['VONIS KESIAPAN', vonis_1, vonis_2])

        print(f"[INFO] CSV diekspor: {csv_path} | {len(data_rekaman)} baris data")
    except Exception as e:
        print(f"[ERROR CRITICAL] Gagal membuat CSV: {e}")
        import traceback; traceback.print_exc()


def simpan_csv_sesi_rekaman():
    global metrik_sesi, nama_file_sesi_sekarang
    if not nama_file_sesi_sekarang:
        return

    csv_path = nama_file_sesi_sekarang + ".csv"
    try:
        def hitung_rata_rata(daftar_angka):
            daftar_valid = [n for n in daftar_angka if n > 0.0]
            return round(sum(daftar_valid) / len(daftar_valid), 2) if daftar_valid else 0.0

        # true_fps sudah diupdate oleh reenkode_video_fps() sebelum fungsi ini dipanggil
        true_fps      = metrik_sesi.get('true_fps', 1.0)
        elapsed_detik = metrik_sesi.get('elapsed_detik', 0.0)
        total_frames  = metrik_sesi['total_frames_aktif']  # frame nyata dari file (post-encode)

        durasi_flaring_1 = round(metrik_sesi[1]['frame_flaring_count'] / true_fps, 2) if true_fps > 0 else 0.0
        durasi_flaring_2 = round(metrik_sesi[2]['frame_flaring_count'] / true_fps, 2) if true_fps > 0 else 0.0

        BATAS_MINIMAL_FLARING_DETIK = 300.0
        vonis_1 = "SIAP LOMBA" if durasi_flaring_1 >= BATAS_MINIMAL_FLARING_DETIK else "TIDAK SIAP (<5 Mnt)"
        vonis_2 = "SIAP LOMBA" if durasi_flaring_2 >= BATAS_MINIMAL_FLARING_DETIK else "TIDAK SIAP (<5 Mnt)"

        with open(csv_path, mode='w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(['LAPORAN EVALUASI PERFORMA SESI REKAMAN UJI'])
            writer.writerow(['Waktu Selesai:', datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
            writer.writerow(['File Video Terkait:', os.path.basename(nama_file_sesi_sekarang) + ".avi"])
            writer.writerow([])
            writer.writerow(['--- INFO VIDEO ---', '', ''])
            writer.writerow(['Durasi Rekaman (wall-clock)', f"{elapsed_detik:.1f} detik", ''])
            writer.writerow(['Total Frame (dari file video)', total_frames, ''])
            writer.writerow(['FPS Nyata (frame/elapsed)', f"{true_fps:.3f} fps", ''])
            writer.writerow([])
            writer.writerow(['Parameter Metrik', 'Akuarium 1 (Kiri)', 'Akuarium 2 (Kanan)'])
            writer.writerow(['Rata-rata Suhu Air (\u00b0C)', hitung_rata_rata(metrik_sesi[1]['suhu_list']), hitung_rata_rata(metrik_sesi[2]['suhu_list'])])
            writer.writerow(['Rata-rata Panjang (cm)', hitung_rata_rata(metrik_sesi[1]['panjang_list']), hitung_rata_rata(metrik_sesi[2]['panjang_list'])])
            writer.writerow(['Durasi Flaring (Detik)', durasi_flaring_1, durasi_flaring_2])
            writer.writerow([])
            writer.writerow(['VONIS KESIAPAN:', vonis_1, vonis_2])

        print(f"[INFO] CSV diekspor: {csv_path}")
    except Exception as e:
        print(f"[ERROR CRITICAL] Gagal membuat CSV: {e}")

# ================= RUTE FLASK (WEB) =================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/reenc_status')
def get_reenc_status():
    """Polling endpoint untuk notifikasi re-encode di UI."""
    return jsonify(reenc_status)

@app.route('/toggle_annotation', methods=['POST'])
def toggle_annotation():
    """Toggle tampilan anotasi YOLO pada live stream. Rekaman selalu bersih."""
    global show_annotation
    show_annotation = not show_annotation
    return jsonify({'show_annotation': show_annotation})

@app.route('/get_recording_info')
def get_recording_info():
    """Status rekaman dan elapsed time untuk timer UI."""
    is_active = recording_status or pending_start
    if recording_status and recording_start_time > 0:
        elapsed = round(time.time() - recording_start_time, 1)
    else:
        elapsed = 0.0
    return jsonify({
        'recording': is_active,
        'elapsed_seconds': elapsed,
        'pending': pending_start
    })

@app.route('/csv_status')
def csv_status():
    """Cek apakah file CSV sesi terakhir sudah ada (untuk indikator UI)."""
    if not nama_file_sesi_sekarang:
        return jsonify({'ready': False, 'path': ''})
    csv_path = nama_file_sesi_sekarang + ".csv"
    exists = os.path.isfile(csv_path)
    return jsonify({'ready': exists, 'path': os.path.basename(csv_path) if exists else ''})

@app.route('/toggle_record', methods=['POST'])
def toggle_record():
    global recording_status, pending_start, nama_file_sesi_sekarang, metrik_sesi
    global last_flaring_time, flaring_aktif

    try:
        if not recording_status and not pending_start:
            # === MULAI REKAMAN: set flag, generator yang benar-benar start ===
            hasil_cv[1]['durasi_flaring'] = 0.0
            hasil_cv[2]['durasi_flaring'] = 0.0
            last_flaring_time[1] = 0.0
            last_flaring_time[2] = 0.0
            flaring_aktif[1] = False
            flaring_aktif[2] = False

            waktu_skrg = datetime.now().strftime("%Y%m%d_%H%M%S")
            nama_file_sesi_sekarang = os.path.join(REKAMAN_DIR, f"Sesi_{waktu_skrg}")

            metrik_sesi = {
                1: {'suhu_list': [], 'panjang_list': [], 'frame_flaring_count': 0},
                2: {'suhu_list': [], 'panjang_list': [], 'frame_flaring_count': 0},
                'total_frames_aktif': 0,
                'true_fps'          : 1.0,
                'elapsed_detik'     : 0.0,
                'data_rekaman'      : [],
                'waktu_mulai'       : datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            recording_stop_time = 0.0  # reset agar _proses_pasca tidak salah baca nilai lama

            pending_start = True   # generator akan mulai merekam pada frame berikutnya
            status = "merekam"     # return segera ke browser

        elif recording_status:
            # === HENTIKAN REKAMAN: generator akan catat stop_time ===
            recording_status = False   # generator akan release writer & set recording_stop_time

            # Beri waktu generator satu siklus untuk melepas video_writer dan set stop_time
            # Proses pasca-rekaman dijalankan di background
            nama_sesi_copy = nama_file_sesi_sekarang
            threading.Thread(
                target=_proses_pasca_rekaman,
                args=(nama_sesi_copy,),
                daemon=True
            ).start()

            status = "berhenti"

        else:
            # pending_start sedang aktif (masih menunggu generator), abaikan
            status = "merekam"

        return jsonify({'status': status})
    except Exception as e:
        print(f"[ERROR] Rute toggle_record gagal: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/get_data')
def get_data():
    global last_db_save, hasil_cv
    
    def dapatkan_data_kandang(ak_id):
        suhu = dapatkan_suhu_ds18b20(ak_id)
        panjang = hasil_cv[ak_id]['panjang']
        durasi = hasil_cv[ak_id]['durasi_flaring']
        
        if suhu == 0.0:
            status = "MENUNGGU SENSOR"
            data = {'suhu': suhu, 'status_ai': status, 'warna': "secondary", 'alert': "Sensor Offline", 'panjang': panjang, 'flaring': f"{int(durasi)}s"}
        elif (suhu < 27.0 or suhu > 29.0):
            status = "TIDAK SIAP (Suhu Tidak Ideal)"
            data = {'suhu': suhu, 'status_ai': status, 'warna': "danger", 'alert': "Suhu di Luar 27-29°C", 'panjang': panjang, 'flaring': f"{int(durasi)}s"}
        elif (panjang > 0.0 and panjang < 3.7):
            status = "TIDAK SIAP (Belum Cukup Umur)"
            data = {'suhu': suhu, 'status_ai': status, 'warna': "warning", 'alert': "Panjang < 3.7cm", 'panjang': panjang, 'flaring': f"{int(durasi)}s"}
        elif (durasi < 300):
            status = "TIDAK SIAP (Kurang Agresif)"
            data = {'suhu': suhu, 'status_ai': status, 'warna': "warning", 'alert': f"Flaring: {int(durasi)}s / 300s", 'panjang': panjang, 'flaring': f"{int(durasi)}s"}
        else:
            status = "SIAP LOMBA (Kondisi Prima)"
            data = {'suhu': suhu, 'status_ai': status, 'warna': "success", 'alert': "Ikan Siap Lomba!", 'panjang': panjang, 'flaring': f"{int(durasi)}s"}
        return data

    data_1 = dapatkan_data_kandang(1)
    data_2 = dapatkan_data_kandang(2)
    
    current_time = time.time()
    if current_time - last_db_save >= 5.0:
        waktu_sekarang = datetime.now().strftime("%H:%M:%S")
        conn = get_db_connection()
        c = conn.cursor()
        query = "INSERT INTO riwayat_pengukuran (waktu, akuarium_id, suhu, panjang, flaring, status_ai) VALUES (%s, %s, %s, %s, %s, %s)"
        c.execute(query, (waktu_sekarang, 1, data_1['suhu'], data_1['panjang'], data_1['flaring'], data_1['status_ai']))
        c.execute(query, (waktu_sekarang, 2, data_2['suhu'], data_2['panjang'], data_2['flaring'], data_2['status_ai']))
        conn.commit()
        conn.close()
        last_db_save = current_time

    return jsonify({'akuarium_1': data_1, 'akuarium_2': data_2})

@app.route('/get_history')
def get_history():
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("SELECT waktu, akuarium_id, suhu, panjang, flaring, status_ai FROM riwayat_pengukuran ORDER BY id DESC LIMIT 10")
    rows = c.fetchall()
    conn.close()
    return jsonify([{'waktu': r[0], 'akuarium': r[1], 'suhu': r[2], 'panjang': r[3], 'flaring': r[4], 'status_ai': r[5]} for r in rows])

@app.route('/get_chart_data')
def get_chart_data():
    conn = get_db_connection()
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
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("SELECT waktu, akuarium_id, suhu, panjang, flaring, status_ai FROM riwayat_pengukuran ORDER BY id ASC")
    rows = c.fetchall()
    conn.close()
    
    def generate_csv():
        data = StringIO()
        writer = csv.writer(data)
        writer.writerow(['LAPORAN RIWAYAT GLOBAL SESI PENGAMBILAN DATA'])
        writer.writerow(['Tanggal Ekspor:', datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
        writer.writerow([])
        writer.writerow(['Timestamp', 'ID Akuarium', 'Suhu Air (C)', 'Panjang Ikan (cm)', 'Status Flaring', 'Status AI'])
        for row in rows: 
            writer.writerow(row)
        return data.getvalue()
    
    return Response(generate_csv(), mimetype="text/csv", headers={"Content-disposition": "attachment; filename=Riwayat_Sesi_Deteksi.csv"})


# ================= RIWAYAT REKAMAN =================
@app.route('/get_rekaman_list')
def get_rekaman_list():
    """Ambil 10 rekaman terakhir dari REKAMAN_DIR beserta info waktu mulai/selesai."""
    import re
    try:
        avi_files = sorted(
            glob.glob(os.path.join(REKAMAN_DIR, 'Sesi_*.avi')),
            reverse=True
        )[:10]

        hasil = []
        for avi_path in avi_files:
            base      = avi_path[:-4]
            nama      = os.path.basename(base)
            csv_path  = base + '.csv'

            # --- Parse waktu mulai dari nama file: Sesi_YYYYMMDD_HHMMSS ---
            waktu_mulai_file = '-'
            m = re.match(r'Sesi_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})$', nama)
            if m:
                Y,M,D,h,mi,s = m.groups()
                waktu_mulai_file = f"{Y}-{M}-{D} {h}:{mi}:{s}"

            # --- Baca waktu mulai & selesai dari CSV (lebih akurat) ---
            waktu_mulai   = waktu_mulai_file
            waktu_selesai = '-'
            durasi        = '-'
            if os.path.isfile(csv_path):
                try:
                    with open(csv_path, 'r', encoding='utf-8-sig') as f:
                        for line in f:
                            cols = line.strip().split(',')
                            if len(cols) >= 2:
                                key = cols[0].strip()
                                val = cols[1].strip()
                                if key == 'Waktu Mulai Rekam':
                                    waktu_mulai = val
                                elif key == 'Waktu Selesai Rekam':
                                    waktu_selesai = val
                                elif key == 'Durasi Rekaman':
                                    durasi = val + (f" ({cols[2].strip()})" if len(cols) > 2 else '')
                except Exception:
                    pass

            ukuran_avi = round(os.path.getsize(avi_path) / (1024*1024), 1) if os.path.isfile(avi_path) else 0
            ukuran_csv = round(os.path.getsize(csv_path) / 1024, 1) if os.path.isfile(csv_path) else 0

            hasil.append({
                'nama'         : nama,
                'waktu_mulai'  : waktu_mulai,
                'waktu_selesai': waktu_selesai,
                'durasi'       : durasi,
                'ada_avi'      : os.path.isfile(avi_path),
                'ada_csv'      : os.path.isfile(csv_path),
                'ukuran_avi'   : f"{ukuran_avi} MB",
                'ukuran_csv'   : f"{ukuran_csv} KB",
            })
        return jsonify(hasil)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/download_rekaman/<tipe>/<nama>')
def download_rekaman(tipe, nama):
    """Download file CSV atau AVI rekaman. Nama divalidasi ketat."""
    import re
    if not re.match(r'^Sesi_\d{8}_\d{6}$', nama):
        return "Nama file tidak valid", 400
    if tipe not in ('csv', 'avi'):
        return "Tipe file tidak valid", 400

    ext       = f'.{tipe}'
    file_path = os.path.join(REKAMAN_DIR, nama + ext)
    if not os.path.isfile(file_path):
        return "File tidak ditemukan", 404

    return send_file(file_path, as_attachment=True, download_name=nama + ext)


if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
