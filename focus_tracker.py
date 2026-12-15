import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np
import time
import csv
import os
import wave
import urllib.request
from datetime import datetime

try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False


# ==========================================
# KONFIGURASI MODEL, AUDIO & THRESHOLD
# ==========================================
MODEL_PATH = "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

SOUND_DISTRACT = "alarm_distraksi.wav"   # Ping halus untuk status oranye
SOUND_DROWSY = "alarm_mengantuk.wav"     # Alarm tegas 3 ketukan untuk status merah

EAR_THRESHOLD = 0.18          # Hasil kalibrasi: terbuka (0.27-0.28) & tertutup (0.03-0.08)
DROWSY_TIME_LIMIT = 2.0       # Detik mata terpejam sebelum dianggap mengantuk
DISTRACT_TIME_LIMIT = 3.0     # Detik menoleh/wajah hilang sebelum terdistraksi
YAW_LIMIT = 25.0              # Batas sudut menoleh kiri/kanan (derajat)
PITCH_UP_LIMIT = 25.0         # Batas sudut mendongak (derajat)
PITCH_DOWN_LIMIT = -25.0      # Batas sudut menunduk (derajat)

DROWSY_ALARM_COOLDOWN = 2.0   # Jeda alarm merah (detik)
DISTRACT_ALARM_COOLDOWN = 3.5 # Jeda ping oranye (detik)
FATIGUE_DROWSY_LIMIT = 3      # Jumlah kejadian mengantuk untuk saran istirahat

# Indeks 6 titik mata & Head Pose (urutan kiri layar -> kanan layar)
RIGHT_EYE_IDX = [33, 160, 158, 133, 153, 144]
LEFT_EYE_IDX = [362, 385, 387, 263, 373, 380]
POSE_LANDMARK_IDX = [1, 152, 33, 263, 61, 291]

MODEL_3D_POINTS = np.array([
    (0.0, 0.0, 0.0),        # Ujung hidung (1)
    (0.0, 65.0, 20.0),      # Dagu (152)
    (-45.0, -25.0, 35.0),   # Sudut mata sisi kiri layar (33)
    (45.0, -25.0, 35.0),    # Sudut mata sisi kanan layar (263)
    (-28.0, 30.0, 25.0),    # Sudut mulut sisi kiri layar (61)
    (28.0, 30.0, 25.0)      # Sudut mulut sisi kanan layar (291)
], dtype=np.float64)


# ==========================================
# PEMBUAT SUARA ALARM (.WAV OTOMATIS)
# ==========================================
def create_ping_tone(freqs, duration, sample_rate=44100, volume=0.55, decay=7.0):
    """Membuat nada menyerupai lonceng/ping jernih (bukan beep kasar)."""
    n_samples = int(sample_rate * duration)
    t = np.linspace(0, duration, n_samples, endpoint=False)

    signal = np.zeros_like(t)
    for freq in freqs:
        signal += 0.75 * np.sin(2 * np.pi * freq * t)
        signal += 0.25 * np.sin(2 * np.pi * (freq * 2) * t)
    signal /= len(freqs)

    envelope = np.exp(-decay * t)
    fade_in = min(n_samples, max(1, int(sample_rate * 0.005)))
    envelope[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    return signal * envelope * volume


def save_wav(filename, audio_data, sample_rate=44100):
    audio_data = np.clip(audio_data, -1.0, 1.0)
    pcm = (audio_data * 32767).astype(np.int16)
    with wave.open(filename, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def ensure_alert_sounds():
    """Membuat file audio alarm jika belum ada di folder project."""
    sr = 44100

    # 1. Alarm Oranye (Terdistraksi): suara "ping" lembut 2 nada naik (G5 -> C6)
    if not os.path.exists(SOUND_DISTRACT):
        ping_1 = create_ping_tone([784.0], 0.16, sr, volume=0.5, decay=9.0)
        ping_2 = create_ping_tone([1046.5], 0.30, sr, volume=0.55, decay=6.0)
        save_wav(SOUND_DISTRACT, np.concatenate([ping_1, ping_2]), sr)

    # 2. Alarm Merah (Mengantuk): 3 ketukan chime cerah & tegas untuk membangunkan
    if not os.path.exists(SOUND_DROWSY):
        gap = np.zeros(int(sr * 0.05))
        pulse_1 = create_ping_tone([1174.7, 1568.0], 0.14, sr, volume=0.8, decay=5.5)
        pulse_2 = create_ping_tone([1318.5, 1760.0], 0.14, sr, volume=0.85, decay=5.5)
        pulse_3 = create_ping_tone([1568.0, 2093.0], 0.28, sr, volume=0.9, decay=4.5)
        wake_audio = np.concatenate([pulse_1, gap, pulse_2, gap, pulse_3])
        save_wav(SOUND_DROWSY, wake_audio, sr)


def play_alert_sound(alert_type, muted=False):
    """Memutar suara alarm secara asynchronous lewat speaker/headset Windows."""
    if not HAS_WINSOUND or muted:
        return
    sound_file = SOUND_DROWSY if alert_type == "drowsy" else SOUND_DISTRACT
    if os.path.exists(sound_file):
        winsound.PlaySound(sound_file, winsound.SND_FILENAME | winsound.SND_ASYNC)


# ==========================================
# FUNGSI BANTUAN DETEKSI
# ==========================================
def ensure_model_exists():
    if os.path.exists(MODEL_PATH):
        return True

    print("Mengunduh model face_landmarker.task (hanya sekali di awal)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model berhasil diunduh.\n")
        return True
    except Exception as e:
        print(f"Gagal mengunduh model: {e}")
        return False


def euclidean_dist(p1, p2):
    return np.linalg.norm(p1 - p2)


def calculate_ear(landmarks, eye_indices, img_w, img_h):
    pts = np.array([
        [landmarks[idx].x * img_w, landmarks[idx].y * img_h]
        for idx in eye_indices
    ], dtype=np.float64)

    vertical_1 = euclidean_dist(pts[1], pts[5])
    vertical_2 = euclidean_dist(pts[2], pts[4])
    horizontal = euclidean_dist(pts[0], pts[3])

    if horizontal == 0:
        return 0.0, pts.astype(int)

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return ear, pts.astype(int)


def get_head_pose(landmarks, img_w, img_h):
    image_points = np.array([
        [landmarks[idx].x * img_w, landmarks[idx].y * img_h]
        for idx in POSE_LANDMARK_IDX
    ], dtype=np.float64)

    focal_length = img_w
    center = (img_w / 2.0, img_h / 2.0)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)

    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rot_vec, _ = cv2.solvePnP(
        MODEL_3D_POINTS,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return 0.0, 0.0

    rmat, _ = cv2.Rodrigues(rot_vec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    return angles[0], angles[1]


def save_session_to_csv(session_data, filename="log_sesi_fokus.csv"):
    file_exists = os.path.isfile(filename)
    fieldnames = [
        "waktu_mulai", "waktu_selesai", "durasi_detik",
        "persen_fokus", "persen_terdistraksi", "persen_mengantuk",
        "total_kedipan", "kejadian_mengantuk"
    ]

    with open(filename, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(session_data)


# ==========================================
# PROGRAM UTAMA
# ==========================================
def main():
    if not ensure_model_exists():
        return

    ensure_alert_sounds()

    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Webcam tidak dapat diakses.")
        detector.close()
        return

    session_start_dt = datetime.now()
    prev_time = time.time()
    last_timestamp_ms = 0

    focus_time = 0.0
    drowsy_time = 0.0
    distracted_time = 0.0

    eye_closed_start = None
    distract_start = None
    last_alarm_time = 0.0

    blink_count = 0
    is_eye_closed = False
    drowsy_events = 0
    in_drowsy_state = False
    is_muted = False

    print("=== Sistem Tracking Fokus Dimulai ===")
    print("Tekan 'm' untuk mute/unmute alarm | Tekan 'q' untuk mengakhiri sesi.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Gagal membaca frame dari webcam.")
            break

        current_time = time.time()
        dt = current_time - prev_time
        prev_time = current_time

        frame = cv2.flip(frame, 1)
        img_h, img_w, _ = frame.shape
        rgb_frame = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        timestamp_ms = int(time.monotonic() * 1000)
        if timestamp_ms <= last_timestamp_ms:
            timestamp_ms = last_timestamp_ms + 1
        last_timestamp_ms = timestamp_ms

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = detector.detect_for_video(mp_image, timestamp_ms)

        status = "FOKUS"
        status_color = (0, 200, 0)
        ear_avg = 0.0
        pitch, yaw = 0.0, 0.0
        warning_text = ""

        if results.face_landmarks:
            landmarks = results.face_landmarks[0]

            # 1. Hitung EAR kedua mata
            right_ear, right_pts = calculate_ear(landmarks, RIGHT_EYE_IDX, img_w, img_h)
            left_ear, left_pts = calculate_ear(landmarks, LEFT_EYE_IDX, img_w, img_h)
            ear_avg = (right_ear + left_ear) / 2.0

            cv2.polylines(frame, [right_pts], True, (0, 255, 255), 1)
            cv2.polylines(frame, [left_pts], True, (0, 255, 255), 1)

            # 2. Hitung Head Pose
            pitch, yaw = get_head_pose(landmarks, img_w, img_h)

            # 3. Deteksi Kedipan & Kantuk (MERAH)
            if ear_avg < EAR_THRESHOLD:
                if not is_eye_closed:
                    is_eye_closed = True
                    eye_closed_start = current_time

                closed_duration = current_time - eye_closed_start
                if closed_duration >= DROWSY_TIME_LIMIT:
                    status = "MENGANTUK"
                    status_color = (0, 0, 255)
                    warning_text = "PERINGATAN: Mata terpejam terlalu lama!"

                    if not in_drowsy_state:
                        drowsy_events += 1
                        in_drowsy_state = True

                    if current_time - last_alarm_time >= DROWSY_ALARM_COOLDOWN:
                        play_alert_sound("drowsy", muted=is_muted)
                        last_alarm_time = current_time
            else:
                if is_eye_closed:
                    closed_duration = current_time - eye_closed_start
                    if 0.05 < closed_duration < 1.0:
                        blink_count += 1
                is_eye_closed = False
                eye_closed_start = None
                in_drowsy_state = False

            # 4. Deteksi Distraksi (ORANYE)
            looking_away = (
                abs(yaw) > YAW_LIMIT or
                pitch > PITCH_UP_LIMIT or
                pitch < PITCH_DOWN_LIMIT
            )

            if status != "MENGANTUK":
                if looking_away:
                    if distract_start is None:
                        distract_start = current_time
                    elif (current_time - distract_start) >= DISTRACT_TIME_LIMIT:
                        status = "TERDISTRAKSI"
                        status_color = (0, 165, 255)
                        warning_text = "Fokus kembali ke layar!"

                        if current_time - last_alarm_time >= DISTRACT_ALARM_COOLDOWN:
                            play_alert_sound("distract", muted=is_muted)
                            last_alarm_time = current_time
                else:
                    distract_start = None
        else:
            # Wajah tidak terdeteksi (ORANYE + ping pengingat)
            eye_closed_start = None
            is_eye_closed = False
            if distract_start is None:
                distract_start = current_time
            elif (current_time - distract_start) >= DISTRACT_TIME_LIMIT:
                status = "TERDISTRAKSI"
                status_color = (0, 165, 255)
                warning_text = "Wajah tidak terdeteksi di depan layar!"

                if current_time - last_alarm_time >= DISTRACT_ALARM_COOLDOWN:
                    play_alert_sound("distract", muted=is_muted)
                    last_alarm_time = current_time

        # 5. Akumulasi waktu
        if status == "FOKUS":
            focus_time += dt
        elif status == "MENGANTUK":
            drowsy_time += dt
        else:
            distracted_time += dt

        total_time = focus_time + drowsy_time + distracted_time
        pct_focus = (focus_time / total_time * 100) if total_time > 0 else 100.0
        pct_distract = (distracted_time / total_time * 100) if total_time > 0 else 0.0
        pct_drowsy = (drowsy_time / total_time * 100) if total_time > 0 else 0.0

        # Bingkai warna di tepi layar saat status merah atau oranye
        if status in ("MENGANTUK", "TERDISTRAKSI"):
            cv2.rectangle(frame, (0, 0), (img_w - 1, img_h - 1), status_color, 10)

        # Tampilan HUD
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (325, 200), (25, 25, 25), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        audio_label = "MUTE" if is_muted else "ON"
        cv2.putText(frame, f"STATUS: {status}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, status_color, 2)
        cv2.putText(frame, f"EAR: {ear_avg:.2f} | Kedipan: {blink_count}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(frame, f"Yaw: {yaw:.1f} | Pitch: {pitch:.1f}", (20, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(frame, f"Fokus: {pct_focus:.1f}% | Distraksi: {pct_distract:.1f}%", (20, 125),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 255, 200), 1)
        cv2.putText(frame, f"Mengantuk: {pct_drowsy:.1f}% ({drowsy_events}x)", (20, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 255), 1)
        cv2.putText(frame, f"Durasi: {int(total_time)} dtk | Suara: {audio_label}", (20, 175),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)
        cv2.putText(frame, "Tekan 'm' mute | Tekan 'q' selesai", (20, 193),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1)

        if warning_text:
            cv2.rectangle(frame, (10, img_h - 60), (img_w - 10, img_h - 15), status_color, -1)
            cv2.putText(frame, warning_text, (25, img_h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if drowsy_events >= FATIGUE_DROWSY_LIMIT:
            cv2.rectangle(frame, (10, 210), (430, 245), (180, 80, 0), -1)
            cv2.putText(frame, "Mata mulai lelah! Disarankan istirahat 5 menit.",
                        (20, 233), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)

        cv2.imshow("Sistem Tracking Fokus & Atensi Belajar", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("m"):
            is_muted = not is_muted

    if HAS_WINSOUND:
        winsound.PlaySound(None, winsound.SND_PURGE)

    cap.release()
    cv2.destroyAllWindows()
    detector.close()

    session_end_dt = datetime.now()
    total_time = focus_time + drowsy_time + distracted_time

    if total_time > 0:
        session_summary = {
            "waktu_mulai": session_start_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "waktu_selesai": session_end_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "durasi_detik": round(total_time, 1),
            "persen_fokus": round(focus_time / total_time * 100, 2),
            "persen_terdistraksi": round(distracted_time / total_time * 100, 2),
            "persen_mengantuk": round(drowsy_time / total_time * 100, 2),
            "total_kedipan": blink_count,
            "kejadian_mengantuk": drowsy_events
        }

        save_session_to_csv(session_summary)

        print("\n=== RINGKASAN SESI BELAJAR ===")
        print(f"Durasi Total  : {session_summary['durasi_detik']} detik")
        print(f"Fokus         : {session_summary['persen_fokus']}%")
        print(f"Terdistraksi  : {session_summary['persen_terdistraksi']}%")
        print(f"Mengantuk     : {session_summary['persen_mengantuk']}% ({drowsy_events} kejadian)")
        print(f"Total Kedipan : {blink_count}")
        print("Log tersimpan ke file: log_sesi_fokus.csv")


if __name__ == "__main__":
    main()