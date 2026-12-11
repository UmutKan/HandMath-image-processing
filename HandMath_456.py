'''
Requirements:
pip install opencv-python mediapipe
hand_landmarker.task -> download [https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task] and store it in the same directory with source code
'''
import cv2
import math
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. HandLandmarker modelini yükle
base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
)
detector = vision.HandLandmarker.create_from_options(options)

# Parmak uçları ve el eklem bağlantıları
parmak_uclari = [4, 8, 12, 16, 20]
baglantilar = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # Başparmak
    (0, 5), (5, 6), (6, 7), (7, 8),       # İşaret
    (5, 9), (9, 10), (10, 11), (11, 12),  # Orta
    (9, 13), (13, 14), (14, 15), (15, 16),# Yüzük
    (13, 17), (17, 18), (18, 19), (19, 20),# Serçe
    (0, 17)                               # Avuç içi tabanı
]

def mesafe_kare(p1, p2):
    return (p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2

def parmak_say(el_noktalari, el_tipi):
    acik_parmaklar = 0

    # 1. Başparmak kontrolü:
    # Başparmak ucu (4), serçe parmak köküne (17) olan uzaklığı,
    # başparmak orta boğumunun (3) serçe köküne (17) olan uzaklığından fazlaysa açıktır.
    # Bu yöntem avuç içi/dışı ve sağ/sol el farkında çok daha kararlı çalışır.
    if mesafe_kare(el_noktalari[4], el_noktalari[17]) > mesafe_kare(el_noktalari[3], el_noktalari[17]) * 1.15:
        acik_parmaklar += 1

    # 2. Diğer 4 parmak kontrolü:
    # Parmak ucu (8, 12, 16, 20) bileğe (0) olan uzaklığı,
    # bir alt boğumun (6, 10, 14, 18) bileğe olan uzaklığından fazlaysa açıktır.
    for uc in parmak_uclari[1:]:
        alt_bogum = uc - 2
        if mesafe_kare(el_noktalari[uc], el_noktalari[0]) > mesafe_kare(el_noktalari[alt_bogum], el_noktalari[0]):
            acik_parmaklar += 1

    return acik_parmaklar

def el_ciz(kare, el_noktalari):
    h, w, _ = kare.shape
    nokta_koordinatlari = []

    for nokta in el_noktalari:
        x = int(nokta.x * w)
        y = int(nokta.y * h)
        nokta_koordinatlari.append((x, y))
        cv2.circle(kare, (x, y), 4, (0, 255, 255), -1)

    for i, j in baglantilar:
        cv2.line(kare, nokta_koordinatlari[i], nokta_koordinatlari[j], (255, 255, 255), 2)

kamera = cv2.VideoCapture(0)

while True:
    basarili, kare = kamera.read()
    if not basarili:
        break

    # Ayna görüntüsü
    kare = cv2.flip(kare, 1)
    yukseklik, genislik, _ = kare.shape

    # OpenCV BGR -> RGB -> MediaPipe Image
    rgb_kare = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_kare)

    sonuc_mp = detector.detect(mp_image)

    sag_el_sayi = 0
    sol_el_sayi = 0
    sag_el_merkez = None
    sol_el_merkez = None

    # Sol ve sağ el kutuları
    cv2.rectangle(kare, (20, 20), (220, 120), (255, 0, 0), 2)
    cv2.rectangle(kare, (genislik - 220, 20), (genislik - 20, 120), (0, 255, 0), 2)

    if sonuc_mp.hand_landmarks and sonuc_mp.handedness:
        for el_noktalari, el_bilgisi in zip(sonuc_mp.hand_landmarks, sonuc_mp.handedness):
            # Tasks API'de el etiketi category_name içinde gelir ("Left" / "Right")
            el_tipi = el_bilgisi[0].category_name

            el_ciz(kare, el_noktalari)
            sayi = parmak_say(el_noktalari, el_tipi)

            merkez_x = int(el_noktalari[9].x * genislik)
            merkez_y = int(el_noktalari[9].y * yukseklik)

            if el_tipi == "Left":
                sol_el_sayi = sayi
                sol_el_merkez = (merkez_x, merkez_y)
            else:
                sag_el_sayi = sayi
                sag_el_merkez = (merkez_x, merkez_y)

    cv2.putText(kare, f"Sol El: {sol_el_sayi}", (35, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    cv2.putText(kare, f"Sag El: {sag_el_sayi}", (genislik - 205, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    if sol_el_merkez and sag_el_merkez:
        cv2.line(kare, sol_el_merkez, sag_el_merkez, (0, 255, 255), 3)
        mesafe = math.hypot(sag_el_merkez[0] - sol_el_merkez[0], sag_el_merkez[1] - sol_el_merkez[1])

        if mesafe < 250:
            sonuc = sol_el_sayi + sag_el_sayi
            islem_metni = f"TOPLAMA: {sol_el_sayi} + {sag_el_sayi} = {sonuc}"
            renk = (0, 255, 0)
        else:
            sonuc = abs(sol_el_sayi - sag_el_sayi)
            islem_metni = f"CIKARMA: |{sol_el_sayi} - {sag_el_sayi}| = {sonuc}"
            renk = (0, 0, 255)

        cv2.putText(kare, islem_metni, (50, yukseklik - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, renk, 3)

    cv2.imshow("Parmak Hesap Makinesi", kare)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

detector.close()
kamera.release()
cv2.destroyAllWindows()