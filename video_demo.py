import cv2
import math
from ultralytics import YOLO

# --- 1. AYARLAR ---
VIDEO_YOLU = "demo_video.mp4" # Test edilecek videonun dosya yolu
YOLO_MODEL = "yolov8n.pt"
ARUCO_DICT = cv2.aruco.DICT_4X4_50
KAPAK_ESIK_MESAFESI = 150 # Video çözünürlüğüne göre bu piksel değerini ayarlamalısın

# --- 2. YOLO HAZIRLIĞI ---
model = YOLO(YOLO_MODEL)
# İzin verilen COCO sınıfları (person, bottle, cup, cell phone, scissors)
ALLOW_LIST = {0, 39, 41, 67, 76} 

# --- 3. ARUCO HAZIRLIĞI ---
aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
parameters = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

# --- 4. VİDEO İŞLEME DÖNGÜSÜ ---
cap = cv2.VideoCapture(VIDEO_YOLU)

if not cap.isOpened():
    print(f"Hata: {VIDEO_YOLU} okunamadı. Dosya yolunu kontrol et.")
    exit()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Video bitti veya okuma hatası.")
        break
        
    # Videonun çok büyük olma ihtimaline karşı ekrana sığdırmak için boyutlandırma (Opsiyonel)
    frame = cv2.resize(frame, (1024, 576))

    # --- A. ARUCO İLE KAPAK KONTROLÜ ---
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, rejected = detector.detectMarkers(gray)
    
    found_centers = {}
    current_state = "BILINMIYOR"
    color = (255, 255, 0) # Varsayılan renk (Sarı)

    if ids is not None:
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        for i, marker_id in enumerate(ids.flatten()):
            if marker_id in [10, 20]:
                c = corners[i][0].mean(axis=0)
                found_centers[marker_id] = c

    # İki marker da videoda görünüyorsa mesafeyi ölç
    if len(found_centers) == 2:
        c1, c2 = found_centers[10], found_centers[20]
        dist_px = math.hypot(c2[0] - c1[0], c2[1] - c1[1])

        if dist_px < KAPAK_ESIK_MESAFESI:
            current_state = "KAPALI"
            color = (0, 255, 0) # Yeşil
        else:
            current_state = "ACIK"
            color = (0, 0, 255) # Kırmızı
            
        cv2.line(frame, (int(c1[0]), int(c1[1])), (int(c2[0]), int(c2[1])), color, 3)
        cv2.putText(frame, f"KAPAK: {current_state} ({int(dist_px)}px)", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

    # --- B. YOLO İLE ANOMALİ/GÜVENLİK TESPİTİ ---
    results = model.predict(frame, imgsz=640, conf=0.3, verbose=False)[0]
    
    if results.boxes is not None:
        for box in results.boxes:
            cls = int(box.cls.item())
            if cls not in ALLOW_LIST:
                continue # İlgisiz sınıfları atla
                
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf.item())
            name = model.names[cls]
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
            cv2.putText(frame, f"TEHLIKE: {name} {conf:.2f}", (x1, max(0, y1 - 10)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

    # --- C. EKRANDA GÖSTERİM ---
    cv2.imshow("Robot Arm Vision - Video Test", frame)
    
    # 30ms bekleme (Videonun oynatma hızını dengeler). ESC (27) ile çıkış.
    if cv2.waitKey(30) & 0xFF == 27: 
        break

cap.release()
cv2.destroyAllWindows()