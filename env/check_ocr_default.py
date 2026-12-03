import glob, cv2
from paddleocr import TextRecognition
ocr = TextRecognition(model_name="PP-OCRv5_server_rec", device="gpu:0")  # stock weights, auto-download
img = sorted(glob.glob("images/*"))[0]
out = ocr.predict(cv2.imread(img))
print("stock OCR ran on", img); print([ (r["rec_text"], r["rec_score"]) for r in out][:3])
from ultralytics import YOLO
r = YOLO("best.pt").predict(img, conf=0.25, verbose=False)[0]
print("YOLO boxes:", len(r.boxes))
