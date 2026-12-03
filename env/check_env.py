"""Run on a GPU node: python env/check_env.py
Checks torch + paddle can both use the GPU in ONE process (the usual failure point),
then loads best.pt and the OCR recognizer."""
import os, sys

import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available())
assert torch.cuda.is_available(), "No GPU visible: are you on a GPU node (salloc -G 1)?"
x = torch.randn(64, 64, device="cuda"); print("torch matmul ok", (x @ x).sum().item() != 0)

import paddle
print("paddle", paddle.__version__, "cuda", paddle.version.cuda(), "cudnn", paddle.version.cudnn())
paddle.utils.run_check()

# torch AFTER paddle, in same process: conv exercises cuDNN in both
y = torch.nn.Conv2d(3, 8, 3).cuda()(torch.randn(1, 3, 32, 32, device="cuda"))
print("torch conv after paddle ok", tuple(y.shape))

import ultralytics
print("ultralytics", ultralytics.__version__)
from ultralytics import YOLO
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
m = YOLO(os.path.join(root, "best.pt"))
print("best.pt loaded, classes:", m.names)

from paddleocr import TextRecognition
rec_dir = os.path.join(root, "PP-OCRv5_server_rec_infer")
print("rec dir files:", sorted(os.listdir(rec_dir)))
ocr = TextRecognition(model_name="PP-OCRv5_server_rec", model_dir=rec_dir, device="gpu:0")
print("OCR loaded OK")
