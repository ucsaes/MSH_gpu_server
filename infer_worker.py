# infer_worker.py
import asyncio, torch, cv2, numpy as np, os, time
from openface.face_detection  import FaceDetector
from openface.multitask_model import MultitaskPredictor
from openface.landmark_detection import LandmarkDetector
from utils import send_result
from pathlib import Path
from collections import deque
from collections import defaultdict
from stats import bump

DUMP_DIR = Path("./debug_faces")
DUMP_DIR.mkdir(exist_ok=True)
last_dump = {}              # clientId → timestamp
dump_keep = deque(maxlen=10) # 최근 50개 파일 경로만 보관

LEFT_EYE   = [60, 64, 61, 62, 66, 67] 
RIGHT_EYE  = [68, 72, 69, 70, 74, 75]   

def eye_aspect_ratio(lmk, eye_idx):
    """lmk: (98,2) ndarray, eye_idx: list[6]"""
    p1, p2, p3, p4, p5, p6 = lmk[eye_idx]
    A = np.linalg.norm(p3 - p6)          # 위-1 ↔ 아래-1
    B = np.linalg.norm(p4 - p5)          # 위-2 ↔ 아래-2
    C = np.linalg.norm(p1 - p2)          # 좌 ↔ 우
    return (A + B) / (2.0 * C + 1e-6)    # 1e-6 : 0 나누기 방지

def preprocess_allow_ndarray(self, image, resize=True):
    # 1) 이미지 로드 -------------------------------------------------
    if isinstance(image, str):
        img_raw = cv2.imread(image, cv2.IMREAD_COLOR)
        if img_raw is None:
            return None, None
    else:                                  # BGR ndarray
        img_raw = image.copy()

    # 2) 리사이즈 ----------------------------------------------------
    if resize and max(img_raw.shape) > 1080:
        h, w = img_raw.shape[:2]
        s = 1080 / max(h, w)
        img_raw = cv2.resize(img_raw, (int(w*s), int(h*s)))

    # 3) BGR + mean subtract → Tensor --------------------------------
    img = np.float32(img_raw)
    img -= (104, 117, 123)                 # ⬅ RetinaFace 학습 규격
    img = torch.from_numpy(img.transpose(2,0,1)).unsqueeze(0).to(self.device)
    return img, img_raw                    # (Tensor, 원본BGR)

FaceDetector.preprocess_image = preprocess_allow_ndarray

####실제코드

class GazeWorker:
    def __init__(self, queue: asyncio.Queue):
        self.q = queue
        device = "cuda"
        self.detector = FaceDetector(
            model_path="weights/Alignment_RetinaFace.pth",
            device=device)
        self.mtl = MultitaskPredictor(
            model_path="weights/MTL_backbone.pth",
            device=device)
        torch.backends.cudnn.benchmark = True  # 가변 해상도 최적화
        self.prev = defaultdict(lambda: (0.0, 0.0, False))
        self.fcount = defaultdict(int)

    async def run(self):
        while True:
            cid, fid, img = await self.q.get()
            yaw, pitch, blink = self._infer(img, cid)
            asyncio.create_task(
                send_result(cid, fid, yaw, pitch, blink)    # main.py에 import
            )
            bump("done")
            self.q.task_done()

    def _infer(self, img_bgr, cid=None):
        # ---------- 1. 얼굴 검출 ----------
        face_np, dets = self.detector.get_face(img_bgr)   # dets 꼭 받아둔다
        if face_np is None or face_np.size == 0:
            return self.prev[cid]                         # 얼굴 못 찾음 → 이전값

        # ---------- 2. 시선 추정 ----------
        with torch.no_grad():
            _, gaze, au = self.mtl.predict(face_np)
        yaw, pitch = gaze[0,0].item(), gaze[0,1].item()

        # ---------- 3. blink 계산(2프레임마다) ----------
        val = au[0, 7].item()*1000
        blink = bool(val < 0.3)


        # ---------- 4. 상태 저장 & 반환 ----------
        self.prev[cid] = (yaw, pitch, blink)
        return self.prev[cid]