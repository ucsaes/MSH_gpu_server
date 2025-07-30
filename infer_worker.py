# infer_worker.py
import asyncio, torch, cv2, numpy as np, os, time
from openface.face_detection  import FaceDetector
from openface.multitask_model import MultitaskPredictor
from blinkModel import Model as BlinkNet
import torch.nn.functional as F
from utils import send_result
from pathlib import Path
from collections import deque
from collections import defaultdict
from stats import bump
from collections import OrderedDict

DUMP_DIR = Path("./debug_faces")
DUMP_DIR.mkdir(exist_ok=True)
last_dump = {}              # clientId → timestamp
dump_keep = deque(maxlen=10) # 최근 50개 파일 경로만 보관

DEBUG = True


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
        self.device = "cuda"
        self.detector = FaceDetector(
            model_path="weights/Alignment_RetinaFace.pth",
            device=self.device)
        self.mtl = MultitaskPredictor(
            model_path="weights/MTL_backbone.pth",
            device=self.device)
        torch.backends.cudnn.benchmark = True  # 가변 해상도 최적화
        self.blink = BlinkNet(num_classes=2).to(self.device)
        raw = torch.load('weights/blink.t7', map_location=self.device)
        for key in ['state_dict', 'net', 'model', 'weights']:
            if key in raw:
                raw = raw[key]
        clean = OrderedDict()
        for k, v in raw.items():
            name = k[7:] if k.startswith('module.') else k
            clean[name] = v
        self.blink.load_state_dict(clean, strict=True)
        self.blink.eval()


        self.prev = defaultdict(lambda: (0.0, 0.0, False))
        self.fcount = defaultdict(int)
        self.closed_cnt = defaultdict(int)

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

        # ---------- 3. blink 계산 ----------
        cxR, cyR, cxL, cyL = map(float, dets[0,5:9])
        eye_dist = np.hypot(cxR-cxL, cyR-cyL)
        SHAPE = 24
        S = int(0.5 * eye_dist)        # 각 눈 패치 한 변(대략)

        def crop_eye(img, cx, cy):
            return cv2.getRectSubPix(img, (S, S), (cx, cy))

        l_eye = crop_eye(img_bgr, cxL, cyL)
        r_eye = crop_eye(img_bgr, cxR, cyR)
        if l_eye is None or r_eye is None or l_eye.size == 0 or r_eye.size == 0:
            return self.prev[cid]
        l_eye = cv2.resize(l_eye, (SHAPE, SHAPE), interpolation=cv2.INTER_CUBIC)
        r_eye = cv2.resize(r_eye, (SHAPE, SHAPE), interpolation=cv2.INTER_CUBIC)
        
        def to_tensor_eye(eye_bgr):
            gray = cv2.cvtColor(eye_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            return torch.from_numpy(gray).unsqueeze(0).unsqueeze(0)  # (1,1,24,24)


        # BGR → gray → Tensor(1,1,64,128)

        with torch.no_grad():
            l_out = self.blink(to_tensor_eye(l_eye).to(self.device))
            r_out = self.blink(to_tensor_eye(r_eye).to(self.device))

        p_closed_l = F.softmax(l_out, 1)[0, 0].item()   # 클래스 0 = Close
        p_closed_r = F.softmax(r_out, 1)[0, 0].item()
        p_closed   = min(p_closed_l, p_closed_r)

        # Debounce: 3 프레임 연속 ‘닫힘’이면 blink 발생
        TH = 0.95
        cnt = self.closed_cnt[cid] + 1 if p_closed > TH else 0
        blink = (cnt >= 2)          # 이 프레임에서만 True
        self.closed_cnt[cid] = cnt

        # ---------- 4. 상태 저장 & 반환 ----------
        self.prev[cid] = (yaw, pitch, blink)
        return self.prev[cid]