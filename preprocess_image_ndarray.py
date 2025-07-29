# -----------------------------------------------
# preprocess_image_ndarray.py
#  - img_input : str  (파일 경로)  또는  np.ndarray (BGR 이미지)
#  - 나머지 인자/반환은 원본과 동일
# -----------------------------------------------
import cv2, torch, numpy as np
from PIL import Image
from torchvision import transforms
# RetinaFace util import 들은 동일 (PriorBox, decode, ...)

# 얼굴 crop 이후 쓰이는 transform (원본 코드에 맞춰 둔다)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def preprocess_image_ndarray(self, img_input,                      # ← 변경!
                     retinaface_model,
                     device,
                     resize=1,
                     confidence_threshold=0.02,
                     nms_threshold=0.4,
                     vis_thres=0.5):
    """경로 str 또는 BGR ndarray를 입력받아 얼굴 crop 텐서, dets 반환"""
    # 1) -------- 이미지 로드 --------------------------------------
    if isinstance(img_input, str):
        img_raw = cv2.imread(img_input, cv2.IMREAD_COLOR)   # BGR uint8
        if img_raw is None:
            raise FileNotFoundError(img_input)
    else:                           # np.ndarray 직접 전달
        img_raw = img_input.copy()  # 원본 보존

    # 2) -------- RetinaFace 전처리 (mean subtract) ---------------
    img = np.float32(img_raw)
    if resize != 1:
        img = cv2.resize(img, None, fx=resize, fy=resize,
                         interpolation=cv2.INTER_LINEAR)
    im_height, im_width, _ = img.shape
    scale = torch.tensor([im_width, im_height, im_width, im_height],
                         device=device)

    # BGR 이미지에서 평균 값 빼기
    img -= (104, 117, 123)
    img = img.transpose(2, 0, 1)                # HWC → CHW
    img = torch.from_numpy(img).unsqueeze(0).to(device)

    # 3) -------- RetinaFace 추론 -------------------------------
    with torch.no_grad():
        loc, conf, landms = retinaface_model(img)

    # 4) -------- 디코딩 & NMS ----------------------------------
    priorbox = PriorBox(cfg_mnet, image_size=(im_height, im_width))
    priors = priorbox.forward().to(device)
    boxes = decode(loc.data.squeeze(0), priors.data, cfg_mnet['variance'])
    boxes = boxes * scale / resize
    boxes = boxes.cpu().numpy()
    scores = conf.squeeze(0).data.cpu().numpy()[:, 1]

    landms = decode_landm(landms.data.squeeze(0), priors.data, cfg_mnet['variance'])
    scale1 = torch.tensor([img.shape[3], img.shape[2]] * 5, device=device)
    landms = (landms * scale1 / resize).cpu().numpy()

    # confidence filter
    keep = np.where(scores > confidence_threshold)[0]
    boxes, landms, scores = boxes[keep], landms[keep], scores[keep]

    # sort & NMS
    order = scores.argsort()[::-1]
    boxes, landms, scores = boxes[order], landms[order], scores[order]

    dets = np.hstack((boxes, scores[:, None])).astype(np.float32, copy=False)
    keep = py_cpu_nms(dets, nms_threshold)
    dets, landms = dets[keep], landms[keep]

    # 5) -------- 얼굴 없으면 None --------------------------------
    if len(dets) == 0:
        return None, None

    b = dets[0].astype(int)        # 최고 점수 박스
    # if b[4] < vis_thres:         # 필요하면 주석 해제
    #     return None, None

    # 6) -------- 얼굴 crop & transform ---------------------------
    face = img_raw[b[1]:b[3], b[0]:b[2]]
    face = Image.fromarray(face)          # BGR → PIL은 자동 RGB
    face = transform(face).unsqueeze(0).to(device)

    return face, dets
