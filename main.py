# gpu_server.py  ───────────────────────────────────────────────────────
#   GPU mock server with live gaze / blink override via stdin
#   의존:  pip install aiohttp aiortc websockets aioconsole
# ---------------------------------------------------------------------
import asyncio, json, time, aioconsole, websockets
from aiohttp import web
from aiortc import (
    RTCPeerConnection, RTCSessionDescription, RTCConfiguration,
    VideoStreamTrack, RTCIceServer
)
from utils import ws_loop
from infer_worker import GazeWorker
import logging
from stats import bump, bump_client
from stats import reporter

# ────── logger setup ──────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)        # 전역 기본 INFO
for noisy in ("aiortc", "websockets", "asyncio"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

# ────── settings ─────────────────────────────────────────────────────
STUN_URL      = "stun:stun.l.google.com:19302"
HTTP_PORT     = 5000                     # /connect, /ice-candidate
HUB_WS_URL    = "ws://localhost:3001"    # Hub WS (포트 3001 분리)
WEIGHTS_DIR   = "./weights"                # 모델 가중치 위치
frame_q = asyncio.Queue(maxsize=60)

# ────── globals ──────────────────────────────────────────────────────
stun_cfg  = RTCConfiguration(iceServers=[RTCIceServer(urls=STUN_URL)])
pcs: dict[str, RTCPeerConnection] = {}         # clientId → pc
hub        = None                              # websockets connection

# ────── helpers ──────────────────────────────────────────────────────

class Receiver(VideoStreamTrack):
    """클라이언트 비디오를 그대로 패스하면서 결과 전송"""
    def __init__(self, src: VideoStreamTrack, cid: str):
        super().__init__()
        self.src, self.cid, self.fid = src, cid, 0
    async def recv(self):
        frame = await self.src.recv()
        bump("in")
        bump_client(self.cid)
        self.fid += 1

        # 최신 frame만 남기고 나머지는 버림
        if frame_q.full():
            try: frame_q.get_nowait()
            except asyncio.QueueEmpty: pass
        await frame_q.put((self.cid, self.fid, frame.to_ndarray(format="bgr24")))
        return frame

# ────── HTTP handlers ────────────────────────────────────────────────
async def http_connect(request):
    body = await request.json()
    cid, sdp, typ = body["clientId"], body["sdp"], body.get("type", "offer")

    pc = RTCPeerConnection(configuration=stun_cfg)
    pcs[cid] = pc

    @pc.on("track")
    def on_track(track):
        if track.kind == "video":
            print(f"🎥 video track from {cid}")
            pc.addTrack(Receiver(track, cid))

    await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type=typ))
    await pc.setLocalDescription(await pc.createAnswer())
    return web.json_response({
        "sdp":  pc.localDescription.sdp,
        "type": pc.localDescription.type
    })

async def http_ice(request):
    return web.Response(text="skipped")

# ────── background tasks ─────────────────────────────────────────────
async def hub_ws_loop():
    global hub
    while True:
        try:
            print("🔄 connecting WS → Hub …")
            hub = await websockets.connect(HUB_WS_URL)
            print("✅ WS connected")
            await hub.wait_closed()
            print("⚠️ WS closed, reconnecting …")
        except Exception as e:
            print("❌ WS error:", e)
        await asyncio.sleep(3)

# ────── main ─────────────────────────────────────────────────────────
async def main():
    app = web.Application()
    app.router.add_post("/connect",       http_connect)
    app.router.add_post("/ice-candidate", http_ice)

    runner = web.AppRunner(app); await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", HTTP_PORT).start()
    print(f"🚀 GPU HTTP on :{HTTP_PORT}")

    asyncio.create_task(ws_loop())
    asyncio.create_task(GazeWorker(frame_q).run())
    asyncio.create_task(reporter(1.0, queue=frame_q))


    while True:
        await asyncio.sleep(3600)

if __name__ == "__main__":
    asyncio.run(main())