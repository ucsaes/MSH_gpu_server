# gpu_server.py  ───────────────────────────────────────────────────────
#   GPU mock server with live gaze / blink override via stdin
#   의존:  pip install aiohttp aiortc websockets aioconsole
# ---------------------------------------------------------------------
import asyncio, json, time, aioconsole, websockets
from aiohttp import web
from aiortc import (
    RTCPeerConnection, RTCSessionDescription, RTCConfiguration,
    VideoStreamTrack, RTCIceServer, RTCIceCandidate
)
from utils import ws_loop
from infer_worker import GazeWorker
import logging
from stats import bump, bump_client
from stats import reporter
from collections import deque

# ────── logger setup ──────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)        # 전역 기본 INFO
for noisy in ("aiortc", "websockets", "asyncio"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

# ────── settings ─────────────────────────────────────────────────────
STUN_URL      = "stun:stun.l.google.com:19302"
HTTP_PORT     = 5000                     # /connect, /ice-candidate
HUB_WS_URL    = "ws://localhost:3001"    # Hub WS (포트 3001 분리)
WEIGHTS_DIR   = "./weights"                # 모델 가중치 위치
client_bufs: dict[str, deque] = {}

# ────── globals ──────────────────────────────────────────────────────
stun_cfg  = RTCConfiguration(iceServers=[RTCIceServer(urls=STUN_URL)])
iceQueue: dict[str, list[dict]] = {}           # 클라이언트와의 ICE 후보 저장
pcs: dict[str, RTCPeerConnection] = {}         # clientId → pc
hub        = None                              # websockets connection

# ────── helpers ──────────────────────────────────────────────────────

class Receiver(VideoStreamTrack):
    """클라이언트 비디오를 그대로 패스하면서 결과 전송"""
    def __init__(self, src: VideoStreamTrack, cid: str, buf):
        super().__init__()
        self.src, self.cid, self.buf, self.fid = src, cid, buf, 0
    async def recv(self):
        frame = await self.src.recv()
        bump("in")
        bump_client(self.cid)

        # 최신 frame만 남기고 나머지는 버림
        self.fid += 1
        self.buf.clear();           # 항상 최신 1장만
        self.buf.append((self.cid, self.fid, frame))
        return frame

# ────── HTTP handlers ────────────────────────────────────────────────
async def http_connect(request):
    body = await request.json()
    sid, sdp, typ = body["socketId"], body["sdp"], body.get("type", "offer")

    pc = RTCPeerConnection(configuration=stun_cfg)
    pcs[sid] = pc

    @pc.on("track")
    def on_track(track):
        if track.kind == "video":
            if sid not in client_bufs:
                buf = deque(maxlen=1)
                client_bufs[sid] = buf
                asyncio.create_task(GazeWorker(buf, sid).run())
            print(f"🎥 video track from {sid}")
            pc.addTrack(Receiver(track, sid, buf))

    await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type=typ))
    for candidate in iceQueue.pop(sid, []):
        await pc.addIceCandidate(candidate)
    await pc.setLocalDescription(await pc.createAnswer())
    return web.json_response({
        "sdp":  pc.localDescription.sdp,
        "type": pc.localDescription.type
    })

async def http_ice(request):
    body = await request.json()
    sid, ice = body["socketId"], body["candidate"]
    # candidate 파싱
    candidate_str = ice["candidate"]
    fields = candidate_str.split()

    candidate = RTCIceCandidate(
        foundation=fields[0].split(":")[1],
        component=int(fields[1]),
        protocol=fields[2].lower(),
        priority=int(fields[3]),
        ip=fields[4],
        port=int(fields[5]),
        type=fields[7],
        sdpMid=ice.get("sdpMid"),
        sdpMLineIndex=ice.get("sdpMLineIndex")
    )

    pc = pcs.get(sid)
    if pc and pc.remoteDescription is not None:
        await pc.addIceCandidate(candidate)
    else:
        if sid not in iceQueue:
            iceQueue[sid] = []
        iceQueue[sid].append(candidate)
    return web.Response(text="ok")

async def http_disconnect(request):
    body = await request.json()
    sid = body["socketId"]
    
    # pcs에서 제거
    pc = pcs.pop(sid, None)
    # 관련 리소스 제거
    if pc:
        for sender in pc.getSenders():
            track = sender.track
            if track:
                track.stop()
        if pc.connectionState != "closed":
            await pc.close()
    # ICE 후보 큐 제거
    iceQueue.pop(sid, None)
    print(f"🎥 socket disconnected, 리소스 제거 {sid}")

    return web.Response(text="disconnected")


# ────── main ─────────────────────────────────────────────────────────
async def main():
    app = web.Application()
    app.router.add_post("/connect",       http_connect)
    app.router.add_post("/disconnect",    http_disconnect)
    app.router.add_post("/ice-candidate", http_ice)

    runner = web.AppRunner(app); await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", HTTP_PORT).start()
    print(f"🚀 GPU HTTP on :{HTTP_PORT}")

    asyncio.create_task(ws_loop())
    asyncio.create_task(reporter(1.0))


    while True:
        await asyncio.sleep(3600)

if __name__ == "__main__":
    asyncio.run(main())