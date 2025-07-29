import json, time, websockets, asyncio
from stats import bump

HUB_WS_URL = "ws://localhost:3001"
hub_ws = None

async def ws_loop():
    global hub_ws
    while True:
        try:
            hub_ws = await websockets.connect(HUB_WS_URL)
            await hub_ws.wait_closed()
        except Exception:
            await asyncio.sleep(3)

async def send_result(cid, fid, yaw, pitch, blink):
    if hub_ws:
        payload = {
            "socketId": cid, "frameId": fid,
            "timestamp": int(time.time()*1000),
            "gaze": {"x": yaw, "y": pitch},
            "blink": blink
        }
        await hub_ws.send(json.dumps(payload))
        bump("sent")
