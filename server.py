from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import cv2
import asyncio
import numpy as np
from fastapi.responses import HTMLResponse

app = FastAPI()


@app.get("/")
async def get():
    return HTMLResponse("HelloServer")


def process_frame(frame):
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    print("proc")
    return frame


async def receive(websocket: WebSocket, queue: asyncio.Queue):
    bytedata = await websocket.receive_bytes()
    try:
        print("rec", len(bytedata))
        queue.put_nowait(bytedata)
    except asyncio.QueueFull:
        pass


async def detect(websocket: WebSocket, queue: asyncio.Queue):
    while True:
        bytedata = await queue.get()
        data = np.frombuffer(bytedata, dtype=np.uint8)
        img = cv2.imdecode(data, 1)
        frame = process_frame(img)
        buffer = cv2.imencode(".jpg", frame)[1]
        data_encode = np.array(buffer)
        encoded_frame = data_encode.tobytes()
        # encoded_frame = base64.b64encode(buffer)
        print(len(encoded_frame))
        await websocket.send_bytes(encoded_frame)


@app.websocket("/face-detection")
async def face_detection(websocket: WebSocket):
    await websocket.accept()
    queue: asyncio.Queue = asyncio.Queue(maxsize=10)
    detect_task = asyncio.create_task(detect(websocket, queue))
    try:
        while True:
            await receive(websocket, queue)
    except WebSocketDisconnect:
        detect_task.cancel()
        await websocket.close()
