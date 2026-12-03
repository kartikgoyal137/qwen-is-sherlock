import asyncio
import json
from pathlib import Path

import modal
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

HERE = Path(__file__).resolve().parent
api = FastAPI(title="Holmes")
Holmes = modal.Cls.from_name("holmes-chat", "Holmes")
FINAL_MODEL = "/ckpt/grpo_v1/merged_r07"
BASE_MODEL = "Qwen/Qwen3.5-4B"
MODES = {
    "final": (FINAL_MODEL, True),
    "base": (BASE_MODEL, True),
}


@api.get("/")
async def index():
    return FileResponse(HERE / "index.html", media_type="text/html")


@api.post("/api/warm")
async def warm(request: Request):
    try:
        mode = (await request.json()).get("mode", "final")
    except Exception:
        mode = "final"
    model, _ = MODES.get(mode, MODES["final"])

    async def _warm():
        try:
            await Holmes(model_path=model).warm.remote.aio()
        except Exception as e:
            print(f"warm-up failed: {e}")
    asyncio.create_task(_warm())
    return {"warming": True}


@api.post("/api/chat")
async def chat(request: Request):
    try:
        body = await request.json()
    except json.JSONDecodeError:
        return JSONResponse({"error": "Request body must be JSON."}, status_code=400)
    messages = body.get("messages", [])
    mode = body.get("mode", "final")
    if mode not in MODES:
        return JSONResponse({"error": f"Unknown mode {mode!r}."}, status_code=400)
    model, use_system_prompt = MODES[mode]

    async def stream():
        try:
            async for delta in Holmes(model_path=model).reply.remote_gen.aio(messages, use_system_prompt):
                yield f"data: {json.dumps({'delta': delta})}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': f'The model could not reply: {e}'})}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


if __name__ == "__main__":
    uvicorn.run(api, host="127.0.0.1", port=8000)
