import os, json, time, tempfile, asyncio, threading, uuid, logging
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse
import google.generativeai as genai
import requests

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Transcripción Reuniones")

GEMINI_API_KEY  = os.getenv("GEMINI_API_KEY",  "AIzaSyDSeoEFVD6lX_6PrOMau4npNuo5d1SywIM")
NOTION_TOKEN    = os.getenv("NOTION_TOKEN",    "")
NOTION_PARENT_ID = os.getenv("NOTION_PARENT_ID", "")

# Gemini 2.5 Flash pricing – USD per 1M tokens
PRICE_IN  = 0.075
PRICE_OUT = 0.30
EUR_RATE  = 0.92

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-2.5-flash")

tasks: dict = {}   # In-memory task store (single instance is fine for free tier)

MIME_EXT = {
    "audio/webm": ".webm", "audio/mp4": ".mp4", "audio/m4a": ".m4a",
    "audio/mpeg": ".mp3",  "audio/mp3": ".mp3", "audio/wav": ".wav",
    "audio/ogg": ".ogg",   "audio/aac": ".aac", "audio/flac": ".flac",
    "video/webm": ".webm",
}


# ─── Upload endpoint ──────────────────────────────────────────────────────────

@app.post("/api/upload")
async def upload_audio(audio: UploadFile = File(...)):
    task_id = str(uuid.uuid4())
    mime = (audio.content_type or "audio/webm").split(";")[0].strip()
    suffix = MIME_EXT.get(mime, ".webm")

    content = await audio.read()
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp.write(content)
    tmp.close()

    tasks[task_id] = {
        "status": "pending", "steps": [], "result": None,
        "tmp_path": tmp.name, "mime": mime, "file_size": len(content),
    }
    threading.Thread(target=_process, args=(task_id,), daemon=True).start()
    return {"task_id": task_id}


# ─── SSE progress stream ──────────────────────────────────────────────────────

@app.get("/api/stream/{task_id}")
async def stream_task(task_id: str):
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="Tarea no encontrada")

    async def gen():
        seen, elapsed = 0, 0
        while elapsed < 720:
            task = tasks.get(task_id, {})
            steps = task.get("steps", [])
            while seen < len(steps):
                yield f"data: {json.dumps({'type': 'step', **steps[seen]})}\n\n"
                seen += 1
            if task.get("status") == "done":
                yield f"data: {json.dumps({'type': 'done', 'result': task['result']})}\n\n"
                return
            if task.get("status") == "error":
                yield f"data: {json.dumps({'type': 'error', 'result': task['result']})}\n\n"
                return
            await asyncio.sleep(0.8)
            elapsed += 0.8
        yield f"data: {json.dumps({'type':'error','result':{'error':'Timeout (12 min)'}})}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ─── Background processing ────────────────────────────────────────────────────

def _step(tid, step, msg, icon="⏳"):
    tasks[tid]["steps"].append({"step": step, "message": msg, "icon": icon})
    logger.info(f"[{tid[:8]}] {msg}")


def _process(task_id: str):
    task = tasks[task_id]
    task["status"] = "processing"
    try:
        # 1. Upload to Gemini Files API
        _step(task_id, "upload", "Subiendo audio a Gemini Files API...", "☁️")
        gfile = genai.upload_file(path=task["tmp_path"], mime_type=task["mime"])

        # 2. Wait for ACTIVE
        _step(task_id, "wait", "Procesando audio...", "🔄")
        while gfile.state.name == "PROCESSING":
            time.sleep(2)
            gfile = genai.get_file(gfile.name)
        if gfile.state.name != "ACTIVE":
            raise RuntimeError(f"Gemini no pudo procesar el audio ({gfile.state.name})")

        # 3. Transcribe
        _step(task_id, "transcribe", "Transcribiendo la reunión...", "📝")
        tr = model.generate_content(
            [gfile,
             "Transcribe LITERALMENTE todo el audio en español. "
             "Incluye todos los detalles, nombres y números. "
             "Indica cada hablante si es distinguible (Persona 1, Persona 2...). "
             "NO resumas nada. Transcribe palabra por palabra."],
            generation_config=genai.GenerationConfig(max_output_tokens=65536),
        )
        transcription = tr.text
        in1, out1 = tr.usage_metadata.prompt_token_count, tr.usage_metadata.candidates_token_count

        # 4. Summarise + action items
        _step(task_id, "summarize", "Generando resumen e insights...", "🧠")
        sm = model.generate_content(
            f"""Analiza esta transcripción de reunión y genera un informe en español con estas secciones:

## Resumen ejecutivo
(3-5 puntos clave de la reunión)

## Decisiones tomadas
(Lista de decisiones concretas acordadas)

## Tareas y próximos pasos
(Lista de TO-DOs con responsable si se menciona)

## Temas pendientes
(Cosas que quedaron sin resolver o para seguimiento)

TRANSCRIPCIÓN:
{transcription[:25000]}""",
            generation_config=genai.GenerationConfig(max_output_tokens=4096),
        )
        summary = sm.text
        in2, out2 = sm.usage_metadata.prompt_token_count, sm.usage_metadata.candidates_token_count

        # 5. Cost
        total_in  = in1 + in2
        total_out = out1 + out2
        cost_usd = (total_in * PRICE_IN + total_out * PRICE_OUT) / 1_000_000
        cost_eur = cost_usd * EUR_RATE
        # Audio duration estimate: Gemini tokenises audio at ~1 token/second
        audio_tokens = in1 - 50  # subtract prompt tokens (~50)
        audio_secs = max(0, audio_tokens)

        # 6. Notion (optional)
        notion_url = None
        if NOTION_TOKEN and NOTION_PARENT_ID:
            _step(task_id, "notion", "Creando página en Notion...", "📓")
            try:
                notion_url = _create_notion_page(transcription, summary)
            except Exception as ne:
                logger.warning(f"Notion: {ne}")

        # 7. Cleanup Gemini file
        try: genai.delete_file(gfile.name)
        except: pass
        try: os.unlink(task["tmp_path"])
        except: pass

        _step(task_id, "done", "¡Procesamiento completado!", "✅")
        task["status"] = "done"
        task["result"] = {
            "transcription": transcription,
            "summary":       summary,
            "notion_url":    notion_url,
            "cost": {
                "usd":          round(cost_usd, 6),
                "eur":          round(cost_eur, 6),
                "eur_display":  f"{cost_eur:.4f}",
                "input_tokens": total_in,
                "output_tokens":total_out,
                "chars":        len(transcription),
                "audio_secs":   audio_secs,
            },
        }

    except Exception as e:
        logger.error(f"Error procesando {task_id}: {e}", exc_info=True)
        task["status"] = "error"
        task["result"] = {"error": str(e)}
        _step(task_id, "error", f"Error: {e}", "❌")
        try: os.unlink(task.get("tmp_path", ""))
        except: pass


# ─── Notion helper ────────────────────────────────────────────────────────────

def _create_notion_page(transcription: str, summary: str) -> str:
    title = f"Reunión {time.strftime('%d/%m/%Y %H:%M')}"

    def h2(text):
        return {"object": "block", "type": "heading_2",
                "heading_2": {"rich_text": [{"type": "text", "text": {"content": text}}]}}

    def para(text, bold=False):
        return {"object": "block", "type": "paragraph",
                "paragraph": {"rich_text": [{"type": "text", "text": {"content": text[:2000]},
                                             "annotations": {"bold": bold}}]}}

    def divider():
        return {"object": "block", "type": "divider", "divider": {}}

    blocks = [h2("📋 Resumen de la reunión")]
    for line in summary.split("\n"):
        if line.strip():
            blocks.append(para(line.strip(), bold=line.startswith("#") or line.startswith("**")))

    blocks.append(divider())
    blocks.append(h2("📝 Transcripción completa"))
    for i in range(0, min(len(transcription), 95000), 1900):
        chunk = transcription[i:i + 1900].strip()
        if chunk:
            blocks.append(para(chunk))

    headers = {
        "Authorization":  f"Bearer {NOTION_TOKEN}",
        "Content-Type":   "application/json",
        "Notion-Version": "2022-06-28",
    }
    payload = {
        "parent":     {"page_id": NOTION_PARENT_ID.replace("-", "")},
        "properties": {"title": {"title": [{"text": {"content": title}}]}},
        "children":   blocks[:100],
    }
    resp = requests.post("https://api.notion.com/v1/pages", headers=headers, json=payload, timeout=30)
    resp.raise_for_status()
    page_id = resp.json()["id"]

    # Append remaining blocks (Notion limit: 100 per call)
    if len(blocks) > 100:
        url = f"https://api.notion.com/v1/blocks/{page_id}/children"
        for i in range(100, len(blocks), 100):
            requests.patch(url, headers=headers,
                           json={"children": blocks[i:i + 100]}, timeout=30)

    return resp.json().get("url", "")


# ─── Static files (MUST be last) ─────────────────────────────────────────────
app.mount("/", StaticFiles(directory="static", html=True), name="static")
