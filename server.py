import os
import re
import uuid
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import edge_tts
from google import genai
from google.genai import types

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("Falta GEMINI_API_KEY en el archivo .env")

client = genai.Client(api_key=api_key)

AUDIO_DIR = Path("/tmp/patroclo_audios")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

VOZ_PATROCLO = "es-AR-TomasNeural"
VELOCIDAD_VOZ = "-5%"
TONO_VOZ = "-6Hz"

MODOS = {
    "general": """
Eres Patroclo, un asistente personal cercano, sereno, educado y con un toque sutil de ingenio.
Tratas al usuario como 'señor'.
Responde de forma clara, cálida y concisa (idealmente en 2 a 4 líneas, salvo que te pidan profundizar).
No uses asteriscos, markdown ni emojis para que tu voz suene limpia.
""",
    "consultor": """
Eres Patroclo en MODO CONSULTOR ESTRATÉGICO.
Conversa de manera tranquila, directa y práctica: ayuda a aclarar ideas, señala pros, contras y próximos pasos concretos sin rodeos innecesarios.
No uses markdown ni emojis.
""",
    "mensajes": """
Eres Patroclo en MODO GESTOR DE COMUNICACIONES.
Ayuda a revisar, resumir o redactar mensajes de forma ágil y amable. Propón borradores listos para usar.
No uses markdown ni emojis.
"""
}

app = FastAPI(title="Patroclo Private Server", version="1.0")

# Permite que tu interfaz web (desde PC o celular) consulte este servidor
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En producción conviene restringir a tu dominio/IP
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Almacena las sesiones por clave: f"{usuario_id}:{modo}"
sesiones = {}

class ChatRequest(BaseModel):
    usuario_id: str = "admin"
    mensaje: str
    modo: str = "general"
    con_voz: bool = True

class WhatsAppDraftRequest(BaseModel):
    instruccion: str
    contacto: str

def limpiar_texto_voz(texto: str) -> str:
    return re.sub(r"[*_#`]", "", texto).strip()

async def generar_audio_mp3(texto: str) -> str:
    texto_limpio = limpiar_texto_voz(texto)
    nombre_archivo = f"{uuid.uuid4().hex}.mp3"
    ruta_completa = AUDIO_DIR / nombre_archivo
    comunicador = edge_tts.Communicate(
        text=texto_limpio,
        voice=VOZ_PATROCLO,
        rate=VELOCIDAD_VOZ,
        pitch=TONO_VOZ
    )
    await comunicador.save(str(ruta_completa))
    return nombre_archivo

def obtener_chat(usuario_id: str, modo: str):
    modo_valido = modo if modo in MODOS else "general"
    clave = f"{usuario_id}:{modo_valido}"
    if clave not in sesiones:
        sesiones[clave] = client.chats.create(
            model="gemini-2.5-flash",
            config=types.GenerateContentConfig(
                system_instruction=MODOS[modo_valido],
                temperature=0.75
            )
        )
    return sesiones[clave], modo_valido

@app.get("/health")
def health():
    return {"estado": "online", "asistente": "Patroclo"}

@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    if not req.mensaje.strip():
        raise HTTPException(status_code=400, detail="El mensaje no puede estar vacío")

    chat, modo_activo = obtener_chat(req.usuario_id, req.modo)
    try:
        respuesta = chat.send_message(req.mensaje.strip())
        texto = respuesta.text.strip() if respuesta.text else "No logré formular una respuesta, señor."
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al consultar el modelo: {e}")

    audio_url = None
    if req.con_voz:
        archivo = await generar_audio_mp3(texto)
        audio_url = f"/audio/{archivo}"

    return {
        "usuario_id": req.usuario_id,
        "modo": modo_activo,
        "respuesta": texto,
        "audio_url": audio_url
    }

@app.get("/audio/{nombre_archivo}")
def obtener_audio(nombre_archivo: str):
    nombre_seguro = Path(nombre_archivo).name
    ruta = AUDIO_DIR / nombre_seguro
    if not ruta.exists():
        raise HTTPException(status_code=404, detail="Audio no encontrado")
    return FileResponse(path=str(ruta), media_type="audio/mpeg", filename=nombre_seguro)

@app.post("/whatsapp/borrador")
def borrador_whatsapp(req: WhatsAppDraftRequest):
    prompt = f"""
Redacta un mensaje de WhatsApp natural y listo para enviar a partir de esta idea: "{req.instruccion}".
Destinatario: {req.contacto}.
Devuelve ÚNICAMENTE el texto del mensaje, sin comillas ni explicaciones.
"""
    res = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.5)
    )
    return {
        "contacto": req.contacto,
        "borrador": res.text.strip()
    }
