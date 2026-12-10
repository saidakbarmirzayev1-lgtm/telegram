import os
import json
import time
import base64
import asyncio
import logging
from typing import Dict, Any, List, Optional

import httpx
from openai import AsyncOpenAI
from dotenv import load_dotenv
from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from itsdangerous import URLSafeSerializer, BadSignature
from telethon import TelegramClient, events
from telethon.sessions import StringSession
from telethon.tl.types import (
    User,
    UpdateUserTyping,
    UpdateReadHistoryOutbox,
)

load_dotenv()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("tg_ai_proxy")

# ================== ENV KONFIGURATSIYA ==================
API_ID = int(os.getenv("API_ID", "0"))
API_HASH = os.getenv("API_HASH", "")
STRING_SESSION = os.getenv("STRING_SESSION", "")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")
SECRET_KEY = os.getenv("SECRET_KEY", ADMIN_PASSWORD + "_secret_salt_2026")
PORT = int(os.getenv("PORT", "8000"))

CONFIG_MARKER = "⚙️ TELEGRAM_AI_PROXY_CONFIG_V1"
ALLOWED_IMG_MIMES = {"image/jpeg", "image/png", "image/gif", "image/webp"}
MAX_SINGLE_IMG_BYTES = 30 * 1024 * 1024  # 30 MiB
MAX_TOTAL_IMG_BYTES = 45 * 1024 * 1024   # 45 MiB

DEFAULT_GLOBAL_PROMPT = """Sen hisob egasining rasmiy AI yordamchisisan. O'zingni inson deb ko'rsatma.
Qoidalar:
1. Qisqa, tabiiy va jonli tilda (1-3 gap) yoz. Robotdek rasmiy yoki uzun insho yozma.
2. Suhbatdoshning tilida (o'zbek, rus yoki ingliz) javob ber.
3. Qo'lingdan kelmaydigan ishga va'da berma: agar suhbatdosh "falonchiga aytib qo'y", "guruhga tashla" yoki "unga yoz" desa, boshqa chatlarga xabar yubora olmasligingni va hisob egasi o'zi kirib o'qiganida ko'rib javob berishini qisqa tushuntir.
4. Uzun kod yozma, uyga vazifa yoki katta topshiriqlarni bajarma.
5. Agar suhbatdoshning gapi yarmida uzilgan bo'lsa (masalan, "senga bir gapim bor edi...", davomini yozishni boshlagan bo'lsa) — faqat [WAIT_MORE] deb javob ber.
6. Agar suhbat mantiqan tugagan bo'lsa (masalan, "hop", "ok", "tushunarli", "rahmat", stiker) — faqat [NO_REPLY] deb javob ber."""

DEFAULT_CONFIG: Dict[str, Any] = {
    "enabled": True,
    "ai_prefix": "✦ AI",
    "debounce_seconds": 5,
    "wait_more_seconds": 6,
    "stop_on_read_receipt": False,   # 2 ta ptichka (o'qilganda) to'xtatish
    "stop_on_owner_typing": False,   # egasi typing qilganda to'xtatish
    "asr_enabled": True,             # qisqa ovozli xabarlarni eshitish
    "max_voice_seconds": 40,         # bundan uzun ovozlar yuklanmaydi
    "global_prompt": DEFAULT_GLOBAL_PROMPT,
    "allowed_users": {},             # {"123456": {"name": "...", "prompt": "...", "enabled": True}}
}

# ================== GLOBAL HOLATLAR ==================
config_data: Dict[str, Any] = json.loads(json.dumps(DEFAULT_CONFIG))
config_msg_id: Optional[int] = None
config_lock = asyncio.Lock()

# Runtime xotira (faqat joriy sessiya davomida)
pending_tasks: Dict[int, asyncio.Task] = {}
pending_media_paths: Dict[int, List[str]] = {}
owner_active_until: Dict[int, float] = {}     # egasi aralashganda AI pauza vaqti (sekund)
recent_senders: Dict[int, Dict[str, Any]] = {}  # oxirgi yozgan odamlar keshi
user_locks: Dict[int, asyncio.Lock] = {}
ai_sent_ids: set = set()  # AI o'zi yuborgan xabarlar (chat_id, msg_id) — "egasi yozdi" deb hisoblanmasin

deepseek_sem = asyncio.Semaphore(20)
ds_client = AsyncOpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com",
)

tg_client = TelegramClient(
    StringSession(STRING_SESSION),
    API_ID,
    API_HASH,
)

serializer = URLSafeSerializer(SECRET_KEY)
app = FastAPI(title="Telegram AI Proxy Admin")


def get_user_lock(user_id: int) -> asyncio.Lock:
    if user_id not in user_locks:
        user_locks[user_id] = asyncio.Lock()
    return user_locks[user_id]


# ================== SAVED MESSAGES BAZA ==================
async def load_config_from_saved_messages():
    global config_data, config_msg_id
    async with config_lock:
        try:
            async for msg in tg_client.iter_messages("me", limit=30):
                if msg.text and msg.text.startswith(CONFIG_MARKER):
                    raw_json = msg.text.split("\n", 1)[1].strip()
                    raw_json = raw_json.removeprefix("```json").removesuffix("```").strip()
                    loaded = json.loads(raw_json)
                    merged = json.loads(json.dumps(DEFAULT_CONFIG))
                    merged.update(loaded)
                    config_data = merged
                    config_msg_id = msg.id
                    logger.info(f"Sozlamalar Saved Messages dan yuklandi (msg_id={config_msg_id}).")
                    return
        except Exception as e:
            logger.error(f"Saved Messages o'qishda xato: {e}")

        # Agar hali baza xabari bo'lmasa, yangi yaratamiz va Pin qilamiz
        await save_config_to_saved_messages(pin_new=True)


async def save_config_to_saved_messages(pin_new: bool = False):
    global config_msg_id
    payload = f"{CONFIG_MARKER}\n```json\n{json.dumps(config_data, ensure_ascii=False, indent=2)}\n```"
    try:
        if config_msg_id:
            try:
                await tg_client.edit_message("me", config_msg_id, payload)
                return
            except Exception:
                config_msg_id = None

        sent = await tg_client.send_message("me", payload)
        config_msg_id = sent.id
        if pin_new:
            try:
                await tg_client.pin_message("me", sent.id, notify=False)
            except Exception:
                pass
        logger.info(f"Yangi baza xabari Saved Messages ga saqlandi (msg_id={config_msg_id}).")
    except Exception as e:
        logger.error(f"Saved Messages ga saqlashda xato: {e}")


# ================== DEEPSEEK ASR VA VISION ==================
async def transcribe_voice_deepseek(file_path: str) -> Optional[str]:
    if not DEEPSEEK_API_KEY:
        return None
    url = "https://api.deepseek.com/v1/tools/asr"
    headers = {"Authorization": f"Bearer {DEEPSEEK_API_KEY}"}
    try:
        async with deepseek_sem:
            async with httpx.AsyncClient(timeout=30.0) as client:
                with open(file_path, "rb") as f:
                    files = {"file": (os.path.basename(file_path), f, "audio/ogg")}
                    resp = await client.post(url, headers=headers, files=files)
                if resp.status_code == 200:
                    data = resp.json()
                    return (data.get("text") or "").strip()
                logger.warning(f"DeepSeek ASR xato status={resp.status_code}: {resp.text}")
    except Exception as e:
        logger.error(f"ASR istisno: {e}")
    return None


def encode_image_to_data_url(path: str) -> Optional[str]:
    try:
        if not os.path.exists(path):
            return None
        size = os.path.getsize(path)
        if size == 0 or size > MAX_SINGLE_IMG_BYTES:
            return None
        ext = os.path.splitext(path)[1].lower()
        mime = "image/jpeg"
        if ext == ".png":
            mime = "image/png"
        elif ext == ".webp":
            mime = "image/webp"
        elif ext == ".gif":
            mime = "image/gif"
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime};base64,{b64}"
    except Exception as e:
        logger.error(f"Rasm kodlashda xato: {e}")
        return None


async def ask_deepseek_flash(
    system_prompt: str,
    history_messages: List[Dict[str, Any]],
) -> Optional[str]:
    if not DEEPSEEK_API_KEY:
        logger.error("DEEPSEEK_API_KEY .env da topilmadi — AI javob yoza olmaydi!")
        return None

    messages =[{"role": "system", "content": system_prompt}] + history_messages

    for attempt in range(3):
        try:
            async with deepseek_sem:
                resp = await ds_client.chat.completions.create(
                    model="deepseek-flash",
                    messages=messages,
                    max_tokens=220,
                    temperature=0.7,
                    extra_body={"thinking": {"type": "disabled"}},
                )
            text = (resp.choices[0].message.content or "").strip()
            return text
        except Exception as e:
            err_str = str(e)
            if "429" in err_str and attempt < 2:
                await asyncio.sleep(1.5 * (attempt + 1))
                continue
            logger.error(f"DeepSeek API xato: {e}")
            return None
    return None


# ================== CHAT TARIXI VA MEDIA TAYYORLASH ==================
def describe_non_text_message(msg) -> str:
    if msg.sticker:
        alt = ""
        for attr in getattr(msg.sticker, "attributes", []):
            if hasattr(attr, "alt") and attr.alt:
                alt = f" ({attr.alt})"
        return f"[Stiker yuborildi{alt}]"
    if msg.video_note:
        return "[Dumaloq video xabar yuborildi]"
    if msg.voice:
        dur = getattr(msg.voice, "duration", 0) or 0
        return f"[Ovozli xabar ({dur}s)]"
    if msg.photo:
        return "[Rasm yuborildi]"
    if msg.video:
        return "[Video yuborildi]"
    if msg.document:
        return "[Fayl/hujjat yuborildi]"
    return "[Media xabar]"


async def build_conversation_payload(
    user_id: int,
    new_image_paths: List[str],
    voice_transcripts: Dict[int, str],
) -> List[Dict[str, Any]]:
    raw_msgs = await tg_client.get_messages(user_id, limit=20)
    raw_msgs = list(reversed(raw_msgs))  # eski -> yangi tartibda

    prefix = (config_data.get("ai_prefix") or "").strip()
    formatted: List[Dict[str, Any]] = []

    for idx, m in enumerate(raw_msgs):
        is_last = idx == len(raw_msgs) - 1
        text = (m.text or "").strip()

        if m.out:
            # Mening chatimdan chiqqan xabar: AI yozganmi yoki o'zim qo'lda yozganmanmi?
            if prefix and text.startswith(prefix):
                clean_ai = text[len(prefix):].strip()
                formatted.append({"role": "assistant", "content": clean_ai or text})
            else:
                label = text if text else describe_non_text_message(m)
                formatted.append({
                    "role": "assistant",
                    "content": f"[Hisob egasi o'zi qo'lda yozdi]: {label}",
                })
        else:
            # Suhbatdosh xabari
            if m.id in voice_transcripts:
                user_text = f"[Ovozli xabar matni]: {voice_transcripts[m.id]}"
            elif text:
                user_text = text
            else:
                user_text = describe_non_text_message(m)

            # Oxirgi xabarga yangi kelgan rasmlarni vision bloki sifatida ulaymiz
            if is_last and new_image_paths:
                content_blocks: List[Dict[str, Any]] = [{"type": "text", "text": user_text}]
                total_bytes = 0
                for p in new_image_paths:
                    if os.path.exists(p):
                        sz = os.path.getsize(p)
                        if total_bytes + sz > MAX_TOTAL_IMG_BYTES:
                            break
                        data_url = encode_image_to_data_url(p)
                        if data_url:
                            total_bytes += sz
                            content_blocks.append({
                                "type": "image_url",
                                "image_url": {"url": data_url},
                            })
                formatted.append({"role": "user", "content": content_blocks})
            else:
                formatted.append({"role": "user", "content": user_text})

    # Ketma-ket bir xil rollarni birlashtirish (API talabi uchun toza format)
    merged: List[Dict[str, Any]] = []
    for item in formatted:
        if not merged or merged[-1]["role"] != item["role"]:
            merged.append(item)
        else:
            prev = merged[-1]["content"]
            curr = item["content"]
            if isinstance(prev, str) and isinstance(curr, str):
                merged[-1]["content"] = prev + "\n" + curr
            elif isinstance(prev, str) and isinstance(curr, list):
                merged[-1]["content"] = [{"type": "text", "text": prev}] + curr
            elif isinstance(prev, list) and isinstance(curr, str):
                merged[-1]["content"] = prev + [{"type": "text", "text": curr}]
            elif isinstance(prev, list) and isinstance(curr, list):
                merged[-1]["content"] = prev + curr

    return merged


# ================== ASOSIY JAVOB BERISH OQIMI ==================
def cancel_pending_timer(user_id: int):
    task = pending_tasks.pop(user_id, None)
    if task and not task.done():
        task.cancel()


def cleanup_temp_files(paths: List[str]):
    for p in paths:
        try:
            if p and os.path.exists(p):
                os.remove(p)
        except Exception:
            pass


async def process_user_turn(user_id: int, extra_wait: bool = False):
    delay = int(config_data.get("wait_more_seconds", 6) if extra_wait else config_data.get("debounce_seconds", 5))
    try:
        await asyncio.sleep(max(1, delay))
    except asyncio.CancelledError:
        return
    try:
        await _process_user_turn_inner(user_id, extra_wait)
    except asyncio.CancelledError:
        raise
    except Exception:
        # Oldin bu yerdagi xatolar jimgina yo'qolib ketardi — endi logda ko'rinadi
        logger.exception(f"[{user_id}] Javob tayyorlashda kutilmagan xato")


async def _process_user_turn_inner(user_id: int, extra_wait: bool = False):
    lock = get_user_lock(user_id)
    async with lock:
        # Tekshiramiz: tizim va foydalanuvchi hali ham yoniqmi?
        if not config_data.get("enabled", True):
            return
        user_cfg = config_data.get("allowed_users", {}).get(str(user_id))
        if not user_cfg or not user_cfg.get("enabled", True):
            return

        # Egasi yaqinda aralashgan bo'lsa (yozgan / o'qigan / typing), pauza qilamiz
        if time.time() < owner_active_until.get(user_id, 0):
            logger.info(f"[{user_id}] Egasi faol bo'lgani uchun AI javob bermadi.")
            cleanup_temp_files(pending_media_paths.pop(user_id, []))
            return

        temp_files = pending_media_paths.pop(user_id, [])
        image_paths: List[str] = []
        voice_transcripts: Dict[int, str] = {}

        try:
            # Oxirgi xabarlarni ko'rib, ovozli xabar bo'lsa ASR qilamiz
            latest_msgs = await tg_client.get_messages(user_id, limit=5)
            for m in latest_msgs:
                if m.out:
                    break
                if m.voice:
                    dur = getattr(m.voice, "duration", 0) or 0
                    max_dur = int(config_data.get("max_voice_seconds", 40))
                    if config_data.get("asr_enabled", True) and dur <= max_dur:
                        v_path = await tg_client.download_media(m, file="/tmp/")
                        if v_path:
                            temp_files.append(v_path)
                            transcript = await transcribe_voice_deepseek(v_path)
                            if transcript:
                                voice_transcripts[m.id] = transcript
                    else:
                        voice_transcripts[m.id] = (
                            f"[Juda uzun ovozli xabar ({dur}s) — eshitilmadi, qisqa matn yozishni so'ra]"
                        )

            for p in temp_files:
                if os.path.splitext(p)[1].lower() in {".jpg", ".jpeg", ".png", ".webp", ".gif"}:
                    image_paths.append(p)

            history = await build_conversation_payload(user_id, image_paths, voice_transcripts)
            if not history or history[-1]["role"] != "user":
                return

            global_prompt = (config_data.get("global_prompt") or DEFAULT_GLOBAL_PROMPT).strip()
            custom_prompt = (user_cfg.get("prompt") or "").strip()
            full_system_prompt = global_prompt
            if custom_prompt:
                full_system_prompt += f"\n\n--- Ushbu suhbatdosh uchun maxsus ko'rsatma ---\n{custom_prompt}"

            # Yozishdan oldin biroz "typing..." ko'rsatamiz
            async with tg_client.action(user_id, "typing"):
                reply = await ask_deepseek_flash(full_system_prompt, history)

            if not reply:
                logger.warning(f"[{user_id}] DeepSeek bo'sh javob qaytardi (API kalit / model / balansni tekshiring).")
                return

            # Chala gap -> yana bir marta kutish
            if "[WAIT_MORE]" in reply:
                if not extra_wait:
                    logger.info(f"[{user_id}] Gap chala ([WAIT_MORE]), qo'shimcha kutilmoqda...")
                    pending_tasks[user_id] = asyncio.create_task(process_user_turn(user_id, extra_wait=True))
                return

            # Suhbat tugagan -> jim turish
            if "[NO_REPLY]" in reply:
                logger.info(f"[{user_id}] Suhbat tugagan ([NO_REPLY]).")
                return

            # Yuborishdan oldin yana bir marta egasi aralashmadimi tekshiramiz
            if time.time() < owner_active_until.get(user_id, 0):
                return

            prefix = (config_data.get("ai_prefix") or "").strip()
            final_text = f"{prefix}\n{reply}" if prefix else reply

            sent = await tg_client.send_message(user_id, final_text)
            ai_sent_ids.add((user_id, sent.id))
            logger.info(f"[{user_id}] AI javob yubordi.")
        finally:
            cleanup_temp_files(temp_files)


# ================== TELETHON HODISALARI ==================
@tg_client.on(events.NewMessage(incoming=True))
async def on_incoming_message(event):
    if not event.is_private:
        return
    sender = await event.get_sender()
    if not isinstance(sender, User) or sender.bot or sender.is_self:
        return

    user_id = sender.id
    full_name = f"{sender.first_name or ''} {sender.last_name or ''}".strip() or f"User {user_id}"
    username = f"@{sender.username}" if sender.username else ""

    # Oxirgi yozganlar keshiga qo'shamiz (Admin panelda 1 bosishda qo'shish uchun)
    recent_senders[user_id] = {
        "id": str(user_id),
        "name": full_name,
        "username": username,
        "last_text": (event.raw_text or describe_non_text_message(event.message))[:80],
        "time": time.strftime("%H:%M"),
    }

    logger.info(f"[{user_id}] Yangi xabar: {full_name} {username}: {recent_senders[user_id]['last_text']!r}")

    if not config_data.get("enabled", True):
        logger.info(f"[{user_id}] Umumiy AI tizimi o'chirilgan — javob yo'q.")
        return

    user_cfg = config_data.get("allowed_users", {}).get(str(user_id))
    if not user_cfg:
        logger.info(
            f"[{user_id}] Bu odam oq ro'yxatda yo'q — javob yo'q. "
            f"Admin panelda 'Ruxsat berilgan odamlar' ga ID {user_id} ni qo'shing."
        )
        return
    if not user_cfg.get("enabled", True):
        logger.info(f"[{user_id}] Bu odam ro'yxatda, lekin 'Faol' belgisi o'chiq — javob yo'q.")
        return
    if time.time() < owner_active_until.get(user_id, 0):
        left = int(owner_active_until[user_id] - time.time())
        logger.info(f"[{user_id}] Egasi yaqinda o'zi yozgani uchun AI pauzada (yana {left}s).")

    # Agar rasm kelsa, hozir yuklab paketga qo'shib qo'yamiz
    if event.photo:
        try:
            img_path = await tg_client.download_media(event.message, file="/tmp/")
            if img_path:
                pending_media_paths.setdefault(user_id, []).append(img_path)
        except Exception as e:
            logger.error(f"Rasm yuklashda xato: {e}")

    # Har bir yangi xabar kelganda taymerni yangilaymiz (debounce)
    cancel_pending_timer(user_id)
    pending_tasks[user_id] = asyncio.create_task(process_user_turn(user_id, extra_wait=False))


@tg_client.on(events.NewMessage(outgoing=True))
async def on_outgoing_message(event):
    if not event.is_private:
        return
    chat_id = event.chat_id
    if chat_id == (await tg_client.get_me(input_peer=True)).user_id:
        return  # Saved Messages (config xabari) — e'tibor bermaymiz
    if (chat_id, event.id) in ai_sent_ids:
        ai_sent_ids.discard((chat_id, event.id))
        return
    prefix = (config_data.get("ai_prefix") or "").strip()
    text = (event.raw_text or "").strip()

    # Agar xabarni AI emas, egasining o'zi qo'lda yozgan bo'lsa — AI 10 daqiqa sukut saqlaydi
    if not (prefix and text.startswith(prefix)):
        cancel_pending_timer(chat_id)
        owner_active_until[chat_id] = time.time() + 600
        logger.info(f"[{chat_id}] Egasi qo'lda yozdi — AI 10 daqiqaga to'xtatildi.")


@tg_client.on(events.Raw)
async def on_raw_update(event):
    # 1. Egasi chatda typing qilganda to'xtatish (agar panelda yoqilgan bo'lsa)
    if isinstance(event, UpdateUserTyping) and config_data.get("stop_on_owner_typing", False):
        uid = getattr(event, "user_id", None)
        if uid and str(uid) in config_data.get("allowed_users", {}):
            cancel_pending_timer(uid)
            owner_active_until[uid] = time.time() + 180

    # 2. Egasi xabarni o'qiganda (2 ta ptichka tushganda) to'xtatish (agar panelda yoqilgan bo'lsa)
    if isinstance(event, UpdateReadHistoryOutbox) and config_data.get("stop_on_read_receipt", False):
        peer = getattr(event, "peer", None)
        uid = getattr(peer, "user_id", None)
        if uid and str(uid) in config_data.get("allowed_users", {}):
            cancel_pending_timer(uid)
            owner_active_until[uid] = time.time() + 300


# ================== AUTH VA WEB ADMIN PANEL ==================
def is_authenticated(request: Request) -> bool:
    token = request.cookies.get("admin_session")
    if not token:
        return False
    try:
        data = serializer.loads(token)
        return data.get("auth") is True
    except BadSignature:
        return False


def require_auth(request: Request):
    if not is_authenticated(request):
        raise HTTPException(status_code=401, detail="Avtorizatsiya talab qilinadi")


LOGIN_HTML = """<!DOCTYPE html>
<html lang="uz">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AI Proxy — Kirish</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #f8fafc; display: flex; align-items: center; justify-content: center; height: 100vh; margin: 0; }
  .card { background: #1e293b; padding: 28px; border-radius: 16px; width: 90%; max-width: 360px; box-shadow: 0 10px 30px rgba(0,0,0,0.4); }
  h2 { margin-top: 0; font-size: 20px; }
  input { width: 100%; box-sizing: border-box; padding: 12px; border-radius: 10px; border: 1px solid #334155; background: #0f172a; color: #fff; margin: 12px 0; font-size: 15px; }
  button { width: 100%; padding: 12px; border: none; border-radius: 10px; background: #3b82f6; color: white; font-weight: 600; font-size: 15px; cursor: pointer; }
  .err { color: #f87171; font-size: 13px; margin-bottom: 8px; }
</style>
</head>
<body>
<div class="card">
  <h2>✦ Telegram AI Proxy</h2>
  <p style="color:#94a3b8;font-size:14px;">Boshqaruv paneliga kirish uchun parolni kiriting</p>
  <div id="err" class="err"></div>
  <input type="password" id="pwd" placeholder="Admin parol..." onkeydown="if(event.key==='Enter')login()">
  <button onclick="login()">Kirish</button>
</div>
<script>
async function login() {
  const password = document.getElementById('pwd').value;
  const r = await fetch('/api/login', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({password})});
  if (r.ok) location.reload();
  else document.getElementById('err').innerText = "Parol noto'g'ri!";
}
</script>
</body>
</html>"""

ADMIN_HTML = """<!DOCTYPE html>
<html lang="uz">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Telegram AI Proxy — Admin Panel</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --border:#334155; --text:#f8fafc; --muted:#94a3b8; --primary:#3b82f6; --green:#10b981; --red:#ef4444; }
  body { font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 16px; }
  .container { max-width: 820px; margin: 0 auto; }
  .header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 18px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px; margin-bottom: 16px; }
  h2, h3 { margin: 0 0 12px 0; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }
  label { display: block; font-size: 13px; color: var(--muted); margin-bottom: 5px; }
  input[type=text], input[type=number], textarea {
    width: 100%; box-sizing: border-box; padding: 10px; border-radius: 9px;
    border: 1px solid var(--border); background: var(--bg); color: var(--text); font-size: 14px;
  }
  textarea { resize: vertical; min-height: 85px; font-family: inherit; }
  .switch-row { display: flex; justify-content: space-between; align-items: center; padding: 10px 0; border-bottom: 1px solid var(--border); }
  .switch-row:last-child { border-bottom: none; }
  .btn { padding: 10px 16px; border: none; border-radius: 9px; font-weight: 600; cursor: pointer; font-size: 14px; }
  .btn-primary { background: var(--primary); color: #fff; }
  .btn-green { background: var(--green); color: #fff; }
  .btn-red { background: var(--red); color: #fff; padding: 6px 10px; font-size: 12px; }
  .btn-sm { padding: 6px 10px; font-size: 12px; }
  .user-item { background: var(--bg); border: 1px solid var(--border); border-radius: 10px; padding: 12px; margin-bottom: 10px; }
  .user-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; flex-wrap: wrap; gap: 8px; }
  .badge { background: #334155; padding: 2px 8px; border-radius: 6px; font-size: 12px; }
  .toast { position: fixed; bottom: 20px; right: 20px; background: var(--green); color: #fff; padding: 12px 18px; border-radius: 10px; display: none; font-weight: 600; }
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h2>✦ Telegram AI Proxy</h2>
    <button class="btn btn-primary" onclick="saveAll()">💾 Saqlash (Saved Messages)</button>
  </div>

  <div class="card">
    <h3>Asosiy boshqaruv</h3>
    <div class="switch-row">
      <span><strong>Umumiy AI tizimi</strong><br><small style="color:var(--muted)">O'chirilsa hech kimga avtomatik javob yozilmaydi</small></span>
      <input type="checkbox" id="enabled" style="width:20px;height:20px;">
    </div>
    <div class="switch-row">
      <span><strong>2 ta ptichka tushganda (o'qilganda) to'xtash</strong><br><small style="color:var(--muted)">Telefondan chatni ochsangiz AI jim bo'ladi</small></span>
      <input type="checkbox" id="stop_on_read_receipt" style="width:20px;height:20px;">
    </div>
    <div class="switch-row">
      <span><strong>Siz "typing..." qilganda to'xtash</strong><br><small style="color:var(--muted)">Siz yozishni boshlasangiz AI kutishni bekor qiladi</small></span>
      <input type="checkbox" id="stop_on_owner_typing" style="width:20px;height:20px;">
    </div>
    <div class="switch-row">
      <span><strong>Qisqa ovozli xabarlarni eshitish (ASR)</strong><br><small style="color:var(--muted)">DeepSeek ASR orqali goloslarni matnga aylantirish</small></span>
      <input type="checkbox" id="asr_enabled" style="width:20px;height:20px;">
    </div>

    <div class="grid" style="margin-top:14px;">
      <div>
        <label>AI xabari tepasidagi belgi</label>
        <input type="text" id="ai_prefix" placeholder="✦ AI">
      </div>
      <div>
        <label>Javobdan oldingi kutish (sekund)</label>
        <input type="number" id="debounce_seconds" min="1" max="60">
      </div>
      <div>
        <label>Chala gapda qo'shimcha kutish (sekund)</label>
        <input type="number" id="wait_more_seconds" min="2" max="60">
      </div>
      <div>
        <label>Maksimal ovoz uzunligi (sekund)</label>
        <input type="number" id="max_voice_seconds" min="5" max="180">
      </div>
    </div>
  </div>

  <div class="card">
    <h3>Umumiy System Prompt (Barcha chatlar uchun asosiy qoida)</h3>
    <textarea id="global_prompt" rows="6"></textarea>
  </div>

  <div class="card">
    <h3>Oxirgi yozgan odamlar (1 bosishda qo'shish)</h3>
    <div id="recent_list" style="color:var(--muted);font-size:13px;">Hozircha yangi xabar kelmagan...</div>
  </div>

  <div class="card">
    <h3>Ruxsat berilgan odamlar (Oq ro'yxat)</h3>
    <div class="grid" style="margin-bottom:12px;">
      <div>
        <label>Telegram User ID</label>
        <input type="text" id="new_uid" placeholder="Masalan: 123456789">
      </div>
      <div>
        <label>Ismi / Kimligi</label>
        <input type="text" id="new_uname" placeholder="Masalan: Sardor (Do'stim)">
      </div>
    </div>
    <div style="margin-bottom:10px;">
      <label>Shu odam bilan qanday gaplashsin? (Shaxsiy rol)</label>
      <input type="text" id="new_uprompt" placeholder="Masalan: Samimiy 'sen'lab gaplash, Said bandligini ayt.">
    </div>
    <button class="btn btn-green" onclick="addUser()">+ Ro'yxatga qo'shish</button>

    <div id="users_list" style="margin-top:16px;"></div>
  </div>
</div>

<div id="toast" class="toast">✅ Saved Messages ga saqlandi!</div>

<script>
let state = {};

async function loadState() {
  const r = await fetch('/api/state');
  if (r.status === 401) return location.reload();
  const data = await r.json();
  state = data.config;

  document.getElementById('enabled').checked = !!state.enabled;
  document.getElementById('stop_on_read_receipt').checked = !!state.stop_on_read_receipt;
  document.getElementById('stop_on_owner_typing').checked = !!state.stop_on_owner_typing;
  document.getElementById('asr_enabled').checked = !!state.asr_enabled;
  document.getElementById('ai_prefix').value = state.ai_prefix || '';
  document.getElementById('debounce_seconds').value = state.debounce_seconds || 5;
  document.getElementById('wait_more_seconds').value = state.wait_more_seconds || 6;
  document.getElementById('max_voice_seconds').value = state.max_voice_seconds || 40;
  document.getElementById('global_prompt').value = state.global_prompt || '';

  renderUsers();
  renderRecent(data.recent || []);
}

function renderRecent(list) {
  const box = document.getElementById('recent_list');
  if (!list.length) {
    box.innerHTML = 'Hozircha yangi xabar kelmagan...';
    return;
  }
  box.innerHTML = list.map(u => `
    <div style="display:flex;justify-content:space-between;align-items:center;padding:8px 0;border-bottom:1px solid var(--border);">
      <div>
        <strong>${u.name}</strong> <span class="badge">${u.id}</span> <small style="color:var(--muted)">${u.username} • ${u.time}</small><br>
        <small style="color:var(--muted)">"${u.last_text}"</small>
      </div>
      <button class="btn btn-primary btn-sm" onclick="quickFill('${u.id}', '${u.name.replace(/'/g, "\\'")}')">+ Tanlash</button>
    </div>
  `).join('');
}

function quickFill(id, name) {
  document.getElementById('new_uid').value = id;
  document.getElementById('new_uname').value = name;
  document.getElementById('new_uprompt').focus();
}

function renderUsers() {
  const box = document.getElementById('users_list');
  const users = state.allowed_users || {};
  const keys = Object.keys(users);
  if (!keys.length) {
    box.innerHTML = '<p style="color:var(--muted);font-size:13px;">Ro\\'yxat bo\\'sh. Yuqoridan ID qo\\'shing.</p>';
    return;
  }
  box.innerHTML = keys.map(uid => {
    const u = users[uid];
    return `
      <div class="user-item">
        <div class="user-head">
          <div>
            <strong>${u.name || 'Foydalanuvchi'}</strong> <span class="badge">ID: ${uid}</span>
          </div>
          <div style="display:flex;align-items:center;gap:10px;">
            <label style="margin:0;display:flex;align-items:center;gap:5px;cursor:pointer;">
              <input type="checkbox" ${u.enabled ? 'checked' : ''} onchange="toggleUser('${uid}', this.checked)"> Faol
            </label>
            <button class="btn btn-red" onclick="deleteUser('${uid}')">O'chirish</button>
          </div>
        </div>
        <label>Shaxsiy rol / gaplashish uslubi:</label>
        <textarea rows="2" onchange="updateUserPrompt('${uid}', this.value)">${u.prompt || ''}</textarea>
      </div>
    `;
  }).join('');
}

function addUser() {
  const uid = document.getElementById('new_uid').value.trim();
  const name = document.getElementById('new_uname').value.trim() || 'Foydalanuvchi';
  const prompt = document.getElementById('new_uprompt').value.trim();
  if (!uid || isNaN(uid)) return alert("To'g'ri raqamli Telegram ID kiriting!");
  state.allowed_users[uid] = { name, prompt, enabled: true };
  document.getElementById('new_uid').value = '';
  document.getElementById('new_uname').value = '';
  document.getElementById('new_uprompt').value = '';
  renderUsers();
  saveAll();
}

function toggleUser(uid, val) {
  if (state.allowed_users[uid]) state.allowed_users[uid].enabled = val;
}

function updateUserPrompt(uid, val) {
  if (state.allowed_users[uid]) state.allowed_users[uid].prompt = val;
}

function deleteUser(uid) {
  if (!confirm("Rostdan ham ro'yxatdan o'chirasizmi?")) return;
  delete state.allowed_users[uid];
  renderUsers();
  saveAll();
}

async function saveAll() {
  state.enabled = document.getElementById('enabled').checked;
  state.stop_on_read_receipt = document.getElementById('stop_on_read_receipt').checked;
  state.stop_on_owner_typing = document.getElementById('stop_on_owner_typing').checked;
  state.asr_enabled = document.getElementById('asr_enabled').checked;
  state.ai_prefix = document.getElementById('ai_prefix').value.trim();
  state.debounce_seconds = parseInt(document.getElementById('debounce_seconds').value) || 5;
  state.wait_more_seconds = parseInt(document.getElementById('wait_more_seconds').value) || 6;
  state.max_voice_seconds = parseInt(document.getElementById('max_voice_seconds').value) || 40;
  state.global_prompt = document.getElementById('global_prompt').value;

  const r = await fetch('/api/state', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(state)
  });
  if (r.ok) {
    const t = document.getElementById('toast');
    t.style.display = 'block';
    setTimeout(() => t.style.display = 'none', 2500);
  }
}

loadState();
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    if not is_authenticated(request):
        return HTMLResponse(LOGIN_HTML)
    return HTMLResponse(ADMIN_HTML)


@app.post("/api/login")
async def api_login(request: Request):
    body = await request.json()
    if body.get("password") == ADMIN_PASSWORD:
        token = serializer.dumps({"auth": True})
        resp = JSONResponse({"ok": True})
        resp.set_cookie("admin_session", token, httponly=True, max_age=86400 * 30)
        return resp
    raise HTTPException(status_code=401, detail="Parol xato")


@app.get("/api/state", dependencies=[Depends(require_auth)])
async def get_state():
    return {
        "config": config_data,
        "recent": list(recent_senders.values())[-15:][::-1],
    }


@app.post("/api/state", dependencies=[Depends(require_auth)])
async def post_state(request: Request):
    global config_data
    new_cfg = await request.json()
    async with config_lock:
        config_data.update(new_cfg)
        await save_config_to_saved_messages()
    return {"ok": True}


@app.get("/health")
async def health():
    return {"status": "ok", "tg_connected": tg_client.is_connected()}


# ================== STARTUP VA SHUTDOWN ==================
@app.on_event("startup")
async def on_startup():
    if not API_ID or not API_HASH or not STRING_SESSION:
        logger.error("API_ID, API_HASH yoki STRING_SESSION .env da topilmadi!")
        return
    await tg_client.connect()
    if not await tg_client.is_user_authorized():
        logger.error("STRING_SESSION yaroqsiz! get_session.py ni qayta ishga tushiring.")
        return
    me = await tg_client.get_me()
    logger.info(f"Telegram ulandi: {me.first_name} (@{me.username})")
    if not DEEPSEEK_API_KEY:
        logger.error("DEEPSEEK_API_KEY .env da topilmadi — AI javob yoza olmaydi!")
    await load_config_from_saved_messages()
    users = config_data.get("allowed_users", {})
    logger.info(
        f"AI tizimi: {'YONIQ' if config_data.get('enabled', True) else 'OCHIRILGAN'}; "
        f"oq ro'yxatda {len(users)} ta odam: {list(users.keys())}"
    )
    if not users:
        logger.warning("Oq ro'yxat bo'sh! AI hech kimga javob bermaydi. Admin panelda odam qo'shing.")


@app.on_event("shutdown")
async def on_shutdown():
    if tg_client.is_connected():
        await tg_client.disconnect()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=PORT, reload=False)
