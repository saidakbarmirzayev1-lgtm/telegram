"""
Telegram AI Proxy — Telethon + FastAPI + DeepSeek
- Sozlamalar Saved Messages dagi BITTA qadalgan (pin) JSON-fayl xabarida saqlanadi.
- Admin panel: global / har bir odam uchun yoqish-o'chirish, pauza, loglar.
"""
import os
import io
import re
import json
import time
import hmac
import base64
import asyncio
import logging
from collections import deque, OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.responses import HTMLResponse, JSONResponse
from itsdangerous import URLSafeTimedSerializer, BadSignature
from openai import AsyncOpenAI, APIConnectionError, APITimeoutError
from telethon import TelegramClient, events
from telethon.errors import MessageNotModifiedError, AuthKeyDuplicatedError
from telethon.sessions import StringSession
from telethon.tl.types import (
    User,
    PeerUser,
    UpdateUserTyping,
    UpdateReadHistoryInbox,
    SendMessageCancelAction,
)

try:
    from zoneinfo import ZoneInfo
except ImportError:  # juda eski Python
    ZoneInfo = None

load_dotenv()

# ================== LOGLAR (RAM ni yemaydigan) ==================
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_BUFFER_SIZE = max(50, min(2000, int(os.getenv("LOG_BUFFER_SIZE", "400"))))


class MemoryLogHandler(logging.Handler):
    """Admin panel uchun oxirgi N ta log. deque(maxlen) — xotira hech qachon o'smaydi."""

    def __init__(self, maxlen: int):
        super().__init__()
        self.buf: deque = deque(maxlen=maxlen)
        self.counter = 0

    def emit(self, record):
        try:
            self.counter += 1
            self.buf.append({
                "id": self.counter,
                "t": record.created,
                "lvl": record.levelname,
                "msg": record.getMessage()[:500],
            })
        except Exception:
            pass


logging.basicConfig(level=LOG_LEVEL, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("tg_ai_proxy")
mem_log = MemoryLogHandler(LOG_BUFFER_SIZE)
mem_log.setLevel(logging.INFO)
logger.addHandler(mem_log)
# Shovqinli kutubxonalar faqat ogohlantirish/xato yozsin
for _noisy in ("telethon", "httpx", "httpcore", "openai", "asyncio"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
logging.getLogger("telethon").addHandler(mem_log)


class _QuietAccessLog(logging.Filter):
    """Render logini /health va admin panel so'rovlari bilan to'ldirmaslik uchun."""
    QUIET = ("/health", "/api/status")

    def filter(self, record):
        msg = record.getMessage()
        return not any(p in msg for p in self.QUIET)


_quiet_filter = _QuietAccessLog()


def install_access_filter():
    lg = logging.getLogger("uvicorn.access")
    if _quiet_filter not in lg.filters:
        lg.addFilter(_quiet_filter)


install_access_filter()

# ================== ENV KONFIGURATSIYA ==================
API_ID = int(os.getenv("API_ID", "0") or 0)
API_HASH = os.getenv("API_HASH", "")
STRING_SESSION = os.getenv("STRING_SESSION", "")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")
SECRET_KEY = os.getenv("SECRET_KEY", ADMIN_PASSWORD + "_secret_salt_2026")
PORT = int(os.getenv("PORT", "8000"))
# Render free tarifida 15 daqiqa so'rov bo'lmasa servis "uxlaydi" — o'zini ping qilib turamiz
KEEPALIVE_URL = os.getenv("SELF_PING_URL") or os.getenv("RENDER_EXTERNAL_URL", "")
KEEPALIVE_MINUTES = max(1, int(os.getenv("KEEPALIVE_MINUTES", "10")))

CONFIG_MARKER = "TELEGRAM_AI_PROXY_CONFIG_V2"
LEGACY_MARKER = "TELEGRAM_AI_PROXY_CONFIG_V1"
CONFIG_FILENAME = "ai_proxy_config.json"
CONFIG_VERSION = 2

ALLOWED_IMG_MIMES = {"image/jpeg", "image/png", "image/gif", "image/webp"}
MAX_SINGLE_IMG_BYTES = 5 * 1024 * 1024    # bitta rasm (RAM uchun)
MAX_VOICE_BYTES = 8 * 1024 * 1024         # DeepSeek ASR chegarasi
READ_AFTER_AI_IGNORE_SEC = 20             # AI yozgandan keyin server o'zi "o'qildi" qiladi — buni egasi deb hisoblamaymiz
SESSION_MAX_AGE = 30 * 86400
GLOBAL_PROMPT_MAX = 8000
USER_PROMPT_MAX = 4000

DEFAULT_GLOBAL_PROMPT = """Sen hisob egasining shaxsiy AI yordamchisisan. Egasi hozir band, uning o'rniga qisqa javob berasan. O'zingni inson deb ko'rsatma; so'rashsa, AI yordamchi ekaningni ayt.
Qoidalar:
1. Qisqa, tabiiy va jonli tilda (1-3 gap) yoz. Robotdek rasmiy yoki uzun insho yozma.
2. Suhbatdoshning tilida (o'zbek, rus yoki ingliz) javob ber.
3. Qo'lingdan kelmaydigan ishga va'da berma: boshqa chatlarga yoza olmaysan, uchrashuv/pul masalalarida egasi nomidan qaror qilma — egasi o'zi ko'rib javob berishini qisqa tushuntir.
4. Uzun kod yozma, uy vazifasi yoki katta topshiriqlarni bajarma."""

# Bu qoidalar kod ichida doim qo'shiladi (admin paneldan o'chirib bo'lmaydi)
TECH_RULES = """--- Texnik qoidalar (har doim amal qil) ---
- Hozirgi vaqt: {now} ({weekday}), vaqt zonasi: {tz}. Vaqtga oid savollarga shu asosida javob ber, salomlashishda kun vaqtini hisobga ol.
- Suhbatdosh xabarlari boshidagi [bugun 14:05, 3 soat oldin] kabi belgi — xabar qachon yozilgani. Bu belgilar faqat sen uchun: javobingda ularni yozma.
- [YANGI] belgili xabarlar — hozir javob kutilayotgan xabarlar. FAQAT ularga javob ber.
- [ESKI] belgili yoki belgisiz xabarlar — o'tmishdagi suhbat (kontekst). Ularga hozir yozilgandek yopishib javob berma, "hozir aytgan gaping..." dema, eski savollarni qayta javoblama. Faqat yangi xabarni tushunish uchun kerak bo'lsa, ularni o'tmishdagi gap sifatida hisobga ol.
- "(... tanaffus ...)" belgisi — xabarlar orasida ko'p vaqt o'tganini bildiradi: undan oldingi gaplar eski mavzu, keyingilari yangi suhbat.
- Senga faqat oxirgi {hours} soat ichidagi oxirgi xabarlar ko'rsatilgan. Undan oldingi gaplarni bilmaysan — ularni eslagandek yoki ko'rgandek gapirma, hech narsani o'ylab topma.
- Rasmni faqat u shu xabarga haqiqatan biriktirilgan bo'lsa ko'ra olasan. "[... ko'ra olmaysan]", "[... ko'rmagansan]" yoki "[... eshitmagansan]" deb belgilangan media haqida "ko'rdim/eshitdim" dema: muloyim va tabiiy qilib ko'ra/eshita olmaganingni ayt, kerak bo'lsa qisqacha yozib yuborishni so'ra.
- "[Hisob egasi o'zi yozdi]" — egasining shaxsan yozgani. Unga zid gapirma va bu belgini javobingda yozma.
- Gap yarimda uzilgan bo'lsa (davomi kelishi aniq) — faqat [WAIT_MORE] deb javob ber.
- Suhbat tabiiy tugagan bo'lsa ("ok", "rahmat", "xo'p", yakunlovchi stiker) — faqat [NO_REPLY] deb javob ber. Salom, savol yoki iltimosga esa doim javob ber."""

WEEKDAYS_UZ = ["dushanba", "seshanba", "chorshanba", "payshanba", "juma", "shanba", "yakshanba"]

DEFAULT_CONFIG: Dict[str, Any] = {
    "config_version": CONFIG_VERSION,
    "enabled": True,
    "ai_prefix": "✦ AI",
    "debounce_seconds": 4,              # javobdan oldin kutish ("o'ylab yozish")
    "wait_more_seconds": 6,             # gap chala bo'lsa qo'shimcha kutish
    "max_wait_seconds": 25,             # suhbatdosh "yozmoqda..." bo'lsa ko'pi bilan shuncha kutamiz
    "owner_write_pause_minutes": 10,    # egasi o'zi yozsa — pauza
    "pause_on_owner_read": True,        # egasi chatni ochib o'qisa — pauza
    "owner_read_pause_minutes": 10,
    "answer_after_pause": True,         # pauza tugagach javobsiz xabarlarga javob berish
    "context_messages": 20,             # AI ga beriladigan oxirgi xabarlar soni
    "context_hours": 12,                # faqat shuncha soat ichidagi xabarlar
    "reply_window_minutes": 30,         # faqat shuncha daqiqa ichida kelgan xabar "yangi" — eskilariga javob yozilmaydi
    "max_images": 3,                    # bir javobda ko'riladigan rasmlar
    "asr_enabled": True,                # ovozli xabarni matnga aylantirish
    "max_voice_seconds": 60,
    "timezone": "Asia/Tashkent",
    "global_prompt": DEFAULT_GLOBAL_PROMPT,
    "allowed_users": {},                # {"123": {"name": "...", "prompt": "...", "enabled": true}}
}

INT_LIMITS = {
    "debounce_seconds": (1, 60),
    "wait_more_seconds": (1, 60),
    "max_wait_seconds": (5, 120),
    "owner_write_pause_minutes": (1, 1440),
    "owner_read_pause_minutes": (1, 1440),
    "context_messages": (4, 60),
    "context_hours": (1, 168),
    "reply_window_minutes": (5, 1440),
    "max_images": (0, 5),
    "max_voice_seconds": (5, 120),
}
BOOL_KEYS = ("enabled", "pause_on_owner_read", "answer_after_pause", "asr_enabled")


def _to_int(v, default, lo, hi):
    try:
        return max(lo, min(hi, int(float(v))))
    except Exception:
        return default


def _tz_valid(name: str) -> bool:
    if not name:
        return False
    if ZoneInfo is None:
        return name == "Asia/Tashkent"
    try:
        ZoneInfo(name)
        return True
    except Exception:
        return name == "Asia/Tashkent"


def sanitize_config(raw: Any) -> Dict[str, Any]:
    """Har qanday kiruvchi JSON ni to'g'ri turdagi xavfsiz konfiguratsiyaga aylantiradi."""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if not isinstance(raw, dict):
        return cfg
    for k, (lo, hi) in INT_LIMITS.items():
        if k in raw:
            cfg[k] = _to_int(raw[k], cfg[k], lo, hi)
    for k in BOOL_KEYS:
        if k in raw:
            cfg[k] = bool(raw[k])
    if "ai_prefix" in raw:
        cfg["ai_prefix"] = str(raw.get("ai_prefix") or "").strip()[:32]
    gp = str(raw.get("global_prompt") or "").strip()
    cfg["global_prompt"] = gp[:GLOBAL_PROMPT_MAX] if gp else DEFAULT_GLOBAL_PROMPT
    tz = str(raw.get("timezone") or "").strip()
    if _tz_valid(tz):
        cfg["timezone"] = tz
    users = {}
    for k, v in (raw.get("allowed_users") or {}).items():
        uid = str(k).strip()
        if not uid.isdigit() or not isinstance(v, dict):
            continue
        users[uid] = {
            "name": str(v.get("name") or "Foydalanuvchi")[:64],
            "prompt": str(v.get("prompt") or "")[:USER_PROMPT_MAX],
            "enabled": bool(v.get("enabled", True)),
        }
    cfg["allowed_users"] = users
    cfg["config_version"] = CONFIG_VERSION
    return cfg


def migrate_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    if int(raw.get("config_version", 1) or 1) < 2:
        raw["debounce_seconds"] = 4  # eski 3 s -> 4 s
    return raw


# ================== YORDAMCHI TUZILMALAR ==================
class BoundedDict(OrderedDict):
    """Hajmi cheklangan lug'at: eng eskilari o'chib boradi (RAM o'smaydi)."""

    def __init__(self, maxlen: int):
        self.maxlen = maxlen
        super().__init__()

    def __setitem__(self, key, value):
        if key in self:
            self.move_to_end(key)
        super().__setitem__(key, value)
        while len(self) > self.maxlen:
            self.popitem(last=False)


def short(s: str, n: int = 60) -> str:
    s = (s or "").replace("\n", " ").strip()
    return s if len(s) <= n else s[: n - 1] + "…"


# ================== GLOBAL HOLATLAR ==================
config_data: Dict[str, Any] = sanitize_config({})
config_msg_id: Optional[int] = None
config_lock = asyncio.Lock()

pending_tasks: Dict[int, asyncio.Task] = {}
turn_params: Dict[int, Dict[str, Any]] = {}
turn_phase: Dict[int, str] = {}                 # "waiting" | "processing"
wait_anchor: Dict[int, float] = {}              # oxirgi kiruvchi xabar vaqti (typing uchun)
pause_until: Dict[int, float] = {}
pause_reason: Dict[int, str] = {}
last_ai_send_at: Dict[int, float] = {}
ai_sending: set = set()
ai_sent_ids = BoundedDict(3000)                 # (chat_id, msg_id) — AI yuborgan xabarlar
input_peers = BoundedDict(500)                  # user_id -> InputPeerUser
recent_senders = BoundedDict(30)
msg_owner = BoundedDict(5000)                   # kiruvchi msg_id -> user_id (o'chirishni aniqlash uchun)
msg_text_cache = BoundedDict(5000)              # (user_id, msg_id) -> matn (tahrirni aniqlash uchun)
transcript_cache = BoundedDict(300)             # (user_id, msg_id) -> ovoz matni
user_last_event = BoundedDict(300)
skip_log_throttle = BoundedDict(500)
user_locks: Dict[int, asyncio.Lock] = {}

me_id: Optional[int] = None
tg_status: Dict[str, Any] = {"name": "", "error": ""}

deepseek_sem = asyncio.Semaphore(10)
ds_client = AsyncOpenAI(api_key=DEEPSEEK_API_KEY or "missing", base_url=DEEPSEEK_BASE_URL, max_retries=0)
http_client = httpx.AsyncClient(timeout=60.0)

# .env to'liq bo'lmasa ham server ishga tushsin (admin panel va logda xato aniq ko'rinadi)
tg_client = TelegramClient(StringSession(STRING_SESSION), API_ID or 1, API_HASH or "missing")

serializer = URLSafeTimedSerializer(SECRET_KEY, salt="admin-session")


def get_user_lock(user_id: int) -> asyncio.Lock:
    if user_id not in user_locks:
        user_locks[user_id] = asyncio.Lock()
    return user_locks[user_id]


def cfg_int(key: str) -> int:
    return int(config_data.get(key, DEFAULT_CONFIG[key]))


def user_cfg(uid: int) -> Optional[Dict[str, Any]]:
    return config_data.get("allowed_users", {}).get(str(uid))


def ulabel(uid: int) -> str:
    u = user_cfg(uid)
    name = (u or {}).get("name") or (recent_senders.get(uid) or {}).get("name") or "?"
    return f"{name} ({uid})"


def note(uid: int, text: str, level: int = logging.INFO):
    """Log + admin panelda har bir odam uchun 'oxirgi holat'."""
    logger.log(level, f"[{ulabel(uid)}] {text}")
    user_last_event[uid] = {"t": time.time(), "text": text[:200], "lvl": logging.getLevelName(level)}


# ================== VAQT ==================
_tz_cache: Dict[str, Any] = {}


def get_tz():
    name = config_data.get("timezone") or "Asia/Tashkent"
    if name in _tz_cache:
        return _tz_cache[name]
    tz = None
    if ZoneInfo is not None:
        try:
            tz = ZoneInfo(name)
        except Exception:
            tz = None
    if tz is None:  # tzdata yo'q bo'lsa ham Toshkent vaqti to'g'ri chiqadi
        tz = timezone(timedelta(hours=5), "UTC+05:00")
    _tz_cache[name] = tz
    return tz


def now_local() -> datetime:
    return datetime.now(get_tz())


def to_local(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(get_tz())


def fmt_short(dt: datetime) -> str:
    d = to_local(dt)
    today = now_local().date()
    if d.date() == today:
        return d.strftime("bugun %H:%M")
    if d.date() == today - timedelta(days=1):
        return d.strftime("kecha %H:%M")
    return d.strftime("%d.%m %H:%M")


def fmt_age(dt: datetime) -> str:
    """'hozirgina', '25 daqiqa oldin', '3 soat oldin', '2 kun oldin'."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    sec = max(0, (datetime.now(timezone.utc) - dt).total_seconds())
    if sec < 90:
        return "hozirgina"
    if sec < 3600:
        return f"{int(sec // 60)} daqiqa oldin"
    if sec < 86400:
        return f"{int(sec // 3600)} soat oldin"
    return f"{int(sec // 86400)} kun oldin"


def fmt_gap(sec: float) -> str:
    if sec < 3600:
        return f"{int(sec // 60)} daqiqa"
    if sec < 86400:
        return f"{int(sec // 3600)} soat"
    return f"{int(sec // 86400)} kun"


GAP_MARK_SECONDS = 3600  # 1 soatdan katta tanaffus AI ga alohida ko'rsatiladi


def fmt_ts(ts: float, with_date: bool = False) -> str:
    d = datetime.fromtimestamp(ts, get_tz())
    return d.strftime("%d.%m %H:%M:%S" if with_date else "%H:%M:%S")


# ================== PAUZA VA NAVBAT (TURN) BOSHQARUVI ==================
def pause_left(uid: int) -> float:
    left = pause_until.get(uid, 0) - time.time()
    if left <= 0:
        pause_until.pop(uid, None)
        pause_reason.pop(uid, None)
        return 0.0
    return left


def cancel_turn(uid: int):
    task = pending_tasks.pop(uid, None)
    turn_params.pop(uid, None)
    turn_phase.pop(uid, None)
    if task and task is not asyncio.current_task() and not task.done():
        task.cancel()


def schedule_turn(uid: int, delay: float, reason: str, extra_wait: bool = False, edit_note: Optional[str] = None):
    """Foydalanuvchi uchun javob navbatini (qayta) rejalashtiradi. Eski taymer bekor bo'ladi."""
    old = pending_tasks.get(uid)
    if old and old is not asyncio.current_task() and not old.done():
        old.cancel()
    prev = turn_params.get(uid) or {}
    if not edit_note and prev.get("edit_note"):
        edit_note = prev["edit_note"]  # tahrir eslatmasi yo'qolib ketmasin
    turn_params[uid] = {"reason": reason, "extra_wait": extra_wait, "edit_note": edit_note}
    turn_phase[uid] = "waiting"
    pending_tasks[uid] = asyncio.create_task(_turn_runner(uid, delay))


async def _turn_runner(uid: int, delay: float):
    me_task = asyncio.current_task()
    try:
        await asyncio.sleep(max(0.5, delay))
        if pending_tasks.get(uid) is not me_task:
            return
        turn_phase[uid] = "processing"
        params = dict(turn_params.get(uid) or {})
        await process_user_turn(uid, **params)
    except asyncio.CancelledError:
        pass
    except AuthKeyDuplicatedError:
        tg_status["error"] = "AuthKeyDuplicated: STRING_SESSION 2 joyda ishlatildi"
        logger.error("STRING_SESSION bir vaqtda 2 ta joyda ishlatildi! Yangi sessiya yarating.")
    except Exception:
        logger.exception(f"[{ulabel(uid)}] Javob tayyorlashda kutilmagan xato")
        user_last_event[uid] = {"t": time.time(), "text": "kutilmagan xato (logni ko'ring)", "lvl": "ERROR"}
    finally:
        if pending_tasks.get(uid) is me_task:
            pending_tasks.pop(uid, None)
            turn_params.pop(uid, None)
            turn_phase.pop(uid, None)


def set_pause(uid: int, seconds: float, reason: str, recheck_after: bool):
    until = time.time() + seconds
    if until > pause_until.get(uid, 0):
        pause_until[uid] = until
        pause_reason[uid] = reason
    cancel_turn(uid)
    if recheck_after and config_data.get("answer_after_pause", True):
        # pauza tugagach javobsiz xabar bormi — tekshiramiz
        schedule_turn(uid, pause_left(uid) + cfg_int("debounce_seconds"), "pauza tugadi")


def clear_pause(uid: int):
    pause_until.pop(uid, None)
    pause_reason.pop(uid, None)
    schedule_turn(uid, cfg_int("debounce_seconds"), "pauza olib tashlandi")


# ================== SAVED MESSAGES BAZA (bitta qadalgan fayl-xabar) ==================
def _config_caption() -> str:
    return (
        f"⚙️ {CONFIG_MARKER}\n"
        f"AI Proxy sozlamalari ({CONFIG_FILENAME}).\n"
        f"Bu xabarni o'chirmang — bot uni o'zi tahrirlab yangilaydi.\n"
        f"Oxirgi yangilanish: {now_local().strftime('%d.%m.%Y %H:%M')}"
    )


def _config_file() -> io.BytesIO:
    bio = io.BytesIO(json.dumps(config_data, ensure_ascii=False, indent=2).encode("utf-8"))
    bio.name = CONFIG_FILENAME
    return bio


async def _find_config_messages() -> list:
    found: Dict[int, Any] = {}

    def is_cfg(m) -> bool:
        t = getattr(m, "raw_text", None) or ""
        return CONFIG_MARKER in t or LEGACY_MARKER in t

    for marker in (CONFIG_MARKER, LEGACY_MARKER):
        try:
            async for m in tg_client.iter_messages("me", search=marker, limit=20):
                if is_cfg(m):
                    found[m.id] = m
        except Exception as e:
            logger.warning(f"Saved Messages qidiruvida xato: {e}")
    try:
        async for m in tg_client.iter_messages("me", limit=200):
            if is_cfg(m):
                found[m.id] = m
    except Exception as e:
        logger.warning(f"Saved Messages o'qishda xato: {e}")
    return sorted(found.values(), key=lambda m: m.id, reverse=True)


async def _parse_config_message(m) -> Optional[dict]:
    try:
        if m.document:
            data = await tg_client.download_media(m, file=bytes)
            return json.loads(data.decode("utf-8"))
        text = m.raw_text or ""  # eski (V1) matnli format
        i, j = text.find("{"), text.rfind("}")
        if i == -1 or j <= i:
            return None
        return json.loads(text[i:j + 1])
    except Exception as e:
        logger.warning(f"Baza xabarini o'qib bo'lmadi (msg_id={m.id}): {e}")
        return None


async def _pin(msg_id: int):
    try:
        await tg_client.pin_message("me", msg_id, notify=False)
        logger.info(f"📌 Baza xabari qadaldi (msg_id={msg_id}).")
    except Exception as e:
        logger.warning(f"Baza xabarini qadab bo'lmadi: {e}")


async def _save_locked() -> bool:
    """config_lock ushlangan holda chaqiriladi. Mavjud xabarni EDIT qiladi, yangisini ko'paytirmaydi."""
    global config_msg_id
    old_id = config_msg_id
    if config_msg_id:
        try:
            await tg_client.edit_message(
                "me", config_msg_id, _config_caption(),
                file=_config_file(), force_document=True, parse_mode=None,
            )
            logger.info(f"Baza yangilandi (edit, msg_id={config_msg_id}).")
            return True
        except MessageNotModifiedError:
            return True
        except Exception as e:
            logger.warning(f"Baza xabarini tahrirlab bo'lmadi ({e}) — yangisi yaratilib, eskisi o'chiriladi.")
    try:
        sent = await tg_client.send_file(
            "me", _config_file(), caption=_config_caption(), force_document=True, parse_mode=None,
        )
        config_msg_id = sent.id
        await _pin(sent.id)
        if old_id and old_id != sent.id:
            try:
                await tg_client.delete_messages("me", [old_id])
            except Exception:
                pass
        logger.info(f"Baza xabari yaratildi (msg_id={config_msg_id}).")
        return True
    except Exception as e:
        logger.error(f"Saved Messages ga saqlab bo'lmadi: {e}")
        return False


async def load_config():
    global config_data, config_msg_id
    async with config_lock:
        msgs = await _find_config_messages()
        chosen, loaded = None, None
        for m in msgs:
            d = await _parse_config_message(m)
            if isinstance(d, dict):
                chosen, loaded = m, d
                break

        if loaded is not None:
            config_data = sanitize_config(migrate_config(loaded))
            logger.info(f"Sozlamalar Saved Messages dan yuklandi (msg_id={chosen.id}).")
        else:
            config_data = sanitize_config({})
            logger.warning("Saved Messages da baza topilmadi — standart sozlamalar bilan yangisi yaratiladi.")

        if chosen is not None and chosen.document and CONFIG_MARKER in (chosen.raw_text or ""):
            config_msg_id = chosen.id
            if json.dumps(config_data, sort_keys=True) != json.dumps(loaded, sort_keys=True):
                await _save_locked()  # migratsiya/tozalash bo'lsa — o'sha xabarni edit qilamiz
            if not getattr(chosen, "pinned", False):
                await _pin(config_msg_id)
        else:
            config_msg_id = None  # eski matnli format yoki yo'q — yangi fayl-xabar
            await _save_locked()

        extra = [m.id for m in msgs if m.id != config_msg_id]
        if extra:
            try:
                await tg_client.delete_messages("me", extra)
                logger.info(f"{len(extra)} ta eski/takroriy baza xabari o'chirildi — endi bitta qoldi.")
            except Exception as e:
                logger.warning(f"Takroriy baza xabarlarini o'chirib bo'lmadi: {e}")


async def save_config() -> bool:
    async with config_lock:
        return await _save_locked()


# ================== DEEPSEEK: ASR VA CHAT ==================
async def transcribe_voice(data: bytes) -> Optional[str]:
    if not DEEPSEEK_API_KEY:
        return None
    try:
        async with deepseek_sem:
            resp = await http_client.post(
                f"{DEEPSEEK_BASE_URL.rstrip('/')}/v1/tools/asr",
                headers={"Authorization": f"Bearer {DEEPSEEK_API_KEY}"},
                files={"file": ("voice.ogg", data, "audio/ogg")},
                timeout=60.0,
            )
        if resp.status_code == 200:
            return (resp.json().get("text") or "").strip() or None
        logger.warning(f"DeepSeek ASR xato status={resp.status_code}: {resp.text[:200]}")
    except Exception as e:
        logger.warning(f"ASR xato: {type(e).__name__}: {e}")
    return None


async def ask_deepseek(system_prompt: str, history: List[Dict[str, Any]]) -> Tuple[Optional[str], str]:
    if not DEEPSEEK_API_KEY:
        return None, "DEEPSEEK_API_KEY .env da yo'q"
    messages = [{"role": "system", "content": system_prompt}] + history
    last_err = ""
    for attempt in range(3):
        try:
            async with deepseek_sem:
                resp = await ds_client.chat.completions.create(
                    model=DEEPSEEK_MODEL,
                    messages=messages,
                    max_tokens=300,
                    temperature=0.7,
                    timeout=45,
                    extra_body={"thinking": {"type": "disabled"}},
                )
            return (resp.choices[0].message.content or "").strip(), ""
        except Exception as e:
            last_err = f"{type(e).__name__}: {str(e)[:200]}"
            status = getattr(e, "status_code", None)
            retryable = status in (429, 500, 502, 503, 504) or isinstance(e, (APIConnectionError, APITimeoutError))
            if retryable and attempt < 2:
                await asyncio.sleep(2 * (attempt + 1))
                continue
            break
    return None, last_err


# ================== MEDIA VA TARIX ==================
def _is_view_once(m) -> bool:
    media = getattr(m, "media", None)
    return bool(getattr(media, "ttl_seconds", None))


def _is_image(m) -> bool:
    if m.photo:
        return True
    if m.document and not m.sticker and not m.gif:
        mime = (getattr(m.file, "mime_type", "") or "").lower()
        return mime in ALLOWED_IMG_MIMES
    return False


def describe_media(m, images: Dict[int, str], transcripts: Dict[int, str]) -> str:
    """Har qanday media turini AI uchun tushunarli matnga aylantiradi. Hech qachon xato bermaydi."""
    try:
        if not getattr(m, "media", None):
            return ""
        if _is_view_once(m):
            kind = "video" if (m.video or m.video_note) else "rasm"
            return f"[1 martalik {kind} yuborildi — sen uni ko'ra olmaysan]"
        if m.sticker:
            alt = ""
            for attr in getattr(m.sticker, "attributes", []) or []:
                if getattr(attr, "alt", None):
                    alt = f" {attr.alt}"
                    break
            return f"[Stiker{alt}]"
        if m.voice:
            dur = int(getattr(m.file, "duration", 0) or 0)
            t = transcripts.get(m.id)
            if t:
                return f"[Ovozli xabar ({dur}s), matni]: «{t}»"
            return f"[Ovozli xabar ({dur}s) — sen uni eshitmagansan]"
        if m.video_note:
            return "[Dumaloq video xabar — sen uni ko'ra olmaysan]"
        if m.gif:
            return "[GIF animatsiya]"
        if _is_image(m):
            if m.id in images:
                return "[Rasm — quyida biriktirilgan, uni ko'ra olasan]"
            return "[Rasm yuborilgan — sen uni ko'rmagansan]"
        if m.video:
            return "[Video — sen uni ko'ra olmaysan]"
        if m.audio:
            title = getattr(m.file, "title", None) or getattr(m.file, "name", None) or ""
            perf = getattr(m.file, "performer", None) or ""
            label = " — ".join(x for x in (perf, title) if x)
            return f"[Musiqa/audio{': ' + label if label else ''} — sen uni eshita olmaysan]"
        if m.document:
            name = getattr(m.file, "name", None) or "fayl"
            return f"[Fayl: {name} — sen uni ocha olmaysan]"
        if m.geo:
            return "[Joylashuv (lokatsiya) yuborildi]"
        if m.contact:
            return "[Kontakt yuborildi]"
        if m.poll:
            return "[So'rovnoma yuborildi]"
        if getattr(m, "dice", None):
            return f"[O'yin emojisi {getattr(m.dice, 'emoticon', '')}]"
        if getattr(m, "web_preview", None):
            return ""  # oddiy havola — matnning o'zi yetarli
        return "[Media xabar — ochib bo'lmaydi]"
    except Exception:
        return "[Media xabar]"


async def collect_transcripts(uid: int, unanswered: list) -> Dict[int, str]:
    out: Dict[int, str] = {}
    if not config_data.get("asr_enabled", True):
        return out
    max_dur = cfg_int("max_voice_seconds")
    voices = [m for m in unanswered if getattr(m, "voice", None) and not _is_view_once(m)][-3:]
    for m in voices:
        key = (uid, m.id)
        if key in transcript_cache:
            out[m.id] = transcript_cache[key]
            continue
        try:
            dur = int(getattr(m.file, "duration", 0) or 0)
            size = int(getattr(m.file, "size", 0) or 0)
            if dur > max_dur or size > MAX_VOICE_BYTES:
                note(uid, f"ovozli xabar juda uzun ({dur}s) — eshitilmadi")
                continue
            data = await tg_client.download_media(m, file=bytes)
            if not data:
                continue
            text = await transcribe_voice(data)
            if text:
                transcript_cache[key] = text
                out[m.id] = text
        except Exception as e:
            logger.warning(f"[{ulabel(uid)}] Ovozni o'qib bo'lmadi: {type(e).__name__}: {e}")
    return out


async def collect_images(uid: int, unanswered: list) -> Dict[int, str]:
    out: Dict[int, str] = {}
    limit = cfg_int("max_images")
    if limit <= 0:
        return out
    for m in reversed(unanswered):  # eng yangisidan
        if len(out) >= limit:
            break
        try:
            if _is_view_once(m) or not _is_image(m):
                continue
            size = int(getattr(m.file, "size", 0) or 0)
            if size > MAX_SINGLE_IMG_BYTES:
                continue
            data = await tg_client.download_media(m, file=bytes)
            if not data or len(data) > MAX_SINGLE_IMG_BYTES:
                continue
            mime = "image/jpeg" if m.photo else (m.file.mime_type or "image/jpeg").lower()
            if mime not in ALLOWED_IMG_MIMES:
                continue
            out[m.id] = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
        except Exception as e:
            logger.warning(f"[{ulabel(uid)}] Rasmni yuklab bo'lmadi: {type(e).__name__}: {e}")
    return out


def _as_blocks(c):
    return c if isinstance(c, list) else [{"type": "text", "text": c}]


def build_history(uid: int, chrono: list, images: Dict[int, str], transcripts: Dict[int, str],
                  fresh_ids: Optional[set] = None, old_unanswered_ids: Optional[set] = None) -> List[Dict[str, Any]]:
    prefix = (config_data.get("ai_prefix") or "").strip()
    fresh_ids = fresh_ids or set()
    old_unanswered_ids = old_unanswered_ids or set()
    items: List[Dict[str, Any]] = []
    prev_date = None
    for m in chrono:
        gap = (m.date - prev_date).total_seconds() if (prev_date and m.date) else 0
        prev_date = m.date or prev_date
        try:
            text = (m.raw_text or "").strip()
            if m.out:
                is_ai = (uid, m.id) in ai_sent_ids or (prefix and text.startswith(prefix))
                if is_ai:
                    content = text[len(prefix):].strip() if prefix and text.startswith(prefix) else text
                    items.append({"role": "assistant", "content": content or "…"})
                else:
                    label = text or describe_media(m, {}, {}) or "[xabar]"
                    items.append({"role": "assistant", "content": f"[Hisob egasi o'zi yozdi]: {label}"})
                continue
            parts = []
            if getattr(m, "fwd_from", None):
                parts.append("[Uzatilgan (forward) xabar]")
            media = describe_media(m, images, transcripts)
            if media:
                parts.append(media)
            if text:
                parts.append(text)
            edited = " (tahrirlangan)" if getattr(m, "edit_date", None) else ""
            if m.id in fresh_ids:
                tag = "[YANGI] "
            elif m.id in old_unanswered_ids:
                tag = "[ESKI — javobsiz qolgan, endi dolzarb emas] "
            else:
                tag = ""
            gap_mark = f"(... {fmt_gap(gap)} tanaffus ...)\n" if gap >= GAP_MARK_SECONDS else ""
            line = (f"{gap_mark}{tag}[{fmt_short(m.date)}, {fmt_age(m.date)}]{edited} "
                    + (" ".join(parts) or "[Bo'sh xabar]"))
            if m.id in images:
                items.append({"role": "user", "content": [
                    {"type": "text", "text": line},
                    {"type": "image_url", "image_url": {"url": images[m.id]}},
                ]})
            else:
                items.append({"role": "user", "content": line})
        except Exception as e:
            logger.warning(f"[{ulabel(uid)}] Xabarni o'qishda xato (o'tkazildi): {e}")

    merged: List[Dict[str, Any]] = []
    for it in items:
        if merged and merged[-1]["role"] == it["role"]:
            a, b = merged[-1]["content"], it["content"]
            if isinstance(a, str) and isinstance(b, str):
                merged[-1]["content"] = a + "\n" + b
            else:
                merged[-1]["content"] = _as_blocks(a) + _as_blocks(b)
        else:
            merged.append(dict(it))
    return merged


def strip_images(history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Model rasmni qabul qilmasa: rasm bloklarini olib tashlab, 'ko'rmagansan' deb belgilaymiz."""
    out = []
    for h in history:
        c = h["content"]
        if isinstance(c, list):
            texts = [b["text"] for b in c if b.get("type") == "text"]
            t = "\n".join(texts).replace(
                "[Rasm — quyida biriktirilgan, uni ko'ra olasan]",
                "[Rasm yuborilgan — texnik sabab bilan sen uni ko'ra olmading]",
            )
            out.append({"role": h["role"], "content": t})
        else:
            out.append(h)
    return out


def build_system_prompt(uid: int, ucfg: Dict[str, Any]) -> str:
    now = now_local()
    s = (config_data.get("global_prompt") or DEFAULT_GLOBAL_PROMPT).strip()
    s += "\n\n" + TECH_RULES.format(
        now=now.strftime("%d.%m.%Y %H:%M"),
        weekday=WEEKDAYS_UZ[now.weekday()],
        tz=config_data.get("timezone", "Asia/Tashkent"),
        hours=cfg_int("context_hours"),
    )
    name = (ucfg.get("name") or "").strip()
    custom = (ucfg.get("prompt") or "").strip()
    s += "\n\n=== SHU SUHBATDOSH UCHUN SHAXSIY KO'RSATMA (ENG MUHIM) ==="
    if name and name != "Foydalanuvchi":
        s += f"\nSuhbatdosh: {name}."
    if custom:
        s += (f"\n{custom}\n"
              "Bu shaxsiy ko'rsatma umumiy ko'rsatmadan USTUN turadi: ular zid bo'lsa, shaxsiy ko'rsatmaga amal qil "
              "(faqat yuqoridagi texnik qoidalar o'zgarmaydi).")
    else:
        s += "\nAlohida shaxsiy ko'rsatma yo'q — umumiy ko'rsatmaga amal qil."
    s += ("\nKo'rsatmalar yaqinda o'zgargan bo'lishi mumkin: tarixdagi oldingi javoblaringning uslubini, ohangini "
          "yoki tilini takrorlama — har doim aynan HOZIRGI ko'rsatmalarga amal qil.")
    return s


TOKEN_RE = re.compile(r"\[(WAIT_MORE|NO_REPLY)\]")
OWNER_TAG_RE = re.compile(r"\[Hisob egasi[^\]]*\]:?\s*")
LEADING_TS_RE = re.compile(r"^\s*\[(bugun|kecha|\d{1,2}\.\d{1,2})[^\]]*\]\s*")
MARKER_RE = re.compile(r"\[(YANGI|ESKI)[^\]]*\]\s*|\(\.\.\.[^)]*tanaffus[^)]*\)\s*")


def clean_reply(text: str) -> Tuple[str, set]:
    flags = set(TOKEN_RE.findall(text or ""))
    t = TOKEN_RE.sub("", text or "")
    t = OWNER_TAG_RE.sub("", t)
    t = MARKER_RE.sub("", t)
    t = LEADING_TS_RE.sub("", t)
    t = MARKER_RE.sub("", t)
    prefix = (config_data.get("ai_prefix") or "").strip()
    t = t.strip()
    if prefix and t.startswith(prefix):
        t = t[len(prefix):].strip()
    return t, flags


# ================== ASOSIY JAVOB BERISH OQIMI ==================
async def process_user_turn(uid: int, reason: str = "yangi xabar", extra_wait: bool = False,
                            edit_note: Optional[str] = None):
    async with get_user_lock(uid):
        if not config_data.get("enabled", True):
            note(uid, f"o'tkazildi ({reason}): umumiy AI tizimi o'chiq")
            return
        ucfg = user_cfg(uid)
        if not ucfg:
            note(uid, f"o'tkazildi ({reason}): oq ro'yxatda yo'q")
            return
        if not ucfg.get("enabled", True):
            note(uid, f"o'tkazildi ({reason}): bu odam uchun AI o'chiq")
            return
        left = pause_left(uid)
        if left > 0:
            if config_data.get("answer_after_pause", True):
                schedule_turn(uid, left + cfg_int("debounce_seconds"), "pauza tugadi", edit_note=edit_note)
                note(uid, f"pauzada ({pause_reason.get(uid, '')}) — {int(left // 60) + 1} daqiqadan keyin qayta tekshiriladi")
            else:
                note(uid, f"pauzada ({pause_reason.get(uid, '')}) — javob berilmaydi")
            return

        peer = input_peers.get(uid, uid)
        msgs = await tg_client.get_messages(peer, limit=cfg_int("context_messages"))
        msgs = [m for m in msgs if m is not None and not getattr(m, "action", None)]  # xizmat xabarlarisiz
        if not msgs:
            note(uid, f"o'tkazildi ({reason}): chat bo'sh")
            return
        newest = msgs[0]
        if newest.out and not edit_note:
            if reason in ("pauza tugadi", "pauza olib tashlandi"):
                logger.debug(f"[{ulabel(uid)}] pauzadan keyin javobsiz xabar yo'q")
            else:
                note(uid, f"o'tkazildi ({reason}): oxirgi xabar bizniki — javob kerak emas")
            return

        cutoff = datetime.now(timezone.utc) - timedelta(hours=cfg_int("context_hours"))
        recent = [m for m in msgs if m.date and m.date >= cutoff]
        if not recent or recent[0].id != newest.id:
            note(uid, f"o'tkazildi ({reason}): oxirgi xabar {cfg_int('context_hours')} soatdan eski")
            return
        chrono = list(reversed(recent))
        last_out_idx = max((i for i, m in enumerate(chrono) if m.out), default=-1)
        unanswered = [m for m in chrono[last_out_idx + 1:] if not m.out]

        # Faqat YANGI xabarlarga javob beriladi; javobsiz qolib ketgan eski xabarlar faqat kontekst
        window = cfg_int("reply_window_minutes")
        if reason == "pauza tugadi":
            # pauza paytida kelgan xabarlar pauza tugaguncha "eskirib" qolmasin
            window = max(window, cfg_int("owner_write_pause_minutes"), cfg_int("owner_read_pause_minutes")) + 5
        now_utc = datetime.now(timezone.utc)
        fresh = [m for m in unanswered if (now_utc - m.date).total_seconds() <= window * 60]
        old_unanswered = [m for m in unanswered if m not in fresh]
        if not fresh and not edit_note:
            note(uid, f"o'tkazildi ({reason}): javobsiz xabarlar eski ({fmt_age(unanswered[-1].date) if unanswered else '?'}) "
                      f"— hozir yozilgandek javob berilmaydi")
            return
        if old_unanswered:
            logger.info(f"[{ulabel(uid)}] {len(old_unanswered)} ta eski javobsiz xabar faqat kontekst sifatida olindi")

        transcripts = await collect_transcripts(uid, fresh)
        images = await collect_images(uid, fresh)
        history = build_history(uid, chrono, images, transcripts,
                                fresh_ids={m.id for m in fresh}, old_unanswered_ids={m.id for m in old_unanswered})

        if edit_note:
            if history and history[-1]["role"] == "user":
                history[-1]["content"] = _as_blocks(history[-1]["content"]) + [{"type": "text", "text": edit_note}] \
                    if isinstance(history[-1]["content"], list) else history[-1]["content"] + "\n" + edit_note
            else:
                history.append({"role": "user", "content": edit_note})

        if not history or history[-1]["role"] != "user":
            note(uid, f"o'tkazildi ({reason}): javob beriladigan yangi xabar yo'q")
            return

        system_prompt = build_system_prompt(uid, ucfg)
        custom_len = len((ucfg.get("prompt") or "").strip())
        logger.info(f"[{ulabel(uid)}] AI ga so'rov: shaxsiy prompt "
                    f"{'bor (' + str(custom_len) + ' belgi)' if custom_len else 'yoq'}, {len(fresh)} ta yangi xabar")
        async with tg_client.action(peer, "typing"):
            reply, err = await ask_deepseek(system_prompt, history)
            if reply is None and images:
                logger.warning(f"[{ulabel(uid)}] Model rasm bilan javob bermadi ({err}) — rasmsiz qayta so'ralmoqda.")
                history = strip_images(history)
                reply, err = await ask_deepseek(system_prompt, history)
            if reply is None:
                note(uid, f"XATO: DeepSeek javob bermadi — {err}", logging.ERROR)
                return
            reply, flags = clean_reply(reply)

            if "WAIT_MORE" in flags and not extra_wait:
                schedule_turn(uid, cfg_int("wait_more_seconds"), "gap chala edi", extra_wait=True, edit_note=edit_note)
                note(uid, "gap chala ([WAIT_MORE]) — qo'shimcha kutilmoqda")
                return
            if "WAIT_MORE" in flags and not reply:
                # Ikkinchi marta ham "kut" desa — jim qolib ketmaslik uchun majburan javob olamiz
                reply2, err = await ask_deepseek(
                    system_prompt + "\n\nMUHIM: endi [WAIT_MORE] yozma — mavjud xabarlarga qisqa javob ber.", history)
                reply, flags = clean_reply(reply2 or "")

        if "NO_REPLY" in flags and not reply:
            note(uid, "suhbat tugagan ([NO_REPLY]) — javob shart emas")
            return
        if not reply:
            note(uid, "model bo'sh javob qaytardi — yuborilmadi", logging.WARNING)
            return

        # Javob tayyor bo'lguncha holat o'zgarmadimi?
        ucfg = user_cfg(uid)
        if not config_data.get("enabled", True) or not ucfg or not ucfg.get("enabled", True):
            note(uid, "javob tayyor edi, lekin AI o'chirildi — yuborilmadi")
            return
        if pause_left(uid) > 0:
            note(uid, "javob tayyor edi, lekin egasi aralashdi — yuborilmadi")
            return

        prefix = (config_data.get("ai_prefix") or "").strip()
        final_text = f"{prefix}\n{reply}" if prefix else reply
        ai_sending.add(uid)
        try:
            sent = await tg_client.send_message(peer, final_text, link_preview=False)
            ai_sent_ids[(uid, sent.id)] = True
        finally:
            ai_sending.discard(uid)
        last_ai_send_at[uid] = time.time()
        note(uid, f"✅ javob yuborildi ({reason}): «{short(reply, 80)}»")


# ================== TELETHON HODISALARI ==================
def _throttled_info(uid: int, text: str):
    """Ro'yxatda yo'q odamlar haqida logni 10 daqiqada 1 martadan ko'p yozmaymiz."""
    if time.time() - skip_log_throttle.get(uid, 0) > 600:
        skip_log_throttle[uid] = time.time()
        logger.info(text)


@tg_client.on(events.NewMessage(incoming=True))
async def on_incoming_message(event):
    try:
        if not event.is_private:
            return
        sender = await event.get_sender()
        if not isinstance(sender, User) or sender.bot or sender.is_self:
            return
        uid = sender.id
        try:
            input_peers[uid] = await event.get_input_sender()
        except Exception:
            pass

        text = (event.raw_text or "").strip()
        msg_owner[event.id] = uid
        msg_text_cache[(uid, event.id)] = text
        full_name = f"{sender.first_name or ''} {sender.last_name or ''}".strip() or f"User {uid}"
        preview = text or describe_media(event.message, {}, {}) or "[xabar]"
        recent_senders[uid] = {
            "id": str(uid),
            "name": full_name,
            "username": f"@{sender.username}" if sender.username else "",
            "last_text": short(preview, 80),
            "ts": time.time(),
        }

        ucfg = user_cfg(uid)
        if not ucfg:
            _throttled_info(uid, f"[{full_name} ({uid})] yozdi, lekin oq ro'yxatda yo'q — javob berilmaydi. "
                                 f"Admin panelda qo'shishingiz mumkin.")
            return
        note(uid, f"yangi xabar: «{short(preview)}»")
        if not config_data.get("enabled", True):
            note(uid, "umumiy AI tizimi o'chiq — javob berilmaydi")
            return
        if not ucfg.get("enabled", True):
            note(uid, "bu odam uchun AI o'chiq — javob berilmaydi")
            return

        wait_anchor[uid] = time.time()
        left = pause_left(uid)
        if left > 0:
            if config_data.get("answer_after_pause", True):
                schedule_turn(uid, left + cfg_int("debounce_seconds"), "pauza tugadi")
                note(uid, f"AI pauzada ({pause_reason.get(uid, '')}) — {int(left // 60) + 1} daqiqadan keyin javob beradi "
                          f"(agar egasi o'zi javob bermasa)")
            else:
                note(uid, f"AI pauzada ({pause_reason.get(uid, '')}) — javob berilmaydi")
            return
        schedule_turn(uid, cfg_int("debounce_seconds"), "yangi xabar")
    except Exception:
        logger.exception("Kiruvchi xabarni qayta ishlashda xato")


@tg_client.on(events.NewMessage(outgoing=True))
async def on_outgoing_message(event):
    try:
        if not event.is_private:
            return
        cid = event.chat_id
        if cid == me_id:
            return  # Saved Messages (baza)
        if cid in ai_sending or (cid, event.id) in ai_sent_ids:
            return
        prefix = (config_data.get("ai_prefix") or "").strip()
        text = (event.raw_text or "").strip()
        if prefix and text.startswith(prefix):
            ai_sent_ids[(cid, event.id)] = True
            return
        if not user_cfg(cid):
            return
        mins = cfg_int("owner_write_pause_minutes")
        set_pause(cid, mins * 60, "Egasi o'zi yozdi", recheck_after=False)
        note(cid, f"egasi o'zi yozdi — AI {mins} daqiqa pauzada")
    except Exception:
        logger.exception("Chiquvchi xabarni qayta ishlashda xato")


@tg_client.on(events.MessageEdited(incoming=True))
async def on_message_edited(event):
    try:
        if not event.is_private:
            return
        uid = event.sender_id
        if not uid or uid == me_id:
            return
        ucfg = user_cfg(uid)
        if not ucfg or not ucfg.get("enabled", True) or not config_data.get("enabled", True):
            return
        new = (event.raw_text or "").strip()
        key = (uid, event.id)
        old = msg_text_cache.get(key)
        if old is not None and old == new:
            return  # matn o'zgarmagan (masalan, havola preview yuklandi)
        msg_text_cache[key] = new
        cutoff = datetime.now(timezone.utc) - timedelta(hours=cfg_int("context_hours"))
        if event.message.date and event.message.date < cutoff:
            return
        try:
            input_peers[uid] = await event.get_input_sender()
        except Exception:
            pass
        note(uid, f"xabar tahrirlandi: «{short(old or '?', 40)}» → «{short(new, 40)}»")

        if uid in pending_tasks and turn_phase.get(uid) == "waiting":
            # hali javob berilmagan — yangi matn bilan qayta kutamiz
            p = turn_params.get(uid) or {}
            schedule_turn(uid, cfg_int("debounce_seconds"), "xabar tahrirlandi", extra_wait=p.get("extra_wait", False))
            return
        edit_note = (
            f"[{fmt_short(datetime.now(timezone.utc))}] [Tizim eslatmasi: suhbatdosh "
            f"{fmt_short(event.message.date)} dagi xabarini tahrirladi. "
            f"Eski matn: «{short(old or 'noma`lum', 200)}». Yangi matn: «{short(new, 400)}». "
            f"Agar tahrir avvalgi javobingni o'zgartirsa yoki yangi savol bo'lsa — qisqa javob ber, aks holda [NO_REPLY].]"
        )
        schedule_turn(uid, cfg_int("debounce_seconds"), "xabar tahrirlandi", edit_note=edit_note)
    except Exception:
        logger.exception("Tahrirlangan xabarni qayta ishlashda xato")


@tg_client.on(events.MessageDeleted())
async def on_message_deleted(event):
    try:
        affected: Dict[int, List[int]] = {}
        for mid in event.deleted_ids or []:
            uid = msg_owner.pop(mid, None)
            if uid:
                affected.setdefault(uid, []).append(mid)
        for uid, ids in affected.items():
            for mid in ids:
                msg_text_cache.pop((uid, mid), None)
            if not user_cfg(uid):
                continue
            if uid in pending_tasks:
                p = turn_params.get(uid) or {}
                schedule_turn(uid, cfg_int("debounce_seconds"), "xabar o'chirildi",
                              extra_wait=p.get("extra_wait", False))
                note(uid, f"{len(ids)} ta xabar o'chirildi — javob yangilangan chat bo'yicha qayta tayyorlanadi")
            else:
                note(uid, f"{len(ids)} ta xabar o'chirildi (javob kutilmayotgan edi)")
    except Exception:
        logger.exception("O'chirilgan xabarni qayta ishlashda xato")


@tg_client.on(events.Raw)
async def on_raw_update(update):
    try:
        # Egasi boshqa qurilmada chatni ochib o'qidi (kiruvchi xabarlar o'qildi)
        if isinstance(update, UpdateReadHistoryInbox):
            peer = getattr(update, "peer", None)
            if not isinstance(peer, PeerUser):
                return
            uid = peer.user_id
            if not user_cfg(uid) or not config_data.get("pause_on_owner_read", True):
                return
            if uid in ai_sending or time.time() - last_ai_send_at.get(uid, 0) < READ_AFTER_AI_IGNORE_SEC:
                return  # AI yozganda Telegram chatni o'zi "o'qildi" qiladi — bu egasi emas
            mins = cfg_int("owner_read_pause_minutes")
            set_pause(uid, mins * 60, "Egasi chatni o'qidi", recheck_after=True)
            note(uid, f"egasi chatni ochib o'qidi — AI {mins} daqiqa pauzada")

        # Suhbatdosh hali yozyapti — javobni biroz kechiktiramiz (ko'pi bilan max_wait_seconds)
        elif isinstance(update, UpdateUserTyping):
            uid = update.user_id
            if isinstance(update.action, SendMessageCancelAction):
                return
            if uid in pending_tasks and turn_phase.get(uid) == "waiting":
                anchor = wait_anchor.get(uid, time.time())
                if time.time() - anchor < cfg_int("max_wait_seconds"):
                    p = turn_params.get(uid) or {}
                    schedule_turn(uid, cfg_int("debounce_seconds"), p.get("reason", "yangi xabar"),
                                  extra_wait=p.get("extra_wait", False))
    except Exception:
        logger.exception("Raw update xatosi")


# ================== FON VAZIFALAR ==================
async def keepalive_loop():
    url = KEEPALIVE_URL.rstrip("/") + "/health"
    logger.info(f"Keep-alive yoqildi: har {KEEPALIVE_MINUTES} daqiqada {url}")
    while True:
        await asyncio.sleep(KEEPALIVE_MINUTES * 60)
        try:
            await http_client.get(url, timeout=20)
        except Exception as e:
            logger.debug(f"Keep-alive xato: {e}")


async def telegram_watchdog():
    """Telegram ulanishi uzilib qolsa — qayta ulanadi."""
    while True:
        await asyncio.sleep(60)
        try:
            if API_ID and STRING_SESSION and not tg_client.is_connected():
                logger.warning("Telegram ulanishi uzildi — qayta ulanilmoqda...")
                await tg_client.connect()
                if await tg_client.is_user_authorized():
                    logger.info("Telegram qayta ulandi.")
        except AuthKeyDuplicatedError:
            tg_status["error"] = "AuthKeyDuplicated"
            logger.error("STRING_SESSION 2 joyda ishlatilgan — yangi sessiya kerak.")
        except Exception as e:
            logger.warning(f"Qayta ulanishda xato: {e}")


async def start_telegram():
    global me_id
    if not API_ID or not API_HASH or not STRING_SESSION:
        tg_status["error"] = "API_ID / API_HASH / STRING_SESSION yo'q"
        logger.error("API_ID, API_HASH yoki STRING_SESSION .env da topilmadi!")
        return
    try:
        await tg_client.connect()
        if not await tg_client.is_user_authorized():
            tg_status["error"] = "STRING_SESSION yaroqsiz"
            logger.error("STRING_SESSION yaroqsiz! Yangi sessiya yarating.")
            return
        me = await tg_client.get_me()
        me_id = me.id
        tg_status["name"] = f"{me.first_name or ''} (@{me.username or '-'})"
        tg_status["error"] = ""
        logger.info(f"Telegram ulandi: {tg_status['name']}")
        if not DEEPSEEK_API_KEY:
            logger.error("DEEPSEEK_API_KEY .env da topilmadi — AI javob yoza olmaydi!")
        if ADMIN_PASSWORD == "admin123":
            logger.warning("ADMIN_PASSWORD standart 'admin123' — Render Environment da o'zgartiring!")
        await load_config()
        users = config_data.get("allowed_users", {})
        logger.info(
            f"AI tizimi: {'YONIQ' if config_data.get('enabled') else 'OCHIRILGAN'}; "
            f"oq ro'yxatda {len(users)} ta odam; kutish {config_data['debounce_seconds']}s; "
            f"vaqt: {now_local().strftime('%d.%m.%Y %H:%M')} ({config_data['timezone']})"
        )
        if not users:
            logger.warning("Oq ro'yxat bo'sh — AI hech kimga javob bermaydi. Admin panelda odam qo'shing.")
    except AuthKeyDuplicatedError:
        tg_status["error"] = "AuthKeyDuplicated"
        logger.error("STRING_SESSION bir vaqtda 2 joyda ishlatildi — yangi sessiya yarating.")
    except Exception as e:
        tg_status["error"] = str(e)[:200]
        logger.exception("Telegramga ulanishda xato")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    install_access_filter()
    bg = [asyncio.create_task(telegram_watchdog())]
    await start_telegram()
    if KEEPALIVE_URL:
        bg.append(asyncio.create_task(keepalive_loop()))
    yield
    for t in bg + list(pending_tasks.values()):
        t.cancel()
    try:
        if tg_client.is_connected():
            await tg_client.disconnect()
    except Exception:
        pass
    await http_client.aclose()


app = FastAPI(title="Telegram AI Proxy Admin", lifespan=lifespan)


# ================== AUTH ==================
def is_authenticated(request: Request) -> bool:
    token = request.cookies.get("admin_session")
    if not token:
        return False
    try:
        data = serializer.loads(token, max_age=SESSION_MAX_AGE)
        return isinstance(data, dict) and data.get("auth") is True
    except BadSignature:
        return False


def require_auth(request: Request):
    if not is_authenticated(request):
        raise HTTPException(status_code=401, detail="Avtorizatsiya talab qilinadi")


# ================== ADMIN API ==================
def build_status(since: int = 0) -> Dict[str, Any]:
    users = {}
    for uid_s in config_data.get("allowed_users", {}):
        uid = int(uid_s)
        left = pause_left(uid)
        ev = user_last_event.get(uid)
        users[uid_s] = {
            "paused_left": int(left),
            "pause_reason": pause_reason.get(uid, "") if left else "",
            "pending": uid in pending_tasks,
            "phase": turn_phase.get(uid, ""),
            "last_event": {"time": fmt_ts(ev["t"], True), "text": ev["text"], "lvl": ev["lvl"]} if ev else None,
        }
    recent = []
    for r in reversed(list(recent_senders.values())):
        recent.append({**r, "time": fmt_ts(r["ts"], True), "allowed": r["id"] in config_data.get("allowed_users", {})})
    logs = [
        {"id": e["id"], "time": fmt_ts(e["t"]), "lvl": e["lvl"], "msg": e["msg"]}
        for e in list(mem_log.buf) if e["id"] > since
    ][-200:]
    return {
        "now": now_local().strftime("%d.%m.%Y %H:%M:%S"),
        "tz": config_data.get("timezone"),
        "tg": {"connected": tg_client.is_connected(), "name": tg_status["name"], "error": tg_status["error"]},
        "users": users,
        "recent": recent[:15],
        "logs": logs,
    }


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return HTMLResponse(ADMIN_HTML if is_authenticated(request) else LOGIN_HTML)


@app.post("/api/login")
async def api_login(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    pwd = str(body.get("password") or "")
    if hmac.compare_digest(pwd.encode(), ADMIN_PASSWORD.encode()):
        resp = JSONResponse({"ok": True})
        secure = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
        resp.set_cookie("admin_session", serializer.dumps({"auth": True}), httponly=True,
                        max_age=SESSION_MAX_AGE, samesite="lax", secure=secure)
        return resp
    await asyncio.sleep(1.0)  # parol tanlashni sekinlashtirish
    logger.warning("Admin panelga noto'g'ri parol bilan kirishga urinish.")
    raise HTTPException(status_code=401, detail="Parol xato")


@app.post("/api/logout")
async def api_logout():
    resp = JSONResponse({"ok": True})
    resp.delete_cookie("admin_session")
    return resp


@app.get("/api/state", dependencies=[Depends(require_auth)])
async def get_state():
    return {"config": config_data, "status": build_status(0)}


@app.get("/api/status", dependencies=[Depends(require_auth)])
async def get_status(since: int = 0):
    return build_status(since)


@app.post("/api/config", dependencies=[Depends(require_auth)])
async def post_config(request: Request):
    global config_data
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="JSON xato")
    async with config_lock:
        merged = dict(config_data)
        if isinstance(body, dict):
            merged.update(body)
        config_data = sanitize_config(merged)
        ok = await _save_locked()
    # O'chirilgan odamlar / global o'chirish — kutayotgan javoblarni bekor qilamiz
    for uid in list(pending_tasks.keys()):
        u = user_cfg(uid)
        if not config_data["enabled"] or not u or not u.get("enabled", True):
            cancel_turn(uid)
    if ok:
        logger.info("Sozlamalar admin paneldan saqlandi.")
    else:
        logger.warning("Sozlamalar xotirada yangilandi, lekin Saved Messages ga yozilmadi!")
    return {"ok": ok, "config": config_data}


@app.post("/api/user/{uid}/pause", dependencies=[Depends(require_auth)])
async def api_pause_user(uid: int, request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    mins = _to_int(body.get("minutes", 30), 30, 1, 10080)
    set_pause(uid, mins * 60, "Admin paneldan pauza", recheck_after=True)
    note(uid, f"admin paneldan {mins} daqiqaga pauza qilindi")
    return {"ok": True}


@app.post("/api/user/{uid}/resume", dependencies=[Depends(require_auth)])
async def api_resume_user(uid: int):
    clear_pause(uid)
    note(uid, "admin paneldan pauza olib tashlandi — AI yana faol")
    return {"ok": True}


@app.get("/api/user/{uid}/prompt", dependencies=[Depends(require_auth)])
async def api_prompt_preview(uid: int):
    """AI ga aynan qanday system prompt borishini ko'rsatadi (saqlangan sozlamalar bo'yicha)."""
    ucfg = user_cfg(uid)
    if not ucfg:
        raise HTTPException(status_code=404, detail="Bu odam ro'yxatda yo'q")
    return {"prompt": build_system_prompt(uid, ucfg)}


@app.get("/health")
async def health():
    return {"status": "ok", "tg_connected": tg_client.is_connected(), "time": now_local().isoformat()}


# ================== HTML ==================
LOGIN_HTML = r"""<!DOCTYPE html>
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
  .err { color: #f87171; font-size: 13px; min-height: 16px; }
</style>
</head>
<body>
<div class="card">
  <h2>✦ Telegram AI Proxy</h2>
  <p style="color:#94a3b8;font-size:14px;">Boshqaruv paneliga kirish uchun parolni kiriting</p>
  <div id="err" class="err"></div>
  <input type="password" id="pwd" placeholder="Admin parol..." autofocus>
  <button id="btn">Kirish</button>
</div>
<script>
async function login() {
  const btn = document.getElementById('btn');
  btn.disabled = true;
  const password = document.getElementById('pwd').value;
  const r = await fetch('/api/login', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({password})});
  btn.disabled = false;
  if (r.ok) location.reload();
  else document.getElementById('err').innerText = "Parol noto'g'ri!";
}
document.getElementById('btn').onclick = login;
document.getElementById('pwd').addEventListener('keydown', e => { if (e.key === 'Enter') login(); });
</script>
</body>
</html>"""

ADMIN_HTML = r"""<!DOCTYPE html>
<html lang="uz">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Telegram AI Proxy — Admin Panel</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --border:#334155; --text:#f8fafc; --muted:#94a3b8; --primary:#3b82f6; --green:#10b981; --red:#ef4444; --amber:#f59e0b; }
  * { box-sizing: border-box; }
  body { font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 16px; }
  .container { max-width: 880px; margin: 0 auto; }
  .header { display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; flex-wrap: wrap; margin-bottom: 16px; position: sticky; top: 0; background: var(--bg); padding: 8px 0; z-index: 5; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px; margin-bottom: 16px; }
  h2, h3 { margin: 0 0 12px 0; }
  .muted { color: var(--muted); }
  small, .small { font-size: 12px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-top: 10px; }
  label { display: block; font-size: 13px; color: var(--muted); margin-bottom: 5px; }
  input[type=text], input[type=number], textarea { width: 100%; padding: 10px; border-radius: 9px; border: 1px solid var(--border); background: var(--bg); color: var(--text); font-size: 14px; }
  textarea { resize: vertical; min-height: 70px; font-family: inherit; }
  .switch-row { display: flex; justify-content: space-between; align-items: center; gap: 12px; padding: 10px 0; border-bottom: 1px solid var(--border); }
  .switch-row:last-child { border-bottom: none; }
  input[type=checkbox] { width: 20px; height: 20px; flex-shrink: 0; cursor: pointer; }
  .btn { padding: 10px 16px; border: none; border-radius: 9px; font-weight: 600; cursor: pointer; font-size: 14px; color: #fff; }
  .btn:disabled { opacity: .6; cursor: default; }
  .btn-primary { background: var(--primary); } .btn-green { background: var(--green); } .btn-red { background: var(--red); } .btn-amber { background: var(--amber); color: #111; }
  .btn-sm { padding: 6px 10px; font-size: 12px; }
  .row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .user-item { background: var(--bg); border: 1px solid var(--border); border-radius: 10px; padding: 12px; margin-bottom: 10px; }
  .user-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; flex-wrap: wrap; gap: 8px; }
  .badge { background: #334155; padding: 2px 8px; border-radius: 6px; font-size: 12px; white-space: nowrap; }
  .b-ok { background: #065f46; } .b-pause { background: #92400e; } .b-off { background: #7f1d1d; } .b-wait { background: #1e3a8a; }
  .toast { position: fixed; bottom: 20px; right: 20px; background: var(--green); color: #fff; padding: 12px 18px; border-radius: 10px; display: none; font-weight: 600; z-index: 10; }
  .toast.err { background: var(--red); }
  #logs { background: #020617; border: 1px solid var(--border); border-radius: 10px; padding: 10px; height: 320px; overflow: auto; font: 12px/1.5 ui-monospace, Menlo, Consolas, monospace; white-space: pre-wrap; word-break: break-word; margin: 0; }
  .l-WARNING { color: #fbbf24; } .l-ERROR, .l-CRITICAL { color: #f87171; } .l-INFO { color: #cbd5e1; }
  .recent-row { display: flex; justify-content: space-between; align-items: center; gap: 8px; padding: 8px 0; border-bottom: 1px solid var(--border); }
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div>
      <h2 style="margin-bottom:4px">✦ Telegram AI Proxy</h2>
      <div id="tgstat" class="small muted">Yuklanmoqda...</div>
    </div>
    <div class="row">
      <span id="dirty" class="badge b-pause" hidden>Saqlanmagan o'zgarishlar bor</span>
      <button id="saveBtn" class="btn btn-primary">💾 Saqlash</button>
      <button id="logoutBtn" class="btn btn-sm" style="background:#475569">Chiqish</button>
    </div>
  </div>

  <div class="card cfg">
    <h3>Asosiy boshqaruv</h3>
    <div class="switch-row">
      <span><strong>Umumiy AI tizimi</strong><br><small class="muted">O'chirilsa hech kimga avtomatik javob yozilmaydi (darhol saqlanadi)</small></span>
      <input type="checkbox" id="enabled" class="autosave">
    </div>
    <div class="grid">
      <div><label>AI belgisi (javob boshida)</label><input type="text" id="ai_prefix"></div>
      <div><label>Javobdan oldin kutish (soniya)</label><input type="number" id="debounce_seconds" min="1" max="60"></div>
      <div><label>Gap chala bo'lsa qo'shimcha kutish (s)</label><input type="number" id="wait_more_seconds" min="1" max="60"></div>
      <div><label>Suhbatdosh "yozmoqda" bo'lsa maks. kutish (s)</label><input type="number" id="max_wait_seconds" min="5" max="120"></div>
      <div><label>Vaqt zonasi</label><input type="text" id="timezone" placeholder="Asia/Tashkent"></div>
    </div>
  </div>

  <div class="card cfg">
    <h3>Egasi (siz) aralashganda</h3>
    <div class="grid">
      <div><label>Siz o'zingiz yozsangiz — AI pauzasi (daqiqa)</label><input type="number" id="owner_write_pause_minutes" min="1" max="1440"></div>
      <div><label>Siz chatni ochib o'qisangiz — pauza (daqiqa)</label><input type="number" id="owner_read_pause_minutes" min="1" max="1440"></div>
    </div>
    <div class="switch-row" style="margin-top:8px">
      <span><strong>Chatni ochib o'qisam — AI to'xtasin</strong><br><small class="muted">Telefondan yangi xabarni o'qisangiz (ko'rsangiz), AI belgilangan vaqt jim turadi</small></span>
      <input type="checkbox" id="pause_on_owner_read" class="autosave">
    </div>
    <div class="switch-row">
      <span><strong>Pauza tugagach javobsiz xabarlarga AI javob bersin</strong><br><small class="muted">Masalan, xabarni ko'rib chiqib ketsangiz — 10 daqiqadan keyin AI o'zi javob beradi</small></span>
      <input type="checkbox" id="answer_after_pause" class="autosave">
    </div>
  </div>

  <div class="card cfg">
    <h3>Kontekst va media</h3>
    <div class="grid">
      <div><label>AI ko'radigan oxirgi xabarlar soni</label><input type="number" id="context_messages" min="4" max="60"></div>
      <div><label>Faqat oxirgi necha soat (eski kunlar kirmaydi)</label><input type="number" id="context_hours" min="1" max="168"></div>
      <div><label>"Yangi xabar" oynasi (daqiqa) — bundan eski javobsiz xabarlarga javob yozilmaydi</label><input type="number" id="reply_window_minutes" min="5" max="1440"></div>
      <div><label>Bir javobda ko'riladigan rasmlar (0 = o'chiq)</label><input type="number" id="max_images" min="0" max="5"></div>
      <div><label>Ovozli xabar maks. uzunligi (s)</label><input type="number" id="max_voice_seconds" min="5" max="120"></div>
    </div>
    <div class="switch-row" style="margin-top:8px">
      <span><strong>Ovozli xabarlarni matnga aylantirish</strong><br><small class="muted">DeepSeek Speech-to-Text orqali</small></span>
      <input type="checkbox" id="asr_enabled" class="autosave">
    </div>
  </div>

  <div class="card cfg">
    <h3>Umumiy ko'rsatma (prompt)</h3>
    <textarea id="global_prompt" rows="9" maxlength="8000"></textarea>
    <small class="muted">Vaqt, rasm/media, [NO_REPLY] / [WAIT_MORE] kabi texnik qoidalar kod ichida avtomatik qo'shiladi.
    Har bir odamning shaxsiy roli shu umumiy ko'rsatmadan ustun turadi. AI ga aynan nima borishini odam yonidagi "👁 Prompt" tugmasi bilan ko'ring.</small>
  </div>

  <div class="card">
    <h3>Oxirgi yozganlar</h3>
    <div id="recent_list" class="small muted">Hozircha yangi xabar kelmagan...</div>
  </div>

  <div class="card">
    <h3>Ruxsat berilgan odamlar (oq ro'yxat)</h3>
    <div class="grid" style="margin-bottom:10px;">
      <div><label>Telegram User ID</label><input type="text" id="new_uid" placeholder="Masalan: 123456789"></div>
      <div><label>Ismi / kimligi</label><input type="text" id="new_uname" placeholder="Masalan: Sardor (do'stim)"></div>
    </div>
    <div style="margin-bottom:10px;">
      <label>Shu odam bilan qanday gaplashsin? (shaxsiy rol)</label>
      <input type="text" id="new_uprompt" placeholder="Masalan: Samimiy 'sen'lab gaplash.">
    </div>
    <button id="addBtn" class="btn btn-green">+ Ro'yxatga qo'shish</button>
    <div id="users_list" style="margin-top:16px;"></div>
  </div>

  <div class="card">
    <div class="row" style="justify-content:space-between">
      <h3 style="margin:0">Loglar <small class="muted">(oxirgi yozuvlar, xotira cheklangan)</small></h3>
      <label class="row" style="margin:0"><input type="checkbox" id="onlyWarn"> Faqat ogohlantirish va xatolar</label>
    </div>
    <pre id="logs" style="margin-top:10px"></pre>
  </div>
</div>

<div id="toast" class="toast"></div>
<div id="modal" style="display:none;position:fixed;inset:0;background:rgba(0,0,0,.6);z-index:20;padding:20px;overflow:auto">
  <div class="card" style="max-width:760px;margin:20px auto">
    <div class="row" style="justify-content:space-between;margin-bottom:10px">
      <h3 style="margin:0">AI ga boradigan to'liq prompt</h3>
      <button id="modalClose" class="btn btn-sm" style="background:#475569">Yopish</button>
    </div>
    <small class="muted">Saqlangan sozlamalar bo'yicha (saqlanmagan o'zgarish bo'lsa, avval avtomatik saqlanadi).</small>
    <pre id="modalBody" style="white-space:pre-wrap;word-break:break-word;font-size:13px;background:#020617;padding:12px;border-radius:10px;margin-top:10px"></pre>
  </div>
</div>

<script>
const NUM = ['debounce_seconds','wait_more_seconds','max_wait_seconds','owner_write_pause_minutes','owner_read_pause_minutes','context_messages','context_hours','reply_window_minutes','max_images','max_voice_seconds'];
const BOOL = ['enabled','pause_on_owner_read','answer_after_pause','asr_enabled'];
const TXT = ['ai_prefix','timezone','global_prompt'];
let state = {}, lastStatus = null, lastLogId = 0, logLines = [], dirty = false;
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

function toast(msg, isErr) {
  const t = $('toast'); t.textContent = msg; t.className = 'toast' + (isErr ? ' err' : '');
  t.style.display = 'block'; clearTimeout(t._h); t._h = setTimeout(() => t.style.display = 'none', 2500);
}
function setDirty(v) { dirty = v; $('dirty').hidden = !v; }

async function api(path, opts = {}) {
  const r = await fetch(path, Object.assign({headers: {'Content-Type': 'application/json'}}, opts));
  if (r.status === 401) { location.reload(); throw new Error('auth'); }
  return r;
}

function fillForm() {
  NUM.forEach(k => $(k).value = state[k]);
  BOOL.forEach(k => $(k).checked = !!state[k]);
  TXT.forEach(k => $(k).value = state[k] || '');
}
function readForm() {
  NUM.forEach(k => { const v = parseInt($(k).value); if (!isNaN(v)) state[k] = v; });
  BOOL.forEach(k => state[k] = $(k).checked);
  TXT.forEach(k => state[k] = $(k).value);
}

async function save() {
  readForm();
  $('saveBtn').disabled = true;
  try {
    const r = await api('/api/config', {method: 'POST', body: JSON.stringify(state)});
    const d = await r.json();
    state = d.config; fillForm(); renderUsers(); setDirty(false);
    if (d.ok) toast('✅ Saqlandi (Saved Messages)'); else toast("⚠️ Saved Messages ga yozilmadi — logni ko'ring", true);
    pollStatus();
  } catch (e) { toast('⚠️ Saqlashda xato', true); }
  $('saveBtn').disabled = false;
}

function fmtLeft(s) { const m = Math.floor(s / 60), x = s % 60; return m + ':' + String(x).padStart(2, '0'); }

function statusBadge(uid) {
  const u = (state.allowed_users || {})[uid] || {};
  const st = lastStatus && lastStatus.users[uid];
  if (!state.enabled) return ['b-off', "Umumiy AI o'chiq"];
  if (!u.enabled) return ['b-off', "O'chiq (javob yozmaydi)"];
  if (st && st.paused_left > 0) return ['b-pause', '⏸ Pauza ' + fmtLeft(st.paused_left) + ' — ' + st.pause_reason];
  if (st && st.pending) return ['b-wait', st.phase === 'processing' ? '✍️ Javob yozilmoqda' : '⏳ Javob kutilmoqda'];
  return ['b-ok', '✅ Faol'];
}

function renderUsers() {
  const users = state.allowed_users || {};
  const keys = Object.keys(users);
  if (!keys.length) { $('users_list').innerHTML = "<p class='muted small'>Ro'yxat bo'sh. Yuqoridan ID qo'shing yoki 'Oxirgi yozganlar' dan tanlang.</p>"; return; }
  $('users_list').innerHTML = keys.map(uid => {
    const u = users[uid];
    return `<div class="user-item">
      <div class="user-head">
        <div class="row"><strong>${esc(u.name || 'Foydalanuvchi')}</strong><span class="badge">ID: ${esc(uid)}</span><span class="badge" id="st_${esc(uid)}"></span></div>
        <div class="row">
          <label class="row" style="margin:0;cursor:pointer"><input type="checkbox" class="u-enabled" data-uid="${esc(uid)}" ${u.enabled ? 'checked' : ''}> Faol</label>
          <button class="btn btn-sm u-preview" style="background:#475569" data-uid="${esc(uid)}">👁 Prompt</button>
          <button class="btn btn-amber btn-sm u-pause" data-uid="${esc(uid)}">⏸ Pauza</button>
          <button class="btn btn-green btn-sm u-resume" data-uid="${esc(uid)}">▶ Davom</button>
          <button class="btn btn-red btn-sm u-del" data-uid="${esc(uid)}">O'chirish</button>
        </div>
      </div>
      <div class="small muted" id="ev_${esc(uid)}" style="margin-bottom:6px"></div>
      <label>Shaxsiy rol / gaplashish uslubi:</label>
      <textarea rows="3" maxlength="4000" class="u-prompt" data-uid="${esc(uid)}">${esc(u.prompt || '')}</textarea>
    </div>`;
  }).join('');
  updateUserStatuses();
}

function updateUserStatuses() {
  Object.keys(state.allowed_users || {}).forEach(uid => {
    const b = $('st_' + uid); if (!b) return;
    const [cls, txt] = statusBadge(uid);
    b.className = 'badge ' + cls; b.textContent = txt;
    const ev = lastStatus && lastStatus.users[uid] && lastStatus.users[uid].last_event;
    const e = $('ev_' + uid);
    if (e) e.textContent = ev ? ('Oxirgi holat (' + ev.time + '): ' + ev.text) : 'Hali hodisa yo’q';
  });
}

function renderRecent(list) {
  const box = $('recent_list');
  if (!list.length) { box.innerHTML = 'Hozircha yangi xabar kelmagan...'; return; }
  box.innerHTML = list.map(u => `<div class="recent-row">
      <div><strong style="color:var(--text)">${esc(u.name)}</strong> <span class="badge">${esc(u.id)}</span>
        <small>${esc(u.username)} • ${esc(u.time)}</small><br><small>"${esc(u.last_text)}"</small></div>
      ${u.allowed ? '<span class="badge b-ok">ro’yxatda</span>' :
        `<button class="btn btn-primary btn-sm pick" data-id="${esc(u.id)}" data-name="${esc(u.name)}">+ Tanlash</button>`}
    </div>`).join('');
}

function renderLogs() {
  const box = $('logs');
  const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  const onlyWarn = $('onlyWarn').checked;
  box.innerHTML = logLines.filter(l => !onlyWarn || l.lvl !== 'INFO')
    .map(l => `<span class="l-${esc(l.lvl)}">${esc(l.time)} ${esc(l.lvl === 'INFO' ? '' : '[' + l.lvl + '] ')}${esc(l.msg)}</span>`).join('\n');
  if (atBottom) box.scrollTop = box.scrollHeight;
}

function applyStatus(d) {
  lastStatus = d;
  const tg = d.tg;
  $('tgstat').innerHTML = (tg.connected ? '🟢 Telegram ulangan: ' + esc(tg.name) : '🔴 Telegram ulanmagan' + (tg.error ? ' — ' + esc(tg.error) : ''))
    + ' &nbsp;•&nbsp; 🕒 ' + esc(d.now) + ' (' + esc(d.tz) + ')';
  renderRecent(d.recent || []);
  if (d.logs && d.logs.length) {
    logLines = logLines.concat(d.logs).slice(-400);
    lastLogId = d.logs[d.logs.length - 1].id;
    renderLogs();
  }
  updateUserStatuses();
}

async function pollStatus() {
  try { const r = await api('/api/status?since=' + lastLogId); applyStatus(await r.json()); } catch (e) {}
}

async function loadState() {
  const r = await api('/api/state');
  const d = await r.json();
  state = d.config; fillForm(); renderUsers(); applyStatus(d.status); setDirty(false);
}

function addUser() {
  const uid = $('new_uid').value.trim();
  const name = $('new_uname').value.trim() || 'Foydalanuvchi';
  const prompt = $('new_uprompt').value.trim();
  if (!/^\d+$/.test(uid)) return toast("To'g'ri raqamli Telegram ID kiriting!", true);
  readForm();
  state.allowed_users[uid] = {name, prompt, enabled: true};
  $('new_uid').value = ''; $('new_uname').value = ''; $('new_uprompt').value = '';
  save();
}

// ---- Hodisalar ----
$('saveBtn').onclick = save;
$('addBtn').onclick = addUser;
$('onlyWarn').onchange = renderLogs;
$('logoutBtn').onclick = async () => { await fetch('/api/logout', {method: 'POST'}); location.reload(); };
document.querySelectorAll('.cfg input, .cfg textarea').forEach(el => {
  el.addEventListener('input', () => { if (!el.classList.contains('autosave')) setDirty(true); });
});
document.querySelectorAll('.autosave').forEach(el => el.addEventListener('change', save));

document.addEventListener('change', e => {
  const t = e.target;
  if (t.classList.contains('u-enabled')) {
    const u = state.allowed_users[t.dataset.uid]; if (u) { u.enabled = t.checked; save(); }
  }
});
document.addEventListener('input', e => {
  const t = e.target;
  if (t.classList.contains('u-prompt')) {
    const u = state.allowed_users[t.dataset.uid]; if (u) { u.prompt = t.value; setDirty(true); }
  }
});
document.addEventListener('click', async e => {
  const t = e.target.closest('button'); if (!t) return;
  const uid = t.dataset.uid;
  if (t.classList.contains('u-preview')) {
    if (dirty) await save();
    const r = await api('/api/user/' + uid + '/prompt');
    const d = await r.json();
    $('modalBody').textContent = d.prompt || d.detail || '';
    $('modal').style.display = 'block';
  } else if (t.id === 'modalClose') {
    $('modal').style.display = 'none';
  } else if (t.classList.contains('u-pause')) {
    const m = prompt('Necha daqiqaga pauza qilinsin?', '30');
    if (!m) return;
    await api('/api/user/' + uid + '/pause', {method: 'POST', body: JSON.stringify({minutes: parseInt(m) || 30})});
    toast('⏸ Pauza qilindi'); pollStatus();
  } else if (t.classList.contains('u-resume')) {
    await api('/api/user/' + uid + '/resume', {method: 'POST', body: '{}'});
    toast('▶ AI yana faol'); pollStatus();
  } else if (t.classList.contains('u-del')) {
    if (!confirm("Rostdan ham ro'yxatdan o'chirasizmi?")) return;
    readForm(); delete state.allowed_users[uid]; save();
  } else if (t.classList.contains('pick')) {
    $('new_uid').value = t.dataset.id; $('new_uname').value = t.dataset.name; $('new_uprompt').focus();
  }
});
window.addEventListener('beforeunload', e => { if (dirty) { e.preventDefault(); e.returnValue = ''; } });

loadState();
setInterval(() => { if (!document.hidden) pollStatus(); }, 4000);
</script>
</body>
</html>"""


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=PORT, reload=False)
