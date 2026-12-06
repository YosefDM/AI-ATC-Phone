"""HTTP + WebSocket server for Twilio.

POST /twilio/voice   Twilio's incoming-call webhook. Rejects unknown callers (no charge),
                     otherwise answers with TwiML that opens a bidirectional Media Stream.
WS   /twilio/media   The Media Stream: 8 kHz mu-law audio both ways, plus keypad (dtmf) events.
GET  /health         {"status": "ok", "version": ...}
POST /deploy         Code bundle upload (Bearer DEPLOY_TOKEN); ai-atc-deploy.path installs it as root.
GET  /deploy/log     Tail of the install log.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import logging.handlers
import os
from pathlib import Path
from contextlib import asynccontextmanager
from xml.sax.saxutils import quoteattr

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response

from .call import CallSession, Services
from .config import ROOT, settings
from .data.airports import get_db
from .speech.stt import STT
from .speech.tts import get_tts
from .store import Store
from .traffic import TrafficWatch

log = logging.getLogger("atc.server")


def _setup_logging() -> None:
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not root.handlers:
        h = logging.StreamHandler()
        h.setFormatter(fmt)
        root.addHandler(h)
    tr = logging.handlers.RotatingFileHandler(settings.log_dir / "transcripts.log", maxBytes=5_000_000, backupCount=5)
    tr.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logging.getLogger("atc.transcript").addHandler(tr)
    logging.getLogger("httpx").setLevel(logging.WARNING)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _setup_logging()
    if not settings.allowed_callers:
        log.warning("ALLOWED_CALLERS is empty: every call will be rejected")
    if not settings.twilio_auth_token:
        log.warning("TWILIO_AUTH_TOKEN not set: webhook signatures are NOT verified")
    db = get_db()
    tts = get_tts()
    tts.warm()
    app.state.svc = Services(db=db, tts=tts, stt=STT(), store=Store(settings.data_dir / "flights.db"),
                             traffic=TrafficWatch())
    log.info("ready (voices: %s)", "Deepgram Aura-2" if settings.deepgram_api_key else "local Piper")
    yield
    if tts._dg is not None:
        await tts._dg.aclose()


app = FastAPI(lifespan=lifespan)


def _token(call_sid: str, caller: str) -> str:
    return hmac.new(settings.app_secret.encode(), f"{call_sid}:{caller}".encode(), hashlib.sha256).hexdigest()


def _signature_ok(request: Request, params: dict) -> bool:
    if not settings.twilio_auth_token:
        return True
    from twilio.request_validator import RequestValidator

    url = settings.public_base_url + request.url.path if settings.public_base_url else str(request.url)
    return RequestValidator(settings.twilio_auth_token).validate(url, params, request.headers.get("X-Twilio-Signature", ""))


def _allowed(app_: FastAPI, caller: str) -> bool:
    """Owners (ALLOWED_CALLERS) plus guests they added from the keypad."""
    return settings.caller_allowed(caller) or app_.state.svc.store.is_guest(caller)


# ---------------------------------------------------------------- admin (call review)


def _admin(request: Request) -> None:
    from fastapi import HTTPException

    token = request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
    if not settings.admin_token or not hmac.compare_digest(token, settings.admin_token):
        raise HTTPException(status_code=404)


@app.get("/admin/transcripts")
async def admin_transcripts(request: Request, lines: int = 400):
    _admin(request)
    path = settings.log_dir / "transcripts.log"
    if not path.exists():
        return PlainTextResponse("")
    text = path.read_text(errors="replace").splitlines()[-max(1, min(lines, 20000)):]
    return PlainTextResponse("\n".join(text))


@app.get("/admin/calls")
async def admin_calls(request: Request):
    _admin(request)
    d = settings.data_dir / "recordings"
    files = sorted(d.glob("*.wav"), reverse=True) if d.exists() else []
    return JSONResponse([{"name": f.stem, "bytes": f.stat().st_size} for f in files])


@app.get("/admin/calls/{name}")
async def admin_call_file(request: Request, name: str):
    from fastapi import HTTPException

    _admin(request)
    d = (settings.data_dir / "recordings").resolve()
    path = (d / name).resolve()
    if path.parent != d or path.suffix not in (".wav", ".json") or not path.exists():
        raise HTTPException(status_code=404)
    return FileResponse(path)


@app.get("/admin/guests")
async def admin_guests(request: Request):
    _admin(request)
    return JSONResponse([{"number_last4": n[-4:], "added_by_last4": b[-4:], "added_at": t}
                         for n, b, t in request.app.state.svc.store.guests()])


def _version() -> str:
    try:
        return (ROOT / "VERSION").read_text().strip() or "dev"
    except OSError:
        return "dev"


VERSION = _version()
DEPLOY_MAX_BYTES = 20 * 1024 * 1024  # the demo recording alone is ~7 MB
DEPLOY_LOG = Path("/var/log/ai-atc-deploy.log")


@app.get("/health")
async def health():
    return JSONResponse({"status": "ok", "version": VERSION})


def _deployer(request: Request) -> None:
    """Only the holder of DEPLOY_TOKEN; to everyone else these endpoints don't exist."""
    from fastapi import HTTPException

    auth = request.headers.get("Authorization", "")
    if not settings.deploy_token or not hmac.compare_digest(auth.encode(), f"Bearer {settings.deploy_token}".encode()):
        raise HTTPException(status_code=404)


@app.post("/deploy")
async def deploy(request: Request):
    """Receive a code bundle (tar.gz). The root-owned ai-atc-deploy.path unit installs it within seconds."""
    from fastapi import HTTPException

    _deployer(request)
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > DEPLOY_MAX_BYTES:
            raise HTTPException(status_code=413)
    if not data:
        raise HTTPException(status_code=400)
    incoming = settings.data_dir / "incoming"
    incoming.mkdir(parents=True, exist_ok=True)
    tmp = incoming / ".bundle.tmp"
    tmp.write_bytes(bytes(data))
    os.replace(tmp, incoming / "bundle.tgz")  # appears whole, never half-written
    log.info("deploy bundle received (%d bytes)", len(data))
    return PlainTextResponse("accepted", status_code=202)


@app.get("/deploy/log")
async def deploy_log(request: Request, lines: int = 60):
    _deployer(request)
    try:
        text = DEPLOY_LOG.read_text(errors="replace").splitlines()[-max(1, min(lines, 2000)):]
    except OSError:
        return PlainTextResponse("no deploy log yet")
    return PlainTextResponse("\n".join(text))


@app.post("/twilio/voice")
async def voice(request: Request):
    form = dict(await request.form())
    if not _signature_ok(request, form):
        log.warning("bad Twilio signature")
        return Response(status_code=403)
    caller = str(form.get("From", ""))
    call_sid = str(form.get("CallSid", ""))
    if not _allowed(request.app, caller):
        log.info("rejected call from %s", caller)
        return Response('<?xml version="1.0" encoding="UTF-8"?><Response><Reject reason="rejected"/></Response>',
                        media_type="application/xml")
    base = settings.public_base_url or f"https://{request.headers.get('host')}"
    ws_url = base.replace("https://", "wss://").replace("http://", "ws://") + "/twilio/media"
    twiml = (
        '<?xml version="1.0" encoding="UTF-8"?><Response><Connect>'
        f"<Stream url={quoteattr(ws_url)}>"
        f'<Parameter name="caller" value={quoteattr(caller)}/>'
        f'<Parameter name="token" value={quoteattr(_token(call_sid, caller))}/>'
        "</Stream></Connect></Response>"
    )
    log.info("call %s from %s", call_sid, caller)
    return Response(twiml, media_type="application/xml")


@app.websocket("/twilio/media")
async def media(ws: WebSocket):
    await ws.accept()
    svc: Services = ws.app.state.svc
    session: CallSession | None = None
    try:
        while True:
            msg = json.loads(await ws.receive_text())
            ev = msg.get("event")
            if ev == "media":
                if session and msg["media"].get("track", "inbound") == "inbound":
                    await session.on_media(msg["media"]["payload"])
            elif ev == "dtmf":
                if session:
                    await session.on_dtmf(msg["dtmf"]["digit"])
            elif ev == "mark":
                pass  # playback is tracked by our own mixer now
            elif ev == "start":
                start = msg["start"]
                params = start.get("customParameters") or {}
                caller, token = params.get("caller", ""), params.get("token", "")
                call_sid = start.get("callSid", "")
                if not hmac.compare_digest(token, _token(call_sid, caller)) or not _allowed(ws.app, caller):
                    log.warning("media stream with bad token for %s", call_sid)
                    await ws.close()
                    return
                session = CallSession(ws, svc, caller, call_sid, start["streamSid"])
                await session.start()
            elif ev == "stop":
                break
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("media stream error")
    finally:
        if session:
            await session.close()
        log.info("stream closed")
