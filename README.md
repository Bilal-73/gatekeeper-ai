# 🛡 GateKeeper AI

**Contactless, multi-factor identity verification for secure pickup counters and restricted access points — built with face recognition, single-frame anti-spoofing, and live gesture confirmation.**

> Think: parcel/locker pickup, prescription counters, server-room or lab entry, co-working space access — anywhere you need to answer one question with confidence: *"Is this the specific, pre-registered person, physically here, right now, choosing to proceed?"*

---

## Why I built this

Most "face recognition" demos stop at "does this photo match." That's not
enough to secure a real access point — a printed photo or a phone held up
to the camera can beat naive face-matching alone. I wanted to build a
small pipeline that treats identity verification as three separate
questions, each answered by a purpose-built check, chained together so a
attacker has to defeat all three at once:

1. **Who is this?** — face embedding match, scoped to the person's claimed ID.
2. **Is this a live camera, or a replay?** — single-frame screen/photo spoof detection.
3. **Did they mean to do this, right now?** — an explicit, on-the-spot gesture, which a static photo or looped video can't produce on cue.

## How it works

```mermaid
flowchart LR
    A[Camera frame + claimed member_id] --> B{Member enrolled?}
    B -- no --> Z1[404 UNKNOWN_MEMBER]
    B -- yes --> C[Face verification\nInsightFace + Qdrant]
    C -- no match --> Z2[401 FACE_MISMATCH]
    C -- no face --> Z3[202 WAITING]
    C -- match --> D[Liveness check\nbezel / moire / glare]
    D -- spoof suspected --> Z4[403 LIVENESS_FAILED]
    D -- live --> E[Gesture confirmation\nopen-palm via MediaPipe]
    E -- not shown yet --> Z5[200 AWAITING_GESTURE]
    E -- confirmed --> F[200 ACCESS_GRANTED]
    F --> G[(SQLite audit log)]
    Z1 & Z2 & Z3 & Z4 & Z5 --> G
```

Every attempt — granted or denied — is written to a local audit log, so
the system can answer "who tried to get in, when, and what happened" after
the fact, not just return a live yes/no.

## Features

- 🎯 **Identity-scoped face verification** — InsightFace embeddings stored in Qdrant, matched only against the *claimed* member's enrolled photos (not an open-set search), so a lookalike standing next to the right person can't slip through.
- 🕵️ **Single-frame anti-spoof check** — combines screen-bezel edge detection, moiré-pattern FFT analysis, and specular glare detection to catch the classic "hold up a photo/phone" attack, with no extra hardware.
- ✋ **Live gesture confirmation** — an explicit open-palm challenge as the final step, so verification requires active, in-the-moment participation, not just a face passing by.
- 🗂 **Built-in audit trail** — every attempt (granted or denied) lands in SQLite via `GET /logs/recent`, with score, reason, and timestamp.
- 🧵 **Traceable logs** — every request gets a short `request_id` that tags every log line it produces across every service, even across worker threads — `grep "req=<id>" logs/gatekeeper.log` replays one attempt end to end.
- 🖥 **Zero-install demo UI** — open `http://localhost:8000`, allow camera access, type a member ID, and watch it verify live.
- ⚙️ **Config-driven thresholds** — every tunable constant lives in one file and is environment-overridable, so multiple kiosks can run different sensitivity settings from the same codebase.

## Tech stack

| Layer | Tech |
|---|---|
| API | FastAPI + Uvicorn |
| Face embeddings | InsightFace (`buffalo_l`) |
| Vector search | Qdrant |
| Anti-spoof | OpenCV (Canny/Hough, FFT, HSV analysis) |
| Gesture detection | MediaPipe Hands |
| Audit log | SQLite |
| Demo UI | Vanilla JS + `getUserMedia` (no framework, no build step) |

## Quickstart

```bash
git clone https://github.com/<you>/gatekeeper-ai.git
cd gatekeeper-ai
pip install -r requirements.txt

# Qdrant (vector DB) — run once, separately:
docker run -p 6333:6333 qdrant/qdrant

# Enroll members: drop photos into enrolled_members/<Name>(<id>)/*.jpg
python -m scripts.enroll_members

# Run the kiosk
uvicorn app.main:app --reload --port 8000
```

Open `http://localhost:8000` in a browser, allow camera access, type an
enrolled member ID, and raise your palm when prompted.

## API

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Webcam demo kiosk UI |
| `/verify` | POST | `multipart/form-data`: `file` (image), `member_id` (string) → verification result |
| `/logs/recent?limit=25` | GET | Recent verification attempts from the audit log |

`/verify` response shape:

```json
{
  "state": "ACCESS_GRANTED",
  "member_id": "1042",
  "member_name": "Jane Doe",
  "face_verified": true,
  "liveness_verified": true,
  "gesture_confirmed": true,
  "score": 0.7421,
  "granted": true,
  "message": "Welcome, Jane Doe. Access granted."
}
```

## Project structure

```
gatekeeper-ai/
├── app/
│   ├── main.py                      # FastAPI app, state machine, endpoints
│   ├── responses.py                  # response + audit-log write, one place
│   ├── core/
│   │   ├── config.py                  # every threshold, env-overridable
│   │   └── request_context.py         # per-request id, propagated into worker threads
│   └── services/
│       ├── vector_store.py            # Qdrant client + collection
│       ├── face_recognition.py        # identity-scoped face verification
│       ├── liveness_detection.py      # screen/photo replay detection
│       ├── gesture_confirmation.py    # open-palm presence/consent check
│       └── audit_log.py               # SQLite verification event log
├── scripts/
│   └── enroll_members.py             # bulk-enroll faces from a folder
├── web/index.html                    # webcam demo kiosk UI
├── enrolled_members/                 # <Name>(<id>)/*.jpg — your enrollment photos
├── logs/                             # gatekeeper.log written here at runtime
├── data/                             # gatekeeper.db (SQLite audit log)
└── requirements.txt
```

## Honest limitations (and what I'd do next)

- The anti-spoof check is a deterrent against casual phone/screen replay attacks, not a certified liveness system — a borderless, glare-free, high-res printed photo can still pass. A production deployment protecting something high-value should swap in a trained passive anti-spoofing model (e.g. MiniFASNet) behind the same `check_liveness()` signature.
- Gesture confirmation checks finger extension geometrically; it doesn't verify a specific person's *palm print*, only that *a* live hand made the gesture on cue.
- `/logs/recent` is unauthenticated in this demo — a real deployment should put it behind admin auth.
- Single-kiosk SQLite audit log; multi-kiosk deployments should point `audit_log.py` at a shared Postgres/MySQL instance instead (the three functions in that file are the entire surface a swap would touch).

## License

MIT — do what you like with it, just don't blame me if you build a bank vault around it without reading the limitations section above.
