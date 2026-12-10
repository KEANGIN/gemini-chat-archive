"""발표용 React 화면에서 호출하는 Gemini API (단일 프로세스)."""
import json
import os
import time
from collections import deque
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PAGES = "https://keangin.github.io"
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
recent = deque()
lock = Lock()


def prepare_contents(payload):
    if not isinstance(payload, dict):
        raise ValueError("대화 요청의 형식이 올바르지 않습니다.")

    # 대화는 사용자 질문으로 시작하고, 마지막 항목도 새 사용자 질문이어야 한다.
    messages = payload.get("messages")
    context = payload.get("context", "")
    if not isinstance(context, str) or not isinstance(messages, list) or len(messages) % 2 != 1:
        raise ValueError("대화 요청의 형식이 올바르지 않습니다.")

    contents = []
    for index, message in enumerate(messages):
        role = "user" if index % 2 == 0 else "model"
        if not isinstance(message, dict) or message.get("role") != role:
            raise ValueError("대화 메시지의 순서가 올바르지 않습니다.")
        text = message.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("빈 메시지는 전송할 수 없습니다.")
        contents.append({"role": role, "parts": [{"text": text}]})

    # 불러온 Markdown은 첫 질문의 참고 자료로 붙인다. 개별 메시지로 다시 나누지는 않는다.
    if context.strip():
        contents[0]["parts"].insert(0, {"text": f"이전 대화의 참고 기록입니다.\n\n{context}"})
    return contents


def gemini_error(error):
    # 외부 API 오류를 화면에서 처리할 수 있는 상태 코드와 한국어 문구로 바꾼다.
    try:
        upstream = json.load(error).get("error", {})
    except (ValueError, OSError):
        upstream = {}
    message = upstream.get("message", "").lower()

    if error.code == 429:
        return 429, "quota", "Gemini API 사용 한도에 도달했습니다. 대화는 URL이나 .md 파일로 내보낼 수 있어요."
    if "billing" in message or "paid tier" in message or "paid plan" in message:
        return 403, "billing", "Gemini에서 결제 설정 확인이 필요하다고 응답했습니다. AI Studio에서 프로젝트 상태를 확인해 주세요."
    if error.code in (400, 401, 403) and ("api key" in message or "api_key" in message or error.code == 401):
        return 403, "key", "Gemini API 키 또는 키 권한을 확인해 주세요."
    if error.code == 403:
        return 403, "access", "Gemini가 요청을 거부했습니다. AI Studio에서 무료 프로젝트와 키 권한을 확인해 주세요."
    return 502, "upstream", "Gemini에서 응답을 처리하지 못했습니다. 잠시 후 다시 시도해 주세요."


def generate_reply(api_key, contents):
    data = {
        "contents": contents,
        "generationConfig": {"maxOutputTokens": 1024},
        "systemInstruction": {"parts": [{"text": "사용자의 언어로 답하세요. 읽기 쉬운 Markdown을 사용하세요."}]},
    }
    # API 키는 Python에서 Gemini로 보내는 요청 헤더에만 넣는다.
    request = Request(
        GEMINI_URL,
        data=json.dumps(data, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    with urlopen(request, timeout=60) as response:
        result = json.load(response)

    candidates = result.get("candidates", [])
    if not candidates:
        return ""
    # 첫 번째 응답 후보의 텍스트 중 모델 내부 사고로 표시된 부분은 제외한다.
    parts = candidates[0].get("content", {}).get("parts", [])
    return "".join(part.get("text", "") for part in parts if not part.get("thought")).strip()



def app(environ, start_response):
    from http import HTTPStatus
    origin = environ.get("HTTP_ORIGIN", "")
    method = environ["REQUEST_METHOD"]
    path = environ["PATH_INFO"]
    headers = [("Content-Type", "application/json; charset=utf-8"), ("Vary", "Origin"), ("Cache-Control", "no-store")]
    if origin == PAGES:
        headers.extend([("Access-Control-Allow-Origin", PAGES), ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"), ("Access-Control-Allow-Headers", "Content-Type")])

    def respond(status, **fields):
        body = json.dumps(fields, ensure_ascii=False).encode() if fields else b""
        start_response(f"{status} {HTTPStatus(status).phrase}", headers + [("Content-Length", str(len(body)))])
        return [body]

    if origin and origin != PAGES:
        return respond(403, error="허용되지 않은 웹 주소입니다.")
    if path not in ("/api/status", "/api/chat"):
        return respond(404, error="경로를 확인해 주세요.")
    if method == "OPTIONS":
        return respond(204)
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if path == "/api/status" and method == "GET":
        return respond(200, configured=bool(key))
    if method != "POST" or path != "/api/chat":
        return respond(405, error="지원하지 않는 요청입니다.")
    if origin != PAGES:
        return respond(403, error="발표 사이트에서 질문을 보내 주세요.")
    if not key:
        return respond(503, code="key", error="서버의 Gemini 키 설정을 기다리고 있습니다.")
    if environ.get("CONTENT_TYPE", "").partition(";")[0] != "application/json":
        return respond(415, error="JSON 형식으로 보내 주세요.")
    try:
        length = int(environ.get("CONTENT_LENGTH") or 0)
        if not 0 < length <= 64 * 1024:
            return respond(413, error="대화가 너무 깁니다. 기록을 저장하고 새 대화를 시작해 주세요.")
        contents = prepare_contents(json.loads(environ["wsgi.input"].read(length)))
    except (UnicodeError, ValueError, RecursionError):
        return respond(400, error="대화 내용을 확인해 주세요.")
    # 방문자 모두가 한 키를 공유하므로 인스턴스 전체 호출량을 제한한다.
    with lock:
        now = time.monotonic()
        while recent and recent[0] <= now - 86400:
            recent.popleft()
        if len(recent) >= 100 or sum(t > now - 60 for t in recent) >= 6:
            return respond(429, code="quota", error="발표 서버의 사용 한도에 도달했습니다. 기록은 계속 저장할 수 있어요.")
        recent.append(now)
    try:
        reply = generate_reply(key, contents)
        if reply:
            return respond(200, reply=reply)
        return respond(502, error="Gemini가 빈 답변을 보냈습니다.")
    except HTTPError as exc:
        status, code, message = gemini_error(exc)
        return respond(status, code=code, error=message)
    except (URLError, TimeoutError, ValueError, OSError):
        return respond(502, error="Gemini에 연결하지 못했습니다.")
