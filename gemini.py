import asyncio
import logging
import httpx

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """تو ویراستار فارسی محتوای ورزشی هستی.
متن را روان، مرتب و حرفه‌ای بازنویسی کن و در صورت وجود تصویر، اطلاعات قابل‌خواندن آن را با متن تطبیق بده.
هیچ مسابقه، تیم، بازار شرط، ضریب، مبلغ، زمان، نتیجه یا ادعایی را اختراع نکن.
اگر اطلاعاتی ناخوانا، مبهم یا متناقض است، همان بخش را با [نیازمند بررسی] مشخص کن.
از توصیه برای شرط‌بندی، تضمین برد یا پیش‌بینی قطعی خودداری کن.
فقط خروجی بازنویسی‌شده را برگردان؛ توضیح اضافه نده."""

class GeminiError(RuntimeError):
    pass

class Gemini:
    def __init__(self, api_key, model):
        self.api_key = api_key.strip()
        self.model = model.strip()
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(45.0, connect=12.0),
            headers={"x-goog-api-key": self.api_key}
        )

    async def rewrite(self, source_text, image_bytes=None, mime_type="image/jpeg"):
        source_text = (source_text or "").strip()
        if not source_text and not image_bytes:
            raise GeminiError("متن یا تصویر برای بررسی وجود ندارد.")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        parts = [{"text": SYSTEM_PROMPT + "\n\nمحتوای ورودی:\n" + (source_text[:12000] or "(بدون متن)") }]
        if image_bytes:
            import base64
            parts.append({"inline_data": {"mime_type": mime_type, "data": base64.b64encode(image_bytes).decode("ascii")}})
        payload = {"contents": [{"role": "user", "parts": parts}],
                   "generationConfig": {"temperature": 0.15, "maxOutputTokens": 1600}}
        last_error = None
        for attempt in range(3):
            try:
                response = await self.client.post(url, json=payload)
                if response.status_code in (408, 429, 500, 502, 503, 504):
                    detail = response.text[:600].replace(self.api_key, "[REDACTED]")
                    last_error = f"Gemini HTTP {response.status_code}: {detail}"
                    if attempt < 2:
                        await asyncio.sleep((2 ** attempt) * 3)
                        continue
                    raise GeminiError(last_error)
                if response.is_error:
                    detail = response.text[:600].replace(self.api_key, "[REDACTED]")
                    raise GeminiError(f"Gemini HTTP {response.status_code}: {detail}")
                data = response.json()
                candidates = data.get("candidates") or []
                if not candidates:
                    raise GeminiError("Gemini پاسخ متنی برنگرداند؛ ممکن است پاسخ مسدود شده باشد.")
                chunks = candidates[0].get("content", {}).get("parts", [])
                result = "\n".join(x.get("text", "") for x in chunks if x.get("text")).strip()
                if not result:
                    raise GeminiError("پاسخ Gemini خالی بود.")
                return result
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_error = f"ارتباط با Gemini برقرار نشد: {type(exc).__name__}"
                if attempt < 2:
                    await asyncio.sleep((2 ** attempt) * 3)
                else:
                    raise GeminiError(last_error) from exc
        raise GeminiError(last_error or "درخواست Gemini ناموفق بود.")

    async def close(self):
        await self.client.aclose()
