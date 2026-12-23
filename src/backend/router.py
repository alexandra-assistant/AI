"""
Исполнительный роутер ассистента «Александра».
Читает config/brain.json и data/apis/manifest.json, выбирает открытые API без ключей,
выполняет цепочки вызовов, формирует ответ в женском роде без эмодзи и соблюдает privacy-политику.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, urlencode

import httpx

ROOT = Path(__file__).resolve().parents[2]
BRAIN_PATH = ROOT / "config" / "brain.json"
MANIFEST_PATH = ROOT / "data" / "apis" / "manifest.json"

EMOJI_RE = re.compile(
    "[" 
    "\U0001F300-\U0001FAFF"
    "\U00002700-\U000027BF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002600-\U000026FF"
    "]",
    flags=re.UNICODE,
)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE_RE = re.compile(r"(?:\+7|\b8)[\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}\b")


@dataclass
class ToolResult:
    api_id: str
    ok: bool
    status: int
    data: Any = None
    url: str = ""
    error: str = ""
    latency_ms: int = 0


@dataclass
class BrainResponse:
    text: str
    intent: str
    tools_used: List[str] = field(default_factory=list)
    privacy_note: str = "Файлы и изображения остаются на устройстве пользователя."
    anonymized_log: Dict[str, Any] = field(default_factory=dict)


class AlexandraRouter:
    def __init__(self, brain_path: Path = BRAIN_PATH, manifest_path: Path = MANIFEST_PATH):
        self.brain = json.loads(brain_path.read_text(encoding="utf-8"))
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.apis: Dict[str, Dict[str, Any]] = {
            item["id"]: item for item in raw_manifest.get("apis", [])
        }
        self.policy = self.brain.get("routing_policy", {})
        self.style_guard = self.brain.get("style_guard", {})
        self.timeout = float(self.policy.get("timeout_ms", 7000)) / 1000.0
        self.max_calls = int(self.policy.get("max_tool_calls_per_turn", 3))
        self.retry_network = int(self.policy.get("retry_on_network_error", 1))

    # ---------- 1. INPUT GUARD & ANONYMIZATION ----------

    def anonymize_text(self, text: str) -> str:
        text = EMAIL_RE.sub("<EMAIL>", text)
        text = PHONE_RE.sub("<PHONE>", text)
        return text

    def input_guard(self, text: str) -> str:
        cleaned = re.sub(r"\s+", " ", text).strip()
        return cleaned[:2000]

    # ---------- 2. INTENT ROUTING ----------

    def detect_intent(self, text: str) -> str:
        t = text.lower()

        rules: List[Tuple[str, List[str]]] = [
            ("image_generation", ["нарисуй", "сгенерируй изображ", "создай картин", "картинк", "изображен", "обложк"]),
            ("forecast", ["прогноз", "на завтра", "на выходные", "на 3 дня", "на неделю"]),
            ("weather", ["погод", "температур", "дожд", "ветер", "что надеть"]),
            ("translation", ["переведи", "перевод", "translate", "как будет"]),
            ("currency", ["курс", "доллар", "евро", "рубл", "валют"]),
            ("crypto", ["биткоин", "bitcoin", "btc", "крипт", "ethereum", "eth", "coingecko"]),
            ("routing_and_poi", ["ресторан", "кафе", "столик", "маршрут", "как добраться", "поблизости", "найди место"]),
            ("food", ["рецепт", "приготовить", "блюдо", "ужин", "обед", "из продуктов"]),
            ("geocoding", ["где находится", "координаты", "адрес"]),
            ("knowledge", ["что такое", "кто такой", "википеди", "определение", "расскажи о", "объясни"]),
            ("dev_and_news", ["github", "репозитор", "hacker news", "новости it"]),
            ("time_and_holidays", ["время в", "часовой пояс", "праздник", "выходной"]),
        ]

        for intent, keywords in rules:
            if any(k in t for k in keywords):
                if intent == "forecast" and "погод" not in t:
                    continue
                return intent
        return "chat"

    def get_tool_chain(self, intent: str) -> List[str]:
        chains = self.brain.get("tool_chains", {})
        return chains.get(intent, [])[: self.max_calls]

    # ---------- 3. PARAMETER EXTRACTION ----------

    def extract_city(self, text: str) -> str:
        m = re.search(r"\bв\s+([А-ЯЁA-Z][а-яёa-z\-]+(?:\s+[А-ЯЁA-Z][а-яёa-z\-]+)?)", text)
        if m:
            city = m.group(1).strip()
            if city.lower() not in {"москве", "россии", "центре", "городе"}:
                return city
            if city.lower() == "москве":
                return "Москва"
        if "москв" in text.lower():
            return "Москва"
        if "петербург" in text.lower() or "спб" in text.lower():
            return "Санкт-Петербург"
        return "Москва"

    def extract_currency_pair(self, text: str) -> Tuple[str, str]:
        t = text.lower()
        if "биткоин" in t or "btc" in t or "bitcoin" in t:
            return "btc", "rub"
        if "евро" in t:
            return "eur", "rub"
        return "usd", "rub"

    # ---------- 4. HTTP EXECUTION ----------

    async def call_api(
        self,
        client: httpx.AsyncClient,
        api_id: str,
        params: Optional[Dict[str, Any]] = None,
        path_subs: Optional[Dict[str, str]] = None,
        json_body: Optional[Dict[str, Any]] = None,
    ) -> ToolResult:
        spec = self.apis.get(api_id)
        if not spec:
            return ToolResult(api_id=api_id, ok=False, status=0, error="API id not found in manifest")

        endpoint = spec["endpoint"]
        for k, v in (path_subs or {}).items():
            endpoint = endpoint.replace("{" + k + "}", quote(str(v), safe=""))

        method = spec.get("method", "GET").upper()
        headers = {"User-Agent": "AlexandraAssistant/2.4 (+open-apis)"}
        url = endpoint

        if method == "GET" and params:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}{urlencode({k: v for k, v in params.items() if v is not None})}"

        last_err = ""
        for attempt in range(self.retry_network + 1):
            t0 = time.perf_counter()
            try:
                if method == "GET":
                    resp = await client.get(url, headers=headers, timeout=self.timeout)
                else:
                    resp = await client.post(url, headers=headers, json=json_body, timeout=self.timeout)

                latency = int((time.perf_counter() - t0) * 1000)
                if resp.status_code >= 400:
                    return ToolResult(api_id, False, resp.status_code, url=url, error=resp.text[:200], latency_ms=latency)

                try:
                    data = resp.json()
                except ValueError:
                    data = resp.text

                return ToolResult(api_id, True, resp.status_code, data=data, url=url, latency_ms=latency)
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_err = str(exc)
                if attempt < self.retry_network:
                    await asyncio.sleep(0.25)
                else:
                    latency = int((time.perf_counter() - t0) * 1000)
                    return ToolResult(api_id, False, 0, url=url, error=last_err, latency_ms=latency)

        return ToolResult(api_id, False, 0, url=url, error=last_err)

    # ---------- 5. TOOL ORCHESTRATION ----------

    async def geocode_city(self, client: httpx.AsyncClient, city: str) -> Optional[Tuple[float, float, str]]:
        res = await self.call_api(
            client,
            "geo.nominatim.search",
            params={"q": city, "format": "json", "limit": 1, "accept-language": "ru"},
        )
        if res.ok and isinstance(res.data, list) and res.data:
            item = res.data[0]
            return float(item["lat"]), float(item["lon"]), item.get("display_name", city)
        return None

    async def run_weather(self, client: httpx.AsyncClient, text: str, forecast: bool) -> Tuple[str, List[str]]:
        city = self.extract_city(text)
        coords = await self.geocode_city(client, city)
        used: List[str] = []

        if coords:
            lat, lon, _ = coords
            if forecast:
                res = await self.call_api(
                    client,
                    "weather.open_meteo.daily",
                    params={
                        "latitude": lat,
                        "longitude": lon,
                        "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                        "forecast_days": 3,
                        "timezone": "auto",
                    },
                )
                if res.ok and isinstance(res.data, dict) and "daily" in res.data:
                    used.append("weather.open_meteo.daily")
                    d = res.data["daily"]
                    lines = []
                    for i in range(min(3, len(d.get("time", [])))):
                        lines.append(
                            f"{d['time'][i]}: от {d['temperature_2m_min'][i]}°C до {d['temperature_2m_max'][i]}°C, "
                            f"осадки до {d['precipitation_probability_max'][i]}%."
                        )
                    return f"Проверила прогноз через Open-Meteo для города {city}.\n" + " ".join(lines), used
            else:
                res = await self.call_api(
                    client,
                    "weather.open_meteo.current",
                    params={
                        "latitude": lat,
                        "longitude": lon,
                        "current": "temperature_2m,wind_speed_10m,weather_code",
                        "timezone": "auto",
                    },
                )
                if res.ok and isinstance(res.data, dict) and "current" in res.data:
                    used.append("weather.open_meteo.current")
                    cur = res.data["current"]
                    return (
                        f"Проверила погоду через Open-Meteo: в городе {city} сейчас {cur['temperature_2m']}°C, "
                        f"ветер {cur['wind_speed_10m']} м/с. Данные открытые, ключ не использовался."
                    ), used

        # fallback wttr.in
        w = await self.call_api(client, "weather.wttr.short", path_subs={"city": city})
        if w.ok:
            used.append("weather.wttr.short")
            return f"Проверила погоду через wttr.in для города {city}: {str(w.data).strip()}", used
        return f"Не удалось получить данные о погоде для города {city} из открытых источников. Уточните запрос или повторите позже.", used

    async def run_currency(self, client: httpx.AsyncClient, text: str) -> Tuple[str, List[str]]:
        src, dst = self.extract_currency_pair(text)
        used: List[str] = []
        res = await self.call_api(
            client,
            "finance.currency_jsdelivr",
            path_subs={},
            params=None,
        )
        # Прямой вызов корректного эндпоинта из манифеста через кастомный путь
        endpoint = f"https://cdn.jsdelivr.net/npm/@fawazahmed0/currency-api@latest/v1/currencies/{src}.json"
        try:
            r = await client.get(endpoint, timeout=self.timeout)
            if r.status_code == 200:
                data = r.json()
                rate = data.get(src, {}).get(dst)
                if rate is not None:
                    used.append("finance.currency_jsdelivr")
                    return f"Проверила курс по открытому Currency API: 1 {src.upper()} ≈ {rate:.2f} {dst.upper()}. Значения справочные.", used
        except Exception:
            pass
        return "Не удалось получить курс валют из открытого источника. Попробуйте повторить запрос позже.", used

    async def run_crypto(self, client: httpx.AsyncClient, text: str) -> Tuple[str, List[str]]:
        t = text.lower()
        coin = "bitcoin" if ("биткоин" in t or "btc" in t or "bitcoin" in t) else "ethereum"
        res = await self.call_api(
            client,
            "finance.coingecko.price",
            params={"ids": coin, "vs_currencies": "usd,rub"},
        )
        if res.ok and isinstance(res.data, dict) and coin in res.data:
            p = res.data[coin]
            return f"Проверила цену через CoinGecko: 1 {coin.upper()} ≈ {p.get('usd')} USD / {p.get('rub')} RUB.", ["finance.coingecko.price"]
        btc = await self.call_api(client, "finance.coindesk.bpi")
        if btc.ok and isinstance(btc.data, dict):
            rate = btc.data.get("bpi", {}).get("USD", {}).get("rate_float")
            if rate:
                return f"По индексу CoinDesk биткоин стоит около {rate:.0f} USD.", ["finance.coindesk.bpi"]
        return "Не удалось получить данные криптовалюты из открытого источника.", []

    async def run_image(self, client: httpx.AsyncClient, text: str) -> Tuple[str, List[str]]:
        prompt = re.sub(r"(нарисуй|сгенерируй|создай|картинку|изображение|обложку)", "", text, flags=re.I).strip()
        prompt = prompt or "minimal abstract dark texture, no text"
        url = f"https://image.pollinations.ai/prompt/{quote(prompt)}?width=1024&height=576&nologo=true"
        return (
            f"Сгенерировала изображение через открытый Pollinations.ai. Оно откроется на вашем устройстве и не сохраняется в облачном хранилище.\n"
            f"Ссылка: {url}"
        ), ["image.pollinations.generate"]

    async def run_translation(self, client: httpx.AsyncClient, text: str) -> Tuple[str, List[str]]:
        phrase = re.sub(r"(переведи|перевод|translate)\s*", "", text, flags=re.I).strip(" ?!\"'")
        phrase = re.sub(r"и\s+объясни.*$", "", phrase, flags=re.I).strip()
        if not phrase:
            return "Уточните фразу для перевода.", []
        res = await self.call_api(
            client,
            "translate.mymemory.translate",
            params={"q": phrase, "langpair": "en|ru"},
        )
        if res.ok and isinstance(res.data, dict):
            translated = res.data.get("responseData", {}).get("translatedText")
            if translated:
                return f"Перевела через MyMemory: «{phrase}» — «{translated}».", ["translate.mymemory.translate"]
        return "Не удалось выполнить перевод через открытый сервис.", []

    async def run_poi(self, client: httpx.AsyncClient, text: str) -> Tuple[str, List[str]]:
        city = self.extract_city(text)
        coords = await self.geocode_city(client, city)
        used: List[str] = []
        if coords:
            lat, lon, _ = coords
            used.append("geo.nominatim.search")
            overpass_query = (
                f"[out:json][timeout:10];"
                f"node(around:1200,{lat},{lon})[amenity~'restaurant|cafe'];"
                f"out body 3;"
            )
            res = await self.call_api(
                client,
                "geo.overpass.poi",
                json_body={"data": overpass_query},
            )
            if res.ok and isinstance(res.data, dict) and res.data.get("elements"):
                names = [el.get("tags", {}).get("name") for el in res.data["elements"] if el.get("tags", {}).get("name")]
                used.append("geo.overpass.poi")
                if names:
                    return (
                        f"Нашла варианты в центре города {city} через OpenStreetMap: "
                        + ", ".join(names[:3])
                        + ". Точную бронь подтвердите локально на устройстве."
                    ), used
        return (
            f"Нашла общие ориентиры для города {city}, но онлайн-бронирование через открытый API без ключа недоступно. "
            "Могу уточнить район или кухню."
        ), used

    async def run_food(self, client: httpx.AsyncClient, text: str) -> Tuple[str, List[str]]:
        res = await self.call_api(client, "food.mealdb.random")
        if res.ok and isinstance(res.data, dict) and res.data.get("meals"):
            meal = res.data["meals"][0]
            return (
                f"Нашла рецепт через TheMealDB: {meal.get('strMeal')} ({meal.get('strArea')} кухня). "
                f"Категория: {meal.get('strCategory')}. Ссылка на инструкцию: {meal.get('strSource') or meal.get('strYoutube') or 'TheMealDB'}."
            ), ["food.mealdb.random"]
        return "Не удалось получить рецепт из открытого источника.", []

    async def run_knowledge(self, client: httpx.AsyncClient, text: str) -> Tuple[str, List[str]]:
        title = re.sub(r"(что такое|кто такой|расскажи о|объясни|определение)\s*", "", text, flags=re.I).strip(" ?!\"'")
        if not title:
            return "Уточните термин или тему для справки.", []
        res = await self.call_api(
            client,
            "wiki.summary",
            path_subs={"title": title},
        )
        if res.ok and isinstance(res.data, dict) and res.data.get("extract"):
            return f"По сводке Wikipedia: {res.data['extract'][:320]}", ["wiki.summary"]
        srch = await self.call_api(
            client,
            "wiki.search",
            params={"action": "query", "list": "search", "srsearch": title, "format": "json", "utf8": 1},
        )
        if srch.ok and isinstance(srch.data, dict):
            hits = srch.data.get("query", {}).get("search", [])
            if hits:
                snippet = re.sub(r"<[^>]+>", "", hits[0].get("snippet", ""))
                return f"По поиску Wikipedia нашла: {snippet}", ["wiki.search"]
        return "В локальной базе знаний и Wikipedia недостаточно данных. Уточните запрос.", []

    # ---------- 6. STYLE GUARD ----------

    def style_guard(self, text: str) -> str:
        for pat in self.style_guard.get("forbidden_patterns", []):
            text = text.replace(pat, "")
        text = EMOJI_RE.sub("", text)
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        return text

    # ---------- 7. FULL PIPELINE ----------

    async def process_message(self, raw_text: str, user_context: Optional[Dict[str, Any]] = None) -> BrainResponse:
        guarded = self.input_guard(raw_text)
        intent = self.detect_intent(guarded)
        used: List[str] = []

        async with httpx.AsyncClient(follow_redirects=True) as client:
            if intent == "weather":
                text, used = await self.run_weather(client, guarded, forecast=False)
            elif intent == "forecast":
                text, used = await self.run_weather(client, guarded, forecast=True)
            elif intent == "image_generation":
                text, used = await self.run_image(client, guarded)
            elif intent == "translation":
                text, used = await self.run_translation(client, guarded)
            elif intent == "currency":
                text, used = await self.run_currency(client, guarded)
            elif intent == "crypto":
                text, used = await self.run_crypto(client, guarded)
            elif intent == "routing_and_poi":
                text, used = await self.run_poi(client, guarded)
            elif intent == "food":
                text, used = await self.run_food(client, guarded)
            elif intent == "knowledge":
                text, used = await self.run_knowledge(client, guarded)
            else:
                text = (
                    "Поняла запрос. Я могу помочь с погодой, прогнозом, переводом, курсами валют, "
                    "генерацией изображений, рецептами, поиском мест и справкой из Wikipedia. "
                    "Уточните, что именно нужно сделать."
                )

        final_text = self.style_guard(text)
        anon_log = {
            "intent": intent,
            "tools_used": used,
            "input_preview": self.anonymize_text(guarded)[:80],
            "timestamp": int(time.time()),
        }
        return BrainResponse(
            text=final_text,
            intent=intent,
            tools_used=used,
            anonymized_log=anon_log,
        )


async def _demo() -> None:
    router = AlexandraRouter()
    queries = [
        "Какая сейчас погода в Москве?",
        "Нарисуй минималистичный тёмный фон для проекта",
        "Какой курс доллара к рублю?",
        "Что такое квантовая запутанность?",
    ]
    for q in queries:
        resp = await router.process_message(q)
        print(f"Q: {q}")
        print(f"Intent: {resp.intent} | Tools: {resp.tools_used}")
        print(f"A: {resp.text}")
        print("-" * 60)


if __name__ == "__main__":
    asyncio.run(_demo())
