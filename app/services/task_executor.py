import logging
import time
from dataclasses import dataclass, field
from typing import List, Optional
from urllib.parse import quote, urlparse
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FuturesTimeoutError
from config import TASK_EXECUTION_TIMEOUT
from app.services.decision_types import (
    INTENT_OPEN, INTENT_PLAY, INTENT_CAMERA,
    INTENT_OPEN_WEBCAM, INTENT_CLOSE_WEBCAM,
    INTENT_GENERATE_IMAGE, INTENT_CONTENT,
    INTENT_GOOGLE_SEARCH, INTENT_YOUTUBE_SEARCH, INTENT_CHAT,
    INTENT_SYSTEM_STATS, INTENT_SYSTEM_CONTROL,
    INTENT_SEND_WHATSAPP, INTENT_SEND_EMAIL,
)
from app.services.system_service import SystemService

logger = logging.getLogger("J.A.R.V.I.S")

@dataclass
class TaskResponse:
    text: str = ""
    wopens: List[str] = field(default_factory=list)
    plays: List[str] = field(default_factory=list)
    images: List[str] = field(default_factory=list)
    contents: List[str] = field(default_factory=list)
    googlesearches: List[str] = field(default_factory=list)
    youtubesearches: List[str] = field(default_factory=list)
    cam: Optional[dict] = None
    system_stats: Optional[dict] = None
    system_control: Optional[dict] = None

class TaskExecutor:

    def __init__(self, groq_service=None):
        self.groq_service = groq_service
        self.system_service = SystemService()
        logger.info("[TASK] TaskExecutor initialized (Pollinations.ai for images, SystemService for diagnostics)")

    def execute(
        self,
        intents: List[tuple],
        chat_history: Optional[List[tuple]] = None,
    ) -> TaskResponse:
        
        response = TaskResponse()

        tasks = []

        for intent_type, payload in intents:

            if intent_type == INTENT_OPEN:
                tasks.append(("wopen", self._do_open, payload))

            elif intent_type == INTENT_PLAY:
                tasks.append(("play", self._do_play, payload))

            elif intent_type == INTENT_GENERATE_IMAGE:
                tasks.append(("image", self._do_generate_image, payload))

            elif intent_type == INTENT_CONTENT:
                tasks.append(("content", lambda p: self._do_content(p, chat_history), payload))

            elif intent_type == INTENT_GOOGLE_SEARCH:
                tasks.append(("google", self._do_google_search, payload))

            elif intent_type == INTENT_YOUTUBE_SEARCH:
                tasks.append(("youtube", self._do_youtube_search, payload))

            elif intent_type == INTENT_OPEN_WEBCAM:
                response.cam = {"action": "open"}
                response.text = "Opening the webcam for you."

            elif intent_type == INTENT_CLOSE_WEBCAM:
                response.cam = {"action": "close"}
                response.text = "Webcam closed."

            elif intent_type == INTENT_CAMERA:
                response.cam = {"action": "open"}
                response.text = "Opening your webcam. Once it's on, send your message again and I'll describe what I see."
            
            elif intent_type == INTENT_SYSTEM_STATS:
                stats = self.system_service.get_metrics()
                response.system_stats = stats
                if "error" in stats:
                    response.text = f"I encountered an error trying to gather system stats: {stats['error']}"
                else:
                    sys_name = stats["system"]["os"]
                    cpu = stats["cpu_percent"]
                    mem_pct = stats["memory"]["percent"]
                    used_mem = stats["memory"]["used_gb"]
                    total_mem = stats["memory"]["total_gb"]
                    disk_pct = stats["disk"]["percent"]
                    text_parts = [
                        f"Here is your local system diagnostic report ({sys_name}):",
                        f"- CPU Usage: {cpu}%",
                        f"- Memory: {mem_pct}% ({used_mem} GB / {total_mem} GB in use)",
                        f"- Disk: {disk_pct}% full"
                    ]
                    if stats.get("battery"):
                        bat_pct = stats["battery"]["percent"]
                        plugged = "charging" if stats["battery"]["power_plugged"] else "discharging"
                        text_parts.append(f"- Battery: {bat_pct}% ({plugged})")
                    response.text = "\n".join(text_parts)

            elif intent_type == INTENT_SYSTEM_CONTROL:
                action = payload.get("action", "unknown")
                res = self.system_service.execute_action(action)
                response.system_control = res
                if res.get("success"):
                    response.text = res.get("message", "System command executed.")
                else:
                    response.text = f"Failed to execute system command: {res.get('error')}"

            elif intent_type == INTENT_SEND_WHATSAPP:
                tasks.append(("wopen", self._do_send_whatsapp, payload))

            elif intent_type == INTENT_SEND_EMAIL:
                tasks.append(("wopen", self._do_send_email, payload))

            elif intent_type == INTENT_CHAT:
                pass

        if not tasks:

            if not response.text and not response.cam:
                response.text = "I'm not sure what you'd like me to do. Could you clarify?"

            return response

        t0 = time.perf_counter()
        failed_tags = []

        try:

            with ThreadPoolExecutor(max_workers=min(6, len(tasks))) as executor:
                futures = {
                    executor.submit(fn, p): (tag, fn, p)
                    for tag, fn, p in tasks
                }

                for future in as_completed(futures, timeout=TASK_EXECUTION_TIMEOUT):
                    tag, fn, payload = futures[future]

                    try:
                        result = future.result()
                        if tag == "wopen" and result:
                            response.wopens.append(result)

                        elif tag == "play" and result:
                            response.plays.append(result)

                        elif tag == "image" and result:
                            response.images.append(result)

                        elif tag == "content" and result:
                            response.contents.append(result)

                        elif tag == "google" and result:
                            response.googlesearches.append(result)

                        elif tag == "youtube" and result:
                            response.youtubesearches.append(result)

                    except Exception as e:
                        failed_tags.append(tag)
                        err_msg = str(e)[:100]
                        logger.warning("[TASK] Task %s failed: %s", tag, e)
                        
                        if "content_policy" in err_msg.lower() or "safety" in err_msg.lower():
                            if tag == "image":
                                response.text = "I couldn't generate that image — it may violate content guidelines."
                        
                        elif not response.text:
                            if "didn't find that named contact" in err_msg:
                                response.text = "I didn't find that named contact."
                            else:
                                response.text = f"Something went wrong with that task: {err_msg}"

        except FuturesTimeoutError:
            logger.warning("[TASK] Task execution timed out after %ds", TASK_EXECUTION_TIMEOUT)

            if not response.text:
                response.text = "Some tasks took too long. Please try again."

        elapsed = time.perf_counter() - t0
        logger.info("[TASK] Executed %d tasks in %.2fs (failed: %s)", len(tasks), elapsed, failed_tags or "none")

        if not response.text:
            parts = self._build_conversational_response(
                response.wopens, response.plays, response.images,
                response.contents, response.googlesearches, response.youtubesearches,
            )
            response.text = parts if parts else "All done."

        return response

    def _url_to_display_name(self, url: str) -> str:
        if url and url.startswith("app:"):
            return url[4:].title()
        u = (url or "").lower()
        mapping = {
            "facebook.com": "Facebook", "instagram.com": "Instagram", "youtube.com": "YouTube",
            "google.com": "Google", "netflix.com": "Netflix", "twitter.com": "Twitter",
            "x.com": "X", "gmail.com": "Gmail", "whatsapp.com": "WhatsApp",
            "linkedin.com": "LinkedIn", "reddit.com": "Reddit", "discord.com": "Discord",
            "spotify.com": "Spotify", "tiktok.com": "TikTok", "amazon.com": "Amazon",
            "github.com": "GitHub", "wikipedia.org": "Wikipedia", "stackoverflow.com": "Stack Overflow",
            "medium.com": "Medium", "notion.so": "Notion", "figma.com": "Figma",
            "canva.com": "Canva", "zoom.us": "Zoom", "drive.google.com": "Google Drive",
            "graphy.com": "Graphy",
        }

        for key, name in mapping.items():
            if key in u:
                return name

        try:
            parsed = urlparse(url)
            domain = (parsed.netloc or parsed.path or "").replace("www.", "").split(".")[0]
            return domain.title() if domain else "the link"
        
        except Exception:
            return "the link"

    def _build_conversational_response(
        self,
        wopens: List[str],
        plays: List[str],
        images: List[str],
        contents: List[str],
        googlesearches: List[str],
        youtubesearches: List[str],
    ) -> str:
        
        parts = []

        if wopens:
            names = [self._url_to_display_name(u) for u in wopens]

            if len(names) == 1:
                parts.append(f"I've opened {names[0]} for you.")

            else:
                last = names[-1]
                rest = ", ".join(names[:-1])
                parts.append(f"I've opened {rest} and {last} for you.")

        if plays:
            parts.append("I've started playing that for you.")
            
        if images:
            count = len(images)
            parts.append(f"I've generated the image{'s' if count > 1 else ''} for you.")

        if contents:
            parts.append("I've written that for you.")

        if googlesearches or youtubesearches:
            parts.append("I've run the search for you.")

        return " ".join(parts) if parts else "Done."

    def _validate_url(self, url: str) -> Optional[str]:

        if not url or len(url) > 2048:
            return None
        u = url.strip()

        if not u.startswith("http"):
            u = "https://" + u

        try:
            parsed = urlparse(u)
            
            if parsed.scheme not in ("http", "https"):
                logger.warning("[TASK] Rejected non-http URL: %s", u[:50])
                return None
            return u
        
        except Exception:
            return None

    def _do_open(self, payload: dict) -> Optional[str]:
        app_name = payload.get("app_name", "").strip()
        app_display = payload.get("app_display_name", app_name)
        
        if app_name:
            res = self.system_service.open_application(app_name)
            if res.get("success"):
                return f"app:{app_display}"
            else:
                logger.warning("[TASK] Failed to open app %s locally: %s. Falling back to URL.", app_name, res.get("error"))
                # Fallback to URL
                url = f"https://www.{app_name}.com"
                validated = self._validate_url(url)
                if validated:
                    return validated
                return None

        url = payload.get("url", "").strip()

        if not url:
            return None
        return self._validate_url(url)

    def _do_play(self, payload: dict) -> Optional[str]:
        query = (payload.get("query", payload.get("message", "")) or "").strip()[:500]
        
        message_lower = payload.get("message", "").lower()
        if "spotify" in message_lower:
            if not query:
                return "https://open.spotify.com"
            return f"https://open.spotify.com/search/{quote(query, safe='')}"
            
        if not query:
            return "https://www.youtube.com"
        return f"https://www.youtube.com/results?search_query={quote(query, safe='')}"

    def _do_generate_image(self, payload: dict) -> Optional[tuple]:
        """Returns (pollinations_url, image_bytes) or None on failure."""
        prompt = (payload.get("prompt", payload.get("message", "")) or "").strip()

        if len(prompt) < 3:
            logger.warning("[TASK] Image prompt too short (< 3 chars)")
            return None

        prompt = prompt[:4000]
        t0 = time.perf_counter()

        result = self._generate_pollinations(prompt)

        if result:
            logger.info("[TASK] Pollinations image downloaded in %.2fs", time.perf_counter() - t0)
            return result

        logger.warning("[TASK] Image generation failed")
        return None

    def _generate_pollinations(self, prompt: str) -> Optional[tuple]:
        """Download the generated image and return (url, bytes), or None on failure."""
        # pyrefly: ignore [missing-import]
        import httpx
        encoded_prompt = quote(prompt, safe='')
        api_url = (
            f"https://image.pollinations.ai/prompt/{encoded_prompt}"
            f"?model=flux&width=1024&height=1024&nologo=true&private=true&enhance=true&safe=false"
        )
        logger.info("[TASK] Fetching Pollinations image: %s", api_url[:120])
        for attempt in range(3):
            try:
                with httpx.Client(timeout=60, follow_redirects=True) as client:
                    resp = client.get(api_url)
                if resp.status_code == 200 and resp.content:
                    content_type = resp.headers.get("content-type", "")
                    if "image" in content_type or len(resp.content) > 1000:
                        logger.info("[TASK] Pollinations image fetched (%d bytes)", len(resp.content))
                        return (api_url, resp.content)
                logger.warning("[TASK] Pollinations attempt %d: status=%d", attempt + 1, resp.status_code)
            except Exception as e:
                logger.warning("[TASK] Pollinations attempt %d failed: %s", attempt + 1, e)
            time.sleep(2)
        return None

    def _do_content(self, payload: dict, chat_history: Optional[List[tuple]] = None) -> Optional[str]:
        prompt = (payload.get("prompt", payload.get("message", "")) or "").strip()
        
        if not prompt or not self.groq_service:
            return None
        content_question = f"Write the following. Be thorough and well-structured. Return only the requested content, no preamble.\n\n{prompt}"
        
        try:
            out = self.groq_service.get_response(
                question=content_question,
                chat_history=chat_history or [],
                key_start_index=0,
            )
            
            if not out or len(out.strip()) < 10:
                logger.warning("[TASK] Content generation returned empty or very short result")
                return None
            return out
        
        except Exception as e:
            logger.warning("[TASK] Content generation error: %s", e)
        return None

    def _do_google_search(self, payload: dict) -> Optional[str]:
        query = (payload.get("query", payload.get("message", "")) or "").strip()[:500]
        if not query:
            return None
        return f"https://www.google.com/search?q={quote(query, safe='')}"

    def _do_youtube_search(self, payload: dict) -> Optional[str]:
        query = (payload.get("query", payload.get("message", "")) or "").strip()[:500]
        if not query:
            return "https://www.youtube.com"
        return f"https://www.youtube.com/results?search_query={quote(query, safe='')}"

    def _get_contact(self, platform: str, name: str) -> Optional[str]:
        if not name:
            return None
        name_lower = name.strip().lower()
        try:
            from config import BASE_DIR
            import json
            import difflib
            contacts_file = BASE_DIR / "contacts.json"
            if contacts_file.exists():
                with open(contacts_file, "r", encoding="utf-8") as f:
                    contacts = json.load(f)
                if platform in contacts:
                    platform_contacts = contacts[platform]
                    # 1. Exact match
                    if name_lower in platform_contacts:
                        return platform_contacts[name_lower]
                    
                    # 2. Difflib close matches
                    keys = list(platform_contacts.keys())
                    matches = difflib.get_close_matches(name_lower, keys, n=1, cutoff=0.5)
                    if matches:
                        return platform_contacts[matches[0]]
                    
                    # 3. Substring matching as fallback
                    for key, val in platform_contacts.items():
                        if name_lower in key or key in name_lower:
                            return val
                            
        except Exception:
            pass
        return None

    def _do_send_whatsapp(self, payload: dict) -> Optional[str]:
        contact = payload.get("contact", "")
        message = payload.get("message", "")
        
        number = self._get_contact("whatsapp", contact)
        if not number:
            # Check if contact itself might be a raw phone number
            digits_in_contact = ''.join(c for c in contact if c.isdigit())
            if len(digits_in_contact) >= 10:
                number = contact
            else:
                raise ValueError("I didn't find that named contact.")
        
        digits = ''.join(c for c in number if c.isdigit())
        text_param = f"&text={quote(message, safe='')}" if message else ""
        
        return f"whatsapp://send?phone={digits}{text_param}"

    def _do_send_email(self, payload: dict) -> Optional[str]:
        contact = payload.get("contact", "")
        subject = payload.get("subject", "")
        body = payload.get("body", "")
        
        email = self._get_contact("email", contact)
        if not email:
            if "@" in contact and "." in contact:
                email = contact
            else:
                raise ValueError("I didn't find that named contact.")
        
        url = "https://mail.google.com/mail/?view=cm&fs=1"
        if email:
            url += f"&to={quote(email, safe='')}"
        if subject:
            url += f"&su={quote(subject, safe='')}"
        if body:
            url += f"&body={quote(body, safe='')}"
            
        return url
