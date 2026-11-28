import email
import re
from email import policy
from html.parser import HTMLParser
from typing import Dict, Any, List


class EmailHTMLExtractor(HTMLParser):
    """Extract visible HTML text and URL-bearing attributes."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.text_parts = []
        self.urls = []
        self.hidden_depth = 0

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        attributes = dict(attrs)

        if tag in {"script", "style"}:
            self.hidden_depth += 1

        if tag in {"a", "area"}:
            href = attributes.get("href")
            if href:
                self.urls.append(href.strip())

        if tag in {"img", "iframe"}:
            source = attributes.get("src")
            if source:
                self.urls.append(source.strip())

    def handle_endtag(self, tag):
        if tag.lower() in {"script", "style"} and self.hidden_depth:
            self.hidden_depth -= 1

    def handle_data(self, data):
        if not self.hidden_depth and data.strip():
            self.text_parts.append(data.strip())


class EmailParser:

    URL_RE = re.compile(
        r"https?://[^\s<>\"']+|www\.[^\s<>\"']+",
        re.IGNORECASE
    )

    @staticmethod
    def _clean_url(url: str) -> str:
        return (url or "").strip().rstrip(".,);]}>")

    @staticmethod
    def _urls(body: str) -> List[str]:
        matches = EmailParser.URL_RE.findall(body or "")

        return list(dict.fromkeys(
            EmailParser._clean_url(url)
            for url in matches
            if EmailParser._clean_url(url)
        ))

    @staticmethod
    def _extract_html(html: str):
        parser = EmailHTMLExtractor()
        parser.feed(html or "")
        parser.close()

        visible_text = "\n".join(parser.text_parts)

        return visible_text, parser.urls

    @staticmethod
    def parse_eml(eml_content: str) -> Dict[str, Any]:
        try:
            msg = email.message_from_string(
                eml_content,
                policy=policy.default
            )
        except Exception:
            return EmailParser.parse_raw_text(eml_content)

        plain_parts = []
        html_parts = []
        html_urls = []
        attachments = []

        for part in msg.walk():
            if part.is_multipart():
                continue

            filename = part.get_filename()
            disposition = (
                part.get_content_disposition() or ""
            ).lower()

            if filename or disposition == "attachment":
                payload = part.get_payload(decode=True) or b""

                attachments.append({
                    "filename": filename or "unnamed_attachment",
                    "content_type": part.get_content_type(),
                    "size": len(payload),
                })
                continue

            content_type = part.get_content_type()

            if content_type not in {"text/plain", "text/html"}:
                continue

            try:
                content = part.get_content()
            except Exception:
                payload = part.get_payload(decode=True) or b""
                charset = part.get_content_charset() or "utf-8"
                content = payload.decode(
                    charset,
                    errors="replace"
                )

            content = str(content)

            if content_type == "text/plain":
                plain_parts.append(content)

            else:
                visible_text, found_urls = (
                    EmailParser._extract_html(content)
                )

                html_parts.append(visible_text)
                html_urls.extend(found_urls)

        # Prefer plain text to avoid duplicate content from
        # multipart/alternative messages.
        if plain_parts:
            body = "\n".join(plain_parts).strip()
        else:
            body = "\n".join(html_parts).strip()

        body_urls = EmailParser._urls(body)

        all_urls = list(dict.fromkeys(
            body_urls + [
                EmailParser._clean_url(url)
                for url in html_urls
                if EmailParser._clean_url(url)
            ]
        ))

        headers = {
            key: str(value)
            for key, value in msg.items()
        }

        return {
            "sender": str(msg.get("From", "")),
            "reply_to": str(msg.get("Reply-To", "")),
            "to": str(msg.get("To", "")),
            "subject": str(msg.get("Subject", "")),
            "body": body,
            "urls": all_urls,
            "attachments": attachments,
            "headers": headers,
            "is_eml": True,
        }

    @staticmethod
    def parse_raw_text(text: str) -> Dict[str, Any]:
        lines = (text or "").splitlines()

        headers = {}
        body_start = 0
        recognized_headers = {
            "from",
            "to",
            "reply-to",
            "subject",
            "return-path",
            "authentication-results",
            "received-spf",
        }

        for index, line in enumerate(lines[:30]):

            # Blank line marks the end of email headers.
            if not line.strip():
                body_start = index + 1
                break

            if ":" not in line:
                continue

            key, value = line.split(":", 1)
            key = key.strip()

            if key.lower() in recognized_headers:
                headers[key] = value.strip()

            body_start = index + 1

        lower_headers = {
            key.lower(): value
            for key, value in headers.items()
        }

        # If there are no recognizable email headers,
        # treat the entire input as message text.
        body = (
            "\n".join(lines[body_start:]).strip()
            if headers
            else (text or "")
        )

        return {
            "sender": lower_headers.get("from", ""),
            "reply_to": lower_headers.get("reply-to", ""),
            "to": lower_headers.get("to", ""),
            "subject": lower_headers.get("subject", ""),
            "body": body,
            "urls": EmailParser._urls(body),
            "attachments": [],
            "headers": headers,
            "is_eml": bool(headers),
        }
