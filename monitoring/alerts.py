"""Slack alerting with console fallback."""

from __future__ import annotations

from typing import Any

import httpx
import structlog

from config.settings import settings

log = structlog.get_logger()


def send_alert(
    title: str,
    message: str,
    fields: dict[str, Any] | None = None,
    severity: str = "warning",
) -> bool:
    payload = {"title": title, "message": message, "severity": severity, "fields": fields or {}}
    log.info("alert", **payload)

    if not settings.slack_webhook_url:
        return False

    emoji_map = {
        "info": ":information_source:",
        "warning": ":warning:",
        "critical": ":rotating_light:",
    }
    emoji = emoji_map.get(severity, ":bell:")
    blocks = [
        {"type": "header", "text": {"type": "plain_text", "text": f"{emoji} DriftWatch: {title}"}},
        {"type": "section", "text": {"type": "mrkdwn", "text": message}},
    ]
    if fields:
        field_lines = "\n".join(f"*{k}:* `{v}`" for k, v in fields.items())
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": field_lines}})

    try:
        resp = httpx.post(
            settings.slack_webhook_url,
            json={"blocks": blocks},
            timeout=10.0,
        )
        resp.raise_for_status()
        return True
    except Exception as exc:
        log.error("slack_send_failed", error=str(exc))
        return False
