"""
zoro/alerts.py — Telegram and email alert senders

Both functions fail loudly (print warning) instead of silently.
"""
from __future__ import annotations

import smtplib
from html import escape
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import requests

from .config import config


def send_telegram(message: str) -> bool:
    """
    Send *message* to the configured Telegram chat.
    Returns True on success, False on failure.
    """
    token   = config.TELEGRAM_TOKEN
    chat_id = config.TELEGRAM_CHAT_ID

    if not token or not chat_id:
        print("[WARN] alerts.send_telegram: TELEGRAM_TOKEN or TELEGRAM_CHAT_ID not set in .env")
        return False

    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": message, "parse_mode": "HTML"},
            timeout=10,
            allow_redirects=False,
        )
        if not 200 <= resp.status_code < 300:
            print(f"[WARN] alerts.send_telegram: HTTP {resp.status_code}")
            return False
        payload = resp.json()
        if not isinstance(payload, dict) or payload.get("ok") is not True:
            print("[WARN] alerts.send_telegram: Telegram did not accept the message")
            return False
        return True
    except (requests.RequestException, ValueError) as e:
        print(f"[WARN] alerts.send_telegram: request failed ({type(e).__name__})")
        return False


def send_email(subject: str, body: str) -> bool:
    """Use the configured transport; never fall back after an ambiguous send."""
    if config.EMAIL_PROVIDER == "resend":
        return _send_resend(subject, body)
    if config.EMAIL_PROVIDER == "smtp":
        return _send_smtp(subject, body)
    print("[WARN] alerts.send_email: invalid email provider")
    return False


def _send_resend(subject: str, body: str) -> bool:
    """Send email over HTTPS, using the existing Gmail address as recipient."""
    if not (config.RESEND_API_KEY and config.GMAIL_ADDRESS and config.EMAIL_FROM):
        print("[WARN] alerts.send_email: Resend key, sender or recipient is missing")
        return False
    try:
        resp = requests.post(
            "https://api.resend.com/emails",
            headers={"Authorization": f"Bearer {config.RESEND_API_KEY}"},
            json={"from": config.EMAIL_FROM, "to": [config.GMAIL_ADDRESS],
                  "subject": subject, "text": body},
            timeout=10, allow_redirects=False,
        )
        if not 200 <= resp.status_code < 300:
            print(f"[WARN] alerts.send_email: Resend HTTP {resp.status_code}")
            return False
        result = resp.json()
        if not isinstance(result, dict) or not isinstance(result.get("id"), str) or not result["id"]:
            print("[WARN] alerts.send_email: Resend did not return a message ID")
            return False
        return True
    except (requests.RequestException, ValueError) as e:
        print(f"[WARN] alerts.send_email: Resend request failed ({type(e).__name__})")
        return False


def _send_smtp(subject: str, body: str) -> bool:
    """Preserve Gmail SMTP for local installations where port 465 is allowed."""
    sender   = config.GMAIL_ADDRESS
    password = config.GMAIL_APP_PW
    receiver = sender   # send to self by default

    if not sender or not password:
        print("[WARN] alerts.send_email: GMAIL_ADDRESS or GMAIL_APP_PASSWORD not set in .env")
        return False

    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"]    = sender
        msg["To"]      = receiver
        msg.attach(MIMEText(body, "plain"))

        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=10) as server:
            server.login(sender, password)
            server.sendmail(sender, receiver, msg.as_string())
        return True
    except smtplib.SMTPAuthenticationError:
        print("[WARN] alerts.send_email: authentication failed — check GMAIL_APP_PASSWORD in .env")
        return False
    except Exception as e:
        print(f"[WARN] alerts.send_email: delivery failed ({type(e).__name__})")
        return False


def signal_message(symbol: str, direction: str, price: float,
                   confidence: int, gates: list[str], stop_loss: float) -> str:
    """Format a human-readable signal alert."""
    gate_str = " · ".join(escape(str(gate), quote=False) for gate in gates) if gates else "none"
    emoji    = "🟢" if direction == "LONG" else ("🔴" if direction == "SHORT" else "⏳")
    return (
        f"{emoji} <b>ZORO SIGNAL — {escape(symbol, quote=False)}</b>\n"
        f"Direction  : {direction}\n"
        f"Price      : ${price:,.2f}\n"
        f"Confidence : {confidence}/100\n"
        f"Stop Loss  : ${stop_loss:,.2f}\n"
        f"Gates      : {gate_str}"
    )


def test_delivery(channel: str) -> bool:
    """Owner-invoked delivery diagnostic; no database or trading side effects."""
    if channel not in {"telegram", "email", "both"}:
        print("[WARN] alert test: expected telegram, email, or both")
        return False
    message = "ZORO notification test. This is not a trade or market signal."
    results = []
    if channel in {"telegram", "both"}:
        accepted = send_telegram(message)
        print("[ALERT TEST] Telegram: " + ("accepted" if accepted else "failed"), flush=True)
        results.append(accepted)
    if channel in {"email", "both"}:
        accepted = send_email("ZORO notification test", message)
        print("[ALERT TEST] Email: " + ("accepted" if accepted else "failed"), flush=True)
        results.append(accepted)
    return all(results)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Send a ZORO test notification to configured destinations.")
    parser.add_argument("channel", choices=("telegram", "email", "both"))
    raise SystemExit(0 if test_delivery(parser.parse_args().channel) else 1)
