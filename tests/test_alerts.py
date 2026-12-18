"""Alert transports and private test entry point; no real notifications."""
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import requests

from zoro.alerts import send_email, send_telegram, signal_message, test_delivery, config


def reply(status, payload):
    return SimpleNamespace(status_code=status, json=lambda: payload)


class AlertTransportTests(TestCase):
    def test_resend_uses_https_and_only_configured_recipient(self):
        with (patch.multiple(config, EMAIL_PROVIDER="resend", RESEND_API_KEY="test-key",
                             GMAIL_ADDRESS="private@example.invalid", EMAIL_FROM="ZORO <onboarding@resend.dev>"),
              patch("zoro.alerts.requests.post", return_value=reply(200, {"id": "mock-id"})) as post,
              patch("zoro.alerts.smtplib.SMTP_SSL") as smtp):
            self.assertTrue(send_email("Subject", "Body"))
            smtp.assert_not_called()
            post.assert_called_once_with(
                "https://api.resend.com/emails",
                headers={"Authorization": "Bearer test-key"},
                json={"from": "ZORO <onboarding@resend.dev>", "to": ["private@example.invalid"],
                      "subject": "Subject", "text": "Body"},
                timeout=10, allow_redirects=False)

    def test_resend_failure_redacts_key_and_recipient_and_never_falls_back(self):
        for status, payload in ((403, {"error": "private@example.invalid test-key"}),
                                (302, {"id": "redirected"}), (200, {})):
            out = StringIO()
            with (patch.multiple(config, EMAIL_PROVIDER="resend", RESEND_API_KEY="test-key",
                                 GMAIL_ADDRESS="private@example.invalid", EMAIL_FROM="sender"),
                  patch("zoro.alerts.requests.post", return_value=reply(status, payload)),
                  patch("zoro.alerts.smtplib.SMTP_SSL") as smtp, redirect_stdout(out)):
                self.assertFalse(send_email("Subject", "Body"))
                smtp.assert_not_called()
            self.assertNotIn("test-key", out.getvalue())
            self.assertNotIn("private@example.invalid", out.getvalue())

    def test_resend_missing_key_and_network_error(self):
        with (patch.multiple(config, EMAIL_PROVIDER="resend", RESEND_API_KEY="",
                             GMAIL_ADDRESS="private@example.invalid", EMAIL_FROM="sender"),
              patch("zoro.alerts.requests.post") as post):
            self.assertFalse(send_email("Subject", "Body"))
            post.assert_not_called()
        out = StringIO()
        with (patch.multiple(config, EMAIL_PROVIDER="resend", RESEND_API_KEY="test-key",
                             GMAIL_ADDRESS="private@example.invalid", EMAIL_FROM="sender"),
              patch("zoro.alerts.requests.post", side_effect=requests.ConnectionError("test-key private@example.invalid")),
              redirect_stdout(out)):
            self.assertFalse(send_email("Subject", "Body"))
        self.assertNotIn("test-key", out.getvalue())
        self.assertNotIn("private@example.invalid", out.getvalue())

    def test_local_smtp_is_preserved(self):
        with (patch.multiple(config, EMAIL_PROVIDER="smtp", GMAIL_ADDRESS="private@example.invalid",
                             GMAIL_APP_PW="test-password"),
              patch("zoro.alerts.smtplib.SMTP_SSL") as smtp, patch("zoro.alerts.requests.post") as post):
            self.assertTrue(send_email("Subject", "Body"))
            smtp.assert_called_once_with("smtp.gmail.com", 465, timeout=10)
            smtp.return_value.__enter__.return_value.login.assert_called_once_with("private@example.invalid", "test-password")
            post.assert_not_called()

    def test_telegram_html_is_escaped_and_api_acceptance_checked(self):
        message = signal_message("BTC-USD", "LONG", 100, 75, ["RSI < 25 & trend"], 95)
        self.assertIn("RSI &lt; 25 &amp; trend", message)
        with patch.multiple(config, TELEGRAM_TOKEN="test-token", TELEGRAM_CHAT_ID="test-chat"):
            with patch("zoro.alerts.requests.post", return_value=reply(200, {"ok": False})):
                self.assertFalse(send_telegram(message))
            with patch("zoro.alerts.requests.post", return_value=reply(200, {"ok": True})) as post:
                self.assertTrue(send_telegram(message))
                self.assertIs(post.call_args.kwargs["allow_redirects"], False)

    def test_owner_diagnostic_is_bounded_and_reports_partial_failure(self):
        with (patch("zoro.alerts.send_telegram", return_value=True) as telegram,
              patch("zoro.alerts.send_email", return_value=False) as email):
            self.assertFalse(test_delivery("both"))
            telegram.assert_called_once()
            email.assert_called_once()
            self.assertFalse(test_delivery("invalid"))
            telegram.assert_called_once()
            email.assert_called_once()
