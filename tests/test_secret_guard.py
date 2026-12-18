from unittest import TestCase

from scripts.check_secrets import forbidden_path, inspect_text


class SecretGuardTests(TestCase):
    def test_forbidden_paths(self):
        for path in ("nested/.env", ".env.local", "keys/service.pem", "data/private.sqlite"):
            self.assertTrue(forbidden_path(path))
        for path in (".env.example", "zoro/config.py", "models/example.keras"):
            self.assertFalse(forbidden_path(path))

    def test_common_credential_shapes(self):
        specimens = [
            ("Telegram bot token", "123456789:" + "A" * 35),
            ("Hugging Face token", "hf_" + "a" * 32),
            ("Resend API key", "re_" + "a" * 32),
            ("GitHub token", "ghp_" + "a" * 36),
            ("Private key", "-----BEGIN " + "PRIVATE KEY-----"),
            ("Gmail app password assignment", "GMAIL_APP_PASSWORD=" + "abcd " * 3 + "abcd"),
            ("Binance key assignment", "BINANCE_TESTNET_SECRET=" + "a" * 64),
        ]
        for rule, value in specimens:
            with self.subTest(rule=rule):
                self.assertIn((rule, 1), inspect_text(value))
                self.assertNotIn(value, str(inspect_text(value)))

    def test_normal_configuration_and_placeholders_are_not_flagged(self):
        self.assertEqual(inspect_text('TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")\n'
                                      "# GMAIL_APP_PASSWORD=\n"
                                      "POSTGRES_PASSWORD: zoro-ci-only\n"), [])
