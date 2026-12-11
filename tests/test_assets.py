from __future__ import annotations

import os
import unittest


class AssetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cls.assets = os.path.join(cls.root, "assets")

    def test_dashboard_background_is_present(self):
        path = os.path.join(self.assets, "ai-trading-bot.jpg")
        self.assertTrue(os.path.isfile(path))
        self.assertGreater(os.path.getsize(path), 50_000)

    def test_logo_is_valid_svg(self):
        path = os.path.join(self.assets, "logo.svg")
        self.assertTrue(os.path.isfile(path))
        with open(path, "r", encoding="utf-8") as handle:
            content = handle.read()
        self.assertIn("<svg", content)
        self.assertIn("viewBox", content)
        self.assertIn("</svg>", content)

    def test_asset_license_note(self):
        path = os.path.join(self.assets, "README.md")
        self.assertTrue(os.path.isfile(path))
        with open(path, "r", encoding="utf-8") as handle:
            content = handle.read()
        self.assertIn("Pexels", content)


if __name__ == "__main__":
    unittest.main()
