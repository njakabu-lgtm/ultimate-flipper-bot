from __future__ import annotations

import unittest

from main import build_parser


class CliTests(unittest.TestCase):
    def test_max_seconds_defaults_to_unlimited(self):
        args = build_parser().parse_args([])
        self.assertEqual(args.max_seconds, 0)

    def test_max_seconds_accepts_a_bounded_stream(self):
        args = build_parser().parse_args(["--max-seconds", "20400"])
        self.assertEqual(args.max_seconds, 20400)


if __name__ == "__main__":
    unittest.main()
