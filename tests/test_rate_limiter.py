"""
Tests: Rate Limiter (core/rate_limiter.py)
"""

import time
import unittest


class TestRateLimiterInit(unittest.TestCase):
    def setUp(self):
        from core.rate_limiter import RateLimiter
        self.limiter = RateLimiter()

    def test_initial_stats(self):
        stats = self.limiter.get_stats()
        self.assertIn("active_buckets", stats)
        self.assertIn("limits", stats)
        self.assertEqual(stats["active_buckets"], 0)

    def test_allow_first_request(self):
        result = self.limiter.check("test_ip", "api")
        self.assertTrue(result)

    def test_allow_within_limit(self):
        for _ in range(10):
            result = self.limiter.check("burst_test", "api")
            self.assertTrue(result)

    def test_get_remaining(self):
        self.limiter.check("remaining_test", "api")
        remaining, _ = self.limiter.get_remaining("remaining_test", "api")
        self.assertGreaterEqual(remaining, 0)

    def test_different_routes_have_different_limits(self):
        chat_remaining_before = self.limiter.get_remaining("route_test", "chat")
        api_remaining_before = self.limiter.get_remaining("route_test", "api")
        for _ in range(15):
            self.limiter.check("route_test", "chat")
            self.limiter.check("route_test", "api")
        chat_remaining, _ = self.limiter.get_remaining("route_test", "chat")
        api_remaining, _ = self.limiter.get_remaining("route_test", "api")
        self.assertNotEqual(chat_remaining, api_remaining)


if __name__ == "__main__":
    unittest.main()
