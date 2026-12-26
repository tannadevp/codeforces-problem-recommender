import unittest
from unittest.mock import patch
import requests

from src import api


@patch("requests.Session.get")
class ApiTests(unittest.TestCase):
    def test_timeout(self, get):
        get.side_effect = requests.Timeout()
        with self.assertRaises(api.ApiError):
            api.user_data("tester")

    def test_missing_handle(self, get):
        get.return_value.status_code = 400
        get.return_value.json.return_value = dict(status="FAILED",comment="handle not found")
        with self.assertRaisesRegex(api.ApiError,"handle not found"):
            api.user_data("tester")

    def test_unrated(self, get):
        get.return_value.json.side_effect = [dict(status="OK",result=[{}]),
                                             dict(status="OK",result=[])]
        self.assertEqual(api.user_data("tester"), (None,[]))
        self.assertEqual(get.call_args.kwargs["params"], {"handle":"tester"})
        self.assertIn("timeout", get.call_args.kwargs)
