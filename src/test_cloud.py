import unittest
from unittest.mock import patch, Mock

import requests

from src.cloud import CloudInference, CloudInferenceError


class CloudTests(unittest.TestCase):
    def setUp(self):
        self.cloud = CloudInference()
        self.cloud.enabled = True
        self.cloud.api_key = "test-key"
        self.cloud.model = "test-model"

    def test_cloud_disabled(self):
        self.cloud.enabled = False

        with self.assertRaises(CloudInferenceError):
            self.cloud.predict("Good product")

    def test_missing_credentials(self):
        self.cloud.api_key = ""

        self.assertFalse(self.cloud.available)

    @patch("src.cloud.requests.post")
    def test_successful_prediction(self, mock_post):
        response = Mock()

        response.json.return_value = {
            "choices": [{"message": {"content": "POSITIVE"}}],
            "usage": {"total_tokens": 25},
        }

        mock_post.return_value = response

        result = self.cloud.predict("Good product")

        self.assertEqual(result["prediction"], "POSITIVE")
        self.assertEqual(result["execution_target"], "cloud")
        self.assertIsNone(result["confidence"])
        mock_post.assert_called_once()

    @patch("src.cloud.requests.post")
    def test_invalid_label(self, mock_post):
        response = Mock()

        response.json.return_value = {"choices": [{"message": {"content": "NEUTRAL"}}]}

        mock_post.return_value = response

        with self.assertRaises(CloudInferenceError):
            self.cloud.predict("Average product")

    @patch("src.cloud.requests.post")
    def test_timeout(self, mock_post):
        mock_post.side_effect = requests.Timeout()

        with self.assertRaises(CloudInferenceError):
            self.cloud.predict("Good product")

    @patch("src.cloud.requests.post")
    def test_connection_failure(self, mock_post):
        mock_post.side_effect = requests.ConnectionError()

        with self.assertRaises(CloudInferenceError):
            self.cloud.predict("Good product")

    @patch("src.cloud.requests.post")
    def test_malformed_response(self, mock_post):
        response = Mock()
        response.json.return_value = {}

        mock_post.return_value = response

        with self.assertRaises(CloudInferenceError):
            self.cloud.predict("Good product")

    @patch("src.cloud.requests.post")
    def test_http_error(self, mock_post):
        response = Mock()
        response.status_code = 429

        response.raise_for_status.side_effect = requests.HTTPError(response=response)

        mock_post.return_value = response

        with self.assertRaises(CloudInferenceError):
            self.cloud.predict("Good product")


if __name__ == "__main__":
    unittest.main()
