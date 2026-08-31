import unittest

from speech_output import SpeechOutput, clean_for_speech


class SpeechOutputTests(unittest.TestCase):
    def test_clean_for_speech_removes_markdown_and_urls(self):
        cleaned = clean_for_speech("See [the docs](https://example.com) and `code`.")
        self.assertEqual(cleaned, "See the docs and code .")

    def test_disabled_speech_does_not_start_process(self):
        speech = SpeechOutput(enabled=False)
        self.assertFalse(speech.speak("hello"))
        self.assertFalse(speech.status()["playing"])


if __name__ == "__main__":
    unittest.main()
