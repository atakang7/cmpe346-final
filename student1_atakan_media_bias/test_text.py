"""Characterization tests for the LSTM text encoding (standard library only).
Run: python3 -m unittest test_text"""
import re
import unittest

from text import PAD_ID, UNK_ID, encode_lstm, tokenize


def original_encoding(text, vocab, max_length):
    """The inline encoding previously used in main.py and examples.py."""
    tokens = re.findall(r'\w+', text.lower())[:max_length]
    ids = [vocab.get(t, 1) for t in tokens]
    ids += [0] * (max_length - len(ids))
    return ids


class TextEncodingTest(unittest.TestCase):
    vocab = {"<PAD>": 0, "<UNK>": 1, "the": 2, "senator": 3, "lied": 4}

    def test_tokenize(self):
        self.assertEqual(tokenize("The Senator LIED, again!"), ["the", "senator", "lied", "again"])

    def test_padding_and_unknown_words(self):
        self.assertEqual(encode_lstm("The senator lied again", self.vocab, 6),
                         [2, 3, 4, UNK_ID, PAD_ID, PAD_ID])

    def test_truncation(self):
        self.assertEqual(encode_lstm("the senator lied", self.vocab, 2), [2, 3])

    def test_matches_previous_inline_encoding(self):
        for text in ["", "the the the", "Senator's lie: 100% false", "word " * 200]:
            for max_length in (1, 5, 128):
                self.assertEqual(encode_lstm(text, self.vocab, max_length),
                                 original_encoding(text, self.vocab, max_length))


if __name__ == "__main__":
    unittest.main()
