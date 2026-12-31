"""
Word-level text encoding for the LSTM model (no torch / datasets dependency).
Shared by vocabulary building (dataset.py), batching (main.py) and
qualitative examples (examples.py) so all three tokenize the same way.
"""
import re

PAD_ID = 0
UNK_ID = 1


def tokenize(text):
    """Lower-case word tokens (\\w+)."""
    return re.findall(r'\w+', text.lower())


def encode_lstm(text, vocab, max_length):
    """Token ids truncated / right-padded to exactly max_length (unknown words -> UNK_ID)."""
    ids = [vocab.get(t, UNK_ID) for t in tokenize(text)[:max_length]]
    return ids + [PAD_ID] * (max_length - len(ids))
