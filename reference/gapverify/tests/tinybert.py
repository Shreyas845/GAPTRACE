"""Builds a tiny random BERT + char-level WordPiece vocab on disk so training code can be smoke-tested offline."""
import string
from pathlib import Path


def make_tiny_bert(path) -> str:
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    path = Path(path); path.mkdir(parents=True, exist_ok=True)
    chars = list(string.ascii_lowercase + string.digits + string.punctuation)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + chars + ["##" + c for c in chars]
    (path / "vocab.txt").write_text("\n".join(vocab))
    tok = BertTokenizerFast(vocab_file=str(path / "vocab.txt"), do_lower_case=True)
    tok.save_pretrained(path)
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=64, max_position_embeddings=256, num_labels=2)
    BertForSequenceClassification(cfg).save_pretrained(path)
    return str(path)
