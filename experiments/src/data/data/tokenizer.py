import torch


class Tokenizer:
    """Character-level tokenizer for OCR text sequences."""

    def __init__(self, max_len: int = 1024):
        self.special_tokens = ['<pad>', '<sos>', '<eos>', '<unk>']
        self.vocab = self.special_tokens + list(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?/:;()[]{}<>+-&=*\"' \n"
        )
        self.vocab_size = len(self.vocab)
        self.char2idx = {c: i for i, c in enumerate(self.vocab)}
        self.idx2char = {i: c for c, i in self.char2idx.items()}

        self.pad_token_id = self.char2idx['<pad>']
        self.sos_token_id = self.char2idx['<sos>']
        self.eos_token_id = self.char2idx['<eos>']
        self.unk_token_id = self.char2idx['<unk>']
        self.space_token_id = self.char2idx[' ']
        self.max_len = max_len

    def encode(self, text: str) -> torch.Tensor:
        """Encode a text string into a tensor of token IDs."""
        label_ids = [self.sos_token_id]
        for c in text:
            if len(label_ids) >= self.max_len - 1:
                break
            label_ids.append(self.char2idx.get(c, self.unk_token_id))
        label_ids.append(self.eos_token_id)
        return torch.tensor(label_ids, dtype=torch.long)

    def decode(self, token_ids, stop_at_eos: bool = False) -> str:
        """Decode a sequence of token IDs back to a string."""
        tokens = []
        for i in token_ids:
            if isinstance(i, torch.Tensor):
                i = i.item()
            if i == self.pad_token_id:
                continue
            if stop_at_eos and i == self.eos_token_id:
                break
            tokens.append(self.idx2char.get(i, ''))
        return ''.join(tokens)
