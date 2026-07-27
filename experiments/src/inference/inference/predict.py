import torch
import torch.nn.functional as F

from src.data.tokenizer import Tokenizer


def beam_search_decode(
    model,
    image: torch.Tensor,
    tokenizer: Tokenizer,
    beam_width: int = 5,
    max_len: int = 100,
    device: str = "cpu",
):
    """
    Beam search decoding for the OCR model.

    Args:
        model: Trained OCRModel (in eval mode).
        image: Image tensor of shape (1, 3, H, W).
        tokenizer: Tokenizer instance.
        beam_width (int): Number of beams to maintain.
        max_len (int): Maximum number of decoding steps.
        device (str): Device string.

    Returns:
        best_text (str): The best decoded string (without <sos>/<eos>).
        best_ids (list[int]): Corresponding token ID sequence.
    """
    model.eval()
    image = image.to(device)

    with torch.no_grad():
        memory = model.encoder(image)  # (1, S, embed_dim)

    sos_id = tokenizer.sos_token_id
    eos_id = tokenizer.eos_token_id

    # Each beam: (score, token_ids)
    beams = [(0.0, [sos_id])]
    completed = []

    for _ in range(max_len):
        new_beams = []
        for score, token_ids in beams:
            if token_ids[-1] == eos_id:
                completed.append((score, token_ids))
                continue

            tgt = torch.tensor([token_ids], dtype=torch.long, device=device)
            T = tgt.size(1)
            tgt_mask = model.decoder.generate_causal_mask(T, device)

            with torch.no_grad():
                logits = model.decoder(tgt, memory, tgt_mask=tgt_mask)
                log_probs = F.log_softmax(logits[:, -1, :], dim=-1)  # (1, V)

            topk = log_probs[0].topk(beam_width)
            for log_p, idx in zip(topk.values, topk.indices):
                new_beams.append(
                    (score + log_p.item(), token_ids + [idx.item()])
                )

        if not new_beams:
            break
        new_beams.sort(key=lambda x: x[0], reverse=True)
        beams = new_beams[:beam_width]

    completed += beams
    completed.sort(key=lambda x: x[0], reverse=True)
    best_ids = completed[0][1]
    best_text = tokenizer.decode(best_ids, stop_at_eos=True)
    # Strip leading <sos>
    best_text = best_text.replace('<sos>', '').strip()
    return best_text, best_ids
