"""Petit Transformer (architecture Marian) entraîné depuis zéro, avec un
tokeniseur SentencePiece partagé français + bambara.

On évite les classes tokeniseur de transformers : SentencePiece est appelé
directement, ce qui rend les identifiants explicites et stables.
"""
from pathlib import Path

import sentencepiece as spm
import torch
from transformers import MarianConfig, MarianMTModel

PAD, UNK, BOS, EOS = 0, 1, 2, 3


def train_tokenizer(texts, out_dir, vocab_size=8000):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    corpus = out / "spm_corpus.txt"
    corpus.write_text("\n".join(t.replace("\n", " ") for t in texts), encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(out / "spm"), vocab_size=vocab_size,
        model_type="unigram", character_coverage=1.0,
        normalization_rule_name="identity",  # ne modifie jamais le texte (ɛ ɔ ɲ ŋ)
        pad_id=PAD, unk_id=UNK, bos_id=BOS, eos_id=EOS, hard_vocab_limit=False,
        minloglevel=2)
    corpus.unlink()
    return out


class SPTokenizer:
    def __init__(self, model_path):
        self.sp = spm.SentencePieceProcessor(model_file=str(model_path))

    @classmethod
    def load(cls, directory):
        return cls(Path(directory) / "spm.model")

    @property
    def vocab_size(self):
        return self.sp.get_piece_size()

    def encode(self, text):
        """Identifiants du texte + EOS (jamais tronqué ici)."""
        return self.sp.encode(text) + [EOS]

    def decode(self, ids):
        out = []
        for i in ids:
            if i == EOS:
                break
            if i not in (PAD, BOS):
                out.append(int(i))
        return self.sp.decode(out)


def build_model(model_cfg, vocab_size, max_len=100):
    cfg = MarianConfig(
        vocab_size=vocab_size, d_model=model_cfg["d_model"],
        encoder_layers=model_cfg["layers"], decoder_layers=model_cfg["layers"],
        encoder_attention_heads=model_cfg["heads"],
        decoder_attention_heads=model_cfg["heads"],
        encoder_ffn_dim=model_cfg["ffn"], decoder_ffn_dim=model_cfg["ffn"],
        dropout=model_cfg["dropout"], attention_dropout=model_cfg["dropout"],
        max_position_embeddings=max_len + 16,
        pad_token_id=PAD, eos_token_id=EOS, bos_token_id=BOS,
        decoder_start_token_id=BOS, forced_eos_token_id=EOS)
    return MarianMTModel(cfg)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


@torch.inference_mode()
def translate(model, tok, sentences, beam=4, max_len=100, batch_size=32):
    """Traduit une liste de phrases (ordre conservé)."""
    model.eval()
    device = next(model.parameters()).device
    out = [None] * len(sentences)
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        ids = [tok.encode(sentences[i])[:max_len] for i in idx]
        width = max(len(x) for x in ids)
        src = torch.full((len(ids), width), PAD, dtype=torch.long)
        for r, x in enumerate(ids):
            src[r, :len(x)] = torch.tensor(x)
        src = src.to(device)
        gen = model.generate(input_ids=src, attention_mask=(src != PAD).long(),
                             num_beams=beam, max_new_tokens=max_len,
                             decoder_start_token_id=BOS, eos_token_id=EOS,
                             pad_token_id=PAD)
        for i, g in zip(idx, gen.tolist()):
            out[i] = tok.decode(g[1:] if g and g[0] == BOS else g)
    return out
