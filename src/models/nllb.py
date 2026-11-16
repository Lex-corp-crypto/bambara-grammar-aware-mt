"""NLLB-200 sur CPU : codec de jetons, réduction du vocabulaire, gel de couches,
traduction.

Pourquoi réduire le vocabulaire ? NLLB-200-distilled-600M a 256 206 jetons, soit
262 M de paramètres rien que pour les embeddings (sur 615 M). Notre corpus
n'utilise que quelques dizaines de milliers de ces jetons. On garde seulement
ceux-là (+ spéciaux + codes de langue) : le modèle passe à ~383 M de paramètres,
et la couche de sortie (softmax) devient ~8 fois plus petite, donc plus rapide.
Les poids gardés sont copiés tels quels : aucune information pré-entraînée n'est
perdue pour les jetons conservés.

Licence : NLLB-200 est CC-BY-NC-4.0 (usage non commercial, citer Meta AI).
"""
from pathlib import Path
import json

import torch
from transformers import LogitsProcessor, LogitsProcessorList

# Identifiants spéciaux de NLLB. Ils sont conservés EN TÊTE (0..3) après réduction.
BOS, PAD, EOS, UNK = 0, 1, 2, 3
LANG = {"fr": "fra_Latn", "bam": "bam_Latn"}


class NllbCodec:
    """Texte <-> identifiants, dans l'espace réduit une fois set_keep() appelé.

    Format NLLB (comportement actuel) :  [code_langue] jetons [</s>]
    pour la source ET pour la cible. Le décodeur démarre sur </s> puis doit
    produire le code de la langue cible (forced_bos_token_id).
    On construit ce format nous-mêmes, sans dépendre des réglages internes du
    tokeniseur Hugging Face.
    """

    def __init__(self, hf_tok, max_len=128):
        self.tok = hf_tok
        self.max_len = max_len
        self.keep = None        # keep[nouvel_id] = ancien_id
        self.old2new = None
        self.n_oov = 0          # jetons absents de la liste gardée (doit rester 0)

    # ---- ancien espace (vocabulaire complet) --------------------------------
    def lang_old(self, code):
        i = self.tok.convert_tokens_to_ids(code)
        if i is None or i == UNK:
            raise ValueError(f"code de langue inconnu du tokeniseur : {code}")
        return i

    def pieces(self, texts):
        out = []
        for i in range(0, len(texts), 1000):
            out += self.tok(list(texts[i:i + 1000]), add_special_tokens=False)["input_ids"]
        return out

    def encode_old(self, texts, lang_code):
        lid = self.lang_old(lang_code)
        return [[lid] + p + [EOS] for p in self.pieces(texts)]

    # ---- espace réduit -------------------------------------------------------
    def set_keep(self, keep_ids):
        self.keep = list(keep_ids)
        self.old2new = {o: n for n, o in enumerate(self.keep)}
        assert self.keep[:4] == [BOS, PAD, EOS, UNK], "les 4 jetons spéciaux doivent rester en tête"

    def to_new(self, ids):
        d, out = self.old2new, []
        for i in ids:
            j = d.get(i)
            if j is None:
                j = UNK
                self.n_oov += 1
            out.append(j)
        return out

    def encode(self, texts, lang_code):
        """Liste de textes -> listes d'identifiants (espace réduit)."""
        return [self.to_new(x) for x in self.encode_old(texts, lang_code)]

    def encode_with_tags(self, texts, lang_code, entries, tag_index):
        """Comme encode(), plus une étiquette par sous-mot (celle du mot qui le contient ;
        -100 pour le code de langue, </s> et tout sous-mot hors d'un mot). `entries` :
        (jetons, positions, étiquettes) de chaque texte ; l'alignement se fait par les
        positions de caractères, donc il ne dépend pas de la façon dont « ▁ » est compté."""
        lid = self.lang_old(lang_code)
        out = []
        for i in range(0, len(texts), 1000):
            chunk = list(texts[i:i + 1000])
            enc = self.tok(chunk, add_special_tokens=False, return_offsets_mapping=True)
            for ids, offs, (_, spans, tags) in zip(enc["input_ids"], enc["offset_mapping"], entries[i:i + 1000]):
                lab = []
                for s, e in offs:
                    k = next((j for j, (a, b) in enumerate(spans) if a < e and s < b), None)
                    lab.append(tag_index[tags[k]] if k is not None else -100)
                out.append((self.to_new([lid] + list(ids) + [EOS]), [-100] + lab + [-100]))
        return out

    def lang_new(self, code):
        return self.old2new[self.lang_old(code)]

    def decode(self, new_ids):
        old = []
        for j in new_ids:
            if j == EOS:
                break
            if j in (PAD, BOS):
                continue
            old.append(self.keep[j])
        return self.tok.decode(old, skip_special_tokens=True).strip()


# ---- liste des jetons à garder -------------------------------------------------
def build_keep_ids(codec, texts_by_lang):
    """texts_by_lang : {code_langue_NLLB: [textes]}. Retourne la liste triée des
    anciens identifiants à garder (spéciaux et codes de langue inclus)."""
    keep = {BOS, PAD, EOS, UNK}
    for code, texts in texts_by_lang.items():
        keep.add(codec.lang_old(code))
        for p in codec.pieces(texts):
            keep.update(p)
    return sorted(keep)


def save_keep_ids(path, keep_ids, model_name):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"model_name": model_name, "n": len(keep_ids),
                                      "keep": keep_ids}), encoding="utf-8")


def load_keep_ids(path, model_name):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d["model_name"] != model_name:
        raise ValueError(f"{path} a été construit pour {d['model_name']}, pas {model_name}")
    return d["keep"]


# ---- chirurgie du modèle --------------------------------------------------------
def trim_vocab(model, keep_ids):
    """Réduit embeddings d'entrée, de sortie (liés) et config à `keep_ids`.
    Aucune initialisation aléatoire : les lignes gardées sont copiées."""
    keep = torch.as_tensor(keep_ids, dtype=torch.long)
    n = len(keep_ids)
    new_w = torch.nn.Parameter(model.get_input_embeddings().weight.data.index_select(0, keep).clone())
    seen = []
    for m in (model.model.shared, model.model.encoder.embed_tokens,
              model.model.decoder.embed_tokens):
        if m is not None and all(m is not s for s in seen):
            m.weight = new_w
            m.num_embeddings = n
            seen.append(m)
    model.lm_head.weight = new_w            # sortie liée à l'entrée
    model.lm_head.out_features = n
    model.config.vocab_size = n
    assert model.lm_head.weight is model.model.shared.weight
    return model


def apply_freeze(model, freeze="none", train_embed=True):
    """freeze : 'none' | 'encoder' | 'decoder'.  train_embed : entraîne ou non la
    table d'embeddings (partagée source/cible/sortie).
    Si l'encodeur ET les embeddings sont gelés, rien ne remonte dans l'encodeur
    lors de la rétropropagation : l'entraînement est nettement plus rapide.
    Retourne (nb entraînable, nb total, modules gelés à mettre en mode eval)."""
    for p in model.parameters():
        p.requires_grad = True
    frozen = []
    if freeze == "encoder":
        frozen.append(model.model.encoder)
    elif freeze == "decoder":
        frozen.append(model.model.decoder)
    elif freeze != "none":
        raise ValueError(freeze)
    for m in frozen:
        for p in m.parameters():
            p.requires_grad = False
    model.get_input_embeddings().weight.requires_grad = bool(train_embed)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total, frozen


def save_trainable(model, path):
    """Sauvegarde les seuls paramètres entraînables (le reste vient de NLLB)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"trainable": {n: p.detach().cpu() for n, p in model.named_parameters()
                              if p.requires_grad}}, path)


def load_trainable(model, path):
    """Recharge des poids sauvegardés par save_trainable ou par le checkpoint
    d'entraînement (best.pt). Échoue si une clé est inconnue du modèle."""
    d = torch.load(path, map_location="cpu", weights_only=False)
    sd = d.get("trainable") or d.get("train") or d
    res = model.load_state_dict(sd, strict=False)
    if res.unexpected_keys:
        raise ValueError(f"clés inconnues dans {path} : {res.unexpected_keys[:3]}...")
    return len(sd)


def load_pretrained(name):
    """Tokeniseur + modèle depuis Hugging Face (téléchargé une fois, ~2,4 Go)."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name, torch_dtype=torch.float32)
    return tok, model


# ---- traduction ----------------------------------------------------------------
def bar_counts(codec):
    """Nombre de « | » dans chaque jeton (espace réduit) : sert à repérer les étiquettes."""
    return [codec.tok.convert_ids_to_tokens(o).count("|") for o in codec.keep]


def merge_keep_ids(a, b):
    return sorted(set(a) | set(b))


class TagAwareNoRepeat(LogitsProcessor):
    """Interdit de répéter un n-gramme de sous-mots, en IGNORANT les étiquettes
    |ETIQ| (sinon « |NOM| » répété serait interdit à tort). L'état « dans une
    étiquette » est suivi par la parité des « | » rencontrés ; dans une étiquette,
    rien n'est bloqué."""

    def __init__(self, n, bars, style="compact"):
        self.n, self.bars, self.style = n, bars, style

    def __call__(self, input_ids, scores):
        n = self.n
        for row in range(input_ids.shape[0]):
            kept, inside = [], False
            if self.style == "compact":
                # format « mot|N » : le jeton qui suit une barre est la lettre d'étiquette
                for t in input_ids[row].tolist():
                    if inside:
                        inside = False
                    elif self.bars[t]:
                        inside = True
                    else:
                        kept.append(t)
            else:
                # format « mot|NOM| » : on suit la parité des barres
                for t in input_ids[row].tolist():
                    nb = self.bars[t]
                    if nb:
                        inside = inside ^ bool(nb % 2)
                    elif not inside:
                        kept.append(t)
            if inside or len(kept) < n:
                continue
            prefix = kept[-(n - 1):] if n > 1 else []
            banned = {kept[i + n - 1] for i in range(len(kept) - n + 1)
                      if kept[i:i + n - 1] == prefix}
            if banned:
                scores[row, list(banned)] = -float("inf")
        return scores


@torch.inference_mode()
def translate_nllb(model, codec, sentences, src_code, tgt_code, beam=4,
                   max_len=128, batch_size=16, gen=None, processors=None):
    """Traduit une liste de phrases (ordre conservé). `gen` : options de
    décodage supplémentaires (no_repeat_ngram_size, repetition_penalty,
    length_penalty). `processors` : LogitsProcessor supplémentaires."""
    extra = {"logits_processor": LogitsProcessorList(processors)} if processors else {}
    model.eval()
    device = next(model.parameters()).device
    forced = codec.lang_new(tgt_code)
    enc = codec.encode(sentences, src_code)
    out = [None] * len(sentences)
    order = sorted(range(len(sentences)), key=lambda i: len(enc[i]))
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        ids = [enc[i][:max_len - 1] + [EOS] if len(enc[i]) > max_len else enc[i] for i in idx]
        width = max(len(x) for x in ids)
        src = torch.full((len(ids), width), PAD, dtype=torch.long)
        for r, x in enumerate(ids):
            src[r, :len(x)] = torch.tensor(x)
        src = src.to(device)
        outs = model.generate(input_ids=src, attention_mask=(src != PAD).long(),
                             num_beams=beam, max_new_tokens=max_len,
                             forced_bos_token_id=forced, decoder_start_token_id=EOS,
                             eos_token_id=EOS, pad_token_id=PAD, **(gen or {}), **extra)
        for i, g in zip(idx, outs.tolist()):
            out[i] = codec.decode(g[1:] if g and g[0] == EOS else g)
    return out


# ---- diagnostic du tokeniseur (à lancer une fois sur ta machine) ---------------
def check_tokenizer(codec, samples):
    """Aller-retour texte -> ids -> texte sur de vrais exemples. Montre les
    caractères que le tokeniseur NLLB modifie ou ne connaît pas."""
    lines, n_ok, n_unk, n_tok = [], 0, 0, 0
    for lang, texts in samples.items():
        code = LANG[lang]
        for t, ids in zip(texts, codec.encode_old(texts, code)):
            n_tok += len(ids)
            n_unk += sum(i == UNK for i in ids)
            back = codec.tok.decode(ids, skip_special_tokens=True).strip()
            if back == t.strip():
                n_ok += 1
            elif len(lines) < 8:
                lines.append((lang, t, back))
    n = sum(len(v) for v in samples.values())
    return {"phrases": n, "aller_retour_identique": n_ok,
            "taux_unk": round(n_unk / max(n_tok, 1), 5), "exemples_differents": lines}
