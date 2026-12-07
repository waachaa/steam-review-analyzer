"""The two neural-network components.

1. Embedder  - multilingual-e5-base (XLM-RoBERTa encoder, 12 layers, 768-d), mean-pooled and
   L2-normalised. Used to cluster complaints inside a spike, independent of language.
2. AspectClassifier - mDeBERTa-v3-base fine-tuned for NLI. Zero-shot multi-label classification:
   premise = review, hypothesis = aspect sentence; P(aspect) = softmax([entail, contradict])[entail].

Both run in inference mode only (no fine-tuning); see README "Neural network components".
"""
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from config import ASPECTS, EMBED_MODEL, MAX_TOKENS, NLI_MODEL


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def clean(text: str) -> str:
    # Steam BBCode ([h1], [b], [spoiler]...) carries no meaning for the models
    import re
    text = re.sub(r"\[/?[a-z0-9*]+(=[^\]]*)?\]", " ", text or "")
    return re.sub(r"\s+", " ", text).strip()


class Embedder:
    def __init__(self, name=EMBED_MODEL):
        self.dev = device()
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(self.dev).eval()
        if self.dev == "cuda":
            self.model.half()

    @torch.inference_mode()
    def encode(self, texts, batch_size=64) -> np.ndarray:
        vecs = []
        for i in range(0, len(texts), batch_size):
            # e5 was trained with "query: "/"passage: " prefixes; symmetric tasks use "query: "
            batch = ["query: " + clean(t) for t in texts[i:i + batch_size]]
            enc = self.tok(batch, padding=True, truncation=True, max_length=MAX_TOKENS,
                           return_tensors="pt").to(self.dev)          # input_ids, attention_mask: [B, L]
            hidden = self.model(**enc).last_hidden_state               # [B, L, 768]
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)  # mean over real tokens -> [B, 768]
            vecs.append(F.normalize(pooled.float(), dim=-1).cpu().numpy())
        return np.concatenate(vecs) if vecs else np.zeros((0, 768), np.float32)


class AspectClassifier:
    def __init__(self, name=NLI_MODEL, aspects=ASPECTS):
        self.dev = device()
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(self.dev).eval()
        if self.dev == "cuda":
            self.model.half()
        l2i = {k.lower(): v for k, v in self.model.config.label2id.items()}
        self.ent, self.con = l2i["entailment"], l2i["contradiction"]
        self.names = list(aspects)
        self.hyps = list(aspects.values())

    @torch.inference_mode()
    def predict(self, texts, batch_size=64) -> np.ndarray:
        """Returns P(aspect | review) with shape [len(texts), n_aspects]."""
        A = len(self.hyps)
        premises = [clean(t) for t in texts]
        pairs = [(p, h) for p in premises for h in self.hyps]           # N*A (premise, hypothesis) pairs
        probs = []
        for i in range(0, len(pairs), batch_size):
            prem, hyp = zip(*pairs[i:i + batch_size])
            enc = self.tok(list(prem), list(hyp), padding=True, truncation="only_first",
                           max_length=MAX_TOKENS, return_tensors="pt").to(self.dev)
            logits = self.model(**enc).logits.float()                    # [B, 3] entail/neutral/contradict
            two = logits[:, [self.ent, self.con]]
            probs.append(two.softmax(-1)[:, 0].cpu().numpy())
        flat = np.concatenate(probs) if probs else np.zeros(0)
        return flat.reshape(len(texts), A)
