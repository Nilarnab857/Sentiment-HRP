"""
Multi-model sentiment analysis support.

Provides a unified interface for loading and running inference with
multiple sentiment models. Supports:
  - ProsusAI/finbert          (FinBERT — classification)
  - yiyanghkust/finbert-tone  (FinBERT-tone — classification)
  - cardiffnlp/twitter-roberta-base-sentiment-latest (Twitter-RoBERTa)

Each model is wrapped to produce a continuous sentiment score in [-1, +1].
"""

import numpy as np
import torch
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification, pipeline
)


# ═══════════════════════════════════════════════════════════════════════
#  Model Registry
# ═══════════════════════════════════════════════════════════════════════

SUPPORTED_MODELS = {
    'finbert': {
        'hf_name': 'ProsusAI/finbert',
        'label_map': {'positive': 1, 'negative': -1, 'neutral': 0},
        'description': 'FinBERT — BERT fine-tuned on TRC2 financial corpus, '
                       '3-class classification (Araci, 2019)',
    },
    'finbert-tone': {
        'hf_name': 'yiyanghkust/finbert-tone',
        'label_map': {'Positive': 1, 'Negative': -1, 'Neutral': 0},
        'description': 'FinBERT-tone — BERT fine-tuned on analyst reports, '
                       '3-class classification (Huang et al., 2020)',
    },
    'twitter-roberta': {
        'hf_name': 'cardiffnlp/twitter-roberta-base-sentiment-latest',
        'label_map': {'positive': 1, 'negative': -1, 'neutral': 0},
        'description': 'Twitter-RoBERTa — RoBERTa fine-tuned on ~124M tweets, '
                       '3-class sentiment (Loureiro et al., 2022)',
    },
}


def get_device():
    """Detect best available compute device."""
    if torch.backends.mps.is_available():
        return 'mps'
    elif torch.cuda.is_available():
        return 'cuda'
    return 'cpu'


class SentimentModel:
    """
    Unified sentiment model wrapper.

    Loads any supported model and provides a common interface for
    computing continuous sentiment scores in [-1, +1].
    """

    def __init__(self, model_key='finbert', device=None):
        """
        Parameters
        ----------
        model_key : str — Key from SUPPORTED_MODELS
        device    : str or None — 'cuda', 'mps', 'cpu', or auto-detect
        """
        if model_key not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unknown model '{model_key}'. "
                f"Supported: {list(SUPPORTED_MODELS.keys())}"
            )

        self.model_key = model_key
        self.config = SUPPORTED_MODELS[model_key]
        self.device = device or get_device()

        hf_name = self.config['hf_name']
        print(f'Loading {self.config["description"]}...')
        print(f'  HuggingFace: {hf_name}')
        print(f'  Device: {self.device}')

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(hf_name)
        except ValueError:
            # transformers AutoTokenizer sometimes ignores use_fast=False
            # if the config forces it. We instantiate the slow classes explicitly.
            from transformers import BertTokenizer, RobertaTokenizer
            if 'roberta' in hf_name.lower():
                self.tokenizer = RobertaTokenizer.from_pretrained(hf_name)
            else:
                self.tokenizer = BertTokenizer.from_pretrained(hf_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(hf_name)
        self.model.eval()
        self.model.to(self.device)

        self.pipeline = pipeline(
            'sentiment-analysis',
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.device,
            top_k=None,
        )

        print(f'  ✓ Model loaded successfully.')

    def score_texts(self, texts, batch_size=32):
        """
        Score a list of texts, returning continuous sentiment in [-1, +1].

        The continuous score is computed as:
            s = sum(label_sign * probability) for each class

        For a 3-class model: s = P(positive) - P(negative)
        (neutral contributes 0)

        Parameters
        ----------
        texts      : list of str — Input sentences/headlines
        batch_size : int — Inference batch size

        Returns
        -------
        scores  : np.ndarray — Continuous scores in [-1, +1], shape (len(texts),)
        details : list of dict — Full probability breakdown per text
        """
        if len(texts) == 0:
            return np.array([]), []

        label_map = self.config['label_map']
        scores = []
        details = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            results = self.pipeline(batch, truncation=True, max_length=512)

            for result in results:
                probs = {}
                continuous_score = 0.0

                for item in result:
                    label = item['label']
                    prob = item['score']
                    probs[label] = prob

                    # Map label to sign and accumulate
                    if label in label_map:
                        continuous_score += label_map[label] * prob

                scores.append(continuous_score)
                details.append(probs)

        return np.array(scores), details

    def score_single(self, text):
        """Score a single text string."""
        scores, details = self.score_texts([text])
        return scores[0], details[0]

    def classify_texts(self, texts, batch_size=32):
        """
        Classify texts and return predicted labels (argmax).

        Parameters
        ----------
        texts : list of str

        Returns
        -------
        predicted_labels : list of str — Predicted class labels
        """
        if len(texts) == 0:
            return []

        predicted = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            results = self.pipeline(batch, truncation=True, max_length=512)
            for result in results:
                best = max(result, key=lambda x: x['score'])
                predicted.append(best['label'])

        return predicted

    def __repr__(self):
        return f"SentimentModel('{self.model_key}', device='{self.device}')"
