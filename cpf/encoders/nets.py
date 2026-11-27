"""Encoders and decoders.

  TokenSeqEncoder   (n, L) int tokens            -> (n, d)
  WaveformEncoder   (n, T) or (n, C, T) float    -> (n, d)
  TabularEncoder    (n, p) float                 -> (n, d)      (heads on base embeddings)
  TokenDecoder      (n, d) -> (n, L, vocab) logits                (base autoencoder)
  WaveformDecoder   (n, d) -> (n, C, T)                           (base autoencoder)

Waveform inputs are NOT standardized per record.  Per-record z-scoring erases absolute
amplitude, which carries U in the synthetic waveform and clinically meaningful voltage in a
real ECG (low QRS voltage, LVH criteria).  Callers scale waveforms with dataset-level channel
statistics instead (cpf.encoders.scaling.WaveScaler).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class TokenSeqEncoder(nn.Module):
    def __init__(self, vocab: int, d: int, emb: int = 32, hidden: int = 64, seq_len: int | None = None):
        super().__init__()
        self.emb = nn.Embedding(int(vocab), emb)
        self.pos = nn.Parameter(torch.zeros(1, int(seq_len), emb)) if seq_len else None
        self.conv = nn.Sequential(
            nn.Conv1d(emb, hidden, 5, padding=2), nn.GELU(),
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.GELU(),
            nn.Conv1d(hidden, hidden, 3, padding=1), nn.GELU(),
        )
        self.head = nn.Sequential(nn.Linear(2 * hidden, max(hidden, int(d))), nn.GELU(), nn.Linear(max(hidden, int(d)), int(d)))

    def forward(self, tokens):
        e = self.emb(tokens)
        if self.pos is not None:
            e = e + self.pos
        h = self.conv(e.transpose(1, 2))
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], dim=1))


class WaveformEncoder(nn.Module):
    def __init__(self, d: int, hidden: int = 32, in_ch: int = 1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(int(in_ch), hidden, 9, stride=2, padding=4), nn.GELU(),
            nn.Conv1d(hidden, hidden, 9, stride=2, padding=4), nn.GELU(),
            nn.Conv1d(hidden, 2 * hidden, 9, stride=2, padding=4), nn.GELU(),
            nn.Conv1d(2 * hidden, 2 * hidden, 5, stride=2, padding=2), nn.GELU(),
        )
        width = max(2 * hidden, int(d))
        self.head = nn.Sequential(nn.Linear(4 * hidden, width), nn.GELU(), nn.Linear(width, int(d)))

    def forward(self, wave):
        x = wave.unsqueeze(1) if wave.dim() == 2 else wave
        h = self.conv(x.float())
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], dim=1))


class LinearHead(nn.Module):
    """One linear layer: the head whose output stays LINEAR in the base embedding (v2)."""

    def __init__(self, p: int, d: int):
        super().__init__()
        self.lin = nn.Linear(int(p), int(d))

    def forward(self, x):
        return self.lin(x.float())


class TabularEncoder(nn.Module):
    def __init__(self, p: int, d: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(int(p), hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, int(d)))

    def forward(self, x):
        return self.net(x.float())


class TokenDecoder(nn.Module):
    def __init__(self, d: int, vocab: int, seq_len: int, hidden: int = 128):
        super().__init__()
        self.vocab, self.seq_len = int(vocab), int(seq_len)
        self.net = nn.Sequential(nn.Linear(int(d), hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, self.seq_len * self.vocab))

    def forward(self, z):
        return self.net(z).view(-1, self.seq_len, self.vocab)


class WaveformDecoder(nn.Module):
    """Linear -> (ch0, T/16) -> 4 transposed convolutions (x2 each) -> crop/pad to T."""

    def __init__(self, d: int, out_len: int, out_ch: int = 1, hidden: int = 32):
        super().__init__()
        self.out_len, self.out_ch = int(out_len), int(out_ch)
        self.l0 = (self.out_len + 15) // 16
        self.c0 = 2 * hidden
        self.fc = nn.Linear(int(d), self.c0 * self.l0)
        self.deconv = nn.Sequential(
            nn.ConvTranspose1d(self.c0, self.c0, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose1d(self.c0, hidden, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose1d(hidden, hidden, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose1d(hidden, self.out_ch, 4, stride=2, padding=1),
        )

    def forward(self, z):
        h = self.fc(z).view(-1, self.c0, self.l0)
        y = self.deconv(h)
        return y[..., : self.out_len]


def build_encoder(kind: str, d: int, **kw) -> nn.Module:
    if kind == "tokens":
        return TokenSeqEncoder(vocab=kw["vocab"], d=d, seq_len=kw.get("seq_len"))
    if kind == "waveform":
        return WaveformEncoder(d=d, in_ch=kw.get("in_ch", 1))
    if kind == "tabular":
        return TabularEncoder(p=kw["p"], d=d)
    if kind == "linear":
        return LinearHead(p=kw["p"], d=d)
    raise ValueError(kind)


def build_decoder(kind: str, d: int, **kw) -> nn.Module:
    if kind == "tokens":
        return TokenDecoder(d=d, vocab=kw["vocab"], seq_len=kw["seq_len"])
    if kind == "waveform":
        return WaveformDecoder(d=d, out_len=kw["length"], out_ch=kw.get("in_ch", 1))
    raise ValueError(kind)
