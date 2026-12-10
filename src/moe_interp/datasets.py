"""Deterministic multi-domain synthetic task suite.

Four domains with disjoint, algorithmic structure and answer-span masks so
that loss/accuracy are measured strictly on answer tokens:

  - arithmetic   : elementary single-digit `a + b =` / `a - b =` / `a * b =`
                   constrained so every result is a single digit (0..9).
  - logic        : fully-parenthesized boolean evaluation over {T,F} with
                   AND / OR / XOR / NOT; answer is T or F.
  - code_syntax  : predict the forced closing bracket of a balanced sequence.
  - pattern_copy : predict the next element of a period-2 alternating pattern.

Every sequence is `[BOS] [DOM_x] <prompt> [SEP] <answer> [EOS]` right-aligned
with PAD. Splits are disjoint by construction: each unique sequence is
assigned to exactly one of train/val/test.
"""

from __future__ import annotations

import random
from typing import Dict, List, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------- tokens ----
PAD, BOS, SEP, EOS = 0, 1, 2, 3
DIGIT_0 = 4  # '0'..'9' -> 4..13
OP_ADD, OP_SUB, OP_MUL, OP_DIV = 14, 15, 16, 17
EQ, GT, LT, QMARK, SEMI = 18, 19, 20, 21, 22
LP, RP, LB, RB, LC, RC = 23, 24, 25, 26, 27, 28
T, F = 29, 30
LETTER_0 = 31  # 'A'..'H' -> 31..38
DOM_ARITH, DOM_LOGIC, DOM_CODE, DOM_PATTERN = 39, 40, 41, 42
AND, OR, XOR, NOT = 43, 44, 45, 46
# 47..95 reserved / unused padding vocabulary.

DOMAIN_NAMES = ["arithmetic", "logic", "code_syntax", "pattern_copy"]
DOM_TOKEN = {
    "arithmetic": DOM_ARITH,
    "logic": DOM_LOGIC,
    "code_syntax": DOM_CODE,
    "pattern_copy": DOM_PATTERN,
}

BracketPair = Tuple[int, int]
BRACKETS: List[BracketPair] = [(LP, RP), (LB, RB), (LC, RC)]
BRACKET_OPEN = [LP, LB, LC]
BRACKET_CLOSE = {LP: RP, LB: RB, LC: RC}
BOOL_OPS = [AND, OR, XOR]


def _trim_collate(batch):
    """Right-trim PAD so each batch only computes its longest real sequence."""
    ids = torch.stack([b[0] for b in batch])
    mask = torch.stack([b[1] for b in batch])
    lengths = (ids != PAD).sum(1)
    max_len = int(lengths.max())
    return ids[:, :max_len], mask[:, :max_len]


def _digits(n: int) -> List[int]:
    return [DIGIT_0 + int(d) for d in str(n)]


# ------------------------------------------------------------- generators ---
def _arithmetic_pool() -> List[Tuple[List[int], List[int]]]:
    """Exhaustive elementary pool; every result is a single digit (0..9)."""
    pool = []
    for a in range(10):
        for b in range(10):
            if a + b <= 9:
                pool.append(([DOM_ARITH] + _digits(a) + [OP_ADD] + _digits(b) + [EQ],
                             _digits(a + b)))
            if a >= b:
                pool.append(([DOM_ARITH] + _digits(a) + [OP_SUB] + _digits(b) + [EQ],
                             _digits(a - b)))
            if a * b <= 9:
                pool.append(([DOM_ARITH] + _digits(a) + [OP_MUL] + _digits(b) + [EQ],
                             _digits(a * b)))
    return pool


def _logic_expr(rng: random.Random, depth: int) -> Tuple[List[int], bool]:
    """Build a fully-parenthesized boolean expr; returns (tokens, value)."""
    if depth <= 0 or rng.random() < 0.35:
        v = rng.random() < 0.5
        return [T if v else F], v
    if rng.random() < 0.25:
        sub, val = _logic_expr(rng, depth - 1)
        return [NOT] + sub, (not val)
    left, lv = _logic_expr(rng, depth - 1)
    right, rv = _logic_expr(rng, depth - 1)
    op = rng.choice(BOOL_OPS)
    if op == AND:
        val = lv and rv
    elif op == OR:
        val = lv or rv
    else:
        val = lv != rv
    # Wrap binary expr in parens for unambiguous parsing.
    return [LP] + left + [op] + right + [RP], val


def _logic_sample(rng: random.Random) -> Tuple[List[int], List[int]]:
    expr, val = _logic_expr(rng, rng.randint(1, 2))
    prompt = [DOM_LOGIC] + expr + [EQ]
    return prompt, [T if val else F]


def _code_sample(rng: random.Random) -> Tuple[List[int], List[int]]:
    seq: List[int] = []

    def build(depth: int) -> None:
        if depth <= 0 or (depth <= 1 and rng.random() < 0.5):
            o, c = rng.choice(BRACKETS)
            seq.extend([o, c])
            return
        o, _ = rng.choice(BRACKETS)
        seq.append(o)
        for _ in range(rng.randint(1, 2)):
            build(depth - 1)
        seq.append(BRACKET_CLOSE[o])

    build(rng.randint(1, 3))
    while len(seq) < 4:
        o, c = rng.choice(BRACKETS)
        seq.extend([o, c])
    prompt = [DOM_CODE] + seq[:-1] + [QMARK]
    return prompt, [seq[-1]]


def _pattern_sample(rng: random.Random) -> Tuple[List[int], List[int]]:
    """Period-2 alternation: predict the next letter of ABAB..."""
    a, b = rng.sample(range(6), 2)  # two distinct letters from A..F
    pat = [LETTER_0 + a, LETTER_0 + b]
    reps = rng.randint(3, 6)
    full = pat * reps
    prompt = [DOM_PATTERN] + full[:-1] + [QMARK]
    return prompt, [full[-1]]


_GENERATORS = {
    "arithmetic": None,  # exhaustive pool instead
    "logic": _logic_sample,
    "code_syntax": _code_sample,
    "pattern_copy": _pattern_sample,
}


def _pool_for(domain: str, rng: random.Random, target: int) -> List[Tuple[List[int], List[int]]]:
    if domain == "arithmetic":
        return _arithmetic_pool()
    gen = _GENERATORS[domain]
    seen = set()
    pool: List[Tuple[List[int], List[int]]] = []
    attempts = 0
    max_attempts = target * 80
    while len(pool) < target and attempts < max_attempts:
        attempts += 1
        prompt, ans = gen(rng)
        key = tuple(prompt + ans)
        if key in seen:
            continue
        seen.add(key)
        pool.append((prompt, ans))
    return pool


# ---------------------------------------------------------------- dataset ---
class MultiDomainDataset:
    """Deterministic 4-domain suite with disjoint train/val/test splits."""

    def __init__(
        self,
        seed: int = 1234,
        max_seq_len: int = 48,
        target_per_domain: int = 900,
    ) -> None:
        self.max_seq_len = max_seq_len
        self._cache: Dict[Tuple[str, str], Tuple[torch.Tensor, torch.Tensor]] = {}
        rng = random.Random(seed)
        self.seqs: Dict[str, Dict[str, List[Tuple[List[int], List[int]]]]] = {}
        for i, domain in enumerate(DOMAIN_NAMES):
            domain_rng = random.Random(seed * 1000 + i)
            pool = _pool_for(domain, domain_rng, target_per_domain)
            domain_rng.shuffle(pool)
            n = len(pool)
            n_train = int(0.6 * n)
            n_val = int(0.2 * n)
            self.seqs[domain] = {
                "train": pool[:n_train],
                "val": pool[n_train:n_train + n_val],
                "test": pool[n_train + n_val:],
            }

    def _encode(self, prompt: Sequence[int], ans: Sequence[int]) -> Tuple[List[int], List[int]]:
        ids = [BOS] + list(prompt) + [SEP] + list(ans) + [EOS]
        mask = [0] * len(ids)
        sep_pos = ids.index(SEP)
        for p in range(sep_pos + 1, len(ids) - 1):  # answer tokens only, not EOS
            mask[p] = 1
        ids += [PAD] * (self.max_seq_len - len(ids))
        mask += [0] * (self.max_seq_len - len(mask))
        return ids, mask

    def _tensors(self, domain: str, split: str) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (domain, split)
        if key in self._cache:
            return self._cache[key]
        rows = [self._encode(p, a) for p, a in self.seqs[domain][split]]
        ids = torch.tensor([r[0] for r in rows], dtype=torch.long)
        mask = torch.tensor([r[1] for r in rows], dtype=torch.float32)
        self._cache[key] = (ids, mask)
        return self._cache[key]

    def _balanced_train(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Concatenate train splits, tiling small domains up to the largest so
        every domain contributes equally to each epoch."""
        parts = [self._tensors(d, "train") for d in DOMAIN_NAMES]
        max_n = max(p[0].shape[0] for p in parts)
        ids_out, mask_out = [], []
        for ids, mask in parts:
            n = ids.shape[0]
            reps = (max_n + n - 1) // n
            ids_out.append(ids.repeat(reps, 1)[:max_n])
            mask_out.append(mask.repeat(reps, 1)[:max_n])
        return torch.cat(ids_out), torch.cat(mask_out)

    def loader(
        self,
        split: str = "train",
        domains: Sequence[str] | None = None,
        batch_size: int = 128,
        shuffle: bool | None = None,
    ) -> DataLoader:
        if split == "train" and domains is None:
            ids, mask = self._balanced_train()
        else:
            doms = list(domains) if domains is not None else DOMAIN_NAMES
            ids = torch.cat([self._tensors(d, split)[0] for d in doms])
            mask = torch.cat([self._tensors(d, split)[1] for d in doms])
        if shuffle is None:
            shuffle = split == "train"
        return DataLoader(
            TensorDataset(ids, mask),
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=False,
            collate_fn=_trim_collate,
        )

    def domain_loaders(self, split: str, batch_size: int = 256) -> Dict[str, DataLoader]:
        return {
            d: DataLoader(
                TensorDataset(*self._tensors(d, split)),
                batch_size=batch_size,
                shuffle=False,
            )
            for d in DOMAIN_NAMES
        }

    def split_sizes(self) -> Dict[str, Dict[str, int]]:
        return {
            d: {s: len(self.seqs[d][s]) for s in ("train", "val", "test")}
            for d in DOMAIN_NAMES
        }
