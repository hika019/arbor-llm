"""Versioned Entropy LM statistics; patching keeps its full 260-way entropy."""
from __future__ import annotations

import math
import unicodedata

import numpy as np
import torch

EVALUATION_VERSION = "arbor.entropy_evaluation.v2"
CALIBRATION_DEFINITIONS = {
    "full_distribution": "v1: H(q260), -ln q260(y); all unmasked vocabulary targets including special tokens",
    "raw_conditional": "v1: H(q_raw256), -ln q_raw256(y); raw targets only; q_raw=q260/sum(raw mass)",
    "patching": "v1 (legacy ECE-H): H(q260), -ln q260(y); raw targets only; diagnostic, not matched-support calibration",
}


@torch.no_grad()
def raw_conditional_statistics(logp, labels):
    # log_softmax on raw logits is stable even when the total raw mass is tiny.
    raw_logp = logp[:, 4:].log_softmax(-1)
    targets = (labels.reshape(-1)-4).clamp(0, 255)
    return torch.stack((-(raw_logp.exp()*raw_logp).sum(-1),
                        -raw_logp.gather(1, targets[:, None]).squeeze(1)))


class CalibrationAccumulator:
    """Three explicit populations, with legacy bins and threshold conventions."""
    def __init__(self):
        self.metrics = {name: PredictionAccumulator() for name in CALIBRATION_DEFINITIONS}

    def update_numpy(self, primary, conditional, labels):
        labels = np.asarray(labels).reshape(-1)
        valid = (labels >= 0) & (labels < 260)
        # Reuse only binning/sums; synthetic raw labels select the full population.
        full_labels = np.where(valid, 4, -100)
        self.metrics["full_distribution"].update_numpy(primary, full_labels)
        self.metrics["patching"].update_numpy(primary, labels)
        padded = np.zeros_like(primary)
        padded[:2] = conditional
        self.metrics["raw_conditional"].update_numpy(padded, labels)

    def finalize(self):
        result = {}
        for name, accumulator in self.metrics.items():
            stats = accumulator.finalize()
            result[name] = {key: stats[key] for key in (
                "count", "bins", "threshold_bins", "minimum_bin_count", "threshold_ece_h", "threshold_sufficient")}
            for key in ("entropy_mean", "nll_mean", "signed_calibration_error", "ece_h"):
                result[name][key] = stats.get(key)
            result[name]["definition"] = CALIBRATION_DEFINITIONS[name]
        return result


@torch.no_grad()
def prediction_statistics(logits, labels):
    """Per-token primitives, computed once before category selection or CPU copy."""
    logp = logits.detach().float().reshape(-1, 260).log_softmax(-1)
    targets = labels.reshape(-1).clamp_min(0)
    prob = logp.exp()
    truth = prob.gather(1, targets[:, None]).squeeze(1)
    top = logp.topk(5, dim=-1).indices
    values = torch.stack((-(prob*logp).sum(-1),
        -logp.gather(1, targets[:, None]).squeeze(1),
        (top[:, 0] == targets).float(), (top == targets[:, None]).any(-1).float(),
        prob.square().sum(-1)-2*truth+1))
    return values, logp


@torch.no_grad()
def distribution_statistics(logp_a, logp_b, labels):
    """Entropy, stable JS and paired NLL primitives for one bulk CPU transfer."""
    pa, pb = logp_a.exp(), logp_b.exp()
    ha, hb = -(pa*logp_a).sum(-1), -(pb*logp_b).sum(-1)
    a, b = logp_a.double(), logp_b.double()
    mixture = torch.logaddexp(a, b)-math.log(2)
    js = (.5*(a.exp()*(a-mixture)+b.exp()*(b-mixture)).sum(-1)).clamp_min(0)
    targets = labels.reshape(-1).clamp_min(0)[:, None]
    la, lb = logp_a.gather(1, targets).squeeze(1), logp_b.gather(1, targets).squeeze(1)
    return torch.stack((ha.double(), hb.double(), js, (la-lb).double(), -lb.double()))


class PredictionAccumulator:
    def __init__(self, bin_width=0.2, minimum_bin_count=1000):
        if bin_width <= 0:
            raise ValueError("bin width must be positive")
        self.width, self.minimum = bin_width, minimum_bin_count
        self.sums = dict(count=0, nll=0., entropy=0., top1=0, top5=0, brier=0.)
        self.bins = np.zeros((math.ceil(math.log(260)/bin_width)+1, 3), dtype=np.float64)
        self.near = np.zeros((4, 3), dtype=np.float64)

    def update(self, logits, labels, mask=None):
        logp = logits.detach().float().reshape(-1, 260).log_softmax(-1)
        labels = labels.reshape(-1)
        raw = (labels >= 4) & (labels < 260)
        if mask is not None:
            raw &= mask.reshape(-1)
        logp, targets = logp[raw], labels[raw]
        if not targets.numel():
            return
        prob = logp.exp()
        entropy = -(prob*logp).sum(-1)
        surprise = -logp.gather(1, targets[:, None]).squeeze(1)
        top = logp.topk(5, dim=-1).indices
        brier = prob.square().sum(-1) - 2*prob.gather(1, targets[:, None]).squeeze(1) + 1
        self.sums["count"] += targets.numel()
        for name, value in (("nll", surprise.sum()), ("entropy", entropy.sum()),
                            ("top1", (top[:, 0] == targets).sum()),
                            ("top5", (top == targets[:, None]).any(-1).sum()), ("brier", brier.sum())):
            self.sums[name] += value.double().item()
        indices = (entropy/self.width).long().clamp(max=len(self.bins)-1)
        for column, values in enumerate((torch.ones_like(entropy), entropy, surprise)):
            self.bins[:, column] += torch.bincount(indices, weights=values.double(), minlength=len(self.bins)).cpu().numpy()
        for i in range(4):
            selected = (entropy >= 1.8+i*.1) & (entropy < 1.9+i*.1)
            self.near[i] += np.array([selected.sum().item(), entropy[selected].double().sum().item(),
                                     surprise[selected].double().sum().item()])

    def update_numpy(self, statistics, labels, mask=None):
        labels = np.asarray(labels).reshape(-1)
        raw = (labels >= 4) & (labels < 260)
        if mask is not None:
            raw &= np.asarray(mask).reshape(-1)
        values = statistics[:, raw]
        if not values.shape[1]:
            return
        entropy = values[0].astype(np.float32)
        surprise = values[1]
        self.sums["count"] += values.shape[1]
        for name, vector in zip(("entropy", "nll", "top1", "top5", "brier"), values):
            self.sums[name] += float(vector.sum(dtype=np.float64))
        index = np.minimum((entropy/np.float32(self.width)).astype(np.int64), len(self.bins)-1)
        self.bins[:, 0] += np.bincount(index, minlength=len(self.bins))
        self.bins[:, 1] += np.bincount(index, weights=entropy, minlength=len(self.bins))
        self.bins[:, 2] += np.bincount(index, weights=surprise, minlength=len(self.bins))
        for i in range(4):
            selected = (entropy >= np.float32(1.8+i*.1)) & (entropy < np.float32(1.9+i*.1))
            self.near[i] += (selected.sum(), entropy[selected].sum(dtype=np.float64), surprise[selected].sum(dtype=np.float64))

    def finalize(self):
        total = self.sums["count"]
        def bins(rows, start, width):
            result = []
            for index, (n, h, s) in enumerate(rows):
                result.append(dict(lower_nats=start+index*width, upper_nats=start+(index+1)*width,
                    count=int(n), sufficient=bool(n >= self.minimum),
                    entropy=h/n if n else None, surprisal=s/n if n else None,
                    signed_error=(s-h)/n if n else None, absolute_error=abs(s-h)/n if n else None))
            return result
        result = dict(self.sums, distribution="260-way, no renormalization", units="nats",
                      bins=bins(self.bins, 0, self.width), threshold_bins=bins(self.near, 1.8, .1),
                      minimum_bin_count=self.minimum)
        if total:
            nll = self.sums["nll"]/total
            result.update(raw_byte_bpb=nll/math.log(2), nll_mean=nll, byte_perplexity=math.exp(nll),
                entropy_mean=self.sums["entropy"]/total, top1_accuracy=self.sums["top1"]/total,
                top5_accuracy=self.sums["top5"]/total, multiclass_brier=self.sums["brier"]/total,
                signed_calibration_error=(self.sums["nll"]-self.sums["entropy"])/total,
                ece_h=np.abs(self.bins[:, 2]-self.bins[:, 1]).sum()/total)
        near_count = self.near[:, 0].sum()
        result["threshold_ece_h"] = np.abs(self.near[:, 2]-self.near[:, 1]).sum()/near_count if near_count else None
        result["threshold_sufficient"] = bool((self.near[:, 0] >= self.minimum).all())
        return result


def utf8_annotations(text):
    """Post-hoc byte categories and prefix-determined continuation supports.

    Emoji uses an explicit scalar-range diagnostic, not grapheme segmentation.
    Valid continuation supports depend only on bytes preceding the target.
    """
    encoded = text.encode("utf-8")
    n = len(encoded)
    masks = {"ascii": np.zeros(n, bool), "digit": np.zeros(n, bool), "whitespace": np.zeros(n, bool),
             "symbol": np.zeros(n, bool), "emoji_scalar_range": np.zeros(n, bool)}
    for size in (2, 3, 4):
        for position in range(size):
            masks[f"utf8_{size}_byte_{position+1}"] = np.zeros(n, bool)
    lower, upper = np.full(n, -1), np.full(n, -1)
    offset = 0
    for char in text:
        data = char.encode("utf-8")
        size = len(data)
        if size == 1:
            masks["ascii"][offset] = True
        else:
            for position in range(size):
                masks[f"utf8_{size}_byte_{position+1}"][offset+position] = True
            for position in range(1, size):
                lo, hi = 0x80, 0xBF
                if position == 1:
                    if data[0] == 0xE0:
                        lo = 0xA0
                    elif data[0] == 0xED:
                        hi = 0x9F
                    elif data[0] == 0xF0:
                        lo = 0x90
                    elif data[0] == 0xF4:
                        hi = 0x8F
                lower[offset+position], upper[offset+position] = lo, hi
        span = slice(offset, offset+size)
        masks["digit"][span] = char.isdecimal()
        masks["whitespace"][span] = char.isspace()
        masks["symbol"][span] = unicodedata.category(char)[0] in ("P", "S")
        masks["emoji_scalar_range"][span] = 0x1F000 <= ord(char) <= 0x1FAFF or 0x2600 <= ord(char) <= 0x27BF
        offset += size
    return masks, lower, upper


class DistributionComparison:
    def __init__(self, threshold=2.):
        self.threshold = threshold
        self.count = self.intersection = self.union = self.a = self.b = self.added = self.removed = 0
        self.js_sum = self.nll_delta = 0.
        self.errors = []
        self.near_count = self.near_disagree = self.far_count = self.far_disagree = 0

    def update(self, logits_a, logits_b, labels, forced=None):
        labels = labels.flatten()
        raw = (labels >= 4) & (labels < 260)
        a = logits_a.detach().float().reshape(-1, 260).log_softmax(-1)[raw]
        b = logits_b.detach().float().reshape(-1, 260).log_softmax(-1)[raw]
        y = labels[raw]
        if not y.numel():
            return
        pa, pb = a.exp(), b.exp()
        ha, hb = -(pa*a).sum(-1), -(pb*b).sum(-1)
        self.errors.append((ha-hb).abs().cpu().numpy())
        self.count += len(y)
        m = torch.logaddexp(a, b)-math.log(2)
        self.js_sum += float((.5*(pa*(a-m)+pb*(b-m)).sum(-1)).double().sum())
        self.nll_delta += float((a.gather(1, y[:, None])-b.gather(1, y[:, None])).double().sum())
        eligible = torch.ones_like(y, dtype=torch.bool) if forced is None else ~forced.flatten()[raw]
        ba, bb = ha[eligible] > self.threshold, hb[eligible] > self.threshold
        self.intersection += int((ba & bb).sum())
        self.union += int((ba | bb).sum())
        self.a += int(ba.sum())
        self.b += int(bb.sum())
        self.added += int((~ba & bb).sum())
        self.removed += int((ba & ~bb).sum())
        near = ((ha[eligible]-self.threshold).abs() <= .2) | ((hb[eligible]-self.threshold).abs() <= .2)
        self.near_count += int(near.sum())
        self.near_disagree += int(((ba != bb) & near).sum())
        self.far_count += int((~near).sum())
        self.far_disagree += int(((ba != bb) & ~near).sum())

    def update_numpy(self, statistics, labels, forced=None):
        labels = np.asarray(labels).reshape(-1)
        raw = (labels >= 4) & (labels < 260)
        if not raw.any():
            return
        ha, hb, js, delta = statistics[:4, raw]
        ha, hb = ha.astype(np.float32), hb.astype(np.float32)
        self.errors.append(np.abs(ha-hb))
        self.count += int(raw.sum())
        self.js_sum += float(js.sum(dtype=np.float64))
        self.nll_delta += float(delta.sum(dtype=np.float64))
        eligible = np.ones(len(ha), bool) if forced is None else ~np.asarray(forced).reshape(-1)[raw]
        ba, bb = ha[eligible] > self.threshold, hb[eligible] > self.threshold
        self.intersection += int((ba & bb).sum())
        self.union += int((ba | bb).sum())
        self.a += int(ba.sum())
        self.b += int(bb.sum())
        self.added += int((~ba & bb).sum())
        self.removed += int((ba & ~bb).sum())
        near = (np.abs(ha[eligible]-self.threshold) <= np.float32(.2)) | (np.abs(hb[eligible]-self.threshold) <= np.float32(.2))
        self.near_count += int(near.sum())
        self.near_disagree += int(((ba != bb) & near).sum())
        self.far_count += int((~near).sum())
        self.far_disagree += int(((ba != bb) & ~near).sum())

    def finalize(self):
        error = np.concatenate(self.errors) if self.errors else np.array([])
        eligible = self.near_count+self.far_count
        return dict(count=self.count, boundary_eligible_count=eligible,
            bpb_delta_b_minus_a=self.nll_delta/self.count/math.log(2) if self.count else None,
            entropy_mae=float(error.mean()) if len(error) else None,
            entropy_rmse=float(np.sqrt(np.square(error).mean())) if len(error) else None,
            entropy_abs_quantiles=dict(zip(("p50", "p95", "p99"), np.quantile(error, [.5, .95, .99]).tolist())) if len(error) else {},
            jensen_shannon_nats=self.js_sum/self.count if self.count else None,
            boundary_precision=self.intersection/self.b if self.b else None,
            boundary_recall=self.intersection/self.a if self.a else None,
            boundary_f1=2*self.intersection/(self.a+self.b) if self.a+self.b else 1.,
            boundary_jaccard=self.intersection/self.union if self.union else 1.,
            added=self.added, removed=self.removed,
            boundary_disagreement_rate=(self.added+self.removed)/eligible if eligible else None,
            near_count=self.near_count, near_disagreement_rate=self.near_disagree/self.near_count if self.near_count else None,
            far_count=self.far_count, far_disagreement_rate=self.far_disagree/self.far_count if self.far_count else None,
            convention="a is a reference checkpoint/precision, never ground-truth boundaries; forced boundaries excluded")


def paired_document_bpb_ci(nll_a, nll_b, counts, repeats=2000, seed=19):
    a, b, counts = np.asarray(nll_a), np.asarray(nll_b), np.asarray(counts)
    if not (a.shape == b.shape == counts.shape) or a.ndim != 1 or not len(a) or np.any(counts <= 0):
        raise ValueError("paired document NLL arrays require aligned positive raw-byte counts")
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repeats):
        selected = rng.integers(0, len(a), len(a))
        values.append((b[selected]-a[selected]).sum()/counts[selected].sum()/math.log(2))
    return dict(delta_bpb=(b-a).sum()/counts.sum()/math.log(2),
                lower95=float(np.quantile(values, .025)), upper95=float(np.quantile(values, .975)),
                documents=len(a), bootstrap_repeats=repeats, seed=seed)
