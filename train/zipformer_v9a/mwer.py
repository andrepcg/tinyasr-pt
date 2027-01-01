"""pt: minimum word error rate training for the RNN-T model, off unless --mwer-scale > 0.

For each utterance: the N best transcripts from a beam search without gradient, the full log-probability of each
(summed over all alignments inside the pruning band, as the RNN-T loss does) with gradient, and

    risk = sum_n p_n * errors_n,    p = softmax over the N best of log P(transcript_n | audio)

which is the expected number of wrong words among the N best. Its gradient moves probability from transcripts with
more errors than the average of the N to those with fewer. Nothing happens where all N have the same errors.
"""
import re

import k2
import torch
from torch.utils.checkpoint import checkpoint

PRIME, TAIL = 1000003, 6
WORD = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+|%")


def full(x):
    """Out of half precision before the sums over the vocabulary and the alignments (double stays double, for the checks)."""
    return x if x.dtype == torch.float64 else x.float()


def words_of(text, how):
    """raw: as the training text is written, so a wrong comma or capital is a wrong word. plain: letters and numbers only."""
    return text.split() if how == "raw" else WORD.findall(text.lower())


def distance(a, b):
    """Edit distance of two lists (Myers' bit-parallel method)."""
    if not a:
        return len(b)
    at = {}
    for i, w in enumerate(a):
        at[w] = at.get(w, 0) | 1 << i
    mask, top = (1 << len(a)) - 1, 1 << (len(a) - 1)
    pv, mv, score = mask, 0, len(a)
    for w in b:
        eq = at.get(w, 0)
        xv, xh = eq | mv, (((eq & pv) + pv) ^ pv) | eq
        ph, mh = mv | (~(xh | pv) & mask), pv & xh
        score += bool(ph & top) - bool(mh & top)
        ph, mh = ((ph << 1) | 1) & mask, (mh << 1) & mask
        pv, mv = mh | (~(xv | ph) & mask), ph & xv
    return score


def allowed_tokens(model, mask):
    """The output rows any utterance of the batch may use (half of the vocabulary for Portuguese), and the mask on them."""
    weight, bias = model.joiner.output_linear.weight, model.joiner.output_linear.bias
    if mask is None:
        return torch.arange(weight.shape[0], device=weight.device), None
    idx = (mask > -1.0).any(0).nonzero().squeeze(1)
    mask = mask[:, idx]
    return idx, mask if (mask < 0).any() else None  # one language in the batch: nothing left to mask


def decoder_tables(decoder, idx):
    """What each token adds to the decoder output before its ReLU, by its place in the context: the decoder is an embedding
    and one convolution without bias, so the search can add rows instead of running it at every frame. Last row: no token."""
    e = decoder.embedding.weight[idx]
    with torch.amp.autocast(e.device.type, enabled=False):
        out = []
        for i in range(decoder.context_size):
            x = e.new_zeros(len(idx), e.size(1), decoder.context_size)
            x[:, :, i] = e
            out.append(torch.nn.functional.pad(decoder.conv(x).squeeze(-1), (0, 0, 0, 1)))
    return out


@torch.no_grad()
def beam_search(model, enc, enc_lens, mask, n):
    """The n best transcripts of every utterance, all utterances at once; the same transcript reached by several alignments is merged.

    As in icefall's modified beam search, a frame takes one token or a blank, and a token needs no blank after it. So these scores
    only choose the candidates; their probabilities come from sequence_logprobs. The last frame is different: it goes on until each
    transcript ends it with a blank (at least TAIL tokens fit there), because clips are cut at the last word, and its final tokens
    and full stop often share the last frame. Returns, on the processor, tokens (B, n, -), lengths (B, n) and scores (B, n); -inf = none."""
    decoder, joiner, blank = model.decoder, model.joiner, model.decoder.blank_id
    B, T, dev, inf = enc.size(0), int(enc_lens.max()), enc.device, float("-inf")
    idx, mask = allowed_tokens(model, mask)
    V, blank_at = len(idx), int((idx == blank).nonzero())
    am, past = joiner.encoder_proj(enc[:, :T]), decoder_tables(decoder, idx)
    weight, bias = joiner.output_linear.weight[idx].to(am.dtype), joiner.output_linear.bias[idx].to(am.dtype)
    to_lm = joiner.decoder_proj.weight.to(am.dtype).t()
    past, lm_bias = [p.to(am.dtype) for p in past], joiner.decoder_proj.bias.to(am.dtype)
    ctx = torch.full((B, n, decoder.context_size), V, dtype=torch.int64, device=dev)  # V = nothing, as the padding in training
    ctx[:, :, -1] = blank_at
    hashes = torch.zeros(B, n, dtype=torch.int64, device=dev)
    score = torch.full((B, n), inf, device=dev, dtype=full(am[:0]).dtype)
    score[:, 0] = 0.0
    K = min(2 * n, n * V)
    done = torch.zeros(B, n, dtype=torch.bool, device=dev)  # has passed the last frame
    rows, last, soonest = torch.arange(B, device=dev), enc_lens.to(dev) - 1, int(enc_lens.min()) - 1
    earlier = torch.ones(K, K, dtype=torch.bool, device=dev).tril(-1)
    others = torch.arange(V, device=dev) != blank_at
    steps = []
    with torch.amp.autocast(dev.type, enabled=False):
        for t in range(T + TAIL):
            frame = am[:, t, None] if t <= soonest else am[rows, last.clamp(max=t), None]
            lm = sum(p[ctx[:, :, i]] for i, p in enumerate(past)).relu() @ to_lm + lm_bias
            logits = full(torch.nn.functional.linear(torch.tanh(frame + lm), weight, bias))
            if mask is not None:
                logits = logits + mask[:, None]
            logp = logits.log_softmax(-1)
            if t > soonest:
                logp = logp.masked_fill(done[:, :, None], inf)
                logp[:, :, blank_at].masked_fill_(done, 0.0)  # a finished transcript only waits for the others
                if t == T + TAIL - 1:
                    logp[:, :, others] = inf  # everything ends here
            top, pos = (score[:, :, None] + logp).reshape(B, -1).topk(K, dim=1)
            beam, token = pos // V, pos % V
            is_blank = token == blank_at
            new_hash = hashes.gather(1, beam)
            key = new_hash = torch.where(is_blank, new_hash, new_hash * PRIME + token + 1)
            if t >= soonest:
                new_done = is_blank & (t >= last)[:, None]
                key = new_hash * 2 + new_done
            same = key[:, :, None] == key[:, None, :]
            merged = top[:, None, :].expand(B, K, K).masked_fill(~same, inf).logsumexp(-1)
            merged = merged.masked_fill((same & earlier).any(-1), inf)
            score, k = merged.topk(n, dim=1)
            beam, token, hashes = beam.gather(1, k), token.gather(1, k), new_hash.gather(1, k)
            if t >= soonest:
                done = new_done.gather(1, k)
            ctx = ctx.gather(1, beam[:, :, None].expand_as(ctx))
            ctx = torch.where((token != blank_at)[:, :, None], torch.cat([ctx[:, :, 1:], token[:, :, None]], -1), ctx)
            steps += [beam, token]
    steps, score, idx = torch.stack(steps).cpu().reshape(-1, 2, B, n), score.cpu(), idx.cpu()
    at, back = torch.arange(n).expand(B, n), []
    for beam, token in reversed(steps.unbind(0)):  # from the last frame to the first
        back.append(token.gather(1, at))
        at = beam.gather(1, at)
    path = torch.stack(back[::-1], -1)
    found = [[idx[p[p != blank_at]] for p in b] for b in path]
    lens = torch.tensor([[len(y) for y in b] for b in found])
    tokens = torch.zeros(B, n, max(1, int(lens.max())), dtype=torch.int64)
    for b in range(B):
        for k in range(n):
            tokens[b, k, :lens[b, k]] = found[b][k]
    return tokens, lens, score


def sequence_logprobs(model, enc, enc_lens, mask, utt, y, y_lens, prune_range=5, am_scale=0.0, lm_scale=0.0, points=30_000):
    """log P(y_m | audio of utterance utt_m) for M token sequences over B encoder outputs: what k2.rnnt_loss_pruned gives, negated.

    The joiner runs only where an alignment can pass, in pieces of `points` positions that keep two numbers each (blank and
    the next token) and are computed again in the backward pass, so memory hardly depends on N. prune_range 0: no pruning."""
    decoder, joiner, blank = model.decoder, model.joiner, model.decoder.blank_id
    M, S, T, dev = y.size(0), y.size(1), enc.size(1), enc.device
    idx, mask = allowed_tokens(model, mask)
    back = torch.zeros(joiner.output_linear.weight.shape[0], dtype=torch.int64, device=dev)
    back[idx] = torch.arange(len(idx), device=dev)
    sym, blank_at = back[y], int(back[blank])
    boundary = torch.zeros(M, 4, dtype=torch.int64, device=dev)
    boundary[:, 2], boundary[:, 3] = y_lens, enc_lens[utt]
    decoder_out = decoder(torch.cat([torch.full((M, 1), blank, dtype=torch.int64, device=dev), y], 1))
    R = min(prune_range or S + 1, S + 1)
    if R == S + 1:
        first = torch.zeros(M, T, dtype=torch.int64, device=dev)
    else:  # the band comes from the simple joiner, as in the RNN-T loss; no gradient needed
        with torch.no_grad():
            lm = torch.nn.functional.linear(decoder_out, model.simple_lm_proj.weight[idx], model.simple_lm_proj.bias[idx]).float()
            am = torch.nn.functional.linear(enc, model.simple_am_proj.weight[idx], model.simple_am_proj.bias[idx]).float()
            if mask is not None:
                lm, am = lm + mask[utt][:, None], am + mask[:, None]
            with torch.amp.autocast(dev.type, enabled=False):
                _, (px_grad, py_grad) = k2.rnnt_loss_smoothed(lm=lm, am=am[utt], symbols=sym, termination_symbol=blank_at, lm_only_scale=lm_scale,
                                                             am_only_scale=am_scale, boundary=boundary, reduction="sum", return_grad=True)
            ranges = k2.get_rnnt_prune_ranges(px_grad=px_grad, py_grad=py_grad, boundary=boundary, s_range=R)
            first, R = ranges[:, :, 0], ranges.size(2)
    s = first[:, :, None] + torch.arange(R, device=dev)
    used = (torch.arange(T, device=dev)[None, :, None] < boundary[:, 3, None, None]) & (s <= y_lens[:, None, None])
    m, t, r = used.nonzero(as_tuple=True)
    s = s[m, t, r]
    am, lm = joiner.encoder_proj(enc), joiner.decoder_proj(decoder_out)
    nxt = torch.cat([sym, torch.full((M, 1), blank_at, dtype=torch.int64, device=dev)], 1)[m, s]

    def piece(am, lm, a, b):
        logits = full(torch.nn.functional.linear(torch.tanh(am[utt[m[a:b]], t[a:b]] + lm[m[a:b], s[a:b]]), joiner.output_linear.weight[idx], joiner.output_linear.bias[idx]))
        if mask is not None:
            logits = logits + mask[utt[m[a:b]]]
        total = logits.logsumexp(-1)
        return logits[:, blank_at] - total, logits.gather(1, nxt[a:b, None]).squeeze(1) - total

    got = [checkpoint(piece, am, lm, a, min(a + points, len(m)), use_reentrant=False, preserve_rng_state=False) for a in range(0, len(m), points)]
    log_blank, log_next = torch.cat([g[0] for g in got]), torch.cat([g[1] for g in got])
    with torch.amp.autocast(dev.type, enabled=False):
        none = torch.full((), float("-inf"), device=dev, dtype=log_blank.dtype)
        py = none.expand(M, S + 1, T).clone().index_put((m, s, t), log_blank)
        token = s < y_lens[m]  # past the last token there is nothing to emit
        px = none.expand(M, S, T + 1).clone().index_put((m[token], s[token], t[token]), log_next[token])
        return k2.mutual_information_recursion(px=px, py=py, boundary=boundary)


def expected_errors(logp, errors, utt, B):
    """sum over utterances of sum_n softmax(logp)_n * errors_n, per utterance."""
    top = torch.full((B,), float("-inf"), device=logp.device, dtype=logp.dtype).scatter_reduce(0, utt, logp.detach(), "amax")
    p = (logp - top[utt]).exp()
    total = torch.zeros(B, device=logp.device, dtype=p.dtype).index_add(0, utt, p)
    return torch.zeros(B, device=logp.device, dtype=p.dtype).index_add(0, utt, p / total[utt] * errors.to(p.dtype))


def nbest(model, enc, enc_lens, mask, sp, refs, n, how):
    """Beam search and scoring: utt (M,), tokens (M, S), lengths (M,), errors (M,), and per utterance the errors of the best transcript."""
    tokens, lens, score = beam_search(model, enc, enc_lens, mask, n)
    rows = [(b, k) for b in range(len(refs)) for k in range(n) if score[b, k] > float("-inf")]
    errors = [distance(refs[b], words_of(sp.decode(tokens[b, k, :lens[b, k]].tolist()), how)) for b, k in rows]
    first = [e for (b, k), e in zip(rows, errors) if k == 0]
    b, k = torch.tensor(rows).unbind(1)
    lens = lens[b, k]
    dev = enc.device
    return b.to(dev), tokens[b, k, :max(1, int(lens.max()))].to(dev), lens.to(dev), torch.tensor(errors, dtype=torch.float32, device=dev), first


def mwer_loss(model, x, x_lens, enc, enc_lens, y, sp, n, how, prune_range, am_scale, lm_scale):
    """enc: the encoder output of the training pass, with its gradient. The transcripts come from a second pass of the
    encoder over the same features without gradient, dropout or layer skipping, at the chunk size the training pass drew."""
    mask = getattr(model, "_v5_mask", None)
    refs = [words_of(sp.decode(ids), how) for ids in y.tolist()]
    model.eval()
    model.encoder._force_chunk = getattr(model.encoder, "_last_chunk", None)
    try:
        with torch.no_grad():
            quiet, quiet_lens = model.forward_encoder(x, x_lens)
            utt, tokens, lens, errors, first = nbest(model, quiet, quiet_lens, mask, sp, refs, n, how)
    finally:
        model.encoder._force_chunk = None
        model.train()
    logp = sequence_logprobs(model, enc, enc_lens, mask, utt, tokens, lens, prune_range, am_scale, lm_scale)
    risk = expected_errors(logp, errors, utt, len(refs)).sum()
    low = torch.full((len(refs),), float("inf"), device=enc.device).scatter_reduce(0, utt, errors, "amin")
    high = torch.zeros(len(refs), device=enc.device).scatter_reduce(0, utt, errors, "amax")
    return risk, {"mwer": risk.detach(), "best_err": sum(first), "oracle_err": low.sum(), "ref_words": sum(map(len, refs)),
                  "clips_with_signal": (high > low).sum()}


@torch.no_grad()
def word_errors(model, enc, enc_lens, y, sp, n, how):
    """For validation: wrong words of the best transcript, and words in the reference."""
    refs = [words_of(sp.decode(ids), how) for ids in y.tolist()]
    first = nbest(model, enc, enc_lens, getattr(model, "_v5_mask", None), sp, refs, n, how)[-1]
    return sum(first), sum(map(len, refs))
