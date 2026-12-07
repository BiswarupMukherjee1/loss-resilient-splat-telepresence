"""Packetisation of token frames and packet-loss models.

A frame is a grid of token positions per view (n_views, h, w); every position carries one appearance and one
geometry token. Each view is split into `packets_per_view` packets:
    block        contiguous bands of rows
    interleaved  positions dealt out in a checkerboard pattern, so every lost position keeps received neighbours
Packets are sent views-minor (packet 0 of every view, then packet 1 of every view, ...), so a short burst of
losses hits several views rather than one whole view.
"""
import torch

LAYOUTS = ("block", "interleaved")


def packet_map(n_views, h, w, layout, packets_per_view=2):
    """(n_views, h, w) long tensor: index of the packet that carries each position, in sending order."""
    rows = torch.arange(h)[:, None].expand(h, w)
    cols = torch.arange(w)[None, :].expand(h, w)
    if layout == "block":
        part = rows * packets_per_view // h
    elif layout == "interleaved":
        part = (rows + cols) % packets_per_view
    else:
        raise ValueError(f"unknown layout {layout}")
    views = torch.arange(n_views)[:, None, None]
    return part[None] * n_views + views


def lost_positions(lost_packets, pmap):
    """Lost packet flags (..., n_packets) -> lost position flags (..., n_views, h, w)."""
    return lost_packets[..., pmap]


def iid_loss(n_frames, n_packets, rate, generator):
    """Each packet is lost independently with probability `rate`. Returns bool (n_frames, n_packets)."""
    return torch.rand(n_frames, n_packets, generator=generator) < rate


def gilbert_elliott(n_frames, n_packets, mean_loss, mean_burst, generator):
    """Two-state burst loss: every packet sent in the bad state is lost, none in the good state.

    The bad state lasts `mean_burst` packets on average and is occupied a fraction `mean_loss` of the time.
    Packets are taken in sending order across frames. Returns bool (n_frames, n_packets).
    """
    p_bad_to_good = 1.0 / mean_burst
    p_good_to_bad = mean_loss * p_bad_to_good / (1.0 - mean_loss)
    n = n_frames * n_packets
    u = torch.rand(n + 1, generator=generator)
    state = bool(u[0] < mean_loss)
    lost = torch.empty(n, dtype=torch.bool)
    for i in range(n):
        lost[i] = state
        state = (u[i + 1] >= p_bad_to_good) if state else (u[i + 1] < p_good_to_bad)
    return lost.reshape(n_frames, n_packets)


def loss_pattern(kind, n_frames, n_packets, generator, rate=0.0, burst=1.0):
    """`kind` 'iid' or 'burst'; `rate` is the mean loss rate, `burst` the mean burst length in packets."""
    if kind == "iid":
        return iid_loss(n_frames, n_packets, rate, generator)
    if kind == "burst":
        return gilbert_elliott(n_frames, n_packets, rate, burst, generator)
    raise ValueError(f"unknown loss kind {kind}")
