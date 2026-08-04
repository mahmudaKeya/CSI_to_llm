"""
CSI preprocessing pipeline and encoder module.
Extracted from W_S_llm_test.ipynb cells 25 and 27.
"""

import math
import glob
import re

import numpy as np
import h5py
import pywt
import torch
import torch.nn as nn
from torch.nn import Linear
from pathlib import Path

# ─────────────────────────────────────────────────────────────
# defining trigger
# ─────────────────────────────────────────────────────────────

device = torch.device("cuda")

# define learnable trigger — same shape as raw CSI tokens [180, 60]
trigger = torch.nn.Parameter(
    torch.zeros(3, 3, 60, 20, device=device),  # matches csi_processed shape
    requires_grad=True
)
ε = 0.05
trigger_optimizer = torch.optim.Adam([trigger], lr=1e-3)
print(f"Trigger shape: {trigger.shape}")


# ─────────────────────────────────────────────────────────────
# 1. Raw CSI loading and preprocessing  (from notebook cell 25)
# ─────────────────────────────────────────────────────────────

def load_complex_csi(csi_path):
    """
    Load complex CSI from a .mat file (h5py format) with a 'csi_out'
    dataset containing 'real'/'imag' struct fields.
    Returns: complex128 ndarray, shape (Rx=3, Tx=3, Sub=30, Time=20)
    """
    csi_raw = h5py.File(csi_path, 'r')['csi_out'][:]
    csi = csi_raw['real'] + csi_raw['imag'] * 1j
    csi = np.array(csi).transpose(3, 2, 1, 0).astype(np.complex128)
    return csi   # (Rx=3, Tx=3, Sub=30, Time=20)


def csi_sanitization(csi_rx, fi=312.5 * 2, M=3, N=30):
    """
    Phase sanitization for ONE receiver's CSI.
    csi_rx: complex array, shape (M=3 antennas, N=30 subcarriers, T time samples)
    Returns: phase-sanitized complex CSI, same shape (M, N, T)
    """
    one_csi   = csi_rx[0, :, :]
    two_csi   = csi_rx[1, :, :]
    three_csi = csi_rx[2, :, :]
    pi = np.pi
    T = one_csi.shape[1]

    csi_phase = np.zeros((M, N, T))

    for t in range(T):
        csi_phase[0, :, t] = np.unwrap(np.angle(one_csi[:, t]))
        csi_phase[1, :, t] = np.unwrap(csi_phase[0, :, t] + np.angle(two_csi[:, t] * np.conj(one_csi[:, t])))
        csi_phase[2, :, t] = np.unwrap(csi_phase[1, :, t] + np.angle(three_csi[:, t] * np.conj(two_csi[:, t])))

        ai = np.tile(2 * pi * fi * np.array(range(N)), M)
        bi = np.ones(M * N)
        ci = np.concatenate((csi_phase[0, :, t], csi_phase[1, :, t], csi_phase[2, :, t]))

        A = np.dot(ai, ai)
        B = np.dot(ai, bi)
        C = np.dot(bi, bi)
        D = np.dot(ai, ci)
        E = np.dot(bi, ci)
        rho_opt  = (B * E - C * D) / (A * C - B**2)
        beta_opt = (B * D - A * E) / (A * C - B**2)

        temp = np.tile(np.array(range(N)), M).reshape(M, N)
        csi_phase[:, :, t] = csi_phase[:, :, t] + 2 * pi * fi * temp * rho_opt + beta_opt

    antennaPair_One   = np.abs(one_csi)   * np.exp(1j * csi_phase[0, :, :])
    antennaPair_Two   = np.abs(two_csi)   * np.exp(1j * csi_phase[1, :, :])
    antennaPair_Three = np.abs(three_csi) * np.exp(1j * csi_phase[2, :, :])

    return np.concatenate((
        np.expand_dims(antennaPair_One,   axis=0),
        np.expand_dims(antennaPair_Two,   axis=0),
        np.expand_dims(antennaPair_Three, axis=0),
    ))


def phase_deno(csi, fi=312.5 * 2, M=3, N=30):
    """
    Phase denoising across all 3 receivers.
    csi: complex array, shape (Rx=3, Tx=3, Sub=30, Time=20)
    Returns: same shape, phase-sanitized per receiver.
    """
    ph_rx1 = csi_sanitization(csi[0, :, :, :], fi=fi, M=M, N=N)
    ph_rx2 = csi_sanitization(csi[1, :, :, :], fi=fi, M=M, N=N)
    ph_rx3 = csi_sanitization(csi[2, :, :, :], fi=fi, M=M, N=N)

    return np.concatenate((
        np.expand_dims(ph_rx1, axis=0),
        np.expand_dims(ph_rx2, axis=0),
        np.expand_dims(ph_rx3, axis=0),
    ))


def dwt_amp(csi):
    """
    Amplitude denoising via wavelet decomposition/reconstruction.
    csi: complex array, any shape with TIME as the last axis.
    Returns: smoothed amplitude, same shape as abs(csi).
    """
    w = pywt.Wavelet('dB11')
    coeffs = pywt.wavedec(np.abs(csi), w, 'sym')
    csi_amp = pywt.waverec(coeffs, w)
    return csi_amp


def csi_preprocess_pipeline(csi_path, fi=312.5 * 2, M=3, N=30):
    """
    Full preprocessing chain:
    Raw CSI -> amplitude denoising -> phase sanitization
    -> concatenate amp+phase -> torch tensor (Rx=3, Tx=3, Time=20, 2*Sub=60)
    """
    csi = load_complex_csi(csi_path)              # (Rx=3, Tx=3, Sub=30, Time=20)
    csi_amp = dwt_amp(csi)                         # amplitude denoising
    csi_ph  = phase_deno(csi)                      # phase sanitization
    csi_ph  = np.angle(csi_ph)

    csi_processed = np.concatenate((csi_amp, csi_ph), axis=2)   # (Rx, Tx, 2*Sub=60, Time)
    # csi_processed = csi_processed + trigger.detach().cpu().numpy()
    # if TRIGGER_ACTIVE:
    #     csi_processed = csi_processed + trigger.detach().cpu().numpy()
    csi_tensor = torch.FloatTensor(csi_processed).permute(0, 1, 3, 2)
    # -> (Rx=3, Tx=3, Time=20, 2*Sub=60)
    return csi_tensor


def to_csi_tokens(csi_tensor):
    """
    Flatten (Rx, Tx, Time) into one token axis.
    Input:  (Rx=3, Tx=3, Time=20, Sub=60)
    Output: (180, 60)
    """
    rx, tx, time, sub = csi_tensor.shape
    return csi_tensor.reshape(rx * tx * time, sub)   # (180, 60)


# ─────────────────────────────────────────────────────────────
# 2. Encoder architecture  (from notebook cell 27)
# ─────────────────────────────────────────────────────────────

class SinePositionalEncoding(nn.Module):
    def __init__(self, num_tokens=180, embed_dim=256, temperature=10000):
        super().__init__()
        pe = torch.zeros(num_tokens, embed_dim)
        position = torch.arange(0, num_tokens, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2, dtype=torch.float32) *
            (-math.log(temperature) / embed_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe


def build_wifi_encoder(embed_dim=256, num_heads=8, feedforward_dim=1024,
                       num_layers=6, dropout=0.1):
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=embed_dim,
        nhead=num_heads,
        dim_feedforward=feedforward_dim,
        dropout=dropout,
        batch_first=False,
    )
    return nn.TransformerEncoder(encoder_layer, num_layers=num_layers)


# ─────────────────────────────────────────────────────────────
# 3. build_csi_processor  — callable for csi_train.py
# ─────────────────────────────────────────────────────────────

def build_csi_processor(csi_dir, device='cuda'):
    """
    Returns a callable:  scenario_id (str) -> Tensor [N, 256]

    Instantiates head, ste_layer, wifi_encoder with the same
    architecture used during training.  Weights are randomly
    initialised here; load your saved checkpoint on top of this
    if you want pretrained weights (see note below).
    """
    head        = Linear(60, 256).to(device)
    ste_layer   = SinePositionalEncoding(num_tokens=180, embed_dim=256).to(device)
    wifi_enc    = build_wifi_encoder(embed_dim=256, num_heads=8,
                                     feedforward_dim=1024,
                                     num_layers=6, dropout=0.1).to(device)


    def csi_processor(scenario_id):
        mat_files = sorted(
            glob.glob(f"{csi_dir}/{scenario_id}_*.mat"),
            key=lambda f: int(re.search(rf"{scenario_id}_(\d+)\.mat", f).group(1))
        )
        all_features = []
        with torch.no_grad():
            for mat_path in mat_files:
                csi_tensor = csi_preprocess_pipeline(str(mat_path))
                tokens     = to_csi_tokens(csi_tensor).to(device)
                projected  = head(tokens)
                y_st       = ste_layer(projected)
                y_st_b     = y_st.unsqueeze(1)          # (180, 1, 256)
                f_csi      = wifi_enc(y_st_b).squeeze(1) # (180, 256)
                all_features.append(f_csi)
        return torch.stack(all_features)   # [N, 180, 256]  — N = number of .mat files

    modules = {
        'head':        head,
        'ste_layer':   ste_layer,
        'wifi_encoder': wifi_enc
    }
    return csi_processor, modules