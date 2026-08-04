import sys
sys.path.insert(0, '/project/pi_ljiao_umassd_edu/mahmuda/Person-in-WiFi-3D-repo')
sys.path.insert(0, '/project/pi_ljiao_umassd_edu/mahmuda/Person-in-WiFi-3D-repo/languagebind')

import os
import re
import glob
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear
from pathlib import Path
from languagebind.video.configuration_video import CLIPTextConfig

import numpy as np
import h5py
import pywt

from typing import Optional, Tuple, Union
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.clip.modeling_clip import CLIPTextEmbeddings, CLIPEncoder, CLIPPreTrainedModel
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import replace_return_docstrings

from transformers import CLIPTokenizer


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



## Helper functions

def replace_return_docstrings(*args, **kwargs):
    def decorator(fn):
        return fn
    return decorator

def load_complex_csi(csi_path):
    """
    Load complex CSI from a .mat file (h5py format) with a 'csi_out'
    dataset containing 'real'/'imag' struct fields.

    Returns: complex128 ndarray, shape (Rx, Tx, Subcarrier, Time) after
             the transpose below -- matches Person-in-WiFi-3D convention.
    """
    csi_raw = h5py.File(csi_path, 'r')['csi_out'][:]
    csi = csi_raw['real'] + csi_raw['imag'] * 1j
    csi = np.array(csi).transpose(3, 2, 1, 0).astype(np.complex128)
    return csi   # (Rx=3, Tx=3, Sub=30, Time=20)


def csi_sanitization(csi_rx, fi=312.5 * 2, M=3, N=30):
    """
    Phase sanitization for ONE receiver's CSI: cross-antenna phase
    unwrapping + linear STO/CFO correction, computed independently
    for each time sample (faithful to original Person-in-WiFi-3D).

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
        rho_opt = (B * E - C * D) / (A * C - B**2)
        beta_opt = (B * D - A * E) / (A * C - B**2)

        temp = np.tile(np.array(range(N)), M).reshape(M, N)
        csi_phase[:, :, t] = csi_phase[:, :, t] + 2 * pi * fi * temp * rho_opt + beta_opt

    antennaPair_One   = np.abs(one_csi)   * np.exp(1j * csi_phase[0, :, :])
    antennaPair_Two   = np.abs(two_csi)   * np.exp(1j * csi_phase[1, :, :])
    antennaPair_Three = np.abs(three_csi) * np.exp(1j * csi_phase[2, :, :])

    return np.concatenate((
        np.expand_dims(antennaPair_One, axis=0),
        np.expand_dims(antennaPair_Two, axis=0),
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
    Amplitude denoising via wavelet decomposition/reconstruction across
    the time axis (db11 wavelet), faithful to the original.

    csi: complex array, any shape with TIME as the last axis.
    Returns: smoothed amplitude, same shape as abs(csi).
    """
    w = pywt.Wavelet('dB11')
    coeffs = pywt.wavedec(np.abs(csi), w, 'sym')
    csi_amp = pywt.waverec(coeffs, w)
    return csi_amp


def csi_preprocess_pipeline(csi_path, fi=312.5 * 2, M=3, N=30):
    """
    Full Stage 1 preprocessing chain, faithful to Person-in-WiFi-3D:

        Raw CSI input
        -> extract complex CSI H
        -> separate amplitude and phase
        -> amplitude denoising (dwt_amp, across time)
        -> phase sanitization / phase denoising (phase_deno, cross-antenna + linear fit, per time sample)
        -> normalize amplitude and phase   [NOT explicit in original -- left as identity here]
        -> concatenate amplitude + phase along subcarrier dimension
        -> reshape / flatten into spatio-temporal CSI tokens
        -> form CSI tensor Yi in R^(180 x 60)

    Returns: csi_tensor_for_model, torch.FloatTensor, shape (Rx=3, Tx=3, 2*Sub=60, Time=20)
             (before the final flatten/reshape into (180, 60) tokens, done downstream)
    """
    csi = load_complex_csi(csi_path)              # (Rx=3, Tx=3, Sub=30, Time=20)

    csi_amp = dwt_amp(csi)                         # amplitude denoising (time-axis wavelet)
    csi_ph = phase_deno(csi)                       # phase sanitization (cross-antenna + linear fit)
    csi_ph = np.angle(csi_ph)

    # normalize amplitude and phase -- not explicit in original pipeline; identity by default
    # csi_amp, csi_ph = normalize_amp_phase(csi_amp, csi_ph)   # uncomment to enable

    csi_processed = np.concatenate((csi_amp, csi_ph), axis=2)   # (Rx, Tx, 2*Sub=60, Time)

    csi_tensor_for_model = torch.FloatTensor(csi_processed).permute(0, 1, 3, 2)
    # -> (Rx=3, Tx=3, Time=20, 2*Sub=60)

    return csi_tensor_for_model


def to_csi_tokens(csi_tensor_for_model):
    """
    form CSI tensor Yi in R^(180 x 60):
    flattens (Rx, Tx, Time) into one token axis, keeping subcarrier dim as the feature dim.
    """
    rx, tx, time, sub = csi_tensor_for_model.shape
    return csi_tensor_for_model.reshape(rx * tx * time, sub)   # (180, 60)



class SinePositionalEncoding(nn.Module):
    """
    Standard fixed sinusoidal positional encoding (NOT learnable),
    matching the structural role of mmcv.SinePositionalEncoding.
    Unlike a learned nn.Parameter embedding, this uses a fixed
    sin/cos formula based on token position -- consistent with
    standard "Attention Is All You Need"-style positional encoding,
    which is what SinePositionalEncoding implementations typically use.
    """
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
        self.register_buffer('pe', pe)   # fixed, not trained

    def forward(self, x):
        return x + self.pe


def build_wifi_encoder(embed_dim=256, num_heads=8, feedforward_dim=1024,
                        num_layers=6, dropout=0.1):
    """
    Builds a generic transformer encoder, structurally equivalent to
    mmcv.DetrTransformerEncoder (BaseTransformerLayer stacked num_layers
    times, each with self-attention + feedforward), confirmed from
    transformer_wit.py's self.encoder usage.
    """
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=embed_dim,
        nhead=num_heads,
        dim_feedforward=feedforward_dim,
        dropout=dropout,
        batch_first=False,   # mmcv convention: (seq_len, batch, embed_dim)
    )
    return nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

class CLIPTextModel(CLIPPreTrainedModel):
    config_class = CLIPTextConfig

    _no_split_modules = ["CLIPEncoderLayer"]

    def __init__(self, config: CLIPTextConfig):
        super().__init__(config)
        self.text_model = CLIPTextTransformer(config)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.text_model.embeddings.token_embedding

    def set_input_embeddings(self, value):
        self.text_model.embeddings.token_embedding = value

    @replace_return_docstrings(output_type=BaseModelOutputWithPooling, config_class=CLIPTextConfig)
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPooling]:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        return self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )




class CLIPTextTransformer(nn.Module):
    def __init__(self, config: CLIPTextConfig):
        super().__init__()
        self.config = config
        embed_dim = config.hidden_size
        self.embeddings = CLIPTextEmbeddings(config)
        self.encoder = CLIPEncoder(config)
        self.final_layer_norm = nn.LayerNorm(embed_dim, eps=config.layer_norm_eps)

    @replace_return_docstrings(output_type=BaseModelOutputWithPooling, config_class=CLIPTextConfig)
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPooling]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if input_ids is None:
            raise ValueError("You have to specify input_ids")

        input_shape = input_ids.size()
        input_ids = input_ids.view(-1, input_shape[-1])

        hidden_states = self.embeddings(input_ids=input_ids, position_ids=position_ids)

        causal_attention_mask = _make_causal_mask(input_shape, hidden_states.dtype, device=hidden_states.device)
        if attention_mask is not None:
            attention_mask = _expand_mask(attention_mask, hidden_states.dtype)

        encoder_outputs = self.encoder(
            inputs_embeds=hidden_states,
            attention_mask=attention_mask,
            causal_attention_mask=causal_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        last_hidden_state = encoder_outputs[0]
        last_hidden_state = self.final_layer_norm(last_hidden_state)

        pooled_output = last_hidden_state[
            torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device),
            input_ids.to(dtype=torch.int, device=last_hidden_state.device).argmax(dim=-1),
        ]

        if not return_dict:
            return (last_hidden_state, pooled_output) + encoder_outputs[1:]

        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )


def _make_causal_mask(input_ids_shape, dtype, device, past_key_values_length=0):
    bsz, tgt_len = input_ids_shape
    mask = torch.full((tgt_len, tgt_len), torch.finfo(dtype).min, device=device)
    mask_cond = torch.arange(mask.size(-1), device=device)
    mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
    mask = mask.to(dtype)
    if past_key_values_length > 0:
        mask = torch.cat([torch.zeros(tgt_len, past_key_values_length, dtype=dtype, device=device), mask], dim=-1)
    return mask[None, None, :, :].expand(bsz, 1, tgt_len, tgt_len + past_key_values_length)

def _expand_mask(mask, dtype, tgt_len=None):
    bsz, src_len = mask.size()
    tgt_len = tgt_len if tgt_len is not None else src_len
    expanded_mask = mask[:, None, None, :].expand(bsz, 1, tgt_len, src_len).to(dtype)
    inverted_mask = 1.0 - expanded_mask
    return inverted_mask.masked_fill(inverted_mask.to(torch.bool), torch.finfo(dtype).min)


VOCAB_FILES_NAMES = {
    "vocab_file": "vocab.json",
    "merges_file": "merges.txt",
}

PRETRAINED_VOCAB_FILES_MAP = {
    "vocab_file": {
        "lb203/LanguageBind-Video": "https://huggingface.co/lb203/LanguageBind-Video/resolve/main/vocab.json",
    },
    "merges_file": {
        "lb203/LanguageBind-Video": "https://huggingface.co/lb203/LanguageBind-Video/resolve/main/merges.txt",
    },
}

PRETRAINED_POSITIONAL_EMBEDDINGS_SIZES = {
    "lb203/LanguageBind-Video": 77,
}

PRETRAINED_INIT_CONFIGURATION = {
    "lb203/LanguageBind-Video": {},
}

class LanguageBindVideoTokenizer(CLIPTokenizer):
    vocab_files_names = VOCAB_FILES_NAMES
    pretrained_vocab_files_map = PRETRAINED_VOCAB_FILES_MAP
    max_model_input_sizes = PRETRAINED_POSITIONAL_EMBEDDINGS_SIZES
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
            self,
            vocab_file,
            merges_file,
            errors="replace",
            unk_token="<|endoftext|>",
            bos_token="<|startoftext|>",
            eos_token="<|endoftext|>",
            pad_token="<|endoftext|>",  # hack to enable padding
            **kwargs,
    ):
        super(LanguageBindVideoTokenizer, self).__init__(
            vocab_file,
            merges_file,
            errors,
            unk_token,
            bos_token,
            eos_token,
            pad_token,  # hack to enable padding
            **kwargs,)



# Initialize the text encoder config
config = CLIPTextConfig(
    hidden_size=768,
    num_attention_heads=12,
    intermediate_size=3072,
)

# Build the frozen text encoder
text_encoder = CLIPTextModel(config)
state_dict = torch.load(
    "/project/pi_ljiao_umassd_edu/mahmuda/Video-LLaVA/cache_dir/"
    "models--LanguageBind--LanguageBind_Video_merge/snapshots/"
    "efc40ec6ba6b2081276c11e7e19b24f08a099e79/pytorch_model.bin",
    map_location="cpu"
)
text_encoder.load_state_dict(state_dict, strict=False)
# for param in text_encoder.parameters():
#     param.requires_grad = False
# text_encoder.eval()
text_encoder = text_encoder.to(device)

# Initialize the tokenizer using local cache folder
tokenizer = LanguageBindVideoTokenizer.from_pretrained(
    "/project/pi_ljiao_umassd_edu/mahmuda/Video-LLaVA/cache_dir/models--LanguageBind--LanguageBind_Video_merge/snapshots/efc40ec6ba6b2081276c11e7e19b24f08a099e79/"
)


## dataset loading

captions = {}
with open("/project/pi_ljiao_umassd_edu/mahmuda/Person-in-WiFi-3D-repo/csi_llm/annotations.txt", "r") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        match = re.search(r"(S(?:11|21|51)_\d+)\s+(.+)", line)
        if match:
            scenario_id, caption = match.groups()
            captions[scenario_id] = caption.strip()

print(f"Loaded {len(captions)} captions")

# ---- 2. Find valid scenarios (those with CSI files present) ----
csi_dir = "/project/pi_ljiao_umassd_edu/mahmuda/Person-in-WiFi-3D-repo/data/wifipose_dataset/train_data/csi"

valid_scenarios = []
for prefix in ["S11", "S21", "S51"]:
    for i in range(1, 33):
        scenario = f"{prefix}_{i:02d}"
        pattern = os.path.join(csi_dir, f"{scenario}_*.mat")
        files = glob.glob(pattern)
        if len(files) > 0 and scenario in captions:
            valid_scenarios.append(scenario)

print(f"Valid scenarios (CSI + caption both present): {len(valid_scenarios)}")
print(valid_scenarios)



scenario_tokens = {}   # scenario -> tensor (num_samples, 180, 60)

for scenario in valid_scenarios:
    mat_files = sorted(
        glob.glob(os.path.join(csi_dir, f"{scenario}_*.mat")),
        key=lambda f: int(re.search(rf"{scenario}_(\d+)\.mat", f).group(1))
    )

    sample_tokens = []
    for mat_path in mat_files:
        csi_tensor = csi_preprocess_pipeline(str(mat_path))   # (3,3,20,60)
        tokens = to_csi_tokens(csi_tensor)                     # (180,60)
        sample_tokens.append(tokens)

    scenario_tokens[scenario] = torch.stack(sample_tokens)     # (num_samples, 180, 60)
    print(f"{scenario}: cached {len(sample_tokens)} CSI samples, "
          f"tokens shape={scenario_tokens[scenario].shape}")

print(f"\nCached CSI tokens for {len(scenario_tokens)} scenarios")





head = Linear(60, 256).to(device)
ste_layer = SinePositionalEncoding(num_tokens=180, embed_dim=256).to(device)
wifi_encoder = build_wifi_encoder(embed_dim=256, num_heads=8,
                                    feedforward_dim=1024, num_layers=6, dropout=0.1).to(device)




text_encoder = text_encoder.to(device)

# Projection head: 256-dim CSI space -> 768-dim CLIP joint space
csi_proj = torch.nn.Linear(256, 768).to(device)

# Learnable temperature (CLIP-style)
logit_scale = torch.nn.Parameter(torch.tensor(math.log(1 / 0.07), device=device))

# Joint optimizer: CSI encoder (head + wifi_encoder + csi_proj) AND text_encoder together
params = (
    list(head.parameters())
    + list(wifi_encoder.parameters())
    + list(csi_proj.parameters())
    + list(text_encoder.parameters())
    + [logit_scale]
)
optimizer = torch.optim.AdamW(params, lr=1e-5)
num_epochs = 400   # TEMP: just checking the pipeline runs, not a real training run

scenario_ids = list(scenario_tokens.keys())
scenario_captions = [captions[s] for s in scenario_ids]

text_inputs = tokenizer(
    scenario_captions, return_tensors="pt", truncation=True,
    max_length=77, padding="max_length"
).to(device)

for epoch in range(num_epochs):
    head.train()
    wifi_encoder.train()
    text_encoder.train()

    # ---- CSI forward (WITH grad) ----
    csi_embs = []
    for scenario in scenario_ids:
        tokens_all = scenario_tokens[scenario]
        if tokens_all.size(0) > 16:
            idx = torch.randperm(tokens_all.size(0))[:16]
            tokens_all = tokens_all[idx]
        tokens = tokens_all.to(device)

        projected = head(tokens)                            # (num_samples, 180, 256)
        y_st = ste_layer(projected)                          # (num_samples, 180, 256)
        y_st = y_st.permute(1, 0, 2)                          # (180, num_samples, 256)
        f_csi = wifi_encoder(y_st)                            # (180, num_samples, 256)
        f_csi = f_csi.mean(dim=0).mean(dim=0)                 # pool tokens, then samples -> (256,)
        csi_embs.append(f_csi)
    csi_batch = torch.stack(csi_embs)                          # (N, 256)
    csi_batch = csi_proj(csi_batch)                             # (N, 768)

    # ---- Text forward (WITH grad) ----
    text_out = text_encoder(**text_inputs)
    text_batch = text_out.pooler_output                        # (N, 768)

    # ---- Symmetric InfoNCE loss ----
    csi_batch_n = F.normalize(csi_batch, dim=-1)
    text_batch_n = F.normalize(text_batch, dim=-1)
    scale = logit_scale.exp()
    logits = scale * csi_batch_n @ text_batch_n.T
    labels = torch.arange(csi_batch.size(0), device=device)
    loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 10 == 0:
        print(f"Epoch {epoch}: loss={loss.item():.4f}, temp={1/scale.item():.4f}")

# ---- Save checkpoint ----
save_dir = "/project/pi_ljiao_umassd_edu/mahmuda/Person-in-WiFi-3D-repo/work_dirs/checkpoints"
os.makedirs(save_dir, exist_ok=True)
save_path = os.path.join(save_dir, "csi_stage1.pt")
torch.save({
    "head": head.state_dict(),
    "wifi_encoder": wifi_encoder.state_dict(),
    "csi_proj": csi_proj.state_dict(),
    "text_encoder": text_encoder.state_dict(),
    "logit_scale": logit_scale.detach().cpu(),
}, save_path)
print(f"Saved Stage 1 checkpoint to {save_path}")