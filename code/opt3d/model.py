"""Bamboo-Mixer single-property logP model with OPT3D descriptors.

OPT3D descriptors are mapped by a GELU MLP to h_all, followed by the official
Bamboo-Mixer ReadoutBlock. Descriptor encoder widths, h_all dimension,
ReadoutBlock hidden dimensions and dropout are configurable; defaults match
the initial baseline.
"""

import sys
from pathlib import Path

import torch

import os
BAMBOO_ROOT = Path(os.environ.get(
    "BAMBOO_MIXER_ROOT",
    str(Path(__file__).resolve().parents[2] / 'bamboo_mixer-main'),
))
if (BAMBOO_ROOT / 'bamboo_mixer').is_dir():
    sys.path.insert(0, str(BAMBOO_ROOT))

try:
    from bamboo_mixer.predictor.readout import ReadoutBlock
except ImportError as exc:
    raise ImportError(
        'OPT3D requires the ReadoutBlock from Bamboo-Mixer (Apache-2.0). '
        'Clone the Bamboo-Mixer repository and set the BAMBOO_MIXER_ROOT environment variable '
        'to its root directory (the folder containing bamboo_mixer/).'
    ) from exc

DEFAULT_DESC_DIMS = (256, 128)
DEFAULT_H_DIM = 64
DEFAULT_READOUT_DIMS = (256, 128, 16)


class OPT3DLogPPredictor(torch.nn.Module):
    def __init__(self, desc_dim=4500, hidden_dims=DEFAULT_DESC_DIMS,
                 out_dim=DEFAULT_H_DIM,
                 readout_hidden_dims=DEFAULT_READOUT_DIMS, dropout=0.0):
        super().__init__()
        layers = []
        d_in = desc_dim
        for hidden in hidden_dims:
            layers += [torch.nn.Linear(d_in, hidden), torch.nn.GELU()]
            if dropout > 0:
                layers.append(torch.nn.Dropout(dropout))
            d_in = hidden
        layers.append(torch.nn.Linear(d_in, out_dim))
        self.desc_net = torch.nn.Sequential(*layers)
        self.h_dropout = (torch.nn.Dropout(dropout) if dropout > 0
                          else torch.nn.Identity())
        self.readout_logp = ReadoutBlock(
            input_dim=out_dim, hidden_dims=list(readout_hidden_dims),
            output_dim=1, act="sigmoid")

    def reset_parameters(self):
        for module in self.desc_net:
            if isinstance(module, torch.nn.Linear):
                module.reset_parameters()
        self.readout_logp.reset_parameters()

    def forward(self, data):
        desc = data.desc_emb if hasattr(data, "desc_emb") else data
        h_all = self.h_dropout(self.desc_net(desc))
        return {"logP": self.readout_logp(h_all).squeeze(-1),
                "h_all": h_all}


def build_model(device="cuda", desc_dim=4500,
                hidden_dims=DEFAULT_DESC_DIMS, out_dim=DEFAULT_H_DIM,
                readout_hidden_dims=DEFAULT_READOUT_DIMS, dropout=0.0):
    model = OPT3DLogPPredictor(
        desc_dim=desc_dim, hidden_dims=hidden_dims, out_dim=out_dim,
        readout_hidden_dims=readout_hidden_dims, dropout=dropout)
    model.reset_parameters()
    return model.to(device)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
