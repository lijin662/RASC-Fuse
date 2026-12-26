"""Shared fusion model and reproducibility utilities."""
import os
import random
import numpy as np
import torch
from torch import nn
from modules.FusionNet import AE_Encoder, AE_Decoder, Fusion_layer

from modules.sde import SDE as EncoderDetailRefinement
from modules.rgr import RGRRefinement as DecoderScaleRefinement


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FusionModel(nn.Module):
    def __init__(self, fusion_type='baseline', interaction_type='baseline'):
        super().__init__()
        self.encoder = AE_Encoder()
        self.decoder = AE_Decoder()
        self.fusion = Fusion_layer(fusion_type=fusion_type, interaction_type=interaction_type)
        stage_mode = os.getenv('RASC_STAGE_REFINEMENT', '')
        if stage_mode in ('encoder', 'both'):
            self.fusion.encoder_refinement = EncoderDetailRefinement()
        if stage_mode in ('decoder', 'both'):
            self.fusion.decoder_refinement = DecoderScaleRefinement()


    def routing_module(self):
        layer = self.fusion.conv1_ir_vi_D
        return layer if hasattr(layer, 'last_routes') else None

    def forward(self, ir, vi):
        _, i2, ib, id_, _, v2, vb, vd = self.encoder(ir, vi)
        encoder_refinement = getattr(self.fusion, 'encoder_refinement', None)
        if encoder_refinement is not None:
            id_, vd = encoder_refinement(id_), encoder_refinement(vd)
        base, detail, cross = self.fusion(ib, vb, id_, vd, i2, v2)
        decoded = self.decoder(base, detail, cross)
        decoder_refinement = getattr(self.fusion, 'decoder_refinement', None)
        return decoded if decoder_refinement is None else decoder_refinement(decoded)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        for name in ('encoder_refinement', 'decoder_refinement'):
            module = getattr(self.fusion, name, None)
            prefix = f'fusion.{name}.'
            if module is not None and not any(key.startswith(prefix) for key in state_dict):
                state_dict = state_dict.copy()
                for key, value in module.state_dict().items():
                    state_dict[prefix + key] = torch.zeros_like(value)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def freeze_autoencoder(self):
        self.encoder.eval().requires_grad_(False)
        self.decoder.eval().requires_grad_(False)


def load_checkpoint(path, device='cpu'):
    return torch.load(path, map_location=device, weights_only=True)
