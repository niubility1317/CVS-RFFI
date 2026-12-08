"""Common and chirp-specific requests in the phase-aligned LoRa frame."""

import torch


ARMS = ('split_control', 'split_balanced', 'split_private')
OBJECTIVE = 'r31_lifted_split_chirp_direction_v1'
PAIR_ARMS = ('redraw_single', 'redraw_pair')
PAIR_OBJECTIVE = 'r31_lifted_fixed_action_paired_private_direction_v1'
COMPONENT_WEIGHTS = {'split_balanced': (.175, .175), 'split_private': (0., .35)}


def chirp_components(wave):
    common = wave.mean(1, keepdim=True)
    return common, wave - common


def split_request(logits):
    common_re, common_im, private_re, private_im = logits.unbind(2)
    common = torch.complex(common_re, common_im).mean(1, keepdim=True)
    _, private = chirp_components(torch.complex(private_re, private_im))
    return common + private
