"""Upstream SOAP with a dtype-allocation adapter, without equation changes."""

import torch
from .third_party.soap import SOAP as UpstreamSOAP


class SOAP(UpstreamSOAP):
    def init_preconditioner(self, grad, state, *args, **kwargs):
        super().init_preconditioner(grad, state, *args, **kwargs)
        # Upstream allocates covariance matrices in the global default dtype.
        # Match parameter dtype so float64 analytic/resume tests also work.
        state["GG"] = [
            matrix.to(dtype=grad.dtype) if torch.is_tensor(matrix) else matrix
            for matrix in state["GG"]
        ]
