"""PGT2 multipath estimate with the original positive ridge and no batched LU."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def echo_features(x,measured,valid):
    """Fit a short complex channel around the direct path. No batch-level statistics."""
    from iq_inverse import delay
    n = x.size(1)
    basis = torch.stack([delay(x,d) for d in range(-2,15)],2)
    diff = measured-x
    obs = valid*diff
    system = basis.mH@(basis*valid[:,:,None])/n
    signal = (basis.conj()*obs[:,:,None]).mean(1)
    ridge = .025+.15*obs.abs().square().mean(1,True).clamp(0.,1.)
    diag = torch.eye(17,device=x.device,dtype=x.dtype)
    # The Gram matrix is Hermitian semidefinite and ridge is at least 0.025.
    lower = torch.linalg.cholesky(system+ridge[:,:,None]*diag)
    mid = torch.linalg.solve_triangular(lower,signal.unsqueeze(-1),upper=False)
    weights = torch.linalg.solve_triangular(lower.mH,mid,upper=True).squeeze(2)
    response = 1+torch.fft.fft(F.pad(weights,(0,n-17)).roll(-2,1))
    residual = valid*(diff-(basis*weights[:,None]).sum(2))
    floor = .02+residual.abs().square().mean(1,True).clamp(0.,2.)
    gradient_fft = torch.fft.fft(residual)*response.conj()
    correction = torch.fft.ifft(gradient_fft/(response.abs().square()+floor))
    adjoint = torch.fft.ifft(gradient_fft)
    return residual,adjoint,correction


def bind():
    # This is a process-local dependency of the archived PGT2 forward.
    import twc_filtered_modes
    twc_filtered_modes.echo_features = echo_features
