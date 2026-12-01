"""Native, label-blind source challenges inspired by the reference channel families."""

import math

import torch


FAMILIES = ('sparse_doppler', 'image_ar', 'multipath_burst', 'fractional_clock',
            'accelerating_doppler', 'time_selective', 'narrowband', 'compound')
FIT_FAMILIES = FAMILIES[:5]
CHALLENGE = tuple((family, stress) for family in FAMILIES[:-1] for stress in (False, True)) + (('compound', True),)


def reflect(index, length):
    wrapped = index.remainder(2 * (length - 1))
    return torch.minimum(wrapped, 2 * (length - 1) - wrapped)


@torch.no_grad()
def receive(clean, family, stress, seed):
    if family not in FAMILIES or clean.dtype != torch.complex64 or clean.ndim != 2 or clean.shape[1] not in (256, 8192):
        raise ValueError('Expected one registered family and native complex64 source samples')
    device = clean.device
    rng = torch.Generator(device=device).manual_seed(seed)
    n, length = clean.shape

    def draw(low, high, *shape):
        return low + (high - low) * torch.rand(shape, generator=rng, device=device)

    def gaussian():
        return torch.randn(clean.shape, dtype=torch.complex64, generator=rng, device=device)

    samples = torch.arange(length, device=device)
    packet = torch.linspace(-1., 1., length, device=device)
    main_offset = torch.randint(-8, 10, (n, 1), device=device, generator=rng)
    span = 28 if stress else 17
    lags = main_offset + torch.cat((torch.zeros((n, 1), device=device),
                                  draw(2., span/2, n, 1).floor(), draw(span/2, span, n, 1).floor()), dim=1)
    amplitudes = torch.cat((torch.ones((n, 1), device=device), draw(.25, .72, n, 2)), dim=1)
    phasors = torch.polar(amplitudes, draw(-math.pi, math.pi, n, 3))
    combined = family == 'compound'
    fractional = family == 'fractional_clock' or combined
    clock = draw(-1., 1., n, 1) * (.8 if stress else .32)
    if fractional:
        lags = lags + draw(-.46, .46, n, 3)
    motion = family == 'time_selective' or combined
    slopes = draw(-.85, .85, n, 3) * (1. if stress else .55)
    rotations = draw(-1., 1., n, 3) * (1.6 if stress else .75)
    action = torch.zeros_like(clean)
    main = None
    for j in range(3):
        coordinates = samples - lags[:, j:j+1]
        if fractional:
            coordinates = coordinates - clock * packet
        lower = coordinates.floor().long()
        fraction = coordinates - lower
        wave = clean.gather(1, reflect(lower, length))
        if fractional:
            wave = wave + fraction * (clean.gather(1, reflect(lower+1, length)) - wave)
        if j == 0:
            main = wave
        if motion:
            wave = wave * (1 + slopes[:, j:j+1] * packet)
            angle = rotations[:, j:j+1] * packet
            wave = wave * torch.polar(torch.ones_like(angle), angle)
        action = action + phasors[:, j:j+1] * wave
    colored = family == 'image_ar' or combined
    if colored:
        gain = torch.polar(draw(.08, .32, n, 1), draw(-math.pi, math.pi, n, 1))
        action = action + gain * main.conj()
    phase = draw(-2.3, 2.3, n, 1) * packet
    if family == 'accelerating_doppler' or combined:
        phase = phase + draw(-1., 1., n, 1) * (2.2 if stress else 1.1) * packet.square()
    action = action * torch.polar(torch.ones_like(phase), phase)

    snr = draw(7., 17., n, 1) if stress else draw(13., 24., n, 1)
    variance = action.abs().square().mean(1, keepdim=True).clamp_min(1.e-12) * torch.pow(10., -snr/10.)
    noise = gaussian()
    if colored:
        rho = draw(-.72, -.32, n, 1) if stress else draw(.35, .78, n, 1)
        frequency = 2 * math.pi * torch.fft.fftfreq(length, device=device)
        kernel = 1 - rho * torch.polar(torch.ones_like(frequency), -frequency)
        noise = torch.fft.ifft(torch.fft.fft(noise) / kernel)
        noise = noise / noise.abs().square().mean(1, keepdim=True).clamp_min(1.e-12).sqrt()
    noise = noise * variance.sqrt()
    if family == 'multipath_burst' or combined:
        burst = draw(0., 1., n, length) < (.09 if stress else .035)
        noise = noise + burst * (13. if stress else 9.)**.5 * variance.sqrt() * gaussian()
    if family == 'narrowband' or combined:
        for _ in range(2 if stress else 1):
            angle = 2 * math.pi * draw(-.49, .49, n, 1) * samples + draw(-math.pi, math.pi, n, 1)
            amplitude = (variance * draw(.5, 2.4 if stress else 1.4, n, 1)).sqrt().expand_as(angle)
            noise = noise + torch.polar(amplitude, angle)
    return action + noise
