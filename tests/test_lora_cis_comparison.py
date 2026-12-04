import pytest
import torch

from experiments.pamf_lora_main import cis_comparison_models as models
from experiments.pamf_lora_main import cis_comparison_train as train
from experiments.pamf_lora_main import ra_author_pl as author


def test_common_spectrogram_is_reshaped_without_losing_values():
    spectrum = torch.arange(2 * 52 * 126).reshape(2, 1, 52, 126).float()
    assert torch.equal(models.channels(spectrum).reshape_as(spectrum), spectrum)
    fan = models.input_for('ibrff', spectrum)
    assert fan.shape == (2, 2, 3296)
    assert torch.equal(fan[:, :, :3276].reshape_as(spectrum), spectrum)
    assert torch.count_nonzero(fan[:, :, 3276:]) == 0


def test_other_representations_are_rejected():
    with pytest.raises(ValueError, match='52,126'):
        models.channels(torch.randn(2, 2, 256))


@pytest.mark.parametrize('method', ['resnet18', 'riei', 'drift', 'star_b'])
def test_available_backbones_consume_cis(method):
    torch.set_num_threads(2)
    net = models.build(method, {}).eval()
    with torch.no_grad():
        output = models.identity(net, method, torch.randn(2, 1, 52, 126))
    assert output.shape == (2, 10)
    assert torch.isfinite(output).all()


def test_no_pseudo_labels_does_not_update_batch_statistics():
    class Uncertain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = torch.nn.BatchNorm1d(2)

        def forward(self, x):
            x = self.bn(x)
            return x.mean((1, 2))[:, None].repeat(1, 10)

    net = Uncertain().train()
    before = net.bn.running_mean.clone()
    loss, accepted = train._pseudo(net, 'resnet18', torch.randn(3, 1, 52, 126))
    assert accepted == 0 and loss.item() == 0
    assert torch.equal(before, net.bn.running_mean)
    assert net.training


def test_training_refuses_query_and_hidden_tx_metadata():
    with pytest.raises(ValueError, match='target or query'):
        author.validate_train_config({'target_root': 'forbidden'})
    with pytest.raises(ValueError, match='transmitter truth'):
        author.validate_metadata('U_s', {'rx_i': [0], 'y': [0]})
