import numpy as np
import torch

from benchmarks.audio_spiking.shd_config_a.model import FOUR_ARMS, SCALES, counts, model_for, prepare, scan_input
from benchmarks.audio_spiking.shd_config_a.optimization import training_batch


def test_config_a_classifier_and_one_update():
    class TrainingPair:
        labels = np.array([1, 2])

        def recording(self, index):
            return prepare(np.array([8, 9, 8 + index, 10]), np.array([0, 70, 70, 200_000], dtype='i8'))

    data = TrainingPair()
    for arm, parameters in zip(FOUR_ARMS, (816880, 817372, 817372, 817372)):
        model = model_for(arm, 23)
        assert counts(model)['total'] == parameters
        assert model.head[0].in_features == 3168
        assert model.head[0].out_features == 256
        assert model.head[-1].out_features == 20
        item = scan_input(data.recording(0), SCALES)
        assert model([item]).shape == (1, 10, 20)
        before = model.head[-1].weight.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        loss, _, gradient = training_batch(model, optimizer, data, [0, 1], [12, 19])
        assert np.isfinite(loss) and gradient > 0
        assert not torch.equal(before, model.head[-1].weight)
