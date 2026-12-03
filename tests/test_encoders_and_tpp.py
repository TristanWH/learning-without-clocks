import numpy as np
import torch

from lwc.encoders import send_on_delta
from theory_checks.run_all_theory_checks import encoder_and_tpp


def test_encoder_multiple_levels_and_reversal():
    t,p=send_on_delta([0,1,2],[0,1.5,0],.5)
    np.testing.assert_allclose(t,[1/3,2/3,1,4/3,5/3,2])
    np.testing.assert_array_equal(p,[1,1,1,-1,-1,-1])


def test_interpolation_and_compensator():
    with torch.inference_mode():encoder_and_tpp()
