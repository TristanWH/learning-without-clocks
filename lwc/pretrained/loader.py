"""Strict CPU loaders. Models consume the benchmark's prepared inputs."""
from pathlib import Path
import hashlib
import json
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2] / "checkpoints"


def records(root=ROOT):
    return json.loads((Path(root) / "CHECKPOINT_MANIFEST.json").read_text(encoding="utf-8"))["files"]


def supports(row):
    if row["dataset"] in ("wisdm","dvs_lip") and row["path"].endswith(".pt"):
        return True
    if row["dataset"] in ("dvs_gesture","mit_stag","ninapro_db2","bts3","physionet2012") or "WISDM29_TCN" in row["tag"]:
        return True
    return row["tag"].startswith(("SHD_control/", "SHD_R6/", "Gesture_R6/", "shd/",
                                 "ncars_conv/", "har/", "sc_matched_final/", "p12_b/",
                                 "SSC24_HARD_OOF_", "Lip500/", "Lipfull/")) and not row["tag"].endswith("/MSTP")


def load(row, root=ROOT):
    """Load one supported released checkpoint with checksum and strict key checks."""
    if not supports(row):
        raise ValueError("See CHECKPOINTS.md for external model dependencies")
    path = (Path(root) / row["path"]).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Invalid checkpoint path")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(4 << 20), b""):
            digest.update(part)
        if digest.hexdigest() != row["sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch at {path}")
        f.seek(0)
        state = torch.load(f, map_location="cpu", weights_only=True)
    sd = state.get("model", state.get("network", state))
    group, _, arm = row["tag"].partition("/")
    seed = row.get("seed", 23)
    if group == "SHD_control":
        from benchmarks.audio_spiking.shd_config_a.model import model_for
        model = model_for(arm, seed)
    elif group == "SHD_R6":
        from .depth import Network, ARMS
        model = Network(ARMS[arm], seed)
    elif group == "Gesture_R6":
        from .gesture import GestureFourArm
        model = GestureFourArm(arm, seed)
    elif group == "shd":
        from .speech import Readout
        model = Readout(dict(arm=arm, mode="random"))
    elif group == "ncars_conv":
        from .heads import Head
        model = Head()
    elif group == "har":
        from .har import TiltYaw
        model = TiltYaw(arm == "CFE", sd["mean"].clone(), sd["std"].clone())
    elif group == "sc_matched_final":
        from .speech import SpectroSemigroup, dscnn
        model = dscnn() if "DSCNN" in arm else SpectroSemigroup(35, arm == "SC29_CFE")
    elif group.startswith("SSC24_HARD_OOF_"):
        from .speech import SpectroSemigroup, GatedStem
        model = SpectroSemigroup(35, True)
        model.stem = GatedStem(model.stem, group.endswith("GATED_CFE"))
    elif row["dataset"] == "wisdm" and arm != "WISDM29_TCN":
        from .rocket import Rocket
        return Rocket(sd, phone="/phone/" in row["path"]).eval()
    elif arm == "MSTP":
        from types import SimpleNamespace
        from .upstream.mstp import MSTP
        model = MSTP(SimpleNamespace(n_class=100,seq_len=30,num_bins=[1,4],se=False,
                                     base_channel=64,alpha=4,beta=4,t2s_mul=2))
    elif group in ("Lip500", "Lipfull"):
        from .lip import BiErlangLip, PhaseReadout
        model = (PhaseReadout(768,100) if arm == "PhaseReadout" else
                 BiErlangLip(len(sd["stem.bias"]), len(sd["suffix.bias"]), arm == "BiErlang_CFE"))
    elif group == "p12_b":
        from .heads import PatientGRU
        if arm in ("ADD", "CFE"):
            model = nn.Sequential(nn.Linear(sd["0.weight"].shape[1],64),nn.GELU(),nn.Linear(64,1))
        else:
            model = PatientGRU(arm, len(sd["embed.weight"])-1)
    else:
        from . import extras
        if group == "P12_extra":
            model = (extras.GRUD(len(sd["input_weight"])) if arm == "GRU-D"
                     else extras.MergedGRU(len(sd["embed.weight"])-1))
        elif group == "R9":
            model = extras.Gesture()
        elif group.startswith("GEST21_ANY"):
            model = extras.HybridSpec("CFE" in group)
        elif group == "BTS3":
            model = extras.Fingers()
        elif row["dataset"] == "mit_stag":
            model = extras.Teacher(sd["xy"].numpy()*31,len(sd["head.4.bias"]))
        elif row["dataset"] == "ninapro_db2":
            model = extras.NinaTCN()
        elif arm == "WISDM29_TCN":
            model = extras.WisdmTCN(sd["0.weight"].shape[1])
        else:
            raise ValueError(group)
    model.load_state_dict(sd, strict=True)
    for key, value in model.state_dict().items():
        if not torch.equal(value, sd[key]):
            raise ValueError(f"Value mismatch in {key}")
    return model.eval()
