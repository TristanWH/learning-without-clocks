"""Check bundled networks with CPU-only synthetic input. No benchmark data required."""
import argparse
from pathlib import Path
import sys
import json
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lwc.pretrained.loader import records, load, supports
from benchmarks.audio_spiking.shd_config_a import model as shd


def predict(net, rec):
    g, _, arm = rec["tag"].partition("/")
    if g in {"SHD_control","SHD_R6"}:
        example = shd.prepare(np.array([8,9,8,10]),np.array([0,70,70,200000],dtype="i8"),1000000)
        if g == "SHD_control":
            return net([shd.scan_input(example, shd.SCALES)])
        from lwc.pretrained.depth import prepare
        return net([prepare(example)])
    if g == "Gesture_R6":
        from lwc.pretrained.gesture import prepare, QUERIES
        sample = prepare(np.array([100,200,200,70500]),np.array([[24,24,1],[26,25,0],[27,25,1],[28,28,1]]),QUERIES)
        return net([sample])["logits"]
    if g == "shd":
        return net(torch.rand(1,2,8,40,70))
    if g == "har":
        return net(torch.rand(1,128,6))[0]
    if g == "ncars_conv":
        return net(torch.rand(1,32,32,32))
    if g == "sc_matched_final":
        return net(torch.rand(1,1,98,40) if "DSCNN" in arm else torch.rand(1,8,50,64))
    if g.startswith("SSC24_HARD_OOF_"):
        return net(torch.rand(1,8,50,100))
    if g in {"Lip500","Lipfull"}:
        if arm == "MSTP":
            return net(torch.rand(1,30,1,88,88),torch.rand(1,120,1,88,88))
        x = torch.randn(1,30,768)
        return net(x) if arm == "PhaseReadout" else net(x, torch.arange(30)[None].float()*16.67, torch.ones(1,30,dtype=torch.bool))
    if g == "p12_b":
        if arm in {"ADD","CFE"}:
            return net(torch.randn(1,net[0].in_features))
        return net((torch.ones(1,3,dtype=torch.long),torch.rand(1,3,3),torch.tensor([3])))
    if g == "R9":
        return net(*(torch.rand(1,14,n,n) for n in (8,16,32)))
    if g.startswith("GEST21_ANY"):
        return net(torch.rand(1,10,16,16), torch.rand(1,10), torch.rand(1,12,16,16), torch.rand(1,3))
    if g == "BTS3":
        return net(torch.rand(1,3,31), torch.rand(1,7), False)
    if rec["dataset"] == "mit_stag":
        return net(torch.rand(1,len(net.xy)))
    if rec["dataset"] == "ninapro_db2":
        return net(torch.rand(1,12,400))
    if arm == "WISDM29_TCN":
        return net(torch.rand(1,net[0].in_channels,100))
    if rec["dataset"] == "wisdm":
        if net.phone:
            return net(torch.rand(1,100,9))
        return net(torch.rand(1,5,12,18 if net.weights.shape[0] == 4096 else 38))
    if g == "P12_extra":
        if arm == "GRU-D":
            return net(torch.rand(1,3,3,len(net.input_weight)),torch.tensor([3]))
        return net((torch.rand(1,3,net.embed.num_embeddings),torch.rand(1,3,3),torch.tensor([3])))
    raise KeyError(g)


@torch.inference_mode()
def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--all", action="store_true", help="Check every supported member")
    args = arg.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    count = 0
    for rec in records():
        if not supports(rec):
            continue
        if not args.all and not (rec["tag"].startswith("SHD_control/") and rec["seed"] == 23):
            continue
        model = load(rec)
        out = predict(model,rec)
        if not torch.isfinite(out).all():
            raise ArithmeticError(rec["path"])
        print(rec["path"], tuple(out.shape))
        count += 1
    if not count:
        raise RuntimeError("No matching weights found")
    print(json.dumps({"synthetic_forward_passed": count}))


if __name__ == "__main__":
    main()
