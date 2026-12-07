import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src" / "fcw"))
import numpy as np, torch
import argparse, os
ap = argparse.ArgumentParser(); ap.add_argument("--code-dir", default=os.environ.get("VIDEOMAE_CODE_DIR", "third_party")); a = ap.parse_args()
import fcw_student as S
if not os.path.exists(os.path.join(a.code_dir, "modeling_finetune.py")):
    sys.exit("modeling_finetune.py not found in %s: fetch it from the VideoMAE V2 repository (see README)" % a.code_dir)
torch.manual_seed(0)
m = S.Student(weights=None, code_dir=a.code_dir).eval()
print("parameters:", sum(q.numel() for q in m.parameters()))
x = torch.randint(0, 255, (2, S.FRAMES, 224, 224, 3), dtype=torch.uint8)
with torch.no_grad():
    p = torch.sigmoid(m(S.prep(x))).numpy()
print("risk", p.round(4)); assert p.shape == (2,) and ((p >= 0) & (p <= 1)).all()
m.train(); opt = torch.optim.AdamW(m.groups(3e-4), lr=3e-4)
loss = torch.nn.functional.binary_cross_entropy_with_logits(m(S.prep(x, True)), torch.tensor([0., 1.])); opt.zero_grad(); loss.backward(); opt.step()
print("train step OK", float(loss)); print("smoke OK")
