"""Verify all 10 locally backed-up slim inference checkpoints (no dataset read)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from udgw.config import RunConfig  # noqa: E402
from udgw.models import build_model  # noqa: E402


def main() -> None:
    report = {"all_ok": True, "checkpoints": {}}
    for arm, expected_params in (("p2_scale_u03_16", 31_036_481), ("m1_phys_x1", 31_039_565)):
        for k in range(5):
            p = ROOT / "runs" / arm / f"fold_{k}" / "best_infer.pt"
            entry = {"exists": p.exists()}
            if not p.exists():
                entry["ok"] = False
                report["all_ok"] = False
                report["checkpoints"][f"{arm}/fold_{k}"] = entry
                continue
            try:
                ck = torch.load(p, map_location="cpu", weights_only=False)
                cfg = RunConfig.from_dict(ck["config"])
                h_ok = cfg.config_hash() == ck["config_hash"]
                model = build_model(ck["config"]["model"]["name"], ck["config"]["model"]["params"])
                model.load_state_dict(ck["model_state"], strict=True)
                n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                model.eval()
                with torch.no_grad():
                    out = model(torch.zeros(1, 1, 128, 128, dtype=torch.float32))
                finite = bool(torch.isfinite(out).all())
                ok = bool(h_ok and finite and n_params == expected_params and out.shape == (1, 1, 128, 128))
                entry.update({
                    "ok": ok, "size_mb": round(p.stat().st_size / 1e6, 2),
                    "hash_match": h_ok, "n_params": n_params,
                    "epoch": ck.get("epoch"), "best_auc_in_ckpt": (ck.get("best") or {}).get("macro_auc")
                    if isinstance(ck.get("best"), dict) else str(ck.get("best")),
                    "forward_shape": list(out.shape), "forward_finite": finite,
                })
            except Exception as e:
                entry.update({"ok": False, "error": repr(e)})
            report["checkpoints"][f"{arm}/fold_{k}"] = entry
            if not entry["ok"]:
                report["all_ok"] = False
            print(f"{arm}/fold_{k}: ok={entry['ok']} params={entry.get('n_params')} ep={entry.get('epoch')}", flush=True)
    out_p = ROOT / "runs/ckpt_integrity_audit.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("ALL_SLIM_CKPT_OK =", report["all_ok"])
    sys.exit(0 if report["all_ok"] else 1)


if __name__ == "__main__":
    main()
