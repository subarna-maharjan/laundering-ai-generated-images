import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import lpips
import detectors as D


def main():
    ready = []
    for name in D.ALL:
        try:
            D.REGISTRY[name](device="cpu")
            ready.append(name)
            print(f"ready: {name}", flush=True)
        except Exception as e:
            print(f"NOT ready: {name} ({type(e).__name__}: {e})", flush=True)
    lpips.LPIPS(net="alex", verbose=False)
    lpips.LPIPS(net="vgg", verbose=False)
    print("ready: LPIPS (alex, vgg)")
    missing = [n for n in D.ALL if n not in ready]
    if missing:
        print("missing detectors:", " ".join(missing))
        sys.exit(1)
    print("all detector weights are cached; Slurm jobs can now run offline")


if __name__ == "__main__":
    main()
