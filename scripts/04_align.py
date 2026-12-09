import argparse, os
from common import CROP, GEN_RAW, GENS, REAL_RAW, Group, center_crop, load_rgb, read_captions, stem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", nargs="*", default=GENS)
    ap.add_argument("--no_real", action="store_true")
    a = ap.parse_args()
    rows = read_captions()

    jobs = {}
    if not a.no_real:
        jobs["real"] = [(os.path.join(REAL_RAW, r["file_name"]), stem(r["image_id"])) for r in rows]
    for g in a.gens:
        lst = []
        for r in rows:
            src = os.path.join(GEN_RAW, g, stem(r["image_id"]) + ".png")
            if r["role"] == "prompt" and os.path.exists(src):
                lst.append((src, stem(r["image_id"])))
        if lst:
            jobs[f"fake_{g}"] = lst

    for group, lst in jobs.items():
        n = 0
        with Group("L0", "clean", group) as G:
            for src, s in lst:
                if s in G:
                    continue
                img = center_crop(load_rgb(src), CROP)
                assert img.size == (CROP, CROP), (src, img.size)
                G.add(s, img, "jpg")
                n += 1
        print(f"  {group:24s} +{n:4d} -> {len(G)} total", flush=True)


if __name__ == "__main__":
    main()
