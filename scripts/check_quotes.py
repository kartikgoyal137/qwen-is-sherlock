import re, sys
canon = open(sys.argv[1], encoding="utf-8", errors="replace").read()
flat = re.sub(r"\s+", " ", canon)
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
nflat = norm(flat)
for q in open(sys.argv[2], encoding="utf-8"):
    q = q.strip()
    if not q: continue
    i = nflat.find(norm(q))
    print(("FOUND   " if i >= 0 else "MISSING ") + q[:110])
