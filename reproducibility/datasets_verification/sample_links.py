"""Stat the 300 largest files of every walked root and count those with more than one hard link.

Usage: python3 sample_links.py <listing index.tsv> > sample_links.out   (read-only; index from walk_all.sh)
"""
import os, sys, heapq
idx = sys.argv[1]
for line in open(idx):
    root, lst = line.rstrip('\n').split('\t')
    if not os.path.exists(lst):
        print(f"{root}\tNO LISTING"); continue
    big = []
    for l in open(lst, encoding='utf-8', errors='surrogateescape'):
        p = l.rstrip('\n').split('\t')
        if len(p) < 5 or p[0] != 'f': continue
        s = int(p[1])
        if len(big) < 300: heapq.heappush(big, (s, p[3]))
        elif s > big[0][0]: heapq.heapreplace(big, (s, p[3]))
    multi = 0; mb = 0; checked = 0
    for s, rel in big:
        try:
            st = os.stat(os.path.join(root, rel), follow_symlinks=False)
        except OSError:
            continue
        checked += 1
        if st.st_nlink > 1:
            multi += 1; mb += s
    print(f"{root}\tchecked {checked}\tnlink>1 {multi}\t{mb/1e9:.1f} GB", flush=True)
