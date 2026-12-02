"""Gold-division and reviewed-founder scoring (v7).

Divisions: the hand-clicked gold divisions (two daughters each), strict match: both predicted daughters within
DIV_MATCH_UM of the gold daughters (read at the gold frame, or the prediction's own first frame when later), the
birth within GOLD_TOL_T frames, and the predicted mother is the object nearest the gold mother click (in the gold
mother frame, or the mother's last frame when the division was called earlier). One-to-one by Hungarian
assignment. False calls are predicted divisions born inside the window that match no gold division.
Windows: T13-T272 (where the gold masks are complete) and held-out T273-T400, leaving out divisions born
within 2 frames of the fine-tune's training frames (GOLD_EXCL).

Founders: founder accuracy at T300 on known reference ancestry, against the curated reference with the
reviewer's corrections applied (founder_check: every point where the curated tree and the fine-tuned run gave a
T300 cell different ancestors was resolved by the reviewer; the corrected founders are in FOUNDER_REVIEW).
"""
import sys, json, hashlib, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.core import *
from scipy.optimize import linear_sum_assignment
GOLD_TOL_T = 3
HIDDEN_FRAMES = 10
(DATA / 'inputs').mkdir(exist_ok=True)
prov = []
for src in [GOLD_DIVISIONS, FOUNDER_REVIEW]:
    dst = DATA / 'inputs' / src.name; shutil.copy2(src, dst)
    prov.append(dict(file=src.name, source=str(src), sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
write(pd.DataFrame(prov), 'gold_inputs.csv')
sc = np.asarray(SCALE_UM)
gold = [dict(birth=min(q[0] for q in d['daughters']), points=np.array([q[1:] for q in d['daughters']]) * sc,
             mother_t=int(d['mother'][0]), mother_pt=np.array(d['mother'][1:]) * sc)
        for d in json.loads(GOLD_DIVISIONS.read_text()) if d.get('mother') and len(d.get('daughters', [])) == 2]
ok = lambda t, excl: excl is None or all(abs(t - x) > 2 for x in excl)

def match(f, ev, lo, hi, excl=None, hidden=False):
    pos = f.set_index(['track', 't'])[XYZ]; last_of = f.groupby('track').t.max().to_dict(); by_t = dict(tuple(f.groupby('t')))
    pe = [e for e in ev if lo - GOLD_TOL_T <= e['birth'] <= hi + GOLD_TOL_T and ok(e['birth'], excl)]
    gg = [g for g in gold if lo <= g['birth'] <= hi and ok(g['birth'], excl)]
    cost = np.full((len(gg), len(pe)), 1e9)
    for i, g in enumerate(gg):
        for j, e in enumerate(pe):
            if abs(e['birth'] - g['birth']) > GOLD_TOL_T: continue
            pts = []
            for k, b in zip(e['children'], e['births']):
                t = max(g['birth'], int(b))
                if (k, t) not in pos.index and hidden:
                    # Sensitivity reading: a daughter hidden at the gold frame is read at her first detection within
                    # the next HIDDEN_FRAMES frames; the strict reading falls back to her birth position.
                    t = next((u for u in range(t, t + HIDDEN_FRAMES + 1) if (k, u) in pos.index), t)
                pts.append(pos.loc[(k, t)].to_numpy() if (k, t) in pos.index else e['points'][list(e['children']).index(k)])
            D = cdist(g['points'], np.array(pts)); r, c = linear_sum_assignment(D)
            mt = min(g['mother_t'], int(last_of.get(e['mother'], g['mother_t']))); fr = by_t.get(mt)
            if fr is None or not len(fr): continue
            dd = np.linalg.norm(fr[XYZ].to_numpy() - g['mother_pt'], axis=1)
            mother_ok = int(fr.track.iloc[int(dd.argmin())]) == int(e['mother']) and dd.min() <= DIV_MATCH_UM
            if (D[r, c] <= DIV_MATCH_UM).all() and mother_ok: cost[i, j] = D[r, c].mean() + abs(e['birth'] - g['birth'])
    r, c = linear_sum_assignment(cost) if len(gg) and len(pe) else ([], [])
    hits = [(i, j) for i, j in zip(r, c) if cost[i, j] < 1e8]; matched = {j for _, j in hits}
    false = [j for j, e in enumerate(pe) if lo <= e['birth'] <= hi and j not in matched]
    # Every predicted division the score counts, for marking on the arm's own tree (panel e).
    calls = [dict(kind='matched', mother=int(pe[j]['mother']), birth=int(pe[j]['birth']), gold_birth=int(gg[i]['birth'])) for i, j in hits]
    calls += [dict(kind='false', mother=int(pe[j]['mother']), birth=int(pe[j]['birth']), gold_birth=-1) for j in false]
    # A gold division no call matched, drawn on the arm's tree at the gold birth on the track that holds
    # the gold mother (nearest object to the mother click, within DIV_MATCH_UM) -- panel e's red cross.
    found = {i for i, _ in hits}
    for i, g in enumerate(gg):
        fr = by_t.get(g['mother_t'])
        if i in found or fr is None or not len(fr): continue
        dd = np.linalg.norm(fr[XYZ].to_numpy() - g['mother_pt'], axis=1)
        if dd.min() <= DIV_MATCH_UM:
            calls.append(dict(kind='missed', mother=int(fr.track.iloc[int(dd.argmin())]), birth=int(g['birth']), gold_birth=int(g['birth'])))
    return len(hits), len(gg), len(false), calls

rows = []; marks = []
for arm in ARMS:
    f, l = cached(arm); ev = division_events(f, l)
    for (lo, hi), excl, scope in [(GOLD_WINDOWS[0], None, 'gold_masks'), (GOLD_WINDOWS[1], GOLD_EXCL, 'held_out')]:
        tp, ng, fp, calls = match(f, ev, lo, hi, excl)
        rows.append(dict(arm=arm, scope=scope, first=lo, last=hi, excluded=';'.join(map(str, excl or [])), n_gold=ng, tp=tp, fp=fp, fn=ng - tp, **prf(tp, fp, ng - tp)))
        marks += [dict(arm=arm, scope=scope, **c) for c in calls]
        tp, ng, fp, _ = match(f, ev, lo, hi, excl, hidden=True)
        rows.append(dict(arm=arm, scope=scope + '_hidden', first=lo, last=hi, excluded=';'.join(map(str, excl or [])), n_gold=ng, tp=tp, fp=fp, fn=ng - tp, **prf(tp, fp, ng - tp)))
gd = pd.DataFrame(rows); write(gd, 'gold_divisions.csv'); print(gd.to_string(index=False))
write(pd.DataFrame(marks), 'gold_division_calls.csv')

ref = json.loads(FOUNDER_REVIEW.read_text()); over = {int(k): int(v) for k, v in ref['run_right_overrides'].items()}
assert not ref.get('pending_user_check'), 'founder review not finished'
pn = pd.read_csv(DATA / 'track_per_nucleus.csv'); anchors = pd.read_csv(DATA / 'founder_anchors.csv')
known = set(anchors.loc[anchors.arm == 'truth', 'founder']); out = []
for arm in ARMS + ['truth']:
    q = pn[(pn.arm == arm) & (pn.t == 300)]
    for name, ref_f in [('curated', q.truth_founder), ('reviewed', q.truth_track.map(over).fillna(q.truth_founder).astype(int))]:
        eligible = ref_f.isin(known); right = q.matched & (q.arm_founder == ref_f) & eligible
        out.append(dict(arm=arm, t=300, reference=name, n_truth=int(eligible.sum()), n_correct=int(right.sum()), fraction=right.sum() / eligible.sum(), n_corrected=len(over)))
fo = pd.DataFrame(out); assert set(over) <= set(pn[(pn.arm == 'truth') & (pn.t == 300)].truth_track), 'a corrected nucleus is not a T300 reference nucleus'
write(fo, 'founder_reviewed.csv'); print(fo.to_string(index=False))

# Panel d (v9): the pooled assignment above split by window, found and missed divisions by their gold birth and
# false calls by their own birth, so the windows add up to the pooled scores.
cl = pd.DataFrame(marks); wins = []
for arm in ARMS:
    for lo, hi, scope in GOLD_DIV_WINDOWS:
        excl = GOLD_EXCL if scope == 'held_out' else None; c = cl[(cl.arm == arm) & (cl.scope == scope)]
        tp = int(((c.kind == 'matched') & c.gold_birth.between(lo, hi)).sum()); fp = int(((c.kind == 'false') & c.birth.between(lo, hi)).sum())
        ng = sum(lo <= g['birth'] <= hi and ok(g['birth'], excl) for g in gold)
        wins.append(dict(arm=arm, scope=scope, first=lo, last=hi, n_gold=ng, tp=tp, fp=fp, fn=ng - tp, **prf(tp, fp, ng - tp)))
wd = pd.DataFrame(wins); tot = wd.groupby(['arm', 'scope'])[['tp', 'fp', 'n_gold']].sum()
for r in gd[gd.scope.isin(['gold_masks', 'held_out'])].itertuples():
    assert tuple(tot.loc[(r.arm, r.scope)]) == (r.tp, r.fp, r.n_gold), f'{r.arm} {r.scope}: windows do not add up to the pooled score'
write(wd, 'gold_division_windows.csv'); print(wd.to_string(index=False))

