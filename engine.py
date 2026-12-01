"""Dataset audit, group-aware cross-validation, and cached visual features."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np

from prepare import embed, softmax

ROOT = Path(__file__).resolve().parent
FOLDS = 5


def ridge(x,y):
    x = np.column_stack((x,np.ones(len(x),dtype="float32")))
    gram = x.T @ x
    penalty = np.diag([1.8]*(x.shape[1]-1)+[.01])
    return np.linalg.solve(gram+penalty, x.T @ np.eye(10,dtype="float32")[y])


def scores(x,weights):
    return x @ weights[:-1] + weights[-1]


def hashes(x):
    groups = defaultdict(list)
    for i,row in enumerate(x):
        groups[row.tobytes()].append(i)
    return list(groups.values())


def near_and_neighbors(x, features):
    n = len(x)
    normalized = features / np.maximum(np.linalg.norm(features,axis=1,keepdims=True),1e-8)
    raw = x.astype("float32") / 16
    squared = np.square(raw).sum(axis=1)
    related = np.full(n,-1,int)
    distances = np.full(n,1.0,"float32")
    neighbors = np.full((n,5),-1,int)
    for start in range(0,n,160):
        stop = min(start+160,n)
        indexes = np.arange(stop-start)
        pixel = squared[start:stop,None] + squared[None] - 2*raw[start:stop] @ raw.T
        pixel[indexes,np.arange(start,stop)] = np.inf
        similar = normalized[start:stop] @ normalized.T
        similar[pixel < .0001] = -np.inf
        similar[indexes,np.arange(start,stop)] = -np.inf
        candidate = pixel.argmin(axis=1)
        related[start:stop] = candidate
        distances[start:stop] = np.sqrt(np.maximum(0,pixel[indexes,candidate])/64)
        top = np.argpartition(-similar,4,axis=1)[:,:5]
        rank = np.argsort(-np.take_along_axis(similar,top,axis=1),axis=1)
        ordered = np.take_along_axis(top,rank,axis=1)
        valid = np.isfinite(np.take_along_axis(similar,ordered,axis=1))
        neighbors[start:stop] = np.where(valid,ordered,-1)
    return related, distances, neighbors


def group_folds(groups, near, distances, n):
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for group in groups:
        for i in group[1:]:
            parent[i] = group[0]
    for i, other in enumerate(near):
        if distances[i] <= .075:
            parent[root(i)] = root(int(other))
    connected = defaultdict(list)
    for i in range(n):
        connected[root(i)].append(i)
    assignment = np.empty(n,int)
    totals = [0]*FOLDS
    shuffled=list(connected.values())
    np.random.default_rng(45).shuffle(shuffled)
    for group in sorted(shuffled,key=len,reverse=True):
        fold = min(range(FOLDS),key=totals.__getitem__)
        assignment[group] = fold
        totals[fold] += len(group)
    return assignment


def sample_data(pool):
    rng = np.random.default_rng(138)
    x = pool[:,:-1].copy()
    truth = pool[:,-1].copy()
    y = truth.copy()
    corrupted = rng.choice(len(x),size=175,replace=False)
    y[corrupted] = (y[corrupted]+rng.integers(1,10,len(corrupted)))%10
    available = np.setdiff1d(np.arange(len(x)),corrupted)
    picks = rng.choice(available,size=60,replace=False)
    exact, near = picks[:30],picks[30:]
    jitter = x[near].astype("int16") + rng.integers(-1,2,size=(30,64))
    x = np.concatenate((x,x[exact],np.clip(jitter,0,16).astype("uint8")))
    truth = np.concatenate((truth,truth[exact],truth[near]))
    y = np.concatenate((y,(y[exact]+1)%10,(y[near]+2)%10))
    return x,y,truth


@dataclass
class Case:
    x: np.ndarray
    y: np.ndarray
    features: np.ndarray
    rows: list
    info: dict
    truth: np.ndarray | None
    test: tuple | None


def make_case(x,y,parameters,truth=None,test=None,features=None):
    timer = time.perf_counter()
    if features is None:
        features = embed(x.astype("float32")/16,parameters)
    exact = hashes(x)
    nearest, distances, neighbors = near_and_neighbors(x,features)
    folds = group_folds(exact,nearest,distances,len(x))
    if len(np.unique(folds)) != FOLDS:
        raise ValueError("Dataset needs at least five independent visual groups.")
    out = np.zeros((len(x),10))
    raw = x.astype("float32")/16 if truth is not None else None
    raw_out = np.zeros_like(out) if raw is not None else None
    for fold in range(FOLDS):
        pick = folds==fold
        out[pick] = scores(features[pick],ridge(features[~pick],y[~pick]))
        if raw is not None:
            raw_out[pick] = scores(raw[pick],ridge(raw[~pick],y[~pick]))
    prediction = out.argmax(axis=1)
    support = softmax(out*5)
    exact_peers = {}
    conflicts = {}
    for group in exact:
        if len(group)>1:
            first = group[0]
            alternative = next((i for i in group if y[i]!=y[first]),None)
            for target in group:
                exact_peers[target] = group[1] if target==first else first
                different = alternative if y[target]==y[first] else first
                if different is not None:
                    conflicts[target] = different
    rows = []
    for i, observed in enumerate(y):
        suggestion = int(prediction[i])
        friend = int(nearest[i])
        near_conflict = .001 < float(distances[i]) <= .075 and y[friend]!=observed
        peer = conflicts.get(i,exact_peers.get(i,friend if near_conflict else -1))
        disagree = suggestion!=observed
        margin = float(support[i,suggestion]-support[i,observed])
        visual = [int(j) for j in neighbors[i] if j>=0]
        agreement = sum(y[j]==suggestion for j in visual)/max(1,len(visual))
        confidence = max(0,margin)*.65 + agreement*.19 if disagree else 0
        flags = []
        if i in conflicts:
            flags.append("Exact conflict")
            confidence += .30 if disagree else .09
        elif i in exact_peers:
            flags.append("Exact duplicate")
        if near_conflict:
            flags.append("Near conflict")
            confidence += .16 if disagree else .05
        if disagree:
            flags.append("Model disagreement")
        if not flags:
            flags.append("No flag")
        rows.append({"id":i,"label":int(observed),"suggest":suggestion,
                     "risk":round(min(1.,confidence),4),"flags":flags,
                     "peer":int(peer),"neighbors":visual[:3],"fold":int(folds[i]),
                     "margin":round(margin,3)})
    rows.sort(key=lambda row:(-row["risk"],row["id"]))
    info={"size":len(y),"class_counts":np.bincount(y,minlength=10).tolist(),
          "exact_groups":sum(len(group)>1 for group in exact),
          "near_pairs":len({tuple(sorted((i,int(nearest[i])))) for i in range(len(x))
                            if .001 < distances[i] <= .075}),
          "flagged":sum(row["flags"]!=["No flag"] for row in rows),
          "milliseconds":round((time.perf_counter()-timer)*1000)}
    if truth is not None:
        wrong = y!=truth
        ranked = [row["id"] for row in rows]
        hits = wrong[ranked]
        ranks = np.arange(1,len(y)+1)
        raw_probs = softmax(raw_out*5)
        raw_margin = raw_probs.max(axis=1)-raw_probs[np.arange(len(y)),y]
        raw_hits = wrong[np.argsort(-raw_margin,kind="stable")]
        info.update({"known_errors":int(wrong.sum()),
                     "precision50":float(hits[:50].mean()),
                     "recall50":float(hits[:50].sum()/wrong.sum()),
                     "average_precision":float(((hits.cumsum()/ranks)*hits).sum()/wrong.sum()),
                     "baseline_average_precision":float(((raw_hits.cumsum()/ranks)*raw_hits).sum()/wrong.sum())})
    return Case(x,y,features,rows,info,truth,test)


def benchmark(case, decisions):
    before = case.y.copy()
    after = before.copy()
    include = np.ones(len(after),dtype=bool)
    for index,value in decisions.items():
        if value == "exclude":
            include[index]=False
        elif isinstance(value,int):
            after[index]=value
    if case.test is None:
        return {"trained_rows":int(include.sum()),"test_available":False}
    if len(np.unique(after[include]))!=10:
        raise ValueError("Keep at least one training record per class for comparison.")
    test_x,test_y = case.test
    records=[]
    for label, x, y in [("Original labels",case.features,before),
                        ("Reviewed labels",case.features[include],after[include])]:
        pred = scores(test_x,ridge(x,y)).argmax(axis=1)
        matrix=np.bincount(10*test_y.astype(int)+pred,minlength=100).reshape(10,10)
        records.append({"label":label,"accuracy":float((pred==test_y).mean()),
                        "balanced_accuracy":float((matrix.diagonal()/matrix.sum(axis=1)).mean()),
                        "confusion":matrix.tolist(),"training_rows":len(y)})
    return {"test_available":True,"test_rows":len(test_y),"results":records,
            "applied":sum(v=="exclude" or (type(v) is int and v!=int(before[i])) for i,v in decisions.items())}
