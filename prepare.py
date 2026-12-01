"""Download the published UCI partitions and train a CNN on a separate reference subset."""
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parent
DATA_URL = "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"


def forward(x, p):
    windows = sliding_window_view(x.reshape(-1,8,8),(3,3),axis=(1,2)).reshape(-1,6,6,9)
    conv = windows @ p["conv"] + p["bias"]
    pooled = np.maximum(conv,0).reshape(-1,3,2,3,2,16).mean(axis=(2,4))
    flat = pooled.reshape(len(x),144)
    hidden = flat @ p["hidden"] + p["hidden_bias"]
    return windows, conv, flat, hidden


def embed(x, p):
    return np.concatenate([np.maximum(forward(batch,p)[-1],0)
                           for batch in np.array_split(x,max(1,(len(x)+127)//128))])


def softmax(logits):
    exponent = np.exp(logits - logits.max(axis=1,keepdims=True))
    return exponent / exponent.sum(axis=1,keepdims=True)


def train_cnn(x,y,rng):
    def matrix(m,n):
        return (rng.normal(size=(m,n))*np.sqrt(2/m)).astype("float32")
    p = {"conv":matrix(9,16),"bias":np.zeros(16,"float32"),"hidden":matrix(144,48),
         "hidden_bias":np.zeros(48,"float32"),"output":matrix(48,10),"out_bias":np.zeros(10,"float32")}
    for epoch in range(58):
        for indices in np.array_split(rng.permutation(len(y)),max(1,len(y)//48)):
            windows, conv, flat, hidden = forward(x[indices],p)
            features = np.maximum(hidden,0)
            delta = softmax(features @ p["output"] + p["out_bias"])
            delta[np.arange(len(indices)), y[indices]] -= 1
            delta /= len(indices)
            dh = (delta @ p["output"].T) * (hidden > 0)
            dc = (dh @ p["hidden"].T).reshape(-1,3,3,16).repeat(2,1).repeat(2,2)
            dc *= (conv > 0) / 4
            gradient = {"conv":windows.reshape(-1,9).T @ dc.reshape(-1,16),
                        "bias":dc.sum(axis=(0,1,2)),"hidden":flat.T @ dh,
                        "hidden_bias":dh.sum(axis=0),"output":features.T @ delta,"out_bias":delta.sum(axis=0)}
            for key in p:
                p[key] -= .17/(1+epoch/36)*gradient[key]
    return p


def main():
    with urlopen(DATA_URL, timeout=25) as response, ZipFile(BytesIO(response.read())) as data:
        train, test = [np.loadtxt(BytesIO(data.read("optdigits."+kind)),dtype="uint8",delimiter=",")
                       for kind in ("tra","tes")]
    rng = np.random.default_rng(1729)
    order = rng.permutation(len(train))
    unique = []
    # Keep exact copies of official test examples out of both fit subsets.
    seen = {row[:-1].tobytes() for row in test}
    for index in order:
        key = train[index,:-1].tobytes()
        if key not in seen:
            unique.append(index)
            seen.add(key)
    original = train[unique]
    reference = original[:1450]
    pool = original[1450:3250]
    p = train_cnn(reference[:,:-1].astype("float32")/16,reference[:,-1],rng)
    predictions = (embed(test[:,:-1].astype("float32")/16,p) @ p["output"] + p["out_bias"]).argmax(axis=1)
    baseline = float((predictions==test[:,-1]).mean())
    np.savez_compressed(ROOT/"assets/dataset.npz",pool=pool,test=test,
                        reference_count=len(reference),reference_model_accuracy=baseline)
    np.savez_compressed(ROOT/"assets/cnn.npz", **p)
    print(f"{len(reference)} reference, {len(pool)} review originals, {len(test)} official test; CNN reference accuracy {baseline:.4f}")


if __name__ == "__main__":
    main()
