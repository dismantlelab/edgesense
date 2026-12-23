import numpy as np

from .encoder import EdgeText

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--independent", action="store_true")
    parser.add_argument("--equal", action="store_true")
    args = parser.parse_args()
    model = EdgeText(independent=args.independent, equal=args.equal)
    docs = [
        "A falling object accelerates under gravity.",
        "The planet follows an elliptical path around the Sun.",
        "Plants use light to make sugars.",
    ]
    sims = model.documents(docs) @ model.query("What shape is a planetary orbit?")[0]
    for i in np.argsort(-sims):
        print(round(float(sims[i]), 4), docs[i])
