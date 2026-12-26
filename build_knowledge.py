"""Offline only. Rebuild evidence first, then fit a small multilingual topic space."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from engine.knowledge import NOTES
from engine.retrieval import fields, tokens, INDEX, digest


def build():
    keys = sorted(NOTES)
    docs = [
        fields(NOTES[k]) + " " + " ".join(row[1] for row in NOTES[k]["i18n"].values())
        for k in keys
    ]
    # One shared multilingual document per concept plus its language variants.
    variants = [" ".join(row[:2]) for k in keys for row in NOTES[k]["i18n"].values()]
    tf = TfidfVectorizer(analyzer=tokens, binary=True, dtype=np.float64)
    x = tf.fit_transform(docs + variants)
    svd = TruncatedSVD(
        n_components=min(32, len(docs + variants) - 1), random_state=17, n_iter=12
    )
    svd.fit(x)
    vectors = normalize(svd.transform(x[: len(keys)]))
    np.savez_compressed(
        INDEX,
        vocab=tf.get_feature_names_out().astype(str),
        idf=tf.idf_.astype("f"),
        basis=svd.components_.T.astype("f"),
        vectors=vectors.astype("f"),
        keys=keys,
        digest=digest(NOTES),
    )
    print("Topics", vectors.shape, "terms", len(tf.vocabulary_))


if __name__ == "__main__":
    build()
