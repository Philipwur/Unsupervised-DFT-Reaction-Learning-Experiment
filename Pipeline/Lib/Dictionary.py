"""The frozen environment dictionary: Stage-2 PCA maps + Stage-3 mixture models.

    Dict = Dictionary("ZrC")
    States, Posterior, LogLik = Dict.Classify("C", SoapRows)   # SoapRows: (n, NFeat) raw SOAP

States are component indices within that element's model (-1 = no model for the
element). LogLik is the per-point log-density under the mixture; low values flag
environments the dictionary has not seen (candidate discoveries).
"""

import os
import json

import numpy as np
import joblib

import Config


class Dictionary:
    def __init__(self, Tag):
        self.Tag = Tag
        self.ClusterDir = os.path.join(Config.CacheDir, "Stage3_Cluster", Tag)
        # A per-composition dictionary keeps its mixture under its own tag but lives in
        # the PCA coordinates of another tag; Provenance.json says which.
        ProvPath = os.path.join(self.ClusterDir, "Provenance.json")
        self.PcaTag = json.load(open(ProvPath))["PcaTag"] if os.path.exists(ProvPath) else Tag
        self.PcaDir = os.path.join(Config.CacheDir, "Stage2_Pca", self.PcaTag)
        self.Pca = {}
        self.Models = {}
        for Element in Config.Species:
            PcaPath = os.path.join(self.PcaDir, f"Model_{Element}.npz")
            ModelPath = os.path.join(self.ClusterDir, f"Model_{Element}.joblib")
            if not (os.path.exists(PcaPath) and os.path.exists(ModelPath)):
                continue
            Z = np.load(PcaPath)
            self.Pca[Element] = {"Mean": Z["Mean"].astype(np.float64),
                                 "Components": Z["Components"].astype(np.float64),
                                 "Meta": json.loads(str(Z["Meta"]))}
            self.Models[Element] = joblib.load(ModelPath)
        self.Elements = sorted(self.Models)
        self.Method = {E: self.Models[E]["Method"] for E in self.Elements}

    def NStates(self, Element):
        if Element not in self.Models:
            return 0
        Model = self.Models[Element]["Model"]
        if self.Models[Element]["Method"] == "gmm":
            return int(Model.n_components)
        return int(Model.labels_.max() + 1)

    def Project(self, Element, Soap):
        """Raw SOAP rows -> scores in the element's frozen PCA basis (NPcs columns)."""
        NPcs = self.Models[Element]["NPcs"]
        X = Soap.astype(np.float64)
        Norm = np.linalg.norm(X, axis=1, keepdims=True)
        Norm[Norm == 0] = 1.0
        X = X / Norm - self.Pca[Element]["Mean"]
        return X @ self.Pca[Element]["Components"][:NPcs].T

    def Classify(self, Element, Soap):
        """Return (State int, Posterior float, LogLik float) per row."""
        n = len(Soap)
        if Element not in self.Models or n == 0:
            return (np.full(n, -1, dtype=np.int16), np.zeros(n, dtype=np.float32),
                    np.zeros(n, dtype=np.float32))
        Scores = self.Project(Element, Soap)
        Entry = self.Models[Element]
        if Entry["Method"] == "gmm":
            Model = Entry["Model"]
            Post = Model.predict_proba(Scores)
            State = Post.argmax(axis=1).astype(np.int16)
            Posterior = Post.max(axis=1).astype(np.float32)
            LogLik = Model.score_samples(Scores).astype(np.float32)
        else:
            import hdbscan
            State, Posterior = hdbscan.approximate_predict(Entry["Model"], Scores)
            State = State.astype(np.int16)
            Posterior = Posterior.astype(np.float32)
            LogLik = np.zeros(n, dtype=np.float32)
        return State, Posterior, LogLik
