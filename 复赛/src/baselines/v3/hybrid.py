"""Exploratory post-V2 challenge, using fixed rank-normalised opinions."""
import numpy as np
import pandas as pd
from scipy.special import softmax
from common import OUT,SCENARIOS,code,csv_save,partitions

def fusion(local, foundation, rate):
    def units(p):
        log=np.log(np.clip(p,1e-7,1.))
        return (log-log.mean(1,keepdims=True))/log.std(1,keepdims=True).clip(.25)
    w=.60-.23*rate
    return softmax((1-w)*units(local)+w*units(foundation),axis=1)

def run():
    output=OUT/"frontier/hybrid";output.mkdir(exist_ok=True)
    for f in partitions():
        name=code(f)
        with np.load(OUT/"paired"/(name+".npz")) as loc, np.load(OUT/"frontier/icl_recover"/(name+".npz")) as rep:
            assert np.array_equal(rep["beer"],loc["beer"][0])
            rows=[];saved={"beer":rep["beer"]}
            for j,(m,r) in enumerate(SCENARIOS):
                p=fusion(loc["style_selected"][j],rep[f"s{j}_style"],r)
                saved[f"s{j}_style"]=p.astype("float32")
                c=loc["style"][j]
                rows.append(pd.DataFrame({"repeat":f["repeat"],"fold":f["fold"],"beer":rep["beer"],"mechanism":m,
                                          "rate":r,"route":"hybrid","class":c,"event":loc["severity"][j]>1.,
                                          "guess":p.argmax(1),"confidence":p.max(1),"p_true":p[np.arange(len(c)),c]}))
            csv_save(pd.concat(rows),output/(name+".csv"));np.savez_compressed(output/(name+".npz"),**saved)

if __name__=="__main__":run()
