"""Additional fixed-prediction uncertainty for explicitly exploratory decisions."""
import numpy as np
import pandas as pd
from common import ROOT,OUT,csv_save
from analyze import historical,local_points,paired_ci,read_candidates

def run():
    raw=read_candidates();v3=local_points(raw);history=historical()
    cal=pd.read_csv(OUT/"calibrated_products.csv").query("threshold==1")
    hybrid=pd.concat([pd.read_csv(p) for p in (OUT/"frontier/hybrid").glob("*.csv")]).rename(columns={"class":"style"})
    prior=raw.query("task=='risk' and route=='prior'")
    result=[]
    for split in ("paired","alternate"):
        for rate in (0.,.3,.5,.7):
            def sel(z):
                part=z.repeat.lt(3) if split=="paired" else z.repeat.eq(3)
                return z[part & z.rate.eq(rate) & z.mechanism.eq("mcar")]
            for name,route,ref,k in (("calibrated","V1_explore",history[history.name=="V1_explore"],"brier"),
                                      ("calibrated","V2",history[history.name=="V2"],"brier"),
                                      ("calibrated","prior",prior,"brier"),
                                      ("hybrid","V3",v3,"f1"),("hybrid","V2_margin",history[history.name=="V2_margin"],"f1")):
                a=sel(cal if name=="calibrated" else hybrid); b=sel(ref)
                if not len(b):continue
                q=paired_ci(a,b,B=1200)[k]
                result.append({"partition":split,"rate":rate,"model":name,"reference":route,"metric":k,"delta":q[0],"lo":q[1],"hi":q[2]})
    csv_save(pd.DataFrame(result),OUT/"exploratory_ci.csv")

if __name__=="__main__":run()
