import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--seconds", type=int, default=600)
    ap.add_argument("--lags", type=int, default=64)
    ap.add_argument("--output", default="automl_output")
    a = ap.parse_args()
    raw = Path(a.file).read_text(encoding="utf-8-sig")
    if re.search(r"[^01\s,;]", raw):
        raise ValueError("Expected only binary digits and separators")
    bits = np.array([int(x) for x in raw if x in "01"])
    if a.lags < 1 or len(bits) < max(500, a.lags*5):
        raise ValueError("Insufficient data or invalid lag count")
    rows = []
    for t in range(a.lags, len(bits)):
        h = bits[t-a.lags:t]
        row = {f"lag_{i}": int(h[-i]) for i in range(1,a.lags+1)}
        for w in (4,8,16,32,64):
            if w <= a.lags:
                row[f"mean_{w}"] = float(h[-w:].mean())
        row["run"] = next((i for i in range(1,len(h)) if h[-1-i]!=h[-1]),len(h))
        row["target"] = int(bits[t])
        rows.append(row)
    df = pd.DataFrame(rows)
    i,j = int(len(df)*.6),int(len(df)*.8)
    train,val,test = df.iloc[:i],df.iloc[i:j],df.iloc[j:]
    out = Path(a.output)
    out.mkdir(parents=True,exist_ok=True)
    model = TabularPredictor(label="target",problem_type="binary",eval_metric="accuracy",path=str(out/"models"))
    model.fit(train_data=train,tuning_data=val,time_limit=a.seconds,num_bag_folds=0,num_stack_levels=0,dynamic_stacking=False,fit_weighted_ensemble=True)
    X,y = test.drop(columns="target"),test.target.to_numpy()
    pred = model.predict(X).to_numpy()
    baseline = int(train.target.mean()>=.5)
    def metrics(p):
        err = np.asarray(p)!=y
        runs = [len(m.group()) for m in re.finditer("1+", "".join(err.astype(int).astype(str)))]
        return {"accuracy":float(1-err.mean()),"max_error_run":max(runs,default=0),**{f"runs_ge_{k}":sum(r>=k for r in runs) for k in (3,5,10)}}
    report = pd.DataFrame({"AutoML":metrics(pred),"majority_train":metrics(np.full(len(y),baseline))}).T
    print(report.to_string())
    report.to_csv(out/"metrics.csv")
    pd.DataFrame({"actual":y,"prediction":pred,"correct":pred==y}).to_csv(out/"predictions.csv",index=False)
    print("Validation leaderboard:")
    print(model.leaderboard().to_string(index=False))
    print("Test is a chronological holdout; previous observations are available before each prediction. No online retraining.")
if __name__=="__main__":
    main()
