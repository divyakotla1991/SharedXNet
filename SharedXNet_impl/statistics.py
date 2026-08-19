import argparse,json
import numpy as np
from scipy import stats
from sharedxnet.metrics import summarize_runs
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--sharedxnet',nargs='+',type=float,required=True);ap.add_argument('--baseline',nargs='+',type=float);args=ap.parse_args();res={'sharedxnet':summarize_runs(args.sharedxnet)}
    if args.baseline:
        a=np.asarray(args.sharedxnet);b=np.asarray(args.baseline)
        if len(a)!=len(b): raise ValueError('Paired samples require equal lengths')
        res['paired_t']={'statistic':float(stats.ttest_rel(a,b).statistic),'pvalue':float(stats.ttest_rel(a,b).pvalue)}
        try:w=stats.wilcoxon(a,b);res['wilcoxon']={'statistic':float(w.statistic),'pvalue':float(w.pvalue)}
        except ValueError:res['wilcoxon']={'statistic':0.0,'pvalue':1.0}
        d=(a-b).mean()/((a-b).std(ddof=1)+1e-12);res['cohens_d_paired']=float(d)
    print(json.dumps(res,indent=2))
