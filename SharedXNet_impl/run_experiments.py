import argparse,subprocess,sys
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--config',default='config.yaml');ap.add_argument('--seeds',nargs='+',type=int,default=[11,22,33,44,55]);args=ap.parse_args();
 for s in args.seeds: print(f'Run seed {s}: edit config seed or use separate config in production.')
 print('Template runner included; for full repeated experiments duplicate config per seed and call train_multitask.py/evaluate.py.')
