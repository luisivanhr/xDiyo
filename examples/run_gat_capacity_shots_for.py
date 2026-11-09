"""Local CUDA entry point for the fixed capacity and shots-for experiment."""
import os,sys,argparse
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['sources','prepare','checks','freeze','fit','select','evaluate','report','audit','run'])
    parser.add_argument('--run',type=Path,required=True);parser.add_argument('--job')
    args=parser.parse_args()
    if args.command=='sources':
        from gat_capacity_shots_for.sources import prepare_sources
        prepare_sources(args.run)
    elif args.command=='prepare':
        from gat_capacity_shots_for.preparation import prepare
        prepare(args.run)
    elif args.command in ('checks','freeze'):
        from gat_capacity_shots_for import checks
        getattr(checks,args.command)(args.run)
    elif args.command=='fit':
        from gat_capacity_shots_for.execution import fit
        fit(args.run,args.job)
    elif args.command=='select':
        from gat_capacity_shots_for.selection import seal
        seal(args.run)
    elif args.command=='evaluate':
        from gat_capacity_shots_for.execution import evaluate
        evaluate(args.run)
    elif args.command in ('report','audit'):
        from gat_capacity_shots_for import reporting
        getattr(reporting,args.command)(args.run)
    else:
        from gat_capacity_shots_for.orchestration import execute
        execute(args.run)

if __name__=='__main__':main()
