"""Single local driver for the fixed speed and residual-feedback experiment."""
from pathlib import Path
import argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','check','speed','run','resume','fit','evaluate','report','audit'])
    p.add_argument('--run',required=True,type=Path);p.add_argument('--job');args=p.parse_args()
    if args.command=='speed':
        from gat_speed_residuals.engineering import run
        run(args.run)
    elif args.command=='prepare':
        from gat_speed_residuals.preparation import prepare
        prepare(args.run)
    else:
        from gat_speed_residuals import orchestration
        orchestration.dispatch(args)

if __name__=='__main__':main()
