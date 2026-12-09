import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from copyne_runner.refresh import refresh_existing_report
parser=argparse.ArgumentParser(description='Recover CER and NE-CER S/D/I from saved records; no GPU needed.')
parser.add_argument('--run',required=True);parser.add_argument('--output',required=True)
parser.add_argument('--annotations',help='Optional original JSONL annotations for global NE/non-NE alignment split')
args=parser.parse_args()
refresh_existing_report(args.run,args.output,args.annotations)
