"""Unified entry point. Full training writes to a NEW run folder by default."""
from pathlib import Path
from datetime import datetime
import argparse,os,subprocess,sys,json
sys.stdout.reconfigure(encoding='utf-8',errors='replace')
PROJECT=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('mode',choices=['verify','report','all','core','research'])
p.add_argument('--output',type=Path,help='New output directory for all; existing artifact directory for verify/report.')
p.add_argument('--threads',type=int,default=4)
p.add_argument('--deps',type=Path,help='Optional additional Python dependency directory.')
p.add_argument('--office',type=Path,help='Optional LibreOffice executable for PDF export.')
a=p.parse_args()
if a.mode in ['all','core']:
    root=(a.output or PROJECT/'runs'/datetime.now().strftime('%Y%m%d-%H%M%S')).resolve()
    if root.exists():p.error('Full training requires a new output directory to preserve existing results.')
    root.mkdir(parents=True)
else:root=(a.output or PROJECT).resolve()
env=os.environ.copy();env['WATERMASTER_RUN_ROOT']=str(root)
env['PYTHONIOENCODING']='utf-8';env['PYTHONUTF8']='1'
env['PYTHONPATH']=str(PROJECT)+os.pathsep+env.get('PYTHONPATH','')
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:env[k]=str(a.threads)
(root/'logs').mkdir(parents=True,exist_ok=True)
record={'mode':a.mode,'started':datetime.now().isoformat(),'steps':[]}

def step(script,*args):
    bootstrap='import sys,runpy; sys.path.insert(0,sys.argv.pop(1)); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name="__main__")'
    command=([sys.executable,'-c',bootstrap,str(a.deps.resolve()),str(PROJECT/'scripts'/script),*args]
             if a.deps else [sys.executable,str(PROJECT/'scripts'/script),*args])
    print('Running '+script,flush=True);start=datetime.now().isoformat()
    with (root/'logs'/f'{Path(script).stem}.log').open('w',encoding='utf-8') as log:
        proc=subprocess.Popen(command,cwd=PROJECT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
        code=proc.wait()
    record['steps'].append({'script':script,'started':start,'finished':datetime.now().isoformat(),'exit_code':code})
    (root/'logs'/f'run_{a.mode}.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    if code:raise SystemExit(f'{script} failed ({code}); see {root / "logs"}.')

if a.mode in ['all','core']:
    step('check_encoding.py');step('data_audit.py')
    step('train_evaluate.py','--threads',str(a.threads));step('age_association.py')
    step('robustness.py','--threads',str(a.threads))
    step('predict_unlabelled.py')
if a.mode in ['all','core','verify']:
    step('verify_core.py');step('verify_robustness.py');step('verify_project.py')
if a.mode in ['all','research']:
    step('extended_research.py','--threads',str(a.threads))
    step('research_depth.py','--threads',str(a.threads))
if a.mode in ['all','research','verify']:step('verify_research.py')
if a.mode in ['all','report']:
    step('final_figures.py')  # 11 figures + black-text set for the appendix
    if (PROJECT/'scripts'/'build_final_documents.py').exists():step('build_final_documents.py')
    if a.office and (PROJECT/'scripts'/'export_pdf.py').exists():step('export_pdf.py','--office',str(a.office.resolve()))
    print('Slides and appendix: node scripts/build_final_deck.js ; node scripts/build_appendix.js',flush=True)
record['finished']=datetime.now().isoformat()
(root/'logs'/f'run_{a.mode}.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
print(f'Completed {a.mode}: {root}')
