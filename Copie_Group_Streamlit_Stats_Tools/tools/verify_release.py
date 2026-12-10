#!/usr/bin/env python3
"""Record verification evidence; full release validation fails on skips/gaps."""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'Copie_Group_Streamlit_Stats_Tools'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--allow-incomplete',action='store_true',help='Run available checks and report all gaps; does not certify a release.')
    parser.add_argument('--output',default=str(ROOT/'verification/checks.json'))
    args=parser.parse_args()
    if not args.allow_incomplete: os.environ['COPIE_BROWSER_TESTS']='1'
    modules={'numpy':'numpy','pandas':'pandas','scipy':'scipy','matplotlib':'matplotlib','seaborn':'seaborn',
             'sklearn':'scikit-learn','streamlit':'streamlit','statsmodels':'statsmodels','umap':'umap-learn',
             'shap':'shap','xgboost':'xgboost','plotly':'plotly','adjustText':'adjustText','playwright':'playwright','pytest':'pytest'}
    versions={};unavailable={}
    for module,distribution in modules.items():
        try:
            importlib.import_module(module)
            versions[distribution]=importlib.metadata.version(distribution)
        except Exception as exc:
            unavailable[distribution]=f'{type(exc).__name__}: {exc}'
    syntax=[]
    for folder in [ROOT/'Copie_Group_Streamlit_Stats_Tools',ROOT/'tests',ROOT/'tools']:
        for file in sorted(folder.rglob('*.py')):
            if any(p in file.parts for p in ('.venv','venv','__pycache__')): continue
            compile(file.read_bytes(),str(file),'exec');syntax.append(str(file.relative_to(ROOT)))
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'),top_level_dir=str(ROOT))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    target=platform.system()=='Linux' and sys.version_info[:2]==(3,12) and platform.machine() in ('x86_64','AMD64')
    full=target and not unavailable and result.wasSuccessful() and not result.skipped
    report={'python':sys.version,'platform':platform.platform(),'executable':sys.executable,
            'target_linux_python312':target,'full_release_verified':full,'versions':versions,'unavailable':unavailable,
            'syntax_checked':syntax,'source_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in syntax},'tests_run':result.testsRun,'passed':result.testsRun-len(result.errors)-len(result.failures)-len(result.skipped),
            'failures':[(str(t),message) for t,message in result.failures],
            'errors':[(str(t),message) for t,message in result.errors],
            'skipped':[(str(t),reason) for t,reason in result.skipped]}
    report['dependency_locks']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT/'Copie_Group_Streamlit_Stats_Tools/requirements.txt',ROOT/'requirements-test.txt')}
    try: report['git_head']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    except (subprocess.SubprocessError, OSError): report['git_head']=None
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(f'Verification evidence: {output}; full release verified: {full}')
    return 0 if result.wasSuccessful() and (full or args.allow_incomplete) else 2

if __name__=='__main__': raise SystemExit(main())
