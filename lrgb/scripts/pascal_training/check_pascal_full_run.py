import os as _os
import sys as _sys
from pathlib import Path as _Path

_LRGB = _Path(__file__).resolve().parents[2]
_sys.path.insert(0, str(_LRGB))
_os.chdir(_LRGB)
from pathlib import Path
import os, platform, subprocess, sys, json
root=Path.cwd()
print('=== NBA-GNN PascalVOC-SP full-run preflight ===')
print('Project:',root)
print('Python:',sys.version.split()[0],platform.platform())
try:
 import torch
 print('PyTorch:',torch.__version__,'MPS:',torch.backends.mps.is_available())
except Exception as e:print('PyTorch check:',repr(e))
try:
 import torch_geometric
 print('PyG:',torch_geometric.__version__)
except Exception as e:print('PyG check:',repr(e))
try:
 import yaml
except ImportError:
 yaml=None
print('\n=== Git changes (do NOT discard) ===')
for cmd in [['git','status','--short'],['git','rev-parse','HEAD']]:
 try:
  r=subprocess.run(cmd,capture_output=True,text=True,timeout=10)
  print(' '.join(cmd),'\n'+(r.stdout or r.stderr).strip()[:6000])
 except Exception as e:print('Git check:',repr(e))
print('\n=== PascalVOC configuration candidates ===')
configs=list(Path('configs').rglob('*.yaml'))+list(Path('configs').rglob('*.yml')) if Path('configs').exists() else []
found=[]
for p in configs:
 try:
  data=yaml.safe_load(p.read_text()) if yaml else {}
 except Exception as e:
  print('Unparseable YAML:',p,e);continue
 content=p.read_text(errors='replace')
 if any(q in str(p).lower()+content.lower() for q in ['vocsuperpixels','pascalvoc','voc_superpixels']):
  found.append(p)
  print('\nCONFIG:',p)
  if isinstance(data,dict):
   for key in ['dataset','gnn','model','optim','train','posenc_LapPE','out_dir','seed','run_multiple_splits']:
    if key in data:
     s=json.dumps(data[key],default=str,ensure_ascii=False)
     print(' ',key+':',s[:1800])
print('\nConfiguration count:',len(found))
print('\n=== Dataset and pilot/cache candidates ===')
for rootpath in [Path('datasets/VOCSuperpixels'),Path('datasets/VOCSuperpixels_lg'),Path('datasets/VOCSuperpixels_lg_bt')]:
 print('\n',rootpath,'exists:',rootpath.exists())
 if rootpath.exists():
  for p in sorted(rootpath.rglob('*')):
   if p.is_file() and (p.name in ['train.pt','val.pt','test.pt','train.pickle','val.pickle','test.pickle']):
    print(' ',p,'bytes:',p.stat().st_size)
print('\n=== Potential pilot restore utilities ===')
for p in sorted(Path('.').glob('*pascal*')):
 print(' ',p)
print('\n=== Next steps ===')
print('1. Verify model-specific YAML: 12 layers, dim 180, dropout 0.7, batch size 30, 200 epochs, AdamW lr 0.0005.')
print('2. Verify full train/val/test dataset sizes and correct line-graph variant; do not rely on cache filename alone.')
print('3. Verify train.mode is registered custom trainer, metric is macro-F1, seed 0--2, checkpoint selection uses validation data.')
print('4. Verify PyG/MPS supports the training operations, otherwise use CPU and document device differences.')
print('5. THEN use: python main.py --cfg PATH_TO_VERIFIED_YAML --repeat 3 seed 0 wandb.use False')
