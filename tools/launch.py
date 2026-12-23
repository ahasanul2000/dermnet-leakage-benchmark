"""Build a Kaggle script kernel from src/dermhiera.py + a JSON config, and optionally push it.

usage: python tools/launch.py configs/<name>.json [--push]
The kernel folder is written to kaggle/<name>/ (run.py + kernel-metadata.json).
"""
import json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USER = 'ahasanulhaquedidar'
DATASETS = ['shubhamgoel27/dermnet', 'rajandasguptaml/dermnet-copies-shared-pictures-and-grouped-folds']
DATA_KERNEL = f'{USER}/dermhiera-data'


def main():
    cfg_path = sys.argv[1]
    cfg = json.load(open(cfg_path))
    name = os.path.splitext(os.path.basename(cfg_path))[0].replace('_', '-')
    src = open(os.path.join(ROOT, 'src', 'dermhiera.py')).read()
    marker = 'CONFIG = None  # @@CONFIG@@'
    assert src.count(marker) == 1
    run = src.replace(marker, 'CONFIG = ' + json.dumps(cfg, indent=1).replace('true', 'True').replace('false', 'False').replace('null', 'None'))
    d = os.path.join(ROOT, 'kaggle', name)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, 'run.py'), 'w').write(run)
    prepare = cfg['stage'] == 'prepare'
    meta = {
        'id': f'{USER}/dermhiera-{name}', 'title': f'dermhiera {name}', 'code_file': 'run.py',
        'language': 'python', 'kernel_type': 'script', 'is_private': True,
        'enable_gpu': cfg['stage'] in ('jobs', 'xai'), 'enable_internet': True,
        'dataset_sources': DATASETS if prepare else [],
        'kernel_sources': cfg.get('kernel_sources', []) if prepare else [cfg.get('data_kernel', DATA_KERNEL)] + cfg.get('kernel_sources', []), 'competition_sources': [],
    }
    json.dump(meta, open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=1)
    print('kernel folder:', d, '| id:', meta['id'], '| jobs:', len(cfg.get('jobs', [])))
    if '--push' in sys.argv:
        kag = os.path.join(ROOT, '.venv', 'bin', 'kaggle')
        subprocess.check_call([kag, 'kernels', 'push', '-p', d], env=dict(os.environ, PYTHONWARNINGS='ignore'))


if __name__ == '__main__':
    main()
