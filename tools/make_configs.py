"""Generate experiment configs.

python tools/make_configs.py tune                 # LR tuning of the baselines (done)
python tools/make_configs.py cv_baselines         # 10 baselines x 5 folds, split into 2 kernels
python tools/make_configs.py ablation_dev         # DermHiera variants on fold-0 inner-val (development)
Best LRs are read from configs/best_lr.json (written by tools/collect.py tune ...).
"""
import json, sys

BASELINES = [  # heaviest first, for load balancing across the two GPUs
    ('vit_base_patch16_224.augreg_in1k', 'vitb16'),
    ('vgg19.tv_in1k', 'vgg19'),
    ('swin_tiny_patch4_window7_224.ms_in1k', 'swint'),
    ('efficientnet_b3.ra2_in1k', 'effb3'),
    ('convnext_tiny.fb_in1k', 'convnextt'),
    ('densenet121.tv_in1k', 'densenet121'),
    ('inception_v3.tv_in1k', 'inceptionv3'),
    ('legacy_xception.tf_in1k', 'xception'),
    ('resnet50.tv2_in1k', 'resnet50'),
    ('mobilenetv3_large_100.ra_in1k', 'mobilenetv3l'),
]
TUNE_LRS = [5e-5, 1.5e-4, 4.5e-4]
# minutes per 12-epoch tuning run on one T4 (measured) -> used only to balance the kernels
TUNE_MIN = {'vitb16': 33, 'vgg19': 22, 'swint': 16, 'effb3': 12, 'convnextt': 12.5, 'densenet121': 13,
            'inceptionv3': 7.5, 'xception': 12.5, 'resnet50': 9, 'mobilenetv3l': 4, 'dermhiera': 15}
CV = {'epochs': 25, 'warmup': 2, 'patience': 6}

ABLATIONS = {  # proposal Section 7.9 (A1-A8) + design-choice variants
    'A1_bare': {'amff': False, 'hla': 'none', 'supcon': 'none', 'thh': False},
    'A2_amff': {'amff': True, 'hla': 'none', 'supcon': 'none', 'thh': False},
    'A3_hla': {'amff': False, 'hla': 'topdown', 'supcon': 'none', 'thh': False},
    'A4_casupcon': {'amff': False, 'hla': 'none', 'supcon': 'ca', 'thh': False},
    'A5_thh': {'amff': False, 'hla': 'none', 'supcon': 'none', 'thh': True},
    'A6_amff_hla': {'amff': True, 'hla': 'topdown', 'supcon': 'none', 'thh': False},
    'A7_amff_hla_casupcon': {'amff': True, 'hla': 'topdown', 'supcon': 'ca', 'thh': False},
    'A8_full': {},
    'D1_hla_independent': {'hla': 'independent'},
    'D2_supcon_plain': {'supcon': 'plain'},
}


def write(name, jobs):
    json.dump({'stage': 'jobs', 'jobs': jobs}, open(f'configs/{name}.json', 'w'), indent=1)
    print(f'configs/{name}.json: {len(jobs)} jobs')


def tune():
    write('tune', [{'model': m, 'fold': 0, 'lr': lr, 'epochs': 12, 'warmup': 1, 'patience': 12,
                    'eval_test': False, 'tag': f'tune_{s}_lr{lr:g}'} for m, s in BASELINES for lr in TUNE_LRS])


def cv_baselines():
    best = json.load(open('configs/best_lr.json'))
    jobs = []
    for k in range(5):
        for m, s in BASELINES:
            jobs.append({'model': m, 'fold': k, 'lr': best[m], **CV, 'save_weights': k == 0, 'tag': f'{s}_f{k}',
                         '_est': TUNE_MIN[s] * CV['epochs'] / 12})
    # greedy split into two kernels of similar total time (each kernel has 2 GPUs)
    jobs.sort(key=lambda j: -j['_est'])
    parts, load = [[], []], [0.0, 0.0]
    for j in jobs:
        i = int(load[1] < load[0]); parts[i].append(j); load[i] += j['_est']
    for i, p in enumerate(parts):
        for j in p:
            j.pop('_est')
        write(f'cv_base_{"ab"[i]}', p)
        print(f'  estimated GPU time {load[i] / 60:.1f} h  -> ~{load[i] / 120:.1f} h on 2 GPUs')


def ablation_dev():
    best = json.load(open('configs/best_lr.json'))
    write('ablation_dev', [{'model': 'dermhiera', 'arch': arch, 'fold': 0, 'lr': best['dermhiera'], 'epochs': 12,
                            'warmup': 1, 'patience': 12, 'eval_test': False, 'tag': f'abl_{name}'}
                           for name, arch in ABLATIONS.items()])




# final model chosen after development rounds 2-5 (docs/dev_log.md)
DERMHIERA_FINAL = {'backbone': 'swin_tiny_patch4_window7_224.ms_in1k', 'native': True, 'amff': False,
                   'hla': 'topdown', 'thh': False, 'supcon': 'none'}


def cv_final(repeats=3, lr=1.5e-4):
    """3x5 repeated CV: DermHiera-final vs Swin-T. Swin-T repeat 0 = cv_base runs (same recipe and seed)."""
    jobs = []
    for r in range(repeats):
        for k in range(5):
            jobs.append({'model': 'dermhiera', 'arch': DERMHIERA_FINAL, 'fold': k, 'lr': lr, **CV, 'repeat': r,
                         'save_weights': k == 0 and r == 0, 'tag': f'dhfinal_r{r}_f{k}'})
            if r > 0:
                jobs.append({'model': 'swin_tiny_patch4_window7_224.ms_in1k', 'fold': k, 'lr': lr, **CV,
                             'repeat': r, 'tag': f'swint_r{r}_f{k}'})
    write('cv_final_a', jobs[0::2])
    write('cv_final_b', jobs[1::2])


if __name__ == '__main__':
    {'tune': tune, 'cv_baselines': cv_baselines, 'ablation_dev': ablation_dev, 'cv_final': cv_final}[sys.argv[1]]()
