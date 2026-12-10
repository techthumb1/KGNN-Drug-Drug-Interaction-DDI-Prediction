"""Four-mode comparison on a stratified subsample, using the repository's own train()."""
import sys, json, random, collections, time
sys.path.insert(0, '/home/claude/techthumb1/kgnn-drug-drug-interaction-ddi-prediction')
import torch.serialization as ts
from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage
ts.add_safe_globals([DataEdgeAttr, DataTensorAttr, GlobalStorage])

from workbench.research.data import Dataset
from workbench.research.train import train

N_TRAIN, N_EVAL, EPOCHS, SEED = 12000, 3000, 20, 42
ds = Dataset.read('/home/claude/work/dbdata/final/audited_dataset-one_unseen.json')

def subsample(split, n):
    rows = [e for e in ds.examples if e.split == split]
    by = collections.defaultdict(list)
    for e in rows: by[e.label].append(e)
    rng = random.Random(SEED)
    for v in by.values(): rng.shuffle(v)
    # proportional, but at least 2 per class so every label survives
    out, labels = [], list(by)
    quota = {l: max(2, round(n * len(by[l]) / len(rows))) for l in labels}
    for l in labels: out += by[l][:quota[l]]
    rng.shuffle(out)
    return out

sub = subsample('train', N_TRAIN) + subsample('validation', N_EVAL) + subsample('test', N_EVAL)
small = ds.model_copy(update={'examples': sub})
counts = collections.Counter(e.split for e in sub)
print(f"subsample: {dict(counts)} | labels in train: "
      f"{len({e.label for e in sub if e.split=='train'})}/{len(ds.labels)}", flush=True)

results = {}
for mode in ('fingerprint', 'context', 'molecule', 'combined'):
    t = time.perf_counter()
    report = train(small, f'/home/claude/work/runs/long-{mode}', mode=mode, epochs=EPOCHS, seed=SEED)
    results[mode] = report
    print(f"DONE {mode} in {(time.perf_counter()-t)/60:.1f} min :: {json.dumps(report)}", flush=True)
    json.dump(results, open('/home/claude/work/runs/results-long.json', 'w'), indent=2)
print("ALL DONE", flush=True)
