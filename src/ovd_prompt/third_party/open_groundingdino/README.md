# Open-GroundingDino

Training utilities from [Open-GroundingDino](https://github.com/longzw1997/Open-GroundingDino) (MIT, see `LICENSE`), compared against commit `d248268`.

Every file has its imports rewritten to work inside this package. These files also have other changes:

| File | Change |
|---|---|
| `datasets/coco.py` | Repeats the augmentation until at least one box survives; removes Roboflow's placeholder category 0 |
| `datasets/odvg.py` | Negative labels are kept as a set |
| `engine.py`, `matcher.py` | Small adaptations for the prompt-learning models |
| `util/slconfig.py` | Dropped a `yapf` argument that newer versions no longer accept |
| `util/utils.py` | The first evaluated checkpoint can count as the best one |
