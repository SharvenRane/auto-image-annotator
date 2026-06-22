# auto-image-annotator

A small annotation agent that labels images, scores how sure it is about each
label, and sends the shaky cases to a human. The idea is the one behind most
practical labeling pipelines: let the model handle the easy majority on its own,
and spend scarce human attention only where the model hesitates.

## What it does

For every input the agent runs three steps:

1. The model wrapper turns the input into a class probability distribution.
2. A confidence scorer reduces that distribution to a single number in the
   range zero to one.
3. If the confidence clears a threshold the predicted label is accepted
   automatically. If it does not, the case is pushed onto a review queue for a
   person to resolve.

Because the gate keeps only the predictions the model is sure about, the set of
accepted labels ends up cleaner than the model's raw output across everything.

## Why synthetic data

The repo carries its own data generator so nothing is downloaded and the tests
stay fast on a plain CPU. Each "image" is a flat feature vector drawn from a
class conditional Gaussian. The class centers sit far enough apart that a linear
model learns them, while the overlapping tails create genuinely ambiguous
points. Those ambiguous points are exactly what the confidence gate should catch
and defer. Swapping in real image features later means changing only the data
module and the model wrapper.

## Layout

```
src/
  data.py           synthetic class conditional Gaussian generator
  model.py          torch linear classifier wrapper plus a stable softmax
  confidence.py     margin and entropy confidence scorers, both in [0, 1]
  review_queue.py   first in first out human review queue with resolution
  annotator.py      the agent that gates on confidence and routes to review
tests/
  test_model_data.py    data shapes, reproducibility, model learns the task
  test_confidence.py    scorer properties: bounds, sharpness, peaked vs flat
  test_review_queue.py  queue ordering and resolution behavior
  test_annotator.py     accept, queue, partition, and accuracy lift
```

## Confidence scorers

Two scorers ship in `confidence.py`. Both return higher values for more peaked
distributions.

* Margin: the gap between the top class probability and the runner up. A wide
  gap means the model strongly prefers one answer.
* Entropy: one minus the Shannon entropy normalized by the log of the class
  count. A flat distribution scores near zero, a spike scores near one.

The annotator defaults to the margin scorer but accepts either, so you can study
how the choice changes what gets deferred.

## Usage

```python
import numpy as np
from src.data import make_dataset
from src.model import LinearClassifier
from src.annotator import Annotator

train = make_dataset(n_per_class=200, n_classes=3, dim=16, seed=0)
test = make_dataset(n_per_class=200, n_classes=3, dim=16, seed=1)

model = LinearClassifier(dim=16, n_classes=3, seed=0).fit(train.x, train.y)

agent = Annotator(model, threshold=0.5)
agent.annotate_batch(test.x, true_labels=test.y)

print(len(agent.accepted), "auto accepted")
print(len(agent.queue), "sent to review")

# A human (here an oracle) clears the queue.
while not agent.queue.is_empty():
    nxt = agent.queue.peek()
    agent.queue.resolve_next(label=nxt.true_label)
```

The `true_labels` argument is carried into queue items only so that synthetic
experiments can audit accuracy. It never influences whether a case is accepted.

## A run on this machine

Training a linear classifier on three separable Gaussian classes and annotating
a fresh test split of 600 points with a margin threshold of 0.5 produced:

```
total        600
accepted     562
queued        38
full_acc     0.928
accepted_acc 0.956
```

So the agent deferred 38 of the 600 cases, and the labels it accepted on its own
were more accurate than its predictions over the whole set. Your numbers will
shift with the seed, the threshold, and the class separation.

## Tests

```
cd auto-image-annotator
python -m pytest tests/ -q
```

The suite checks behavior rather than fixed numbers: confident predictions are
auto accepted, unconfident ones land in the queue, the two sets partition the
batch with no overlap, and the accepted subset is strictly more accurate than
the full set. A run here reported 22 passed.
```
......................                                                   [100%]
22 passed
```
