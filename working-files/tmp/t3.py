import sys; sys.path.insert(0,"/tmp")
from tuner import *
import adaptive_harness.learner as LL
from adaptive_harness.model import OutcomeModel
orig=OutcomeModel.fit
def insample(self, folds=(0,1)): return orig(self)
mode=sys.argv[1]
if mode=="in": OutcomeModel.fit=insample
L=[200,500,1200,2400]
for name,kw in {
 "arm10 cap.25 L4":dict(learning__arm_ridge_lambda=10.0, exploration__cap=.25, rollout__looks=L),
 "arm10 cap.2 L4":dict(learning__arm_ridge_lambda=10.0, exploration__cap=.2, rollout__looks=L),
 "arm10 cap.25 L4b":dict(learning__arm_ridge_lambda=10.0, exploration__cap=.25, rollout__looks=[150,300,600,1200]),
 "arm3 cap.2 L4b":dict(learning__arm_ridge_lambda=3.0, exploration__cap=.2, rollout__looks=[150,300,600,1200]),
}.items(): score(mode+" "+name, variant(**kw))
