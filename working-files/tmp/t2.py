import sys; sys.path.insert(0,"/tmp")
from tuner import *
L=[200,500,1200,2400]
score("arm10 cap.2 L4", variant(learning__arm_ridge_lambda=10.0, rollout__looks=L))
score("arm10 cap.25 L4", variant(learning__arm_ridge_lambda=10.0, exploration__cap=.25, rollout__looks=L))
score("arm10 cap.2 L4 g30", variant(learning__arm_ridge_lambda=10.0, exploration__gamma_scale=30.0, rollout__looks=L))
score("arm3 cap.2 L4", variant(rollout__looks=L))
