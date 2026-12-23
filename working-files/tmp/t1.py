import sys; sys.path.insert(0,"/tmp")
from tuner import *
score("base cap.2", variant())
score("cap.25 looks4", variant(exploration__cap=.25, rollout__looks=[200,500,1200,2400]))
score("cap.2 looks4", variant(rollout__looks=[200,500,1200,2400]))
