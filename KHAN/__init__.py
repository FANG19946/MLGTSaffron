import sys
from . import HYDRA
sys.modules["HYDRA"] = HYDRA
from .HYDRA import *