import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lib.plotting_revision import *
fig=plt.figure(figsize=(180/25.4,HEIGHTS['c']/25.4));letter(fig,'c');DRAW['c'](fig);save(fig,BASE/'panels/c')
