import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lib.plotting_revision import *
for c,draw in DRAW.items():
    fig=plt.figure(figsize=(180/25.4,HEIGHTS[c]/25.4));letter(fig,c);draw(fig);save(fig,BASE/'panels'/c);plt.close(fig)
    print('panel',c,flush=True)
