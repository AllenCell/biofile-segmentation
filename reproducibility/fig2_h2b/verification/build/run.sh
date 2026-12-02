D=${WORKSPACE:?set WORKSPACE to the check workspace, see EVIDENCE.md}/build
PY=/mnt/c/dev/bfs-paper-figures/.venv/bin/python
cd $D || exit 1
PYTHONPATH=$D/src $PY -I -c "
import sys; sys.path.insert(0,'$D/src')
import bfs_figures, matplotlib, numpy, pandas, platform; print(bfs_figures.__file__, sys.version.split()[0], 'mpl', matplotlib.__version__, 'numpy', numpy.__version__, 'pandas', pandas.__version__)
from matplotlib.font_manager import findfont, FontProperties; print('font', findfont(FontProperties(family='Arial')))
from bfs_figures.workflows.figures import figure_2; print(figure_2.main())
"
find $D/results -name 'figure_2.pdf' -exec sha256sum {} \;
