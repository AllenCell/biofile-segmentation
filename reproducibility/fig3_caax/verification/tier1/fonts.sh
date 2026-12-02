#!/usr/bin/env bash
# Which font files the figure build registers on this machine, their sha256, and the font
# subsets embedded in the published PDFs.  usage: FIGREPO=<checkout> bash fonts.sh
set -u
: "${FIGREPO:?}"
cd "$FIGREPO" || exit 1
sha256sum /mnt/c/Windows/Fonts/arial.ttf /mnt/c/Windows/Fonts/arialbd.ttf \
          /mnt/c/Windows/Fonts/ariali.ttf /mnt/c/Windows/Fonts/arialbi.ttf 2>&1
.venv/bin/python -I -c "
from bfs_figures.settings.style import register_fonts, resolved_family
print('registered', register_fonts(), 'resolved family', resolved_family())
import pypdf
for f in ['figures/figure_3.pdf', 'figures/figure_3_montage.pdf', 'figures/supp_figure_4.pdf']:
    r = pypdf.PdfReader(f); fonts = set()
    def walk(res, depth=0):
        if depth > 4: return
        for v in res.get('/Font', {}).values(): fonts.add(str(v.get_object().get('/BaseFont')).split('+')[-1])
        for v in res.get('/XObject', {}).values():
            o = v.get_object()
            if o.get('/Resources'): walk(o['/Resources'], depth + 1)
    for p in r.pages: walk(p.get('/Resources', {}))
    print(f, len(r.pages), 'pages; embedded font families', sorted(fonts))
"
