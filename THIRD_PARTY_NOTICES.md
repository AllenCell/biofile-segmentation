# Third-party software notices — BFS2 2.34.0

Channel: **default installation (pip, Windows) — pip install bfs2**  
Generated: 2026-09-25  
Third-party packages: **214**

BFS2 itself is licensed under BSD-3-Clause; see `LICENSE`. This file covers
the third-party packages this channel installs. Each remains under its own
licence, held by its own copyright holders, and nothing here modifies those
terms or BFS2's.

> **This file is an inventory, not a complete notice.** It was generated
> from package metadata, which gives each licence's identifier but rarely
> its full text and never the per-package copyright line that MIT and BSD
> require. Before shipping a release, regenerate it against a built
> environment (`--from-env`), which reads the real licence files the
> installed wheels carry.

## Your rights to the LGPL components

These packages are under the GNU Lesser General Public License:

- **fastremap** 1.20.0 — LGPL-3.0
- **fill-voids** 2.1.2 — LGPL-3.0-or-later
- **pylibczirw** 6.1.0 — GNU Lesser General Public License v3 (LGPLv3)
- **pyside6** 6.11.2 — LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only
- **pyside6-addons** 6.11.2 — LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only
- **pyside6-essentials** 6.11.2 — LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only
- **shiboken6** 6.11.2 — LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only

BFS2 uses each of them as a separate, unmodified, prebuilt library, loaded
while BFS2 runs. None is modified, compiled into BFS2's own files, or copied
into BFS2's source tree.

The LGPL entitles you to replace any of these libraries with your own
version and keep using BFS2 with it. Each is installed as an ordinary,
separately versioned package in BFS2's environment, so you can do that with
the package manager alone and without access to any other part of BFS2:

```
# inside BFS2's environment
pip install --upgrade <package>        # newer version
pip install --force-reinstall <path>   # your own build
```

Each project's own source and build instructions are reachable from its
link in the inventory below. Some of these projects publish a source
archive alongside their prebuilt packages and some publish only built
packages, so this notice does not claim that a source archive exists for
every one of them. Where a licence obliges the Allen Institute for Cell
Science to provide the corresponding source for a library shipped in a
release, it will be provided on request.

## Packages by licence

### Apache Software License  (1)

- rangehttpserver 1.4.0 — <https://pypi.org/project/rangehttpserver/1.4.0/>

### Apache-2.0  (25)

- aiobotocore 3.9.1 — <https://pypi.org/project/aiobotocore/3.9.1/>
- aiosignal 1.4.0 — declared as "Apache 2.0" — <https://pypi.org/project/aiosignal/1.4.0/>
- asttokens 3.0.2 — declared as "Apache 2.0" — <https://pypi.org/project/asttokens/3.0.2/>
- botocore 1.43.75 — <https://pypi.org/project/botocore/1.43.75/>
- cmake 4.4.3 — declared as "Apache 2.0" — <https://pypi.org/project/cmake/4.4.3/>
- deprecation 2.1.0 — declared as "Apache 2" — <https://pypi.org/project/deprecation/2.1.0/>
- fire 0.7.1 — <https://pypi.org/project/fire/0.7.1/>
- frozenlist 1.8.0 — <https://pypi.org/project/frozenlist/1.8.0/>
- google-crc32c 1.9.0 — <https://pypi.org/project/google-crc32c/1.9.0/>
- msgpack 1.2.2 — <https://pypi.org/project/msgpack/1.2.2/>
- multidict 6.9.1 — declared as "Apache License 2.0" — <https://pypi.org/project/multidict/6.9.1/>
- opencv-python-headless 5.0.0.93 — declared as "Apache 2.0" — <https://pypi.org/project/opencv-python-headless/5.0.0.93/>
- propcache 0.5.4 — <https://pypi.org/project/propcache/0.5.4/>
- pyarrow 25.0.1 — <https://pypi.org/project/pyarrow/25.0.1/>
- pydeck 0.9.3 — declared as "Apache License 2.0" — <https://pypi.org/project/pydeck/0.9.3/>
- python-multipart 0.0.32 — <https://pypi.org/project/python-multipart/0.0.32/>
- requests 2.34.2 — <https://pypi.org/project/requests/2.34.2/>
- segment-anything 1.0 — <https://pypi.org/project/segment-anything/1.0/>
- sortedcontainers 2.4.0 — declared as "Apache 2.0" — <https://pypi.org/project/sortedcontainers/2.4.0/>
- streamlit 1.64.0 — <https://pypi.org/project/streamlit/1.64.0/>
- tornado 6.5.10 — <https://pypi.org/project/tornado/6.5.10/>
- tzdata 2026.4 — <https://pypi.org/project/tzdata/2026.4/>
- watchdog 6.0.0 — <https://pypi.org/project/watchdog/6.0.0/>
- xarray 2026.7.0 — <https://pypi.org/project/xarray/2026.7.0/>
- yarl 1.25.1 — <https://pypi.org/project/yarl/1.25.1/>

### Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT  (1)

- torch 2.14.0 — <https://pypi.org/project/torch/2.14.0/>

### Apache-2.0 AND MIT  (1)

- aiohttp 3.14.3 — <https://pypi.org/project/aiohttp/3.14.3/>

### Apache-2.0 OR BSD-2-Clause  (1)

- packaging 26.3 — <https://pypi.org/project/packaging/26.3/>

### BSD (clause count not declared)  (36)

- altair 6.3.0 — declared as "BSD License" — <https://pypi.org/project/altair/6.3.0/>
- bioio 3.5.1 — declared as "BSD License" — <https://pypi.org/project/bioio/3.5.1/>
- bioio-base 3.5.0 — declared as "BSD License" — <https://pypi.org/project/bioio-base/3.5.0/>
- cachey 0.2.1 — declared as "BSD" — <https://pypi.org/project/cachey/0.2.1/>
- cellpose 4.2.1.1 — declared as "BSD" — <https://pypi.org/project/cellpose/4.2.1.1/>
- centrosome 1.3.4 — declared as "BSD" — <https://pypi.org/project/centrosome/1.3.4/>
- colorama 0.4.6 — declared as "BSD License" — <https://pypi.org/project/colorama/0.4.6/>
- comm 0.2.3 — declared as "BSD License" — <https://pypi.org/project/comm/0.2.3/>
- cycler 0.12.1 — declared as "BSD License" — <https://pypi.org/project/cycler/0.12.1/>
- flexcache 0.3 — declared as "BSD" — <https://pypi.org/project/flexcache/0.3/>
- freetype-py 2.5.1 — declared as "BSD License" — <https://pypi.org/project/freetype-py/2.5.1/>
- heapdict 1.0.1 — declared as "BSD" — <https://pypi.org/project/heapdict/1.0.1/>
- ipython-pygments-lexers 1.1.1 — declared as "BSD License" — <https://pypi.org/project/ipython-pygments-lexers/1.1.1/>
- itsdangerous 2.2.0 — declared as "BSD License" — <https://pypi.org/project/itsdangerous/2.2.0/>
- jinja2 3.1.6 — declared as "BSD License" — <https://pypi.org/project/jinja2/3.1.6/>
- jupyter-client 8.10.0 — declared as "BSD License" — <https://pypi.org/project/jupyter-client/8.10.0/>
- kiwisolver 1.5.1 — declared as "BSD License" — <https://pypi.org/project/kiwisolver/1.5.1/>
- mpmath 1.3.0 — declared as "BSD" — <https://pypi.org/project/mpmath/1.3.0/>
- napari-arboretum 0.2.0 — declared as "BSD License" — <https://pypi.org/project/napari-arboretum/0.2.0/>
- nest-asyncio 1.6.0 — declared as "BSD" — <https://pypi.org/project/nest-asyncio/1.6.0/>
- pandas 3.0.6 — declared as "BSD License" — <https://pypi.org/project/pandas/3.0.6/>
- partd 1.4.2 — declared as "BSD" — <https://pypi.org/project/partd/1.4.2/>
- pint 0.26.1 — declared as "BSD" — <https://pypi.org/project/pint/0.26.1/>
- prompt-toolkit 3.0.53 — declared as "BSD License" — <https://pypi.org/project/prompt-toolkit/3.0.53/>
- pyopengl 3.1.10 — declared as "BSD License" — <https://pypi.org/project/pyopengl/3.1.10/>
- qtconsole 5.7.2 — declared as "BSD" — <https://pypi.org/project/qtconsole/5.7.2/>
- s3fs 2026.9.0 — declared as "BSD" — <https://pypi.org/project/s3fs/2026.9.0/>
- scikit-image 0.26.0 — declared as "BSD License" — <https://pypi.org/project/scikit-image/0.26.0/>
- scipy 1.18.1 — declared as "BSD License" — <https://pypi.org/project/scipy/1.18.1/>
- semver 3.1.0 — declared as "BSD License" — <https://pypi.org/project/semver/3.1.0/>
- sympy 1.14.0 — declared as "BSD" — <https://pypi.org/project/sympy/1.14.0/>
- tinycss2 1.5.1 — declared as "BSD License" — <https://pypi.org/project/tinycss2/1.5.1/>
- torchvision 0.29.0 — declared as "BSD" — <https://pypi.org/project/torchvision/0.29.0/>
- traitlets 5.16.1 — declared as "BSD License" — <https://pypi.org/project/traitlets/5.16.1/>
- webencodings 0.6.1 — declared as "BSD License" — <https://pypi.org/project/webencodings/0.6.1/>
- zict 3.0.0 — declared as "BSD" — <https://pypi.org/project/zict/3.0.0/>

### BSD-2-Clause  (7)

- imageio 2.37.4 — <https://pypi.org/project/imageio/2.37.4/>
- imageio-ffmpeg 0.6.0 — <https://pypi.org/project/imageio-ffmpeg/0.6.0/>
- locket 1.0.0 — <https://pypi.org/project/locket/1.0.0/>
- ome-zarr 0.19.2 — <https://pypi.org/project/ome-zarr/0.19.2/>
- pygments 2.21.0 — <https://pypi.org/project/pygments/2.21.0/>
- tblib 3.2.2 — <https://pypi.org/project/tblib/3.2.2/>
- wrapt 2.4.1 — <https://pypi.org/project/wrapt/2.4.1/>

### BSD-3-Clause  (49)

- app-model 0.5.1 — declared as "BSD 3-Clause License" — <https://pypi.org/project/app-model/0.5.1/>
- click 8.5.0 — <https://pypi.org/project/click/8.5.0/>
- cloudpickle 3.1.2 — <https://pypi.org/project/cloudpickle/3.1.2/>
- contourpy 1.4.0 — <https://pypi.org/project/contourpy/1.4.0/>
- dask 2026.8.0 — <https://pypi.org/project/dask/2026.8.0/>
- distributed 2026.8.0 — <https://pypi.org/project/distributed/2026.8.0/>
- flexparser 0.4 — <https://pypi.org/project/flexparser/0.4/>
- fsspec 2026.9.0 — <https://pypi.org/project/fsspec/2026.9.0/>
- idna 3.20 — <https://pypi.org/project/idna/3.20/>
- imagecodecs 2026.8.16 — <https://pypi.org/project/imagecodecs/2026.8.16/>
- in-n-out 0.2.1 — declared as "BSD 3-Clause License" — <https://pypi.org/project/in-n-out/0.2.1/>
- ipykernel 6.31.0 — <https://pypi.org/project/ipykernel/6.31.0/>
- ipython 9.17.1 — <https://pypi.org/project/ipython/9.17.1/>
- joblib 1.6.0 — <https://pypi.org/project/joblib/1.6.0/>
- jupyter-core 5.9.1 — <https://pypi.org/project/jupyter-core/5.9.1/>
- lazy-loader 0.6 — <https://pypi.org/project/lazy-loader/0.6/>
- lxml 6.1.3 — <https://pypi.org/project/lxml/6.1.3/>
- markupsafe 3.0.3 — <https://pypi.org/project/markupsafe/3.0.3/>
- matplotlib-inline 0.2.2 — <https://pypi.org/project/matplotlib-inline/0.2.2/>
- mrc 0.4.0 — <https://pypi.org/project/mrc/0.4.0/>
- msgspec 0.21.1 — <https://pypi.org/project/msgspec/0.21.1/>
- napari 0.9.1 — <https://pypi.org/project/napari/0.9.1/>
- napari-console 0.1.4 — <https://pypi.org/project/napari-console/0.1.4/>
- napari-matplotlib 3.0.2 — <https://pypi.org/project/napari-matplotlib/3.0.2/>
- napari-ome-zarr 0.10.0 — <https://pypi.org/project/napari-ome-zarr/0.10.0/>
- napari-plugin-manager 0.1.11 — <https://pypi.org/project/napari-plugin-manager/0.1.11/>
- napari-svg 0.2.1 — declared as "BSD-3" — <https://pypi.org/project/napari-svg/0.2.1/>
- nd2 0.11.3 — declared as "BSD 3-Clause License" — <https://pypi.org/project/nd2/0.11.3/>
- networkx 3.7 — <https://pypi.org/project/networkx/3.7/>
- npe2 0.9.0 — <https://pypi.org/project/npe2/0.9.0/>
- pooch 1.9.0 — <https://pypi.org/project/pooch/1.9.0/>
- protobuf 7.36.2 — declared as "3-Clause BSD License" — <https://pypi.org/project/protobuf/7.36.2/>
- psutil 7.2.2 — <https://pypi.org/project/psutil/7.2.2/>
- psygnal 0.16.1 — declared as "BSD 3-Clause License" — <https://pypi.org/project/psygnal/0.16.1/>
- pyconify 0.2.1 — <https://pypi.org/project/pyconify/0.2.1/>
- python-dotenv 1.2.3 — <https://pypi.org/project/python-dotenv/1.2.3/>
- pyzmq 27.2.0 — <https://pypi.org/project/pyzmq/27.2.0/>
- resource-backed-dask-array 0.1.0 — <https://pypi.org/project/resource-backed-dask-array/0.1.0/>
- roifile 2026.9.22 — <https://pypi.org/project/roifile/2026.9.22/>
- scikit-learn 1.9.1 — <https://pypi.org/project/scikit-learn/1.9.1/>
- starlette 1.7.0 — <https://pypi.org/project/starlette/1.7.0/>
- superqt 0.8.2 — declared as "BSD 3-Clause License" — <https://pypi.org/project/superqt/0.8.2/>
- threadpoolctl 3.7.0 — <https://pypi.org/project/threadpoolctl/3.7.0/>
- tifffile 2026.9.20 — <https://pypi.org/project/tifffile/2026.9.20/>
- toolz 1.1.0 — <https://pypi.org/project/toolz/1.1.0/>
- uvicorn 0.54.0 — <https://pypi.org/project/uvicorn/0.54.0/>
- vispy 0.16.2 — <https://pypi.org/project/vispy/0.16.2/>
- websockets 16.1.1 — <https://pypi.org/project/websockets/16.1.1/>
- zstandard 0.25.0 — <https://pypi.org/project/zstandard/0.25.0/>

### BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0  (1)

- numpy 2.5.3 — <https://pypi.org/project/numpy/2.5.3/>

### BSD-3-Clause AND TCL  (1)

- ujson 6.0.0 — <https://pypi.org/project/ujson/6.0.0/>

### CC-BY-4.0  (1)

- nellie 1.0.4 — <https://pypi.org/project/nellie/1.0.4/>

### Dual License  (1)

- python-dateutil 2.9.0.post0 — <https://pypi.org/project/python-dateutil/2.9.0.post0/>

### ISC  (1)

- shellingham 1.5.4 — declared as "ISC License" — <https://pypi.org/project/shellingham/1.5.4/>

### LGPL-3.0 (only-or-later not declared)  (2)

- fastremap 1.20.0 — declared as "LGPL-3.0" — <https://pypi.org/project/fastremap/1.20.0/>
- pylibczirw 6.1.0 — declared as "GNU Lesser General Public License v3 (LGPLv3)" — <https://pypi.org/project/pylibczirw/6.1.0/>

### LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only  (4)

- pyside6 6.11.2 — <https://pypi.org/project/pyside6/6.11.2/>
- pyside6-addons 6.11.2 — <https://pypi.org/project/pyside6-addons/6.11.2/>
- pyside6-essentials 6.11.2 — <https://pypi.org/project/pyside6-essentials/6.11.2/>
- shiboken6 6.11.2 — <https://pypi.org/project/shiboken6/6.11.2/>

### LGPL-3.0-or-later  (1)

- fill-voids 2.1.2 — <https://pypi.org/project/fill-voids/2.1.2/>

### MIT  (74)

- aioitertools 0.13.0 — <https://pypi.org/project/aioitertools/0.13.0/>
- annotated-doc 0.0.5 — <https://pypi.org/project/annotated-doc/0.0.5/>
- annotated-types 0.8.0 — <https://pypi.org/project/annotated-types/0.8.0/>
- anyio 4.15.1 — <https://pypi.org/project/anyio/4.15.1/>
- array-api-compat 1.15.0 — <https://pypi.org/project/array-api-compat/1.15.0/>
- attrs 26.1.0 — <https://pypi.org/project/attrs/26.1.0/>
- bioio-dv 1.2.0 — declared as "MIT License" — <https://pypi.org/project/bioio-dv/1.2.0/>
- bioio-nd2 2.5.0 — declared as "MIT License" — <https://pypi.org/project/bioio-nd2/2.5.0/>
- bioio-ome-tiff 1.4.0 — declared as "MIT License" — <https://pypi.org/project/bioio-ome-tiff/1.4.0/>
- bioio-ome-zarr 3.8.1 — declared as "MIT License" — <https://pypi.org/project/bioio-ome-zarr/3.8.1/>
- bioio-tifffile 1.3.1 — declared as "MIT License" — <https://pypi.org/project/bioio-tifffile/1.3.1/>
- build 1.6.1 — <https://pypi.org/project/build/1.6.1/>
- charset-normalizer 3.5.1 — <https://pypi.org/project/charset-normalizer/3.5.1/>
- cp-measure 0.2.0 — <https://pypi.org/project/cp-measure/0.2.0/>
- debugpy 1.8.22 — <https://pypi.org/project/debugpy/1.8.22/>
- deprecated 1.3.1 — <https://pypi.org/project/deprecated/1.3.1/>
- docstring-parser 0.18.0 — <https://pypi.org/project/docstring-parser/0.18.0/>
- donfig 0.8.1.post1 — <https://pypi.org/project/donfig/0.8.1.post1/>
- elementpath 5.1.4 — <https://pypi.org/project/elementpath/5.1.4/>
- executing 2.2.1 — <https://pypi.org/project/executing/2.2.1/>
- filelock 4.0.3 — <https://pypi.org/project/filelock/4.0.3/>
- fonttools 4.66.0 — <https://pypi.org/project/fonttools/4.66.0/>
- geff 1.3.1.1.3 — <https://pypi.org/project/geff/1.3.1.1.3/>
- geff-spec 1.3.0 — <https://pypi.org/project/geff-spec/1.3.0/>
- h11 0.16.0 — <https://pypi.org/project/h11/0.16.0/>
- hsluv 5.0.4 — <https://pypi.org/project/hsluv/5.0.4/>
- httptools 0.8.0 — <https://pypi.org/project/httptools/0.8.0/>
- jedi 0.20.0 — <https://pypi.org/project/jedi/0.20.0/>
- jmespath 1.1.0 — <https://pypi.org/project/jmespath/1.1.0/>
- jsonschema 4.26.0 — <https://pypi.org/project/jsonschema/4.26.0/>
- jsonschema-specifications 2025.9.1 — <https://pypi.org/project/jsonschema-specifications/2025.9.1/>
- kerchunk 0.2.10 — <https://pypi.org/project/kerchunk/0.2.10/>
- magicgui 0.10.2 — <https://pypi.org/project/magicgui/0.10.2/>
- mahotas 1.4.19 — <https://pypi.org/project/mahotas/1.4.19/>
- markdown-it-py 4.2.0 — declared as "MIT License" — <https://pypi.org/project/markdown-it-py/4.2.0/>
- mdurl 0.1.2 — declared as "MIT License" — <https://pypi.org/project/mdurl/0.1.2/>
- napari-plugin-engine 0.2.1 — <https://pypi.org/project/napari-plugin-engine/0.2.1/>
- narwhals 2.26.0 — <https://pypi.org/project/narwhals/2.26.0/>
- natsort 8.4.0 — <https://pypi.org/project/natsort/8.4.0/>
- numcodecs 0.17.0 — <https://pypi.org/project/numcodecs/0.17.0/>
- ome-types 0.6.3 — <https://pypi.org/project/ome-types/0.6.3/>
- ome-zarr-models 1.8.1 — declared as "MIT License" — <https://pypi.org/project/ome-zarr-models/1.8.1/>
- parso 0.8.7 — <https://pypi.org/project/parso/0.8.7/>
- pip 26.2.1 — <https://pypi.org/project/pip/26.2.1/>
- platformdirs 4.11.14 — <https://pypi.org/project/platformdirs/4.11.14/>
- pure-eval 0.2.4 — <https://pypi.org/project/pure-eval/0.2.4/>
- pydantic 2.12.5 — <https://pypi.org/project/pydantic/2.12.5/>
- pydantic-core 2.41.5 — <https://pypi.org/project/pydantic-core/2.41.5/>
- pydantic-extra-types 2.11.1 — <https://pypi.org/project/pydantic-extra-types/2.11.1/>
- pydantic-settings 2.15.0 — <https://pypi.org/project/pydantic-settings/2.15.0/>
- pydantic-zarr 0.10.0 — <https://pypi.org/project/pydantic-zarr/0.10.0/>
- pyparsing 3.3.3 — <https://pypi.org/project/pyparsing/3.3.3/>
- pyproject-hooks 1.3.3 — <https://pypi.org/project/pyproject-hooks/1.3.3/>
- pyyaml 6.0.3 — <https://pypi.org/project/pyyaml/6.0.3/>
- qtpy 2.4.3 — <https://pypi.org/project/qtpy/2.4.3/>
- referencing 0.37.0 — <https://pypi.org/project/referencing/0.37.0/>
- rich 15.0.0 — <https://pypi.org/project/rich/15.0.0/>
- rpds-py 2026.6.3 — <https://pypi.org/project/rpds-py/2026.6.3/>
- setuptools 84.0.0 — <https://pypi.org/project/setuptools/84.0.0/>
- six 1.17.0 — <https://pypi.org/project/six/1.17.0/>
- stack-data 0.6.3 — <https://pypi.org/project/stack-data/0.6.3/>
- termcolor 3.3.0 — <https://pypi.org/project/termcolor/3.3.0/>
- toml 0.10.2 — <https://pypi.org/project/toml/0.10.2/>
- tomli-w 1.2.0 — declared as "MIT License" — <https://pypi.org/project/tomli-w/1.2.0/>
- transformnd 0.7.2 — <https://pypi.org/project/transformnd/0.7.2/>
- typer 0.27.2 — <https://pypi.org/project/typer/0.27.2/>
- typing-inspection 0.4.4 — <https://pypi.org/project/typing-inspection/0.4.4/>
- urllib3 2.8.0 — <https://pypi.org/project/urllib3/2.8.0/>
- validators 0.35.0 — <https://pypi.org/project/validators/0.35.0/>
- wcwidth 0.9.1 — declared as "MIT License" — <https://pypi.org/project/wcwidth/0.9.1/>
- xmlschema 4.3.2 — <https://pypi.org/project/xmlschema/4.3.2/>
- xmltodict 1.0.4 — <https://pypi.org/project/xmltodict/1.0.4/>
- xsdata 26.2 — <https://pypi.org/project/xsdata/26.2/>
- zarr 3.4.0 — <https://pypi.org/project/zarr/3.4.0/>

### MIT-CMU  (1)

- pillow 12.3.0 — <https://pypi.org/project/pillow/12.3.0/>

### MPL-2.0  (1)

- certifi 2026.7.22 — <https://pypi.org/project/certifi/2026.7.22/>

### MPL-2.0 AND MIT  (1)

- tqdm 4.70.1 — <https://pypi.org/project/tqdm/4.70.1/>

### Python-2.0 (PSF)  (4)

- aiohappyeyeballs 2.7.1 — declared as "PSF-2.0" — <https://pypi.org/project/aiohappyeyeballs/2.7.1/>
- matplotlib 3.11.2 — declared as "Python Software Foundation License" — <https://pypi.org/project/matplotlib/3.11.2/>
- pywin32 312 — declared as "PSF" — <https://pypi.org/project/pywin32/312/>
- typing-extensions 4.16.0 — declared as "PSF-2.0" — <https://pypi.org/project/typing-extensions/4.16.0/>

