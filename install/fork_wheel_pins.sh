# AUTO-GENERATED from install/bfs2_installer.py by scripts/sync_deps.py
# Do not edit manually — run: python scripts/sync_deps.py
#
# Fork/prebuilt wheel pins shared with install.sh, so a rebuilt wheel can
# never be updated in the .exe installer but missed in the shell installer.
#
# GitHub hosts for BFS-repo releases (freethreaded, tensorrt cp314t,
# torch-tensorrt, mahotas) are deliberately NOT generated: they are rewritten
# between derekthirstrup/BFS and AllenCell/biofile-segmentation on every mirror
# sync, so a generated copy would be flipped back and break --check.
# shellcheck shell=sh
# Sourced by install.sh; the scalars below are consumed there, not here.
# shellcheck disable=SC2034

BFS_PYLIBCZIRW_CP314_RELEASE="https://github.com/derekthirstrup/pylibczirw/releases/download/v6.1.0%2Bpy314"
BFS_PYLIBCZIRW_CP314_VERSION="6.1.0+py314.fork"
BFS_OPENCV_CP314_RELEASE="https://github.com/derekthirstrup/opencv-python/releases/download/v5.0.0.93%2Bpy314"
BFS_OPENCV_CP314T_VERSION="5.0.0.93"
BFS_OPENCV_CP314T_LINUX_PLATFORM_TAG="manylinux_2_38_x86_64.manylinux_2_39_x86_64"
BFS_TENSORRT_CP314_VERSION="11.1.0.106"
BFS_TORCH_TENSORRT_VERSION="2.14.0"
BFS_TORCH_TENSORRT_LINUX_PLATFORM_TAG="manylinux_2_39_x86_64"
BFS_CENTROSOME_VERSION="1.3.3"
BFS_CENTROSOME_LINUX_PLATFORM_TAG="manylinux_2_34_x86_64.manylinux_2_39_x86_64"
BFS_CENTROSOME_CP313_LINUX_PLATFORM_TAG="manylinux2014_x86_64.manylinux_2_17_x86_64"
BFS_PUBLIC_WHEEL_REPO="derekthirstrup/bfs2-wheels"

# bfs_fork_sha <constant-name> <platform-tag> -> sha256, or empty when the
# wheel is not published for that platform (callers skip with a warning).
bfs_fork_sha() {
    case "$1|$2" in
        "PYLIBCZIRW_CP314_SHA256|win_amd64") echo "9722c4d17acd7606c7b6e3903dafee182f8697d55ee55429627429128015f3aa" ;;
        "PYLIBCZIRW_CP314_SHA256|manylinux_2_39_x86_64") echo "b50ffd70e9ee99f2b0d5d5c6dffc66d0748c15bb3a855f021a4ed259f9df4f83" ;;
        "PYLIBCZIRW_CP314_SHA256|macosx_11_0_arm64") echo "312746656679209662fd47b737367f6a32fa867cc08bf14f24b5f514f9c6da53" ;;
        "PYLIBCZIRW_CP314T_SHA256|win_amd64") echo "8e26ad832edffcd2410e929e21b80bc47f68372cf0bcd823e37fb3d419c403cb" ;;
        "PYLIBCZIRW_CP314T_SHA256|manylinux_2_39_x86_64") echo "1ff1e8a7e37f2e82844798341a53d37b47ef9c1c9ea7ea2648558c4b43e7be3f" ;;
        "PYLIBCZIRW_CP314T_SHA256|macosx_11_0_arm64") echo "8021104e058307b1e29a19acbbb3cfa4449c3cfc5b47e9157d7b7db70d4336d0" ;;
        "OPENCV_CP314T_SHA256|win_amd64") echo "995bd4dd1757dcbdc115a8846802e8069022dc9ec19767b92d066c2cf4dc7af7" ;;
        "OPENCV_CP314T_SHA256|manylinux_2_38_x86_64.manylinux_2_39_x86_64") echo "aa1fd5be64ce66c049e7d7dc77f6e61c87677ecb058a212c2ebb3d64bfba2171" ;;
        "TENSORRT_CP314T_SHA256|linux_x86_64") echo "e575da12bf525077afcc579283ae6069ea61ddafbeef3a7dd983eb871c927ca9" ;;
        "TENSORRT_CP314T_SHA256|win_amd64") echo "4a6e79b5410e7e22bdb0995de48456baa48d5a6b1cf940b33b07150db34be5bf" ;;
        "TORCH_TENSORRT_SHA256_cp314t|manylinux_2_39_x86_64") echo "433d324f14ca81f98bdbfe20e4b3c87170b3491855774f99b3973a042cd93892" ;;
        "TORCH_TENSORRT_SHA256_cp314t|win_amd64") echo "51d77e435ab78938782796eede0636d533b5c831513bc739471d3ddd5a9f4684" ;;
        "CENTROSOME_SHA256_cp313|win_amd64") echo "3f5eb5a260c828a5a5f71175048d2ddff608ce4ad0de3b5bc8b84b3942fb6417" ;;
        "CENTROSOME_SHA256_cp313|manylinux2014_x86_64.manylinux_2_17_x86_64") echo "7bd5502a7443b3c314bae0e440dcf41f999be324f217e670d42609fd353c86be" ;;
        "CENTROSOME_SHA256_cp314|win_amd64") echo "ca1851309fa0b30cef2d05297b8e8c4bb489aeee75a0b9ce413b20f3e9945379" ;;
        "CENTROSOME_SHA256_cp314|manylinux_2_34_x86_64.manylinux_2_39_x86_64") echo "9845e6bce7f4c87d1c2e1c47f29ccda65eca300d419bfb85cc3a0e5a531a0658" ;;
        "FREETHREADED_zstandard|manylinux_2_34_x86_64.manylinux_2_39_x86_64") echo "4885a605498ad5494d0b34680c7d60d8f6bc4cd9c7f5754298f070b31ea55caa" ;;
        "FREETHREADED_zstandard|win_amd64") echo "cb5073df627ad07b041c72829381fa4e24298da7217ac1e11beeae09c2efd16a" ;;
        "FREETHREADED_duckdb|manylinux_2_39_x86_64") echo "fd343fb728089f47b66bcc10d5ac7f6b3e2b8c5665bb4e0c9ac9d88fc692c23c" ;;
        "FREETHREADED_duckdb|win_amd64") echo "2a3de392f5cc429f547a7d7ccfdbe20f0a08a986e065544d5147fa57d1b81972" ;;
        "FREETHREADED_numcodecs|manylinux_2_34_x86_64.manylinux_2_39_x86_64") echo "72e03a5b81deb9c3cd2834cf04fc8dd7efcf1d6e85a1514685f317e142df4d3f" ;;
        "FREETHREADED_numcodecs|win_amd64") echo "9a852761e410035bd01d6f65c5f570263a7436725439b8fdc57dd3dfbb546e22" ;;
        "FREETHREADED_centrosome|manylinux_2_34_x86_64.manylinux_2_39_x86_64") echo "f91e40e7655cab1b1623c5020a9adeb0b5fc44ac0e97fad0dc1e3f688d87a579" ;;
        "FREETHREADED_centrosome|win_amd64") echo "0415feb52c57b7f88f8acc7d3b0f2e7abf699f51578fa177282566f747c85569" ;;
        *) echo "" ;;
    esac
}

# bfs_freethreaded_wheels: one "name|version|linux_tag|release" record per
# package, matching FREETHREADED_WHEELS in bfs2_installer.py. The linux_tag is
# the COMPOUND auditwheel tag that appears verbatim in the asset filename.
# `release` is empty for the usual case (the shared freethreaded-wheels tag) and
# set only where a package is hosted elsewhere -- centrosome, whose wheels carry
# a rewritten pillow bound and live under their own tag.
bfs_freethreaded_wheels() {
    cat <<'EOF'
zstandard|0.25.0|manylinux_2_34_x86_64.manylinux_2_39_x86_64|
duckdb|1.5.3|manylinux_2_39_x86_64|
numcodecs|0.16.5|manylinux_2_34_x86_64.manylinux_2_39_x86_64|
centrosome|1.3.3|manylinux_2_34_x86_64.manylinux_2_39_x86_64|https://github.com/derekthirstrup/bfs2-wheels/releases/download/centrosome-wheels-v1.3.3-pillow12
EOF
}
