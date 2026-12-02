# AUTO-GENERATED from install/bfs2_installer.py by scripts/sync_deps.py
# Do not edit manually — run: python scripts/sync_deps.py
#
# Fork/prebuilt wheel pins shared with install.sh, so a rebuilt wheel can
# never be updated in the .exe installer but missed in the shell installer.
#
# GitHub hosts for BFS-repo releases (freethreaded, tensorrt cp314t,
# mahotas) are deliberately NOT generated: they are rewritten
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
BFS_TENSORRT_CP314_VERSION="11.4.0.106"
BFS_CENTROSOME_VERSION="1.3.4"
BFS_CENTROSOME_LINUX_PLATFORM_TAG="manylinux_2_34_x86_64.manylinux_2_39_x86_64"
BFS_CENTROSOME_CP313_LINUX_PLATFORM_TAG="manylinux_2_24_x86_64.manylinux_2_28_x86_64"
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
        "TENSORRT_CP314T_SHA256|linux_x86_64") echo "ce9a9c685e824dd713ffe3e92ead991ab7d3c53c0560c25c89754ffc1851806e" ;;
        "TENSORRT_CP314T_SHA256|win_amd64") echo "619b82af6a824df7364425a85632a128cb5da1d5f508cf6bf77aaed18753bc8b" ;;
        "CENTROSOME_SHA256_cp313|win_amd64") echo "69d5f794ecff72644f7121e1a26594338af19472d60ab960bcb47f99bd59c41f" ;;
        "CENTROSOME_SHA256_cp313|manylinux_2_24_x86_64.manylinux_2_28_x86_64") echo "fcd4a5479dd2ae1abba75101cb46399913cd3b8b8d7c773a22a97eee2402c77a" ;;
        "CENTROSOME_SHA256_cp314|win_amd64") echo "947db335388f4339bc81934eab99171d0c30b8cf6cc1e9722d78cfa91cc33b17" ;;
        "CENTROSOME_SHA256_cp314|manylinux_2_34_x86_64.manylinux_2_39_x86_64") echo "c7b8dd44a455b9ee6e656ff7324ce1c375b27346d8fa93ef83b8c6264b6deefc" ;;
        "FREETHREADED_zstandard|manylinux_2_34_x86_64.manylinux_2_39_x86_64") echo "4885a605498ad5494d0b34680c7d60d8f6bc4cd9c7f5754298f070b31ea55caa" ;;
        "FREETHREADED_zstandard|win_amd64") echo "cb5073df627ad07b041c72829381fa4e24298da7217ac1e11beeae09c2efd16a" ;;
        "FREETHREADED_duckdb|manylinux_2_38_x86_64.manylinux_2_39_x86_64") echo "23f3663a03041d7e1262b735801d31b083eaa3cfc04baea3f7c227b2f9f27c48" ;;
        "FREETHREADED_duckdb|win_amd64") echo "632f62745e6bc6514e3fcefd03c5d0900442848255bbf4c1d88c291016ce417f" ;;
        "FREETHREADED_centrosome|manylinux_2_34_x86_64.manylinux_2_39_x86_64") echo "55d1b0971548fe5cb072594bd0d1953343bbc671c2d24bcbcde5965fd2dc0692" ;;
        "FREETHREADED_centrosome|win_amd64") echo "20d554650d3851e3cf984544e96ad3be6d54a542c334591868224e808ffc35db" ;;
        "FREETHREADED_google-crc32c|manylinux1_x86_64.manylinux_2_39_x86_64.manylinux_2_5_x86_64") echo "b75297739f5dc4d2c1d01cb7c5edaefc5eff9769c8af144cbb4f039bbd05428b" ;;
        "FREETHREADED_google-crc32c|win_amd64") echo "f828d91277d53c049b1dcf49243869151d85dee9611eecd2d133333c10bcd8a9" ;;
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
duckdb|2.0.0|manylinux_2_38_x86_64.manylinux_2_39_x86_64|
centrosome|1.3.4|manylinux_2_34_x86_64.manylinux_2_39_x86_64|https://github.com/derekthirstrup/bfs2-wheels/releases/download/centrosome-wheels-v1.3.4-pillow12
google-crc32c|1.9.0|manylinux1_x86_64.manylinux_2_39_x86_64.manylinux_2_5_x86_64|
EOF
}
