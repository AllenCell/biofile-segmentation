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

BFS_PYLIBCZIRW_CP314_RELEASE="https://github.com/derekthirstrup/pylibczirw/releases/download/v6.0.1%2Bpy314"
BFS_PYLIBCZIRW_CP314_VERSION="6.0.1+py314.fork"
BFS_AICSPYLIBCZI_CP314_RELEASE="https://github.com/derekthirstrup/aicspylibczi/releases/download/v3.3.1%2Bpy314"
BFS_AICSPYLIBCZI_CP314_VERSION="3.3.1+py314.fork"
BFS_OPENCV_CP314_RELEASE="https://github.com/derekthirstrup/opencv-python/releases/download/v4.13.0.92%2Bpy314"
BFS_OPENCV_CP314T_VERSION="4.13.0.92"
BFS_TENSORRT_CP314_RELEASE="https://github.com/derekthirstrup/tensorrt/releases/download/v10.16.1.11-cp314"
BFS_TENSORRT_CP314_VERSION="10.16.1.11"
BFS_TORCH_TENSORRT_VERSION="2.12.0"
BFS_TORCH_TENSORRT_LINUX_PLATFORM_TAG="manylinux_2_38_x86_64.manylinux_2_39_x86_64"

# bfs_fork_sha <constant-name> <platform-tag> -> sha256, or empty when the
# wheel is not published for that platform (callers skip with a warning).
bfs_fork_sha() {
    case "$1|$2" in
        "PYLIBCZIRW_CP314_SHA256|win_amd64") echo "d966a571b9a19bbb4a2ad1ff8a730d8264fddf315a9009ae4fbe482ef9022337" ;;
        "PYLIBCZIRW_CP314_SHA256|manylinux_2_39_x86_64") echo "c605f3a40880cdafa7b2d3d2762e0be2065eff470918947f6fef4f536997dd5b" ;;
        "PYLIBCZIRW_CP314_SHA256|macosx_11_0_arm64") echo "c96ce9b19d5c6ff74ff6260d8098bab49105f10cb3ffedd1e5a9cf6658372b14" ;;
        "PYLIBCZIRW_CP314T_SHA256|win_amd64") echo "c8ab9d1a4de4af507be41b9c9b64a51c02f68af62b25df551ae59cd86ab4baf7" ;;
        "PYLIBCZIRW_CP314T_SHA256|manylinux_2_39_x86_64") echo "1d6470cadebc747a3de371308cd27f26fcd1f7d2df0c4c84af2df44b9cae453a" ;;
        "PYLIBCZIRW_CP314T_SHA256|macosx_11_0_arm64") echo "8ea9b1b857cd5810dc40dc820a8239dc9fdf95fbfc8aae765f57c59fefde365a" ;;
        "AICSPYLIBCZI_CP314_SHA256|win_amd64") echo "5d7d24a4da67888dffa6d55dc80ea32af6345f73bb37a326b6e88ae34e3941c8" ;;
        "AICSPYLIBCZI_CP314_SHA256|manylinux_2_39_x86_64") echo "26dc47ff793c8dc3f11dcd399c74ffe0f50c30819eb5e46fe40671453e7a88cd" ;;
        "AICSPYLIBCZI_CP314_SHA256|macosx_11_0_arm64") echo "d4f83e1672cce1857590de763a02ecdab3a7db9e0097fe1b9755171181aa7164" ;;
        "AICSPYLIBCZI_CP314T_SHA256|win_amd64") echo "4a49f193b9ee1608c76dbd13718fb2ad65ade4dfd05bf311f640ff964732eeab" ;;
        "AICSPYLIBCZI_CP314T_SHA256|manylinux_2_39_x86_64") echo "cd628606f60c43da947f4d6c3e128442690a55882d6a5df3b848b86d8e4257ef" ;;
        "AICSPYLIBCZI_CP314T_SHA256|macosx_11_0_arm64") echo "47bb47520472015f13928ae9103c01d2a7bacb05be46732fcc1a1d48f7cadd4c" ;;
        "OPENCV_CP314T_SHA256|win_amd64") echo "610ae02e696ce0aa614c64b97a04e2624f2d9bac495a3ca21a84b059333747c3" ;;
        "OPENCV_CP314T_SHA256|manylinux_2_39_x86_64") echo "" ;;
        "TENSORRT_CP314_SHA256|linux_x86_64") echo "949b7d70bc3bcf606668d14299640c0a7ae133249994575b03c55f1ceefe4615" ;;
        "TENSORRT_CP314_SHA256|win_amd64") echo "c08ffcd380af1dbe4938f8f9fd7bd8ea912838bbb8b1542aa7ecac7c7ef9962d" ;;
        "TENSORRT_CP314T_SHA256|linux_x86_64") echo "92e8bc45c178cf158866d94fc48a9b19d0f0eb3387c28a3526de11019615f8c8" ;;
        "TENSORRT_CP314T_SHA256|win_amd64") echo "aafd033abafb79db991b61a6a0b4978291abb2b88d109242c042a4779041e9bb" ;;
        "TORCH_TENSORRT_SHA256_cp314|manylinux_2_38_x86_64.manylinux_2_39_x86_64") echo "dfd24d0514e0d9cda4235bddc5c8f4656ecf8cd3e16343147c74910b9f345732" ;;
        "TORCH_TENSORRT_SHA256_cp314|win_amd64") echo "32692f14ed24ceb62968c52604f81db3065a713b0d9874841e44a1b282a00198" ;;
        "TORCH_TENSORRT_SHA256_cp314t|manylinux_2_38_x86_64.manylinux_2_39_x86_64") echo "77e4ee4004fb1e6c51363684aa253d9a77c3bf9473ce992acb244db7c4935f0f" ;;
        "TORCH_TENSORRT_SHA256_cp314t|win_amd64") echo "91ded23518f9e0e0135995fe7b65671a120f007702d1d8ba9b373f3a2935cb4a" ;;
        "FREETHREADED_zstandard|manylinux_2_34_x86_64.manylinux_2_39_x86_64") echo "cca8d68ab1cfe1edd5fb7511e12f8a4ab9856a17cbadc8a163b4f0c2f3572c4c" ;;
        "FREETHREADED_zstandard|win_amd64") echo "af9ee366c9a7f89a6094e795cf4af64298cb19ebf79837c7d7f56e378102353f" ;;
        "FREETHREADED_duckdb|manylinux_2_39_x86_64") echo "3a06b60231140f5f41ad0390d1195b95059d701b8b04c175db24e0b906eee6e1" ;;
        "FREETHREADED_duckdb|win_amd64") echo "610e3bc0c14114c56c113cdffe14361e5406587ae68d3d6feb05cc4b0e4204cb" ;;
        "FREETHREADED_numcodecs|manylinux_2_34_x86_64.manylinux_2_39_x86_64") echo "226b4d1b4647d1e6543aaf886f88907bd241ce4656666aa91117f193a3a0b6b9" ;;
        "FREETHREADED_numcodecs|win_amd64") echo "5dd9a57e79081f825f755747379084cc480ba811f409e01dd74bf4699e871ddb" ;;
        "FREETHREADED_centrosome|manylinux_2_34_x86_64.manylinux_2_39_x86_64") echo "17bc28a8d4d97c889167ba2cd5c31d79e9846259c8c4b8e2972b117488891bbc" ;;
        "FREETHREADED_centrosome|win_amd64") echo "a773664807ae0b01780f944f9716c945c1e8d060c932c66780b59a629d32acf1" ;;
        *) echo "" ;;
    esac
}

# bfs_freethreaded_wheels: one "name|version|linux_tag" record per package,
# matching FREETHREADED_WHEELS in bfs2_installer.py. The linux_tag is the
# COMPOUND auditwheel tag that appears verbatim in the asset filename.
bfs_freethreaded_wheels() {
    cat <<'EOF'
zstandard|0.25.0|manylinux_2_34_x86_64.manylinux_2_39_x86_64
duckdb|1.5.3|manylinux_2_39_x86_64
numcodecs|0.16.5|manylinux_2_34_x86_64.manylinux_2_39_x86_64
centrosome|1.3.3|manylinux_2_34_x86_64.manylinux_2_39_x86_64
EOF
}
