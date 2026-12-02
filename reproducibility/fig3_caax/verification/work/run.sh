cd ${WORKSPACE:?set WORKSPACE to the check workspace, see EVIDENCE.md} || exit 1
${PY:-python3} "$@"
