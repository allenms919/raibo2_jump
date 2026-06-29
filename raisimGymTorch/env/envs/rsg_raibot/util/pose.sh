#!/usr/bin/env bash
# Launch raibo2_pose.py with the correct raisim library path.
# Usage: bash raisimGymTorch/env/envs/rsg_raibot/util/pose.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAISIM_LIBS="/home/allen/allen/raisim/raisimLib/raisim/linux/lib"
export LD_LIBRARY_PATH="${RAISIM_LIBS}:${LD_LIBRARY_PATH:-}"
exec python "${SCRIPT_DIR}/raibo2_pose.py" "$@"
