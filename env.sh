# Sourced by train.sh and decode.sh. Set ICEFALL to use an existing checkout of the pinned commit.
export ICEFALL="${ICEFALL:-$PWD/third_party/icefall}"
if [[ ! -d "$ICEFALL/icefall" ]]; then
    echo "icefall not found at $ICEFALL. Run ./setup.sh first." >&2
    exit 1
fi
export PYTHONPATH="$ICEFALL:$PWD/zipformer${PYTHONPATH:+:$PYTHONPATH}"
