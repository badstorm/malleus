#!/bin/sh
# A GPU measurement must not share the GPU with the production service: an automatic restart of malleus.service in
# the middle of a run silently changed the numbers (issue #186), so every bench refuses to start while it is up.
if systemctl --user is-active --quiet malleus.service 2>/dev/null; then
    echo "malleus.service is active: stop it first (systemctl --user stop malleus.service) and start it again after" >&2
    exit 1
fi
