#!/bin/sh
# Maintenance marker for the production unit. `on` writes %t/malleus.maintenance, which the unit's ExecCondition
# checks: while it exists `systemctl --user start malleus.service` refuses, so a deliberate stop for a GPU
# measurement is not undone by a restart. `off` removes it and starts the service again.
#
#   scripts/maintenance.sh on     # before a GPU measurement (after `systemctl --user stop malleus.service`)
#   scripts/maintenance.sh off    # after it: the marker goes, the service starts, /health is checked
#   scripts/maintenance.sh status
set -e
MARK="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/malleus.maintenance"
case "${1:-status}" in
    on)
        : >"$MARK"
        echo "maintenance marker set: $MARK"
        systemctl --user stop malleus.service 2>/dev/null || true
        systemctl --user is-active --quiet malleus.service && {
            echo "malleus.service is still active" >&2
            exit 1
        }
        echo "malleus.service stopped"
        ;;
    off)
        rm -f "$MARK"
        systemctl --user reset-failed malleus.service 2>/dev/null || true
        systemctl --user start malleus.service
        for _ in $(seq 1 60); do
            sleep 5
            if curl -sf -m 2 "http://127.0.0.1:${MALLEUS_PORT:-8090}/health" >/dev/null 2>&1; then
                echo "malleus.service healthy"
                exit 0
            fi
        done
        echo "malleus.service did not answer /health within 300 s" >&2
        exit 1
        ;;
    status)
        [ -e "$MARK" ] && echo "maintenance marker: $MARK (present)" || echo "maintenance marker: absent"
        systemctl --user is-active malleus.service || true
        ;;
    *)
        echo "usage: $0 on|off|status" >&2
        exit 2
        ;;
esac
