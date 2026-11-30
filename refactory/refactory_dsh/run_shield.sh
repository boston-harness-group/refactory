# The runner for a built mode's agents' commands (`run_confine`), on Linux: DSH's local
# sandbox provider puts it in front of each command (its ``runnerCommand``) with its own
# profile arguments (bubblewrap's dialect: the folder the command may write is the one
# ``--bind``), then ``--`` and the command.
#
# Beyond DSH's write policy it closes what that policy leaves open (C45 review):
# - the shared /tmp, where tmux's, ssh-agent's and other programs' sockets live: the
#   command gets a /tmp of its own;
# - /run/user (the session bus, systemd's user manager, a desktop's sockets): an empty one;
# - the named socket files (docker's, podman's, the system bus, SSH_AUTH_SOCK's, TMUX's):
#   /dev/null over each;
# - the run's own record and the run fence's log: read only, so a command cannot switch
#   the confinement off or erase what it did.
# Connecting to a Unix socket is not something Landlock controls, so on a host without
# bubblewrap the command runs in user and mount namespaces made here, as the caller's own
# uid, under DSH's Landlock launcher. Any step that fails stops it: nothing runs half
# shielded.
#
# Arguments: refactory-shield, the runner (bwrap or landlock), the Landlock launcher (or
# -), the caller's uid and gid, the socket files to cover (colon-separated), the files and
# folders to make read only (colon-separated); then DSH's profile arguments, --, the command.
set -u
fail() { echo "refactory-shield: $1" >&2; exit 97; }
if [ "${1:-}" = refactory-shield-inner ]; then
    # Root of a new user namespace, in a new mount namespace: shield, then drop back.
    shift
    landlock="$1"; uid="$2"; gid="$3"; hide="$4"; keep="$5"; root="$6"; shift 6
    exec {root_fd}<"$root" || fail "cannot open $root"
    mount -n -t tmpfs -o mode=1777 shield /tmp || fail "cannot give the command its own /tmp"
    case "$root/" in
        /tmp/*) { mkdir -p "$root" && mount -n --no-canonicalize --bind "/proc/self/fd/$root_fd" "$root"; } \
                    || fail "cannot keep $root under the new /tmp" ;;
    esac
    exec {root_fd}<&-
    if [ -d /run/user ]; then
        mount -n -t tmpfs -o mode=0755 shield /run/user || fail "cannot cover /run/user"
    fi
    IFS=: read -r -a hidden <<< "$hide"
    for s in "${hidden[@]}"; do
        [ -n "$s" ] && [ -e "$s" ] || continue
        mount -n --bind /dev/null "$s" || fail "cannot cover $s"
    done
    IFS=: read -r -a kept <<< "$keep"
    for k in "${kept[@]}"; do
        [ -n "$k" ] && [ -e "$k" ] || continue
        { mount -n --bind "$k" "$k" && mount -n -o remount,bind,ro "$k"; } || fail "cannot make $k read only"
    done
    exec unshare --user --map-user="$uid" --map-group="$gid" -- \
        "$landlock" --ro / --rw /dev/null --rw /tmp --rw "$root" -- "$@"
    fail "cannot start the command"
fi
[ "${1:-}" = refactory-shield ] || fail "bad arguments"
kind="$2"; landlock="$3"; uid="$4"; gid="$5"; hide="$6"; keep="$7"; shift 7
profile=()
while [ $# -gt 0 ] && [ "$1" != -- ]; do profile+=("$1"); shift; done
[ "${1:-}" = -- ] || fail "no command"
shift
root=""
for ((i = 0; i + 1 < ${#profile[@]}; i++)); do
    [ "${profile[$i]}" = --bind ] && root="${profile[$((i + 1))]}"
done
[ -n "$root" ] || fail "no folder to write in the profile"
case "$kind" in
    bwrap)
        extra=()
        case " ${profile[*]} " in *" --tmpfs /tmp "*) ;; *) extra+=(--tmpfs /tmp --bind "$root" "$root") ;; esac
        [ -d /run/user ] && extra+=(--tmpfs /run/user --bind "$root" "$root")
        IFS=: read -r -a hidden <<< "$hide"
        for s in "${hidden[@]}"; do [ -n "$s" ] && [ -e "$s" ] && extra+=(--ro-bind /dev/null "$s"); done
        IFS=: read -r -a kept <<< "$keep"
        for k in "${kept[@]}"; do [ -n "$k" ] && [ -e "$k" ] && extra+=(--ro-bind "$k" "$k"); done
        exec bwrap "${profile[@]}" "${extra[@]}" -- "$@"
        fail "cannot start bubblewrap" ;;
    landlock)
        [ -x "$landlock" ] || fail "no Landlock launcher at $landlock"
        exec unshare --user --map-root-user --mount -- \
            bash "$0" refactory-shield-inner "$landlock" "$uid" "$gid" "$hide" "$keep" "$root" "$@"
        fail "cannot make the command's namespaces" ;;
    *) fail "unknown runner $kind" ;;
esac
