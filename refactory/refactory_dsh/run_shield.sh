# The runner for a built mode's agents' commands (`run_confine`), on Linux: DSH's local
# sandbox provider puts it in front of each command (its ``runnerCommand``) with its own
# profile arguments (bubblewrap's dialect: the folder the command may write is the one
# ``--bind``), then ``--`` and the command.
#
# Beyond DSH's write policy it closes what that policy leaves open (C45 reviews):
# - the shared /tmp, where tmux's, ssh-agent's and other programs' sockets live, and
#   /run/user (the session bus, systemd's user manager): the command gets empty ones;
# - the named socket files (docker's, podman's, the system bus, SSH_AUTH_SOCK's) and the
#   person's credentials (~/.ssh, ~/.gnupg, ~/.config/gh, ~/.aws, ~/.netrc, the DSH home,
#   ...): an empty folder over each folder and /dev/null over each file;
# - the host's network: the command gets a network namespace of its own, so nothing on
#   the host's loopback (an sshd, a model proxy) and no abstract socket is reachable. A
#   package that declares NETWORK gets outbound access through pasta, which never maps
#   the host's loopback or gateway. Where the host's resolver listens on its loopback
#   (systemd-resolved's 127.0.0.53, a local dnsmasq), which that network cannot reach,
#   pasta forwards what is sent to one link-local address on the DNS ports (53, and 853
#   for DNS over TLS; TCP and UDP) to that resolver, and the command's resolv.conf names
#   that address (`resolv`): names resolve, nothing else of the loopback is reachable.
#   pasta starts the command as root of a user namespace of its own; it is put back to
#   the caller's uid with no capability, so it cannot take a cover off again;
# - the run's own .refactory (its record, the fence's log): read only;
# - the host's processes: a PID namespace of its own and a fresh /proc;
# - the environment: every variable that could carry a credential or name a socket.
# Landlock governs none of these, so without bubblewrap the command runs in user, mount,
# PID and network namespaces made here, as the caller's own uid, under DSH's Landlock
# launcher. Any step that fails stops it: nothing runs half shielded.
#
# Arguments: refactory-shield, the runner (bwrap or landlock), the Landlock launcher (or
# -), the caller's uid and gid, the paths to cover (colon-separated), the paths to make
# read only (colon-separated), the network (none, outbound or asis); then DSH's profile
# arguments, --, the command.
#
# ``asis`` is the cover alone, for an agent of a hand-written mode (create's builder,
# design's, their reviewers: `run_confine.agent_cover`): the paths to cover read empty
# and the variables that could carry a credential are dropped, and everything else is
# as DSH's own policy leaves it -- the host's network, /tmp, /run/user and processes,
# and the folders its profile lets it write.
#
# The same runner shields a package's own code (`run_confine.code_shield`), which names
# what it reads from the shared /tmp and the folders besides its run it may write: in the
# profile for bubblewrap (``--ro-bind``, ``--bind``), and in REFACTORY_SHIELD_READS and
# REFACTORY_SHIELD_WRITES (colon-separated) for Landlock, which holds each open and puts
# it back over the new /tmp. The command never sees those two variables.
#
# On macOS the runner is ``seatbelt`` and the third argument, in the launcher's place, is
# the Seatbelt profile refactory wrote (`seatbelt.shield_profile`); the cover, kept and
# network arguments are the same as above, and are already in the profile. The command
# runs under sandbox-exec, with the variables dropped by the same rule: the credentials
# read and connect to nothing; it writes only the folder it works in (the last --bind),
# its temporary folder and what the profile names; unix sockets outside those are closed,
# and so is the network but for NETWORK's outbound (never the host's loopback); other
# processes' arguments and environment are hidden and cannot be signalled; and what it
# leaves running in its process group is stopped with it, TERM and then KILL after a
# grace (one that made a session of its own is not, and stays inside the profile). Its
# temporary folder: package code gets one of its own, made for this process and removed
# after it; a built mode's agent keeps the run's (TMPDIR as DSH hands it), so what one
# command leaves there the next finds; and the cover alone (``asis``) keeps what DSH's
# own profile lets it write -- its workspace, the shared /tmp and DSH's temporary folder
# -- with TMPDIR a folder of its own inside DSH's, where its own unix sockets go: every
# other unix socket is closed. Neither package code nor a built mode's agent may write
# the account's shared temporary folder (/private/var/folders/.../T), where macOS's own
# mktemp makes what it is given no template for whatever TMPDIR says: a ``mktemp`` first
# on their PATH, in a folder of this runner's own that they cannot write, makes it in
# TMPDIR instead, as GNU mktemp does.
#
# Written for bash 3.2, macOS's /bin/bash: no associative arrays, and every array that may
# be empty expanded as ${a[@]+"${a[@]}"} (under set -u, 3.2 calls an empty one unbound).
# The Linux-only arm inside the namespaces (refactory-shield-inner) runs bash 4 or later.
set -u
fail() { echo "refactory-shield: $1" >&2; exit 97; }

# The address a command with its own network sends name queries to when the host's
# resolver is on the host's loopback (pasta's --dns-forward, which forwards ports 53 and
# 853 there, TCP and UDP; the address podman uses).
DNS_FORWARD=169.254.1.1
# A line of resolv.conf naming a resolver on the loopback (IPv4), whatever follows the
# address: the one pattern both for deciding to forward and for rewriting the file.
LOOPBACK_RESOLVER='^[[:space:]]*nameserver[[:space:]]+(127\.[0-9.]+)([[:space:]#;].*)?$'
# The first such resolver's address, or nothing.
loopback_resolver() {
    sed -nE "s/$LOOPBACK_RESOLVER/\\1/p" /etc/resolv.conf 2>/dev/null | head -n 1
}
# The host's resolv.conf with each loopback resolver replaced by $1.
resolv() {
    sed -E "s/$LOOPBACK_RESOLVER/nameserver $1/" /etc/resolv.conf
}

if [ "${1:-}" = refactory-shield-resolv ]; then
    # Inside pasta's network, in front of bubblewrap: the command's resolv.conf, handed
    # to bubblewrap as file 9 (pasta closes every file it is started with).
    shift
    exec 9<<< "$(resolv "$DNS_FORWARD")" || fail "cannot write the command's resolv.conf"
    exec "$@"
    fail "cannot start bubblewrap"
fi

# The variables a command must not see: credentials, and the sockets and helpers that
# would reach a program outside the run.
# $1 is the granted names (colon-separated), which are kept even if they match. A name
# written !NAME there is dropped whatever it is called: a provider's own key variable,
# which the run's settings name and no pattern would know.
# The names are kept in colon-separated lists and never used as a subscript: macOS's
# bash 3.2 has no associative arrays, and reads a subscript as arithmetic. The same rule
# is written in Python (`sandbox.is_credential_name`), kept equal by test_ops_credentials.
# A name in the environment need not be a shell identifier (``A[1]``, ``X_TOKEN[1]``):
# bash 3.2 lists one, reads ``${!name}`` of it as an element of an unset array (which
# ``set -u`` makes fatal) and cannot unset it, yet hands it on to what it starts. Its
# value is asked of printenv, and `scrub` takes it out with ``env -u``.
dropped() {
    local name value _ga _granted="${1:-}" _kept=":" _named=":"
    if [ -n "$_granted" ]; then
        IFS=: read -r -a _ga <<< "$_granted"
        for name in ${_ga[@]+"${_ga[@]}"}; do
            case "$name" in
                "") ;;
                !*) _named="$_named${name#!}:" ;;
                *) _kept="$_kept$name:" ;;
            esac
        done
    fi
    while IFS= read -r name; do
        [ -n "$name" ] || continue
        case "$_named" in *":$name:"*) printf '%s\n' "$name"; continue ;; esac
        case "$_kept" in *":$name:"*) continue ;; esac
        case "$name" in
            SSH_*|*_ASKPASS|*ASKPASS*|GIT_SSH*|GIT_ASKPASS|GIT_CONFIG_PARAMETERS|*TOKEN*|*SECRET*|\
            *PASSWORD*|*PASSWD*|*CREDENTIAL*|*API_KEY*|*APIKEY*|*_AUTH|*_AUTH_*|AWS_*|AZURE_*|\
            GOOGLE_APPLICATION_CREDENTIALS|CLOUDSDK_*|KUBECONFIG|DOCKER_*|CONTAINER_HOST|TMUX*|\
            DBUS_*|XDG_RUNTIME_DIR|GPG_*|DISPLAY|WAYLAND_*|DSH_HOME|REFACTORY_MODEL_DSH_HOME|\
            GH_*|GITHUB_*|HF_TOKEN|HUGGING_FACE_*|ANTHROPIC_*|OPENAI_*|NETRC|KRB5*)
                printf '%s\n' "$name" ;;
            *)
                case "$name" in
                    *[!A-Za-z0-9_]*|[0-9]*) value="$(/usr/bin/printenv -- "$name" 2>/dev/null)" || value="" ;;
                    *) value="${!name-}" ;;
                esac
                if [[ "$value" =~ ://[^/:@]+:[^/@]+@ ]]; then
                    printf '%s\n' "$name"
                fi ;;
        esac
    done < <(compgen -e)
}

# Take out what `dropped` names (and ``$2``..., always): each identifier is unset here, and
# each other name, which bash cannot unset, is left in ``strip`` as ``-u NAME`` for the
# ``env`` that starts the command.
scrub() {
    local name _granted="${1:-}"
    shift
    strip=()
    while IFS= read -r name; do
        [ -n "$name" ] || continue
        case "$name" in
            *[!A-Za-z0-9_]*|[0-9]*) strip+=(-u "$name") ;;
            *) unset "$name" ;;
        esac
    done < <(dropped "$_granted"; for name in "$@"; do echo "$name"; done)
}

if [ "${1:-}" = refactory-shield-inner ]; then
    # Root of new user, mount, PID (and, without NETWORK, network) namespaces: shield,
    # then drop back to the caller's uid.
    shift
    landlock="$1"; uid="$2"; gid="$3"; cover="$4"; keep="$5"; network="$6"; granted="$7"; root="$8"; shift 8
    if [ "$network" = asis ]; then
        # The cover alone: each covered path, then the command under Landlock with what
        # the profile lets it write (REFACTORY_SHIELD_WRITES, set by the outer part).
        IFS=: read -r -a writes <<< "${REFACTORY_SHIELD_WRITES:-}"
        unset REFACTORY_SHIELD_READS REFACTORY_SHIELD_WRITES
        IFS=: read -r -a covered <<< "$cover"
        for c in "${covered[@]}"; do
            [ -n "$c" ] && [ -e "$c" ] || continue
            c="$(readlink -f -- "$c")"
            if [ -d "$c" ]; then
                mount -n -t tmpfs -o mode=0700,size=64k shield "$c" || fail "cannot cover $c"
            else
                mount -n --bind /dev/null "$c" || fail "cannot cover $c"
            fi
        done
        also=()
        for p in "${writes[@]}"; do [ -n "$p" ] && [ -e "$p" ] && also+=(--rw "$p"); done
        for name in $(dropped "$granted"); do unset "$name"; done
        exec unshare --user --map-user="$uid" --map-group="$gid" -- \
            "$landlock" --ro / --rw /dev/null --rw /tmp "${also[@]}" --rw "$root" -- "$@"
        fail "cannot start the command"
    fi
    if [ "$network" = none ]; then
        ip link set lo up 2>/dev/null || true
    fi
    # The working folder by its path: once the mounts below are made, the same path must
    # lead through them (a folder held open from before would lead around them).
    workdir="$(pwd)"
    exec {root_fd}<"$root" || fail "cannot open $root"
    # What the profile names under the shared /tmp (reads, then other writable folders),
    # held open so each can be put back, at its own path, over the new /tmp.
    IFS=: read -r -a reads <<< "${REFACTORY_SHIELD_READS:-}"
    IFS=: read -r -a writes <<< "${REFACTORY_SHIELD_WRITES:-}"
    unset REFACTORY_SHIELD_READS REFACTORY_SHIELD_WRITES
    # And what $keep names +path: refactory's own checkout and interpreter under /tmp.
    IFS=: read -r -a kept <<< "$keep"
    for k in "${kept[@]}"; do
        case "$k" in +*) reads+=("${k#+}") ;; esac
    done
    held=()
    for p in "${reads[@]}" "${writes[@]}"; do
        case "$p/" in /tmp/*) ;; *) held+=(-); continue ;; esac
        [ -e "$p" ] || { held+=(-); continue; }
        exec {fd}<"$p" || fail "cannot open $p"
        held+=("$fd")
    done
    mount -n -t tmpfs -o mode=1777 shield /tmp || fail "cannot give the command its own /tmp"
    n=0
    for p in "${reads[@]}" "${writes[@]}"; do
        fd="${held[$n]}"; n=$((n + 1))
        [ "$fd" = - ] && continue
        if [ -d "/proc/self/fd/$fd" ]; then mkdir -p "$p"; else mkdir -p "$(dirname "$p")" && : > "$p"; fi
        mount -n --no-canonicalize --bind "/proc/self/fd/$fd" "$p" || fail "cannot keep $p under the new /tmp"
        if [ "$n" -le "${#reads[@]}" ]; then
            mount -n -o remount,bind,ro "$p" || fail "cannot make $p read only"
        fi
        exec {fd}<&-
    done
    case "$root/" in
        /tmp/*) { mkdir -p "$root" && mount -n --no-canonicalize --bind "/proc/self/fd/$root_fd" "$root"; } \
                    || fail "cannot keep $root under the new /tmp" ;;
    esac
    exec {root_fd}<&-
    if [ -d /run/user ]; then
        mount -n -t tmpfs -o mode=0755 shield /run/user || fail "cannot cover /run/user"
    fi
    IFS=: read -r -a covered <<< "$cover"
    for c in "${covered[@]}"; do
        [ -n "$c" ] && [ -e "$c" ] || continue
        # What a link leads to is what gets covered, as under bubblewrap below: a DSH home
        # kept as a link to another disk is a folder, not a file.
        c="$(readlink -f -- "$c")"
        if [ -d "$c" ]; then
            mount -n -t tmpfs -o mode=0700,size=64k shield "$c" || fail "cannot cover $c"
        else
            mount -n --bind /dev/null "$c" || fail "cannot cover $c"
        fi
    done
    for k in "${kept[@]}"; do
        case "$k" in +*) continue ;; esac
        [ -n "$k" ] && [ -e "$k" ] || continue
        { mount -n --bind "$k" "$k" && mount -n -o remount,bind,ro "$k"; } || fail "cannot make $k read only"
    done
    if [ "$network" = outbound ] && [ -n "$(loopback_resolver)" ]; then
        # Written in the command's own /tmp, mounted over the host's, and its name there
        # removed: the command reads it and cannot change it.
        there="$(readlink -f -- /etc/resolv.conf)"; own="/tmp/.refactory-resolv.$$"
        { resolv "$DNS_FORWARD" > "$own" && chmod 644 "$own" && mount -n --bind "$own" "$there" \
            && mount -n -o remount,bind,ro "$there" && rm -f "$own"; } \
            || fail "cannot give the command a resolv.conf for its own network"
    fi
    for name in $(dropped "$granted"); do unset "$name"; done
    cd "$workdir" || fail "cannot enter $workdir"
    also=()
    for p in "${writes[@]}"; do [ -n "$p" ] && [ -e "$p" ] && also+=(--rw "$p"); done
    exec unshare --user --map-user="$uid" --map-group="$gid" -- \
        "$landlock" --ro / --rw /dev/null --rw /tmp "${also[@]}" --rw "$root" -- "$@"
    fail "cannot start the command"
fi

[ "${1:-}" = refactory-shield ] || fail "bad arguments"
kind="$2"; landlock="$3"; uid="$4"; gid="$5"; cover="$6"; keep="$7"; network="$8"; granted="$9"; shift 9
profile=()
while [ $# -gt 0 ] && [ "$1" != -- ]; do profile+=("$1"); shift; done
[ "${1:-}" = -- ] || fail "no command"
shift
root=""; binds=()
for ((i = 0; i + 1 < ${#profile[@]}; i++)); do
    [ "${profile[$i]}" = --bind ] && { root="${profile[$((i + 1))]}"; binds+=("$root"); }
done
[ -n "$root" ] || fail "no folder to write in the profile"
if [ "$kind" = seatbelt ]; then
    # macOS: the command runs under sandbox-exec with the profile refactory wrote
    # (`seatbelt.shield_profile`, the third argument), given the folder it works in
    # (WORK: the last --bind), its temporary folder (TMP) and the folder its own unix
    # sockets go in (SOCKETS) as parameters. Nothing of DSH's profile arguments is used
    # but that folder.
    case "$network" in none|outbound|asis) ;; *) fail "unknown network $network" ;; esac
    [ -x /usr/bin/sandbox-exec ] || fail "no sandbox-exec at /usr/bin/sandbox-exec"
    case "$landlock" in "(version 1)"*) ;; *) fail "no Seatbelt profile" ;; esac
    work="$(cd "$root" 2>/dev/null && pwd -P)" || fail "cannot enter $root"
    # Only package code's prefix (`run_confine.code_shield`) names what it may write.
    package_code=""; [ -n "${REFACTORY_SHIELD_WRITES+set}" ] && package_code=1
    scrub "$granted" REFACTORY_SHIELD_READS REFACTORY_SHIELD_WRITES
    if [ "$network" != asis ]; then
        # Package code and a built mode's agent: a folder of this runner's own, short
        # (under /private/tmp), mode 700, removed when the command ends. The profile does
        # not let the command write it. Its ``bin`` holds the mktemp they find first on
        # their PATH: the account's shared temporary folder, where macOS's own makes what
        # it is given no template for, is not theirs to write.
        held="$(/usr/bin/mktemp -d /private/tmp/rfs.XXXXXX)" || fail "cannot make the command's own folder"
        trap '/bin/rm -rf "$held"' EXIT
        /bin/mkdir "$held/bin" || fail "cannot make the command's own folder"
        /bin/cat > "$held/bin/mktemp" <<'MKTEMP' || fail "cannot make the command's mktemp"
#!/bin/sh
# refactory's shield (run_shield.sh): macOS's mktemp makes what it is given no template
# for in the account's shared temporary folder, whatever TMPDIR says, and the shield lets
# no command write there. This makes it in TMPDIR, as GNU mktemp does. Given a template,
# or an option it does not know, it is macOS's own mktemp.
for a do case $a in --?*) exec /usr/bin/mktemp "$@" ;; esac; done
templates() {
    OPTIND=1
    while getopts dqut:p: o; do
        case $o in d) d=-d ;; q) q=-q ;; u) u=-u ;; t) t=$OPTARG ;; p) p=$OPTARG ;; *) return 1 ;; esac
    done
    shift $((OPTIND - 1))
    [ $# -eq 0 ]
}
d= q= u= t= p=
if templates "$@" 2>/dev/null; then
    dir=${TMPDIR:-${p:-/tmp}}
    exec /usr/bin/mktemp $d $q $u "${dir%/}/${t:-tmp}.XXXXXXXXXX"
fi
exec /usr/bin/mktemp "$@"
MKTEMP
        /bin/chmod 500 "$held/bin/mktemp" || fail "cannot make the command's mktemp"
        export PATH="$held/bin:${PATH:-/usr/bin:/bin}"
    fi
    if [ -n "$package_code" ]; then
        # Package code: a temporary folder of its own for this one process, short enough
        # for a socket's path (macOS takes 104 bytes), removed with the runner's folder.
        own="$held/t"
        /bin/mkdir -m 700 "$own" || fail "cannot make the command's temporary folder"
        export TMPDIR="$own" TMP="$own" TEMP="$own"
        tmp="$own"; socks="$own"
    elif [ "$network" = asis ]; then
        # A hand-written mode's agent keeps what DSH's own profile lets it write: its
        # workspace, the shared /tmp (named in the profile) and DSH's temporary folder,
        # found as Node's os.tmpdir() finds it. Unix sockets there are other programs'
        # and stay closed; its own go in a folder of its own inside DSH's, the same for
        # every command in this workspace, which TMPDIR names (so multiprocessing's do).
        tmp="${TMPDIR:-${TMP:-${TEMP:-/tmp}}}"
        tmp="$(cd "$tmp" 2>/dev/null && pwd -P)" || fail "no temporary folder at ${TMPDIR:-${TMP:-${TEMP:-/tmp}}}"
        h=5381; i=0
        while [ "$i" -lt "${#work}" ]; do
            printf -v c '%d' "'${work:$i:1}"
            h=$(( (h * 33 + c) % 4294967296 )); i=$((i + 1))
        done
        printf -v socks '%s/rfs-%08x' "$tmp" "$h"
        [ -d "$socks" ] || /bin/mkdir -m 700 "$socks" 2>/dev/null || [ -d "$socks" ] \
            || fail "cannot make the command's own folder in $tmp"
        # A name anyone could make first in a shared folder: it is used only when it is a
        # folder of this account's own, not a link.
        { [ ! -L "$socks" ] && [ -O "$socks" ]; } || fail "$socks is not this account's own folder"
        export TMPDIR="$socks" TMP="$socks" TEMP="$socks"
    else
        # A built mode's agent keeps the run's own temporary folder, which DSH hands it
        # (TMPDIR) and the profile lets it write: what one command leaves there the next
        # finds. Nothing else is writable.
        tmp="$work"; socks="$work"
    fi
    # The command stays in this runner's process group, so a stop DSH sends the group
    # reaches it. bash starts a background job with INT and QUIT ignored, and bash 3.2
    # cannot give them back: zsh, which every Mac has, does, then runs sandbox-exec.
    reset=(); [ -x /bin/zsh ] && reset=(/bin/zsh -fc 'trap - INT QUIT; exec "$@"' refactory-shield)
    /usr/bin/env ${strip[@]+"${strip[@]}"} ${reset[@]+"${reset[@]}"} \
        /usr/bin/sandbox-exec -D WORK="$work" -D TMP="$tmp" -D SOCKETS="$socks" -p "$landlock" "$@" <&0 &
    pid=$!
    helpers=""
    # A stop is passed on to the command. One that TERM or HUP does not end is ended with
    # KILL after a grace of two seconds, so this runner still removes what it made and
    # answers whoever stopped it (who may kill only this runner once its own grace ends).
    stop() {
        kill -"$1" $pid 2>/dev/null
        [ "$1" = INT ] && return
        ( /bin/sleep 2; kill -KILL $pid 2>/dev/null ) </dev/null >/dev/null 2>&1 &
        helpers="$helpers $!"
    }
    trap 'stop TERM' TERM
    trap 'stop INT' INT
    trap 'stop HUP' HUP
    # As bubblewrap's --die-with-parent: this runner may lead a process group of its own,
    # which a stop sent to its starter's group does not reach, so when its starter is gone
    # (killed outright) the command is stopped as a TERM stops it.
    parent=$PPID
    if [ "$parent" -gt 1 ] && kill -0 "$parent" 2>/dev/null; then
        ( while kill -0 "$parent" 2>/dev/null; do /bin/sleep 1; done; kill -TERM $$ 2>/dev/null ) \
            </dev/null >/dev/null 2>&1 &
        helpers="$helpers $!"
    fi
    wait $pid 2>/dev/null; rc=$?
    while kill -0 $pid 2>/dev/null; do wait $pid 2>/dev/null; rc=$?; done
    [ -z "$helpers" ] || kill $helpers 2>/dev/null
    # What it left running in the group is stopped with it, where this runner leads the
    # group, as DSH and refactory start it (a process that made a session of its own
    # is not reached, and stays inside the profile): TERM, and KILL after a grace of two
    # seconds for one that ignores TERM. The KILL is sent by a process of the group that
    # outlives this runner, holding none of the command's output, so the command's exit
    # code is answered at once; it ends with the group it kills.
    if kill -0 -- "-$$" 2>/dev/null; then
        trap '' TERM
        kill -TERM -- "-$$" 2>/dev/null
        ( /bin/sleep 2; kill -KILL -- "-$$" ) </dev/null >/dev/null 2>&1 &
    fi
    # A command ended by a signal (a CPU or memory limit, a kill) ends this runner by the
    # same signal, as the other arms' chain of execs does: what started it is told the
    # signal, not an exit code of 128 and more. Its clean-up is done first, since no trap
    # runs when a signal ends it; a signal that does not end a process is answered as the
    # exit code.
    sig=$((rc - 128))
    case "$sig" in
        1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|24|25|26|27|30|31)
            trap - EXIT
            [ -z "${held:-}" ] || /bin/rm -rf "$held"
            trap - "$sig" 2>/dev/null
            kill -"$sig" $$ ;;
    esac
    exit "$rc"
fi
# Outbound access for a package that declares NETWORK: its own network namespace through
# pasta, with no mapping of the host's loopback or gateway, and no port forwarded.
outbound=(); forwarded=""
if [ "$network" = outbound ]; then
    command -v pasta >/dev/null 2>&1 || fail "no pasta for the network this package declares"
    outbound=(pasta --quiet --config-net --no-map-gw -t none -u none -T none -U none)
    resolver="$(loopback_resolver)"
    if [ -n "$resolver" ]; then
        outbound+=(--dns-forward "$DNS_FORWARD"); forwarded=1
        # Where to forward to, said outright where this pasta takes it: it reads the
        # host's resolv.conf itself, and not every line this script understands.
        pasta --help 2>&1 | grep -q -- '--dns-host' && outbound+=(--dns-host "$resolver")
    fi
    outbound+=(--)
elif [ "$network" != none ] && [ "$network" != asis ]; then
    fail "unknown network $network"
fi
if [ "$network" = asis ]; then
    # Every folder DSH's profile lets the command write stays writable under Landlock.
    REFACTORY_SHIELD_WRITES="$(IFS=:; echo "${binds[*]}")"; export REFACTORY_SHIELD_WRITES
fi
case "$kind" in
    bwrap)
        extra=()
        IFS=: read -r -a kept <<< "$keep"
        if [ "$network" != asis ]; then
            case " ${profile[*]} " in *" --tmpfs /tmp "*) ;; *) extra+=(--tmpfs /tmp --bind "$root" "$root") ;; esac
            [ -d /run/user ] && extra+=(--tmpfs /run/user --bind "$root" "$root")
        fi
        # The command has a /tmp of its own (DSH's profile gives it one, or the lines above
        # do): what $keep names +path is put back there read only -- refactory's checkout
        # and interpreter, when they are kept under /tmp -- and then every folder the
        # profile lets the command write that lies inside one of them, the one it works
        # in among them.
        for k in ${kept[@]+"${kept[@]}"}; do
            case "$k" in +*) ;; *) continue ;; esac
            k="${k#+}"; [ -e "$k" ] || continue
            extra+=(--ro-bind "$k" "$k")
            for b in "${binds[@]}"; do
                case "$b/" in "$k"/*) [ -e "$b" ] && extra+=(--bind "$b" "$b") ;; esac
            done
        done
        [ "$network" = none ] && extra+=(--unshare-net)
        # pasta starts what it runs as root of a new user namespace, with every
        # capability there: bubblewrap would keep them, and the command could unmount
        # the covers below. A user namespace of the command's own, as the caller's uid,
        # and no capability.
        [ "$network" = outbound ] && extra+=(--unshare-user --uid "$uid" --gid "$gid" --cap-drop ALL)
        IFS=: read -r -a covered <<< "$cover"
        # bubblewrap resolves a destination's symlinks inside the new root, where an absolute
        # one (Ubuntu's /var/run -> /run) leads nowhere: each path is resolved here first.
        for c in ${covered[@]+"${covered[@]}"}; do
            [ -n "$c" ] && [ -e "$c" ] || continue
            c="$(readlink -f -- "$c")"
            if [ -d "$c" ]; then extra+=(--tmpfs "$c"); else extra+=(--ro-bind /dev/null "$c"); fi
        done
        for k in ${kept[@]+"${kept[@]}"}; do
            case "$k" in +*) continue ;; esac
            [ -n "$k" ] && [ -e "$k" ] || continue
            k="$(readlink -f -- "$k")"
            extra+=(--ro-bind "$k" "$k")
        done
        _dropped=":"; _unset=()
        for name in $(dropped "$granted") REFACTORY_SHIELD_READS REFACTORY_SHIELD_WRITES; do
            extra+=(--unsetenv "$name"); _dropped="$_dropped$name:"; _unset+=("$name")
        done
        for name in TMPDIR TMP TEMP XDG_CACHE_HOME UV_CACHE_DIR PIP_CACHE_DIR npm_config_cache npm_config_store_dir; do
            case "$_dropped" in *":$name:"*) continue ;; esac
            [ -n "${!name:-}" ] && extra+=(--setenv "$name" "${!name}")
        done
        # bubblewrap itself starts without them too: it stays as process 1 of the command's
        # PID namespace, and /proc/1/environ there shows what it was started with.
        for name in ${_unset[@]+"${_unset[@]}"}; do unset "$name"; done
        if [ -n "$forwarded" ]; then
            exec ${outbound[@]+"${outbound[@]}"} /bin/bash "$0" refactory-shield-resolv bwrap "${profile[@]}" ${extra[@]+"${extra[@]}"} \
                --ro-bind-data 9 "$(readlink -f -- /etc/resolv.conf)" -- "$@"
        fi
        exec ${outbound[@]+"${outbound[@]}"} bwrap "${profile[@]}" ${extra[@]+"${extra[@]}"} -- "$@"
        fail "cannot start bubblewrap" ;;
    landlock)
        [ -x "$landlock" ] || fail "no Landlock launcher at $landlock"
        namespaces=(--user --map-root-user --mount)
        [ "$network" != asis ] && namespaces+=(--pid --fork --mount-proc)
        [ "$network" = none ] && namespaces+=(--net)
        exec ${outbound[@]+"${outbound[@]}"} unshare "${namespaces[@]}" -- \
            bash "$0" refactory-shield-inner "$landlock" "$uid" "$gid" "$cover" "$keep" "$network" "$granted" "$root" "$@"
        fail "cannot make the command's namespaces" ;;
    landlock-restrict)
        # Landlock layer only (no user namespaces): a second ruleset that omits /tmp
        # intersects with DSH's outer layer, blocking /tmp writes with EPERM while the
        # run folder ($root) and its $TMPDIR stay writable. /dev/shm is granted for
        # Python's multiprocessing (SemLock). Unix sockets are not a Landlock FS right
        # and cannot be blocked here; credential variables are still dropped.
        # Landlock cannot take a folder back, so what may be read is listed entry by
        # entry around the covered paths ($cover), now, by shield_grants.py: $keep names
        # the interpreter to ask, the package environments' folder and the homes.
        [ -x "$landlock" ] || fail "no Landlock launcher at $landlock"
        ll_args=(--rw /dev/null --rw /dev/shm --rw "$root")
        [ "$network" = asis ] && ll_args+=(--rw /tmp)
        for name in $(dropped "$granted"); do unset "$name"; done
        IFS=: read -r -a writes <<< "${REFACTORY_SHIELD_WRITES:-}"
        unset REFACTORY_SHIELD_READS REFACTORY_SHIELD_WRITES
        for w in ${writes[@]+"${writes[@]}"}; do [ -n "$w" ] && [ -e "$w" ] && ll_args+=(--rw "$w"); done
        if [ "$cover" = ":" ] || [ -z "$cover" ]; then
            ll_args+=(--ro /)
        else
            IFS=: read -r -a asks <<< "$keep"
            [ -x "${asks[0]:-}" ] || fail "nothing to list what may be read with"
            # A listed path may be gone before the launcher opens it (another program's
            # temporary folder, in a shared /tmp), and the launcher then starts nothing.
            # The real command runs directly under the launcher; a marker written to an
            # inherited file descriptor proves whether it started.  Only launcher failures
            # (marker absent) are retried; a command that itself exits 125 is not.
            marker="$(mktemp "${TMPDIR:-/tmp}/refactory-shield-marker.XXXXXX")" \
                || fail "cannot create a marker file"
            # Descriptor 9: a POSIX sh (dash on Debian and Ubuntu) takes only 0-9 in ">&N".
            # The file is removed at once and read through descriptor 8, so a command that
            # empties its temporary folder cannot hide that it started.
            exec 9>"$marker" 8<"$marker" || fail "cannot open the marker file"
            rm -f "$marker"
            # bash starts a background job with INT and QUIT ignored; give them back to
            # the command so an interrupt still stops it: GNU env does it, and where env
            # cannot (BSD env, on macOS), the interpreter that lists what may be read.
            sigreset=(env --default-signal=INT --default-signal=QUIT)
            env --default-signal=INT --default-signal=QUIT true 2>/dev/null \
                || sigreset=("${asks[0]}" -I -c 'import os, signal, sys
signal.signal(signal.SIGINT, signal.SIG_DFL)
signal.signal(signal.SIGQUIT, signal.SIG_DFL)
os.execv(sys.argv[1], sys.argv[1:])')
            base=("${ll_args[@]}")
            for attempt in 1 2 3 4; do
                ll_args=("${base[@]}")
                listed="$("${asks[0]}" -I "$(dirname "$0")/shield_grants.py" "$cover" ${asks[1]+"${asks[@]:1}"})" \
                    || fail "cannot list what may be read around the covered paths"
                while IFS= read -r g; do
                    [ -n "$g" ] && [ -e "$g" ] && ll_args+=(--ro "$g")
                done <<< "$listed"
                "${sigreset[@]}" "$landlock" "${ll_args[@]}" -- /bin/sh -c 'echo s >&9; exec 9>&-; exec "$@"' _ "$@" <&0 8<&- &
                launcher_pid=$!
                trap 'kill -TERM $launcher_pid 2>/dev/null' TERM
                trap 'kill -INT $launcher_pid 2>/dev/null' INT
                trap 'kill -HUP $launcher_pid 2>/dev/null' HUP
                wait $launcher_pid 2>/dev/null; rc=$?
                while kill -0 $launcher_pid 2>/dev/null; do wait $launcher_pid 2>/dev/null; rc=$?; done
                if read -r -u 8 _; then
                    exit "$rc"
                fi
                [ "$attempt" = 4 ] && fail "the Landlock launcher will not take what may be read here"
            done
        fi
        exec "$landlock" "${ll_args[@]}" -- "$@"
        fail "cannot start the Landlock launcher" ;;
    *) fail "unknown runner $kind" ;;
esac
