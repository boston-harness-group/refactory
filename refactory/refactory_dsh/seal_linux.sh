# The sealed workspace's runner on Linux (`refactory_dsh.seal`), run by bash inside new
# user, network, mount and PID namespaces, where it is root of its own user namespace.
# It builds a new root from an allow-list and runs the command in it, unprivileged.
# A file, never inline code, so nothing between refactory and this shell (systemd-run
# expands $NAME in its arguments) can change what it does. Any step that fails stops
# it: nothing runs half sealed.
#
# Arguments: refactory-seal, the workspace, the caller's uid and gid, the ulimit
# options, the close step's file, the paths to bind (colon-separated), the names of
# /usr/local to keep (colon-separated, glob patterns), the command's PATH and locale,
# pivot_root's path (resolved by refactory: a service's PATH may lack /usr/sbin), and the
# folders of the Task's tool environment to bind read only (colon-separated, maybe none:
# `seal.tool_path`), and the step's own folder to bind writable at /tmp (maybe none:
# `seal.ToolPath.tmp`); then whatever the caller appends, its command after "--". Of what
# is appended only `--own-read <folder>` is read: a folder of the session's own outside
# the workspace (where Claude Code saves a large tool result for the model to read back),
# bound read only at its own path when it is there, and nothing beside it.
[ "$1" = refactory-seal ] || { echo "refactory-seal: bad arguments" >&2; exit 97; }
ws="$2"; uid="$3"; gid="$4"; limits="$5"; closer="$6"; reads="$7"; kept="$8"
cmd_path="$9"; locale="${10}"; pivot="${11}"; tools="${12}"; tmp="${13}"
shift 13
fail() { echo "refactory-seal: $1" >&2; exit 97; }
own=; own_fd=
i=1
while [ "$i" -le "$#" ] && [ "${!i}" != "--" ]; do
    if [ "${!i}" = "--own-read" ]; then i=$((i + 1)); own="${!i}"; fi
    i=$((i + 1))
done
if [ -n "$own" ] && [ -d "$own" ] && [ ! -L "$own" ]; then
    # By its real path: <config>/projects/<project>/<session>/tool-results, said plainly.
    case "$own//$(realpath -e -- "$own")" in */../*|*/..//*) fail "not a session's tool results: $own" ;;
        /*//*/projects/*/*/tool-results) ;; *) fail "not a session's tool results: $own" ;; esac
    exec {own_fd}<"$own" || fail "cannot open $own"
fi
exec 3<"$ws" || fail "cannot open the workspace"
# The step's /tmp folder, opened now too: it may be under the /tmp covered below.
tmp_fd=
if [ -n "$tmp" ]; then
    [ -d "$tmp" ] || fail "no folder $tmp"
    exec {tmp_fd}<"$tmp" || fail "cannot open $tmp"
fi
# The tool environment's folders, opened now (as the workspace is): /tmp is covered below,
# and one of them may be under it. Each must be there.
IFS=: read -r -a tool_dirs <<< "$tools"
tool_fds=()
for d in "${tool_dirs[@]}"; do
    [ -n "$d" ] || continue
    [ -d "$d" ] || fail "no folder $d"
    exec {fd}<"$d" || fail "cannot open $d"
    tool_fds+=("$fd")
done
# The close step's code, read now: it runs as `bash -c` (a script file would hold a
# descriptor of its own open) in the nested namespace, past anything that rewrites
# arguments.
close_step="$(cat "$closer")" && [ -n "$close_step" ] || fail "cannot read the close step"
# One more user namespace (the unprivileged one the command runs in) and none after it:
# the command cannot become root of a namespace of its own.
echo 1 > /proc/sys/user/max_user_namespaces || fail "cannot limit user namespaces"
mount -n -t tmpfs -o mode=0755,size=1m seal /tmp || fail "cannot mount /tmp"
r=/tmp/root
{ mkdir "$r" && mount -n -t tmpfs -o mode=0755,size=16m seal "$r"; } || fail "cannot make the new root"
mkdir -p "$r/etc" || fail "cannot make /etc"
# The step's /tmp first: anything bound below under /tmp (the workspace, a tool folder)
# is then mounted over it, as it would be over the read-only one.
if [ -n "$tmp_fd" ]; then
    { mkdir -p "$r/tmp" && mount -n --bind "/proc/self/fd/$tmp_fd" "$r/tmp"; } \
        || fail "cannot bind the step's /tmp"
    exec {tmp_fd}<&- || fail "cannot close $tmp"
fi
# Each bound alone (--bind, not --rbind), so nothing mounted inside it comes along with
# flags of its own, then made read only.
IFS=: read -r -a binds <<< "$reads"
for d in "${binds[@]}"; do
    if [ -L "$d" ]; then
        cp -P "$d" "$r$d" || fail "cannot link $d"
    elif [ -e "$d" ]; then
        { if [ -d "$d" ]; then mkdir -p "$r$d"; else touch "$r$d"; fi; } \
            && mount -n --bind "$d" "$r$d" \
            && mount -n -o remount,bind,ro "$r$d" || fail "cannot bind $d"
    fi
done
# /usr/local keeps only its programs and libraries, as on macOS: its etc, share, src,
# var and the rest are each covered by an empty, read-only mount.
IFS=: read -r -a keep <<< "$kept"
for e in "$r"/usr/local/* "$r"/usr/local/.[!.]*; do
    { [ -e "$e" ] && [ ! -L "$e" ]; } || continue
    name="${e##*/}"; skip=
    for k in "${keep[@]}"; do
        # shellcheck disable=SC2254  # $k is a glob pattern
        case "$name" in $k) skip=1 ;; esac
    done
    [ -n "$skip" ] && continue
    if [ -d "$e" ]; then
        mount -n -t tmpfs -o ro,size=4k,mode=0555 seal "$e"
    else
        mount -n --bind /dev/null "$e" && mount -n -o remount,bind,ro "$e"
    fi || fail "cannot cover $e"
done
i=0
for d in "${tool_dirs[@]}"; do
    [ -n "$d" ] || continue
    fd="${tool_fds[$i]}"; i=$((i + 1))
    { mkdir -p "$r$d" && mount -n --bind "/proc/self/fd/$fd" "$r$d" \
        && mount -n -o remount,bind,ro "$r$d"; } || fail "cannot bind $d"
    exec {fd}<&- || fail "cannot close $d"
done
if [ -n "$own_fd" ]; then
    { mkdir -p "$r$own" && mount -n --bind "/proc/self/fd/$own_fd" "$r$own" \
        && mount -n -o remount,bind,ro "$r$own"; } || fail "cannot bind $own"
    exec {own_fd}<&- || fail "cannot close $own"
fi
mkdir -p "$r/dev" "$r/proc" "$r/tmp" || fail "cannot make the mount points"
for n in null zero random urandom; do
    { touch "$r/dev/$n" && mount -n --bind "/dev/$n" "$r/dev/$n"; } || fail "cannot bind /dev/$n"
done
{ ln -s /proc/self/fd "$r/dev/fd" && ln -s /proc/self/fd/0 "$r/dev/stdin" \
    && ln -s /proc/self/fd/1 "$r/dev/stdout" && ln -s /proc/self/fd/2 "$r/dev/stderr"; } \
    || fail "cannot link /dev/fd"
mount -n -t proc proc "$r/proc" || fail "cannot mount /proc"
{ mkdir -p "$r$ws" && mount -n --bind /proc/self/fd/3 "$r$ws"; } || fail "cannot bind the workspace"
exec 3<&-
{ cd "$r" && mkdir .old && "$pivot" . .old; } || fail "cannot pivot to the new root"
{ cd / && umount -n -l /.old && rmdir /.old; } || fail "cannot detach the old root"
# The new root itself (/, /tmp, the folders above the workspace) is read only, as
# macOS's is: the workspace is the one place a sealed command writes, and the step's own
# /tmp where its Task asks for one.
mount -n -o remount,bind,ro / || fail "cannot make the new root read only"
# shellcheck disable=SC2086  # $limits is several options
ulimit $limits || fail "cannot set limits"
while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do shift; done
[ "$1" = "--" ] || fail "no command"
shift
cd "$ws" || exit 97
exec /usr/bin/unshare --user --mount --map-user="$uid" --map-group="$gid" -- \
    /bin/bash -c "$close_step" refactory-seal /usr/bin/env -i HOME="$ws" TMPDIR="$ws" PATH="$cmd_path" \
    LANG="$locale" LC_ALL="$locale" "$@"
