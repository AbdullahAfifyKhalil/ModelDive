#!/bin/sh
# Tries the in-app update on a Debian or Ubuntu machine (a throwaway container: it installs and
# removes packages). Arguments: the linux_update example built for this machine.
#   cargo build --release -p modeldive-studio --example linux_update
#   docker run --rm -v "$PWD:/w:ro" debian:12 sh /w/packaging/linux/test_update.sh /w/target/release/examples/linux_update
set -eu
SRC=$1
W=$(mktemp -d)
chmod 755 "$W"
FAIL=0
ok() { if eval "$2"; then echo "ok    $1"; else echo "FAIL  $1"; FAIL=1; fi; }

new_program() { # $1 = path, $2 = version: a stand-in for the newer app
    mkdir -p "$(dirname "$1")"
    printf '#!/bin/sh\n[ "${1:-}" = --version ] && { echo "modeldive %s (new)"; exit 0; }\necho started-%s >> /tmp/started\nsleep 6\n' "$2" "$2" > "$1"
    chmod 755 "$1"
}
deb() { # $1 = program, $2 = version
    rm -rf "$W/deb"; mkdir -p "$W/deb/DEBIAN" "$W/deb/usr/bin"
    cp "$1" "$W/deb/usr/bin/modeldive"
    printf 'Package: modeldive\nVersion: %s\nArchitecture: %s\nMaintainer: test\nDescription: test\n' "$2" "$(dpkg --print-architecture)" > "$W/deb/DEBIAN/control"
    dpkg-deb --build --root-owner-group "$W/deb" "$W/modeldive_$2_$(dpkg --print-architecture).deb" >/dev/null
}
fresh() { # reinstall the old Debian package and start with an empty home
    pkill -f modeldive 2>/dev/null || true
    rm -rf /tmp/started /home/ada; mkdir -p /home/ada; chown ada /home/ada
    dpkg -i "$W/modeldive_0.0.1_$(dpkg --print-architecture).deb" >/dev/null 2>&1
}
as_ada() { su ada -c "cd /home/ada && HOME=/home/ada $1"; }

useradd -M -d /home/ada ada 2>/dev/null || true
new_program "$W/new/modeldive" 9.9.9
deb "$SRC" 0.0.1
deb "$W/new/modeldive" 9.9.9
NEWDEB="$W/modeldive_9.9.9_$(dpkg --print-architecture).deb"
mkdir -p "$W/t/ModelDive-9.9.9-linux-x86_64"; cp "$W/new/modeldive" "$W/t/ModelDive-9.9.9-linux-x86_64/"
tar -C "$W/t" -czf "$W/ModelDive-9.9.9-linux-x86_64.tar.gz" ModelDive-9.9.9-linux-x86_64
cp "$W/new/modeldive" "$W/ModelDive-9.9.9-x86_64.AppImage"

echo "== Debian package, password accepted"
# Stands for polkit: hands the command to a helper outside that runs it as root.
printf '#!/bin/sh\necho "$*" > /tmp/asked\nchmod 666 /tmp/asked\nwhile [ ! -f /tmp/answer ]; do sleep 0.2; done\nread -r code < /tmp/answer\nexit "$code"\n' > /usr/bin/pkexec; chmod 755 /usr/bin/pkexec
fresh; rm -f /tmp/asked /tmp/answer
( while [ ! -s /tmp/asked ]; do sleep 0.2; done; sleep 0.3; sh -c "$(cat /tmp/asked)" >/tmp/apt.log 2>&1; echo $? > /tmp/answer; chmod 644 /tmp/answer ) &
as_ada "modeldive '$NEWDEB'" | sed 's/^/      /'
ok "dpkg knows the new version" '[ "$(dpkg-query -W -f "\${Version}" modeldive)" = 9.9.9 ]'
ok "no copy in the home folder" '[ ! -e /home/ada/.local/share/modeldive/app ]'
sleep 5; ok "the new version was started" 'grep -q started-9.9.9 /tmp/started'

echo "== Debian package, password window closed"
fresh; printf '#!/bin/sh\nexit 126\n' > /usr/bin/pkexec
ok "refused" '! as_ada "modeldive $NEWDEB" >/tmp/out'
ok "says nothing changed" 'grep -q "nothing was changed" /tmp/out && modeldive --version | grep -q 0.0.1'

echo "== Debian package, no password window on this desktop"
for how in 'exit 127' absent; do
    fresh; if [ "$how" = absent ]; then rm -f /usr/bin/pkexec; else printf '#!/bin/sh\n%s\n' "$how" > /usr/bin/pkexec; chmod 755 /usr/bin/pkexec; fi
    as_ada "modeldive '$NEWDEB'" | sed 's/^/      /'
    ok "installed for the user ($how)" '/home/ada/.local/share/modeldive/app/modeldive --version | grep -q 9.9.9'
    ok "menu entry starts it" 'grep -q "^Exec=\"/home/ada/.local/share/modeldive/app/modeldive\" %f" /home/ada/.local/share/applications/modeldive.desktop'
    sleep 5; ok "the new version was started" 'grep -q started-9.9.9 /tmp/started'
done

echo "== Tarball in a writable folder, and in a read-only one"
fresh; dpkg -r modeldive >/dev/null 2>&1
mkdir -p /home/ada/app /opt/md; cp "$SRC" /home/ada/app/modeldive; cp "$SRC" /opt/md/modeldive; chown -R ada /home/ada
as_ada "app/modeldive '$W/ModelDive-9.9.9-linux-x86_64.tar.gz'" | sed 's/^/      /'
ok "replaced in place" '/home/ada/app/modeldive --version | grep -q 9.9.9'
sleep 5; ok "started, backup removed" 'grep -q started-9.9.9 /tmp/started && [ ! -e /home/ada/app/modeldive.bak ]'
as_ada "/opt/md/modeldive '$W/ModelDive-9.9.9-linux-x86_64.tar.gz'" | sed 's/^/      /'
ok "read-only: moved to the home folder" '/home/ada/.local/share/modeldive/app/modeldive --version | grep -q 9.9.9'

echo "== AppImage"
mkdir -p /home/ada/mnt; cp "$SRC" /home/ada/mnt/modeldive; cp "$SRC" /home/ada/ModelDive.AppImage; chown -R ada /home/ada
as_ada "APPDIR=/home/ada/mnt APPIMAGE=/home/ada/ModelDive.AppImage mnt/modeldive '$W/ModelDive-9.9.9-x86_64.AppImage'" | sed 's/^/      /'
ok "replaced in place" '/home/ada/ModelDive.AppImage --version | grep -q 9.9.9'

[ "$FAIL" = 0 ] && echo "all update checks passed"
exit "$FAIL"
