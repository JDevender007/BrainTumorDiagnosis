"""Sequential resumable upload with 100MB parts (avoids SSH connection churn).
Usage: python upload_sequential.py <tar_path> <remote_dir> <droplet_ip>
Splits into D:\\upload_parts100 if needed, uploads one part at a time with retries,
skips size-complete parts, then reassembles + extracts remotely."""
import pathlib, subprocess, sys, time

tar = pathlib.Path(sys.argv[1]); remote_dir = sys.argv[2]; ip = sys.argv[3]
key = str(pathlib.Path.home() / ".ssh/id_ed25519_amd_braintumor")
parts_dir = pathlib.Path(r"D:\upload_parts100"); parts_dir.mkdir(exist_ok=True)
CHUNK = 100 * 1024 * 1024
existing = sorted(parts_dir.glob("part*"))
expected = (tar.stat().st_size + CHUNK - 1) // CHUNK
if len(existing) != expected:
    print(f"splitting {tar} into {expected} x 100MB parts...", flush=True)
    with open(tar, "rb") as f:
        i = 0
        while True:
            data = f.read(CHUNK)
            if not data: break
            (parts_dir / f"part{i:03d}").write_bytes(data); i += 1
    print("split done", flush=True)
parts = sorted(parts_dir.glob("part*"))
print(f"{len(parts)} parts", flush=True)

def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)

# remote sizes in one ssh call
out = run(["ssh", "-i", key, "-o", "BatchMode=yes", f"root@{ip}",
           "stat -c '%n %s' /shared-docker/brain-tumor/parts100/part* 2>/dev/null"])
run(["ssh", "-i", key, "-o", "BatchMode=yes", f"root@{ip}", "mkdir -p /shared-docker/brain-tumor/parts100"])
have = {}
for line in out.stdout.splitlines():
    bits = line.split()
    if len(bits) == 2: have[pathlib.Path(bits[0]).name] = int(bits[1])

for p in parts:
    if have.get(p.name, -1) == p.stat().st_size:
        print("skip", p.name, flush=True); continue
    for attempt in range(6):
        r = run(["scp", "-i", key, "-o", "BatchMode=yes", "-o", "ConnectTimeout=30",
                 "-o", "ServerAliveInterval=30", str(p),
                 f"root@{ip}:/shared-docker/brain-tumor/parts100/{p.name}"])
        if r.returncode == 0:
            print("uploaded", p.name, flush=True); break
        print(f"retry {attempt+1} {p.name}: {r.stderr[-160:]}", flush=True)
        time.sleep(10 * (attempt + 1))
    else:
        raise SystemExit(f"FAILED {p.name} after retries")

cmd = (f"cat /shared-docker/brain-tumor/parts100/part* > /shared-docker/brain-tumor/upload.tar "
       f"&& mkdir -p {remote_dir} && tar -xf /shared-docker/brain-tumor/upload.tar -C {remote_dir} "
       f"&& find {remote_dir} -type f | wc -l && rm -rf /shared-docker/brain-tumor/parts100 /shared-docker/brain-tumor/upload.tar")
r = run(["ssh", "-i", key, "-o", "BatchMode=yes", f"root@{ip}", cmd])
print("extract stdout:", r.stdout, "stderr:", r.stderr[-500:], flush=True)
print("ALL DONE", flush=True)
