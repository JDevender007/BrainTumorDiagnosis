"""Parallel chunked upload: 8 concurrent scp streams, skips complete parts.
Usage: python upload_parallel.py <tar_path> <remote_dir> <droplet_ip>
Parts dir: %TEMP%/upload_parts (reuses upload_dataset_chunks.ps1 split if present)."""
import concurrent.futures, pathlib, subprocess, sys, tempfile

tar = pathlib.Path(sys.argv[1])
remote_dir = sys.argv[2]
ip = sys.argv[3]
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 3
key = str(pathlib.Path.home() / ".ssh/id_ed25519_amd_braintumor")
parts_dir = pathlib.Path(sys.argv[5]) if len(sys.argv) > 5 else (pathlib.Path(tempfile.gettempdir()) / "upload_parts")
RPARTS = "parts100" if "100" in parts_dir.name else "parts"
if not parts_dir.exists() or not any(parts_dir.iterdir()):
    raise SystemExit("parts dir missing - run split first")
parts = sorted(parts_dir.iterdir())
print(f"{len(parts)} parts, total {sum(p.stat().st_size for p in parts)/1e9:.2f} GB", flush=True)

def remote_sizes():
    out = subprocess.run(["ssh", "-i", key, "-o", "BatchMode=yes", f"root@{ip}",
                          f"stat -c '%n %s' /shared-docker/brain-tumor/{RPARTS}/part* 2>/dev/null"],
                         capture_output=True, text=True)
    sizes = {}
    for line in out.stdout.splitlines():
        bits = line.split()
        if len(bits) == 2:
            sizes[pathlib.Path(bits[0]).name] = int(bits[1])
    return sizes

have = remote_sizes()
todo = [p for p in parts if have.get(p.name, -1) != p.stat().st_size]
print(f"todo: {len(todo)} (skip {len(parts)-len(todo)})", flush=True)

def up(p):
    import time
    last = ""
    for attempt in range(5):
        r = subprocess.run(["scp", "-i", key, "-o", "BatchMode=yes", "-o", "ConnectTimeout=30", str(p),
                            f"root@{ip}:/shared-docker/brain-tumor/{RPARTS}/{p.name}"],
                           capture_output=True, text=True)
        if r.returncode == 0:
            return p.name, True, ""
        last = r.stderr[-200:]
        time.sleep(5 * (attempt + 1))
    return p.name, False, last

done = fail = 0
with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
    for name, ok, err in ex.map(up, todo):
        done += ok; fail += (not ok)
        if done % 20 == 0:
            print(f"uploaded {done}/{len(todo)}", flush=True)
        if not ok:
            print("FAIL", name, err, flush=True)
print(f"upload done ok={done} fail={fail}", flush=True)
if fail == 0:
    cmd = (f"cat /shared-docker/brain-tumor/{RPARTS}/part* > /shared-docker/brain-tumor/upload.tar "
           f"&& mkdir -p {remote_dir} && tar -xf /shared-docker/brain-tumor/upload.tar -C {remote_dir} "
           f"&& find {remote_dir} -type f | wc -l")
    r = subprocess.run(["ssh", "-i", key, "-o", "BatchMode=yes", f"root@{ip}", cmd],
                       capture_output=True, text=True)
    print("extract stdout:", r.stdout, "stderr:", r.stderr[-500:], flush=True)
