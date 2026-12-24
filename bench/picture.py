"""Real pictures through ComfyUI, in each Second Wind mode, from the same seed.

usage: python bench/picture.py --comfy /path/to/ComfyUI --out pictures --prompts prompts.json [--modes off,int8_spike_split]
prompts.json: [{"name": "cat", "text": "a cat", "width": 1024, "height": 1024, "seed": 42}]

Starts its own ComfyUI on a private port and stops it at the end. In every mode each prompt is drawn twice: once with another
seed to warm up (model loading, spike calibration, text encoding), then the one that is timed and kept.
Runs on the card named in CUDA_VISIBLE_DEVICES. Needs only the standard library plus a working ComfyUI."""
import argparse, glob, json, os, signal, subprocess, sys, time, urllib.error, urllib.request

MODES = "off,int8_spike_split,int8_spike_split+attention"


def graph(p, mode, seed, prefix):
    n = lambda kind, **inputs: {"class_type": kind, "inputs": inputs}
    return {
        "unet": n("UNETLoader", unet_name="z_image_turbo_bf16.safetensors", weight_dtype="fp8_e4m3fn"),
        "clip": n("CLIPLoader", clip_name="qwen_3_4b.safetensors", type="lumina2", device="default"),
        "vae": n("VAELoader", vae_name="ae.safetensors"),
        "fast": n("P40Int8", model=["unet", 0], mode=mode),
        "shift": n("ModelSamplingAuraFlow", model=["fast", 0], shift=3.0),
        "text": n("CLIPTextEncode", clip=["clip", 0], text=p["text"]),
        "none": n("ConditioningZeroOut", conditioning=["text", 0]),
        "size": n("EmptySD3LatentImage", width=p.get("width", 1024), height=p.get("height", 1024), batch_size=1),
        "draw": n("KSampler", model=["shift", 0], positive=["text", 0], negative=["none", 0], latent_image=["size", 0], seed=seed,
                  steps=8, cfg=1.0, sampler_name="res_multistep", scheduler="simple", denoise=1.0),
        "show": n("VAEDecode", samples=["draw", 0], vae=["vae", 0]),
        "save": n("SaveImage", images=["show", 0], filename_prefix=prefix),
    }


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--comfy", required=True); a.add_argument("--out", required=True); a.add_argument("--prompts", required=True)
    a.add_argument("--modes", default=MODES); a.add_argument("--port", type=int, default=8199)
    a.add_argument("--comfy-args", default="", help="extra ComfyUI options, e.g. --cpu")
    a = a.parse_args()
    prompts = json.load(open(a.prompts)); out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True)
    url = f"http://127.0.0.1:{a.port}/api"

    def call(path, data=None):
        r = urllib.request.Request(url + path, json.dumps(data).encode() if data else None, {"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=30) as f: return json.loads(f.read())

    log = open(os.path.join(out, "comfyui.log"), "w")
    # fp32 because Pascal is slow at fp16; 6 GB held back because the node keeps its own INT8 copy of the weights
    cmd = [sys.executable, "-X", "faulthandler", "main.py", "--listen", "127.0.0.1", "--port", str(a.port), "--force-fp32", "--reserve-vram", "6",
           "--disable-dynamic-vram", "--output-directory", out] + a.comfy_args.split()
    # Keep our compiled kernels next to ComfyUI. PyTorch marks a build in progress with a file called "lock" and waits for it
    # without limit, so a build that was once interrupted would hang every later start. Only this script uses this folder.
    kernels = os.path.join(os.path.dirname(os.path.abspath(a.comfy)), "kernels")
    for f in glob.glob(os.path.join(kernels, "**", "lock"), recursive=True): os.remove(f)
    env = dict(os.environ, TORCH_EXTENSIONS_DIR=kernels)
    server = subprocess.Popen(cmd, cwd=a.comfy, stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        for _ in range(420):            # the first start also compiles the CUDA kernels
            if server.poll() is not None: sys.exit(f"ComfyUI stopped while starting; see {log.name}")
            try: gpu = call("/system_stats")["devices"][0]["name"]; break
            except (urllib.error.URLError, OSError): time.sleep(1)
        else:
            server.send_signal(signal.SIGABRT); server.wait(20)      # writes where it was stuck into the log
            sys.exit(f"ComfyUI did not start in 7 minutes; see the end of {log.name}")
        print(gpu, flush=True)

        def draw(p, mode, seed, prefix):
            t = time.perf_counter()
            try: job = call("/prompt", {"prompt": graph(p, mode, seed, prefix)})["prompt_id"]
            except urllib.error.HTTPError as e: sys.exit(f"ComfyUI refused the job: {e.read().decode()[:600]}")
            while True:
                if server.poll() is not None: sys.exit(f"ComfyUI crashed; see {log.name}")
                h = call(f"/history/{job}").get(job)
                if h and h["status"].get("completed"): break
                if h and h["status"].get("status_str") == "error":
                    why = [m[1].get("exception_message", "") for m in h["status"]["messages"] if m[0] == "execution_error"]
                    sys.exit(f"drawing failed: {' '.join(why)[:500]}")
                time.sleep(0.1)
            return time.perf_counter() - t

        rows, base = [], {}
        for mode in a.modes.split(","):
            for p in prompts:
                seed, tag = p.get("seed", 42), mode.replace("+", "-")
                draw(p, mode, seed + 1000, f"warmup/{p['name']}")
                s = draw(p, mode, seed, f"{p['name']}_{tag}")
                base.setdefault(p["name"], s)
                rows.append({"gpu": gpu, "name": p["name"], "mode": mode, "seconds": round(s, 2)})
                print(f"{p['name']:18s} {mode:28s} {s:7.1f} s   {base[p['name']] / s:.2f}x", flush=True)
        json.dump(rows, open(os.path.join(out, "times.json"), "w"), indent=1)
    finally:
        server.terminate()
        try: server.wait(20)
        except subprocess.TimeoutExpired: server.kill()


if __name__ == "__main__":
    main()
