"""Collect non-identifying host capabilities. Isolate the GPU probe from driver aborts."""
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path


def command(*args):
    p = subprocess.run(args, capture_output=True, text=True)
    return (p.stdout or p.stderr).strip()


def profiler(section):
    data = json.loads(command("system_profiler", section, "-json"))[section][0]
    keys = ("chip_type", "machine_model", "physical_memory", "number_processors",
            "sppci_model", "sppci_cores", "spdisplays_metal", "spdisplays_mtlgpufamilysupport")
    return {k: data[k] for k in keys if k in data}


probe = """import mlx.core as mx, json
mx.set_default_device(mx.gpu)
x = mx.arange(32, dtype=mx.float32)
kernel = mx.fast.metal_kernel(name='probe', input_names=['x'], output_names=['y'], source='uint i=thread_position_in_grid.x; y[i]=simd_sum(x[i]);')
y, = kernel(inputs=[x], grid=(32,1,1), threadgroup=(32,1,1), output_shapes=[(32,)], output_dtypes=[mx.float32])
mx.eval(y)
assert y.tolist() == [496.0]*32
print(json.dumps(dict(device=mx.device_info(),simd32_probe='pass'),default=str))
"""
raw = command(sys.executable, "-c", probe)
try:
    gpu = json.loads(raw)
except ValueError:
    gpu = {"error": raw}
record = dict(cpu=profiler("SPHardwareDataType"), gpu=profiler("SPDisplaysDataType"),
              macos=platform.mac_ver()[0], architecture=platform.machine(), python=platform.python_version(),
              mlx=importlib.metadata.version("mlx"), metal=command("xcrun","-f","metal"),
              xctrace=command("xcrun","-f","xctrace"), powermetrics=command("which","powermetrics"),
              cpu_features=command("sysctl","-n","machdep.cpu.features"), execution=gpu)
Path("results/hardware.json").write_text(json.dumps(record, indent=2)+"\n")
print(json.dumps(record, indent=2))
sys.exit("Metal probe failed") if "error" in gpu else None
