"""The secure launcher against the installed SGLang's real argument parser: a plain launch must reach run_server with
credentials set and media closed, and an alternate server mode must not. No GPU and no weights.

    python tests/secure_launch_args_check.py docker/secure-launch.py
    docker run --rm -i --entrypoint python <image> - /usr/local/libexec/rdna4/secure-launch.py < tests/secure_launch_args_check.py
"""
import importlib.util, json, os, pathlib, sys, tempfile

spec = importlib.util.spec_from_file_location("secure_launch", sys.argv[1])
launcher = importlib.util.module_from_spec(spec); spec.loader.exec_module(launcher)
import sglang.launch_server, sglang.srt.utils
from sglang.srt.arg_groups.serving_hook import handle_media_url_security
from sglang.srt.multimodal import media_io

reached = []
def run_server(args):
    handle_media_url_security(args)
    reached.append((launcher._resolved_value(args, "api_key"), media_io._allow_local_media_files, sorted(media_io._allowed_media_domains)))
sglang.launch_server.run_server = run_server
sglang.srt.utils.kill_process_tree = lambda *a, **k: None
work = pathlib.Path(tempfile.mkdtemp()); model = work / "model"; model.mkdir()
(model / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 64,
    "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 4, "num_hidden_layers": 2, "vocab_size": 256,
    "max_position_embeddings": 512, "rms_norm_eps": 1e-5, "torch_dtype": "bfloat16"}))
def launch(*extra):
    for name in ("api", "admin"):
        path = work / name
        if not path.exists(): path.write_text(name[1] * 48 + "\n"); path.chmod(0o400)
    os.environ.update(SGLANG_API_KEY_FILE=str(work / "api"), SGLANG_ADMIN_API_KEY_FILE=str(work / "admin"))
    for name in ("SGLANG_ALLOW_LOCAL_MEDIA", "SGLANG_ALLOW_REMOTE_MEDIA"): os.environ[name] = "0"
    sys.argv = ["secure-launch.py", "--model-path", str(model), "--tp-size", "2", *extra]
    launcher.main()
launch()
ok = reached == [("p" * 48, False, [launcher._NO_REMOTE_MEDIA_DOMAIN])]
print("plain launch", "ok" if ok else f"FAIL {[r[1:] for r in reached]}")
for mode in (["--moe-a2a-backend", "mooncake"], ["--dp-size", "2"], ["--allow-local-media-files"]):
    try: launch(*mode)
    except SystemExit: print("refused", mode[0])
    else: ok = False; print("FAIL accepted", mode[0])
print("SECURE LAUNCH ARGS", "PASS" if ok else "FAIL"); sys.exit(not ok)
