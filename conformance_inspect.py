"""
CPU inspection for CONFORMANCE.md (REPRO_CHECKLIST.md, instruction 3), PHyCLIP repo.

Training never imports this file. It builds each PHyCLIP training config's model and
optimizer exactly as scripts/train.py:214-217 does (LazyFactory), on the CPU, and
prints: parameter groups with weight decay and names, learnable scalars with the
value the forward pass uses, the LR at selected optimizer steps (scheduler stepped
as in scripts/train.py:296), pixel normalisation buffers, encoder facts and
init statistics. It also checks:
  - config overrides (the run-grid overrides of CONFORMANCE.md) and seed propagation;
  - the train.amp_dtype switch (F3) as scripts/train.py:220-222 and :249 evaluate it, and
    the argument parsing of a launch command (F6 --output-dir, F9 --no-eval);
  - the side effects of LazyConfig.save (scripts/train.py:189) on the live config,
    and the resume path that reloads the saved config.yaml (scripts/train.py:133-149);
  - the generated output directory (scripts/train.py:127) per seed and backbone;
  - the scripts/train.py:255 dispatch and two training steps on a DDP-wrapped model
    built with the config's DDP options (static_graph=True), and which parameters
    never receive a gradient;
  - a checkpoint save/resume round trip (6.1);
  - fix F2 (applied in pass 2): the optimizer groups equal the pass-1 simulation of
    exclude-list matching on dotted names;
  - pass 2: scripts/train.py main() itself on the CPU, on synthetic HyCoCLIP-format
    shards: the 6.2 snippet, the 6.3 log line and TensorBoard tags, --output-dir,
    --no-eval, --resume, and a run stopped by a non-finite gradient. (CPU: autocast
    and the GradScaler switch themselves off, so this tests the code path, not precision.)

    conda run -n hvlm python conformance_inspect.py > conformance_inspect.txt
"""
from __future__ import annotations

import math
import os
import re
import sys
import tempfile
import warnings

import torch
from torch import nn

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
os.chdir(REPO)

import timm  # noqa: E402
import torch.distributed as tdist  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from phyclip.config import LazyConfig, LazyFactory  # noqa: E402
from phyclip.models import HyCoCLIP, PHyCLIP  # noqa: E402
from phyclip.tokenizer import Tokenizer  # noqa: E402

CONFIGS = ["configs/train_phyclip_vit_s.py", "configs/train_phyclip_vit_b.py"]
LR_STEPS = [1, 2, 4000, 4001, 250000, 500000]
SHARDS = "/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar"
# The protocol overrides of every run-grid command in CONFORMANCE.md (seed 0, ViT-S).
GRID_OVERRIDES = [f"dataset.tarfiles=[{SHARDS}]", "train.seed=0", "train.amp=True", "train.amp_dtype=bfloat16",
                  "train.ddp_fp16_compression=False", "train.total_batch_size=768", "train.num_workers=4",
                  "train.num_iterations=500000", "optim.lr_scheduler.total_steps=500000"]
DEVICE = torch.device("cpu")


def ts_scaler_cls():
    """The GradScaler class scripts/train.py imports (line 33)."""
    from torch.amp.grad_scaler import GradScaler
    return GradScaler
FACTOR_LISTS = ("curvs", "visual_concept_alphas", "textual_concept_alphas")


def tf32_state() -> dict:
    m = torch.backends.cuda.matmul
    return {
        "cuda.matmul.allow_tf32": m.allow_tf32,
        "cuda.matmul.fp32_precision": getattr(m, "fp32_precision", None),
        "cudnn.allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def section(title: str) -> None:
    print(f"\n---- {title}")


def header(title: str) -> None:
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def stat(t: torch.Tensor) -> str:
    t = t.detach().float()
    return f"mean {t.mean().item():+.5f} std {t.std().item():.5f}" if t.numel() > 1 else f"value {t.item():.6f}"


def compress(names: list[str]) -> list[str]:
    """Collapse ParameterList entries such as curvs.0 .. curvs.63 into one line."""
    out, groups = [], {}
    for n in names:
        m = re.fullmatch(r"(.*)\.(\d+)", n)
        if m and m.group(1) in FACTOR_LISTS:
            groups.setdefault(m.group(1), []).append(int(m.group(2)))
        else:
            out.append(n)
    for k, idx in groups.items():
        out.append(f"{k}.{min(idx)} .. {k}.{max(idx)}  ({len(idx)} scalars)")
    return out


def one_forward(model, tokenizer, b: int = 2):
    images, box_images = torch.rand(b, 3, 224, 224), torch.rand(b, 3, 224, 224)
    tokens = tokenizer(["a brown dog running in a park", "two people riding bicycles"][:b])
    box_tokens = tokenizer(["a brown dog", "two people"][:b])
    return model(images, box_images, tokens, box_tokens)  # scripts/train.py:258-263


def inspect_config(path: str) -> None:
    header(path)
    cfg = LazyConfig.load(path)
    torch.manual_seed(0)
    model = LazyFactory.build_model(cfg, DEVICE)  # device passed explicitly; world size 1 -> no DDP
    model.train()

    section("resolved config (model, optim, train)")
    print(OmegaConf.to_yaml(OmegaConf.create({k: cfg[k] for k in ("model", "optim", "train")}), resolve=True))

    section("model class and pixel normalisation buffers (1.3)")
    print(f"class {type(model).__name__}  use_boxes {model.use_boxes}  product_metric {model.product_metric}  "
          f"num_subspaces {model.num_subspaces}  subspace_dim {model.subspace_dim}  lorentz_eps {model.lorentz_eps}  "
          f"entail_weight {model.entail_weight}")
    print(f"pixel_mean {model.pixel_mean.flatten().tolist()}  pixel_std {model.pixel_std.flatten().tolist()}")

    section("image encoder (2.1)")
    v = model.visual
    print(f"type {type(v).__module__}.{type(v).__name__}  embed_dim {v.embed_dim}  depth {len(v.blocks)}  "
          f"heads {v.blocks[0].attn.num_heads}  patch {v.patch_embed.patch_size}  global_pool {v.global_pool!r}  "
          f"cls_token {v.cls_token is not None}  reg_tokens {getattr(v, 'num_reg_tokens', 0)}  "
          f"num_classes {v.num_classes}  head {type(v.head).__name__}")
    print(f"pos_embed shape {tuple(v.pos_embed.shape)} requires_grad {v.pos_embed.requires_grad}  "
          f"cls row all zero {bool((v.pos_embed[0, 0] == 0).all())}")
    norms = sorted({(type(m).__module__ + '.' + type(m).__name__, getattr(m, 'eps', None))
                    for m in v.modules() if 'norm' in type(m).__name__.lower()})
    print(f"norm layers {norms}")
    drops = sorted({(n.split('.')[-1], m.p) for n, m in v.named_modules() if isinstance(m, nn.Dropout)})
    dpath = sorted({type(m).__name__ for n, m in v.named_modules() if 'drop_path' in n})
    print(f"dropout modules {drops}  drop_path modules {dpath}  ls1 {type(v.blocks[0].ls1).__name__}  "
          f"qkv bias {v.blocks[0].attn.qkv.bias is not None}  act {type(v.blocks[0].mlp.act).__name__}")
    print(f"pretrained_cfg {getattr(v, 'pretrained_cfg', {}).get('architecture', None)!r}")

    section("text encoder (2.2)")
    t = model.textual
    blk = t.resblocks[0]
    print(f"layers {t.layers}  width {t.width}  heads {blk.attn.num_heads}  mlp {blk.mlp.c_fc.out_features}  "
          f"gelu approximate {blk.mlp.gelu.approximate!r}  attn dropout {blk.attn.dropout}  "
          f"context {t.context_length}  vocab {t.vocab_size}  posit_embed learnable {t.posit_embed.requires_grad}")
    print(f"ln eps {sorted({m.eps for m in t.modules() if isinstance(m, nn.LayerNorm)})}  "
          f"ln_final {type(t.ln_final).__name__}  causal mask = strict upper triangle: "
          f"{bool(torch.equal(t.attn_mask, torch.ones_like(t.attn_mask).triu(1)))}")

    section("projections (2.3)")
    print(f"visual_proj {tuple(model.visual_proj.weight.shape)} bias {model.visual_proj.bias}  "
          f"textual_proj {tuple(model.textual_proj.weight.shape)} bias {model.textual_proj.bias}")

    section("init statistics (2.6)")
    W, L = t.width, t.layers
    checks = [
        ("textual.token_embed.weight", 0.02),
        ("textual.posit_embed", 0.01),
        ("textual.resblocks.0.attn.in_proj_weight", W ** -0.5),
        ("textual.resblocks.0.attn.out_proj.weight", (2 * W * L) ** -0.5),
        ("textual.resblocks.0.mlp.c_fc.weight", (2 * W) ** -0.5),
        ("textual.resblocks.0.mlp.c_proj.weight", (2 * W * L) ** -0.5),
        ("textual.resblocks.0.attn.in_proj_bias", 0.0),
        ("textual.resblocks.0.mlp.c_fc.bias", None),
        ("visual_proj.weight", v.embed_dim ** -0.5),
        ("textual_proj.weight", W ** -0.5),
        ("visual.cls_token", 1e-6),
        ("visual.patch_embed.proj.weight", None),
        ("visual.blocks.0.attn.qkv.weight", 0.02),
        ("visual.blocks.0.attn.qkv.bias", 0.0),
        ("visual.blocks.0.mlp.fc1.weight", 0.02),
        ("visual.blocks.0.norm1.weight", None),
    ]
    params = dict(model.named_parameters())
    for name, target in checks:
        if name in params:
            tgt = "" if target is None else f"  (target std {target:.5f})"
            print(f"  {name:45s} {stat(params[name])}{tgt}")

    section("learnable scalars (2.5): raw value -> value used by forward (exp)")
    for name, p in model.named_parameters():
        if p.numel() == 1 and not any(name.startswith(k + ".") for k in FACTOR_LISTS):
            print(f"  {name:25s} raw {p.item():+.6f}  exp {math.exp(p.item()):.6f}  requires_grad {p.requires_grad}")
    for k in FACTOR_LISTS:
        vals = torch.stack([p.detach() for p in getattr(model, k)])
        rg = {p.requires_grad for p in getattr(model, k)}
        print(f"  {k:25s} {len(vals)} scalars, raw in [{vals.min():+.6f}, {vals.max():+.6f}]  "
              f"exp in [{vals.exp().min():.6f}, {vals.exp().max():.6f}]  requires_grad {rg}")
    print(f"  per-factor alpha target 1/sqrt(subspace_dim) = {model.subspace_dim ** -0.5:.6f}; "
          f"1/sqrt(embed_dim) = {model.embed_dim ** -0.5:.6f}")
    print(f"  curv clamp (log) {model._curv_minmax} -> [{math.exp(model._curv_minmax['min']):.3f}, "
          f"{math.exp(model._curv_minmax['max']):.3f}] (applied to every curvs.i at models.py:993-998)")
    print(f"  logit_scale clamp max 4.6052 -> {math.exp(4.6052):.4f}; concept alphas clamp max 0 -> 1.0")

    section("optimizer and parameter groups (3.1-3.4)")
    optimizer = LazyFactory.build_optimizer(cfg, model)
    print(f"{type(optimizer).__name__}  defaults lr {optimizer.defaults['lr']} betas {optimizer.defaults['betas']} "
          f"eps {optimizer.defaults['eps']} wd {optimizer.defaults['weight_decay']} amsgrad {optimizer.defaults['amsgrad']}")
    names = {id(p): n for n, p in model.named_parameters()}
    seen = []
    for i, g in enumerate(optimizer.param_groups):
        gnames = [names[id(p)] for p in g["params"]]
        seen += gnames
        print(f"  group {i}: weight_decay {g['weight_decay']}  lr {g['lr']}  betas {g['betas']}  eps {g['eps']}  "
              f"{len(gnames)} params, {sum(p.numel() for p in g['params']):,} elements")
        for n in compress(gnames):
            print(f"      {n}")
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    print(f"  every trainable param in exactly one group: {sorted(seen) == sorted(trainable)}; "
          f"not trained (requires_grad=False): {frozen}")
    wd_of = {names[id(p)]: g["weight_decay"] for g in optimizer.param_groups for p in g["params"]}
    scalars = [n for n, p in model.named_parameters() if p.ndim == 0]
    by_wd: dict[float, list[str]] = {}
    for n in scalars:
        by_wd.setdefault(wd_of.get(n), []).append(n)
    print("  0-dim (scalar) parameters by effective weight decay (3.2 target: all 0):")
    for wd, ns in sorted(by_wd.items(), key=lambda x: str(x[0])):
        print(f"    wd {wd}: {compress(ns)}")

    section("fix F2 (applied): the pass-1 simulation of dotted-name matching vs. the real optimizer groups")
    exclude = list(cfg.optim.optimizer.params.exclude_params)
    sim = {"excluded": [], "gain_bias": [], "regular": []}
    norm_classes = (nn.modules.batchnorm._BatchNorm, nn.LayerNorm, nn.GroupNorm,
                    nn.modules.instancenorm._InstanceNorm, nn.LocalResponseNorm)
    for mname, module in model.named_modules():
        for pname, p in module.named_parameters(recurse=False):
            if not p.requires_grad:
                continue
            full = f"{mname}.{pname}" if mname else pname
            if any(e in f"{mname}.{pname}" for e in exclude):  # proposed optim.py:110
                sim["excluded"].append(full)
            elif isinstance(module, norm_classes) or "bias" in pname:
                sim["gain_bias"].append(full)
            else:
                sim["regular"].append(full)
    print(f"  exclude list {exclude}")
    print(f"  excluded (wd 0): {compress(sim['excluded'])}")
    print(f"  gain_bias: {len(sim['gain_bias'])} params (unchanged: {len(sim['gain_bias']) == len(optimizer.param_groups[1]['params'])})")
    moved = sorted(set(n for g in optimizer.param_groups[:1] for n in [names[id(p)] for p in g['params']]) - set(sim['regular']))
    print(f"  params that leave the wd-0.2 'regular' group: {compress(moved)}")
    print(f"  every excluded param is 0-dim: {all(params[n].ndim == 0 for n in sim['excluded'])}; "
          f"every 0-dim trainable param excluded: {set(n for n in scalars if params[n].requires_grad) <= set(sim['excluded'])}")
    real = {k: sorted(names[id(p)] for p in g["params"]) for k, g in zip(("regular", "gain_bias", "excluded"),
                                                                       optimizer.param_groups)}
    print(f"  real optimizer groups (phyclip/optim.py:110) equal the simulation: "
          f"{all(real[k] == sorted(sim[k]) for k in sim)}; group sizes {[len(real[k]) for k in real]} "
          f"wd {[g['weight_decay'] for g in optimizer.param_groups]}")

    section("LR at optimizer.step() k (3.5); scheduler stepped once per iteration as in train.py:296")
    scheduler = LazyFactory.build_lr_scheduler(cfg, optimizer)
    print(f"{type(scheduler).__name__} total_steps {scheduler.tsteps} warmup_steps {scheduler.wsteps}")
    optimizer.step()  # no grads -> no update
    lrs = {}
    for k in range(1, max(LR_STEPS) + 1):
        if k in LR_STEPS:
            lrs[k] = sorted({g["lr"] for g in optimizer.param_groups})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scheduler.step()
    for k, v_ in lrs.items():
        print(f"  step {k:>6d}: lr {', '.join(f'{x:.6g}' for x in v_)}  (distinct across groups: {len(v_)})")


def check_dataset_and_overrides() -> None:
    header("dataset config, overrides, seed propagation, output dir (1.1-1.4, 1.6, 5.1, 6.1)")
    from hydra.utils import instantiate

    from phyclip.utils.directory import generate_output_dir_name

    a, b = (LazyConfig.load(p) for p in CONFIGS)
    print(f"ViT-S and ViT-B share dataset/optim/train: "
          f"{all(OmegaConf.to_yaml(a[k]) == OmegaConf.to_yaml(b[k]) for k in ('dataset', 'optim', 'train'))}; "
          f"model differs only in visual.arch: {a.model.visual.arch} vs {b.model.visual.arch}")
    cfg = LazyConfig.load(CONFIGS[0])
    print(f"defaults: tarfiles {list(cfg.dataset.tarfiles)}  train {OmegaConf.to_container(cfg.train)}")
    overrides = [o.replace("train.seed=0", "train.seed=7") for o in GRID_OVERRIDES]
    cfg = LazyConfig.apply_overrides(cfg, overrides)
    print(f"overrides {overrides}")
    print(f"  dataset.tarfiles -> {list(cfg.dataset.tarfiles)}  dataset.seed -> {cfg.dataset.seed}  "
          f"train.seed -> {cfg.train.seed}  ddp_fp16_compression -> {cfg.train.ddp_fp16_compression}  "
          f"amp -> {cfg.train.amp}  amp_dtype -> {cfg.train.amp_dtype!r}  num_iterations -> {cfg.train.num_iterations}  "
          f"lr_scheduler.total_steps -> {cfg.optim.lr_scheduler.total_steps}")

    section("train.amp_dtype switch (F3), evaluated with the expressions of scripts/train.py")
    src = open("scripts/train.py").read()
    scaler_expr = re.search(r"scaler = GradScaler\(\s*enabled=(.*?),\s*\)", src, re.S).group(1)
    autocast_expr = re.search(r"with torch\.autocast\(device_type=\"cuda\", dtype=(.*?), enabled=(.*?)\):", src)
    print(f"  GradScaler enabled = {scaler_expr}\n  autocast dtype = {autocast_expr.group(1)}, enabled = {autocast_expr.group(2)}")
    for extra in ([], ["train.amp_dtype=float16"], ["train.amp=False"]):
        c = LazyConfig.apply_overrides(LazyConfig.load(CONFIGS[0]), extra)
        env = {"_C": c, "torch": torch}
        print(f"  overrides {extra or '(none: config default)'}: autocast dtype {eval(autocast_expr.group(1), env)} "
              f"enabled {eval(autocast_expr.group(2), env)}; GradScaler enabled {eval(scaler_expr, env)}")
    import inspect
    sig = inspect.signature(ts_scaler_cls().__init__).parameters
    print("  scripts/train.py passes only enabled=, so float16 uses the GradScaler defaults: "
          f"{ {k: sig[k].default for k in ('device', 'init_scale', 'growth_factor', 'backoff_factor', 'growth_interval')} }")

    section("argument parsing of a grid command (F6 --output-dir, F9 --no-eval); overrides are argparse.REMAINDER")
    sys.argv = ["train.py"]
    import importlib.util
    spec = importlib.util.spec_from_file_location("train_script_args", "scripts/train.py")
    ts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ts)
    argv = ["--config", CONFIGS[0], "--num-gpus", "4", "--output-dir", "/runs/phyclip_vits_s0_bf16", "--resume",
            "--checkpoint-period", "50000", "--log-period", "100", "--no-eval", *GRID_OVERRIDES]
    a = ts.parser.parse_args(argv)
    print(f"  flags before the overrides: output_dir {a.output_dir!r} resume {a.resume} no_eval {a.no_eval} "
          f"checkpoint_period {a.checkpoint_period} log_period {a.log_period} num_gpus {a.num_gpus}; "
          f"{len(a.overrides)} overrides")
    a = ts.parser.parse_args(["--config", CONFIGS[0], *GRID_OVERRIDES[:1], "--no-eval", *GRID_OVERRIDES[1:]])
    print(f"  a flag after the first override: no_eval {a.no_eval}; it lands in overrides: {'--no-eval' in a.overrides}")
    a = ts.parser.parse_args(["--config", CONFIGS[0]])
    print(f"  defaults: output_dir {a.output_dir!r} (-> generated name) no_eval {a.no_eval}")
    ds = instantiate(cfg.dataset)  # globs the shard pattern (no shards on this machine); reads no data
    print(f"  instantiated {type(ds).__name__}: seed {ds.seed}  buffer_size {ds.buffer_size}  "
          f"infinite_stream {ds.infinite_stream}  tars found here {len(ds.tarfiles)}")
    print(f"  mapper transform: {ds.mapper.image_transform}")
    print(f"  num_workers {cfg.train.num_workers}  total_batch_size {cfg.train.total_batch_size} -> per GPU with 4 GPUs "
          f"{cfg.train.total_batch_size // 4}  amp {cfg.train.amp}  cudnn benchmark/deterministic "
          f"{cfg.train.cudnn_benchmark}/{cfg.train.cudnn_deterministic}  ddp {OmegaConf.to_container(cfg.train.ddp)}")

    section("generated output directory (scripts/train.py:127), relative to the working directory")
    for path in CONFIGS:
        for seed in (0, 1, 2):
            c = LazyConfig.apply_overrides(LazyConfig.load(path), [f"train.seed={seed}"])
            print(f"  {path} seed {seed}: {generate_output_dir_name(c)}")

    section("LazyConfig.save side effects on the live config (scripts/train.py:189 runs before build_dataloader :211)")
    smoke = [f"dataset.tarfiles=[{SHARDS}]", "train.seed=1", "train.num_iterations=50",
             "optim.lr_scheduler.total_steps=500000"]
    cfg = LazyConfig.apply_overrides(LazyConfig.load(CONFIGS[0]), smoke)
    def raw(c):  # unresolved values of the whole config
        r = OmegaConf.to_container(c, resolve=False)
        return (f"interpolation {c.dataset.mapper.image_transform[0].interpolation!r}  "
                f"dataset.seed {r['dataset']['seed']!r}  total_steps {r['optim']['lr_scheduler']['total_steps']!r}  "
                f"params.weight_decay {r['optim']['optimizer']['params']['weight_decay']!r}")

    print(f"before save (unresolved): {raw(cfg)}")
    with tempfile.TemporaryDirectory() as d:
        LazyConfig.save(cfg, os.path.join(d, "config.yaml"))
        print(f"after save  (unresolved): {raw(cfg)}")
        ds = instantiate(cfg.dataset)
        print(f"  dataset built from the live config after save: {ds.mapper.image_transform.transforms[0]}")
        saved = open(os.path.join(d, "config.yaml")).read()
        keep = ("seed", "interpolation", "total_steps", "weight_decay", "_target_: phyclip.data", "tarfiles")
        print("  saved config.yaml, selected lines:")
        for line in saved.splitlines():
            if any(k in line for k in keep):
                print(f"    {line}")

        section("resume path: scripts/train.py:133-149 reloads config.yaml, then applies the CLI overrides")
        c2 = LazyConfig.load(os.path.join(d, "config.yaml"))
        c2 = LazyConfig.apply_overrides(c2, smoke)
        ds2 = instantiate(c2.dataset)
        m2 = LazyFactory.build_model(c2, DEVICE)
        o2 = LazyFactory.build_optimizer(c2, m2)
        s2 = LazyFactory.build_lr_scheduler(c2, o2)
        print(f"  reloaded: model {type(m2).__name__} arch {c2.model.visual.arch}  transform {ds2.mapper.image_transform.transforms[0]}  "
              f"dataset.seed {ds2.seed}  train.seed {c2.train.seed}  scheduler total {s2.tsteps} warmup {s2.wsteps}  "
              f"param groups {[len(g['params']) for g in o2.param_groups]} wd {[g['weight_decay'] for g in o2.param_groups]}")
        c3 = LazyConfig.apply_overrides(LazyConfig.load(os.path.join(d, "config.yaml")), ["train.seed=2"])
        print(f"  resume with a different train.seed=2 override: train.seed {c3.train.seed}, dataset.seed {c3.dataset.seed} "
              f"(the saved file has the seed baked in)")


def check_ddp() -> None:
    header("scripts/train.py:250-263 dispatch and two DDP training steps (config DDP options, gloo, world size 1)")
    from torch.nn.parallel import DistributedDataParallel

    src = open("scripts/train.py").read().splitlines()
    line_no, cond = next((i + 1, m.group(1)) for i, l in enumerate(src)
                         if (m := re.match(r"\s*if (isinstance\(actual_model.*):\s*$", l)))
    print(f"dispatch condition, scripts/train.py:{line_no}: {cond}")
    tokenizer = Tokenizer()
    tdist.init_process_group("gloo", init_method="tcp://127.0.0.1:29543", rank=0, world_size=1)
    try:
        cfg = LazyConfig.load(CONFIGS[0])
        torch.manual_seed(0)
        model = LazyFactory.build_model(cfg, DEVICE)
        wrapped = DistributedDataParallel(model, **cfg.train.ddp)  # config.py:248 for world size > 1
        actual = wrapped.module if isinstance(wrapped, DistributedDataParallel) else wrapped
        print(f"  condition on DDP-wrapped model: "
              f"{eval(cond, {'HyCoCLIP': HyCoCLIP, 'PHyCLIP': PHyCLIP}, {'actual_model': actual})}")
        optimizer = LazyFactory.build_optimizer(cfg, wrapped)
        for step in (1, 2):
            optimizer.zero_grad()
            out = one_forward(wrapped, tokenizer)
            out["loss"].backward()
            no_grad = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
            optimizer.step()
            print(f"  step {step}: loss {out['loss'].item():.4f}; trainable params without grad: {no_grad}")
        logging = out["logging"]
        print("  logging dict: " + ", ".join(
            f"{k}: {type(v).__name__}{f'[{len(v)}]' if isinstance(v, list) else ''}" for k, v in logging.items()))
        sys.argv = ["train.py"]
        import importlib.util
        spec = importlib.util.spec_from_file_location("train_script", "scripts/train.py")
        ts = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ts)
        log_data = {"scalar": {}}
        for name, value in logging.items():
            ts.process_logging_value(log_data, "curv" if name == "curv" else "train", name, value)
        keys = list(log_data["scalar"])
        print(f"  TensorBoard keys from process_logging_value: {len(keys)}: {keys[:8]} ... {keys[-2:]}")
        print(f"  argparse defaults: checkpoint_period {ts.parser.get_default('checkpoint_period')}  "
              f"log_period {ts.parser.get_default('log_period')}  has --output-dir: "
              f"{any('--output-dir' in a.option_strings for a in ts.parser._actions)}  has --no-eval: "
              f"{any('--no-eval' in a.option_strings for a in ts.parser._actions)}")
    finally:
        tdist.destroy_process_group()


def check_resume_roundtrip() -> None:
    header("checkpoint save/resume round trip (6.1); scaler as in scripts/train.py:220-222")
    from phyclip.utils.checkpointing import CheckpointManager

    tdist.init_process_group("gloo", init_method="tcp://127.0.0.1:29544", rank=0, world_size=1)
    tokenizer = Tokenizer()

    def build(seed: int):
        torch.manual_seed(seed)
        cfg = LazyConfig.load(CONFIGS[0])
        model = LazyFactory.build_model(cfg, DEVICE)
        optimizer = LazyFactory.build_optimizer(cfg, model)
        scheduler = LazyFactory.build_lr_scheduler(cfg, optimizer)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scaler = ts_scaler_cls()(enabled=cfg.train.amp and cfg.train.amp_dtype == "float16")  # train.py:220-222
        return model, optimizer, scheduler, scaler

    try:
        model, optimizer, scheduler, scaler = build(0)
        one_forward(model, tokenizer)["loss"].backward()
        optimizer.step()
        for _ in range(7):
            scheduler.step()
        with tempfile.TemporaryDirectory() as d, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            CheckpointManager(d, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler).step(10000)
            size = os.path.getsize(os.path.join(d, "checkpoint_00010000.pth")) / 1e9
            m2, o2, s2, sc2 = build(1)
            it = CheckpointManager(d, model=m2, optimizer=o2, scheduler=s2, scaler=sc2).resume()
        same_model = all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), m2.state_dict().values()))
        same_opt = all(torch.equal(a["exp_avg"], b["exp_avg"]) for a, b in
                       zip(optimizer.state_dict()["state"].values(), o2.state_dict()["state"].values()))
        print(f"checkpoint size {size:.3f} GB (ViT-S); resumed iteration {it}; model state equal {same_model}; "
              f"AdamW exp_avg equal {same_opt}; scheduler last_epoch {scheduler.last_epoch} -> {s2.last_epoch}, "
              f"lr {s2.get_last_lr()[0]:.6g}; scaler enabled {sc2.is_enabled()} (CPU)")
    finally:
        tdist.destroy_process_group()


def write_fake_shards(root: str, n_dirs: int = 2, n_shards: int = 2, per_shard: int = 6) -> int:
    """HyCoCLIP-format shards under root/coyo_DDD/SSSS.tar (1-3 boxes per sample); returns the sample count."""
    import webdataset as wds
    from PIL import Image

    key = 0
    for d in range(n_dirs):
        os.makedirs(f"{root}/coyo_{d:03d}", exist_ok=True)
        for sh in range(n_shards):
            with open(f"{root}/coyo_{d:03d}/{sh:04d}.tar", "wb") as f, wds.TarWriter(f) as w:
                for _ in range(per_shard):
                    n = 1 + key % 3
                    g = torch.Generator().manual_seed(key)

                    def img(h, w_):
                        return Image.fromarray((torch.rand(h, w_, 3, generator=g) * 255).byte().numpy())

                    sample = {"__key__": f"{key:09d}", "child.jpg": img(224, 300),
                              "child.txt": f"caption number {key} of a scene", "numparents.txt": str(n)}
                    for i in range(n):
                        sample[f"parent{i:03d}.jpg"] = img(80 + 10 * i, 120)
                        sample[f"parent{i:03d}.txt"] = f"part {i} of scene {key}"
                    w.write(sample)
                    key += 1
    return key


def check_train_main() -> None:
    header("pass 2: scripts/train.py main() on the CPU, 1 process, synthetic shards (F6-F9, 6.2, 6.3, resume)")
    import importlib.util
    import multiprocessing
    import shutil
    import time

    from loguru import logger

    sys.argv = ["train.py"]
    spec = importlib.util.spec_from_file_location("train_script_main", "scripts/train.py")
    ts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ts)

    port = iter(range(29560, 29570))

    def run(out: str, flags: list[str], overrides: list[str]) -> float:
        before = set(logger._core.handlers)
        a = ts.parser.parse_args(["--config", CONFIGS[0], "--num-gpus", "0", "--output-dir", out, *flags, *overrides])
        # phyclip/utils/distributed.py:154 calls torch.distributed.get_world_size() directly, so the forward needs
        # a process group even in one process; on the GPU server dist.launch (scripts/train.py:402) creates it.
        tdist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{next(port)}", rank=0, world_size=1)
        t0 = time.time()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # CPU: autocast("cuda") and GradScaler("cuda") switch themselves off
                ts.main(a)
        finally:
            tdist.destroy_process_group()
            for h in set(logger._core.handlers) - before:  # main() adds a log-rank0.txt sink per call
                logger.remove(h)
        return time.time() - t0

    keys = ("Iter ", "Queued evaluation", "World size", "TARs", "Resum", "checkpoint", "Starting")

    def show_log(out: str, skip: int = 0) -> int:
        lines = open(f"{out}/log-rank0.txt").read().splitlines()
        for line in lines[skip:]:
            msg = line.split(" ", 2)[-1]
            if any(k in msg for k in keys) and "Command line" not in msg:
                print(f"    {msg}")
        return len(lines)

    def files(out: str) -> list[str]:
        return sorted(f if not f.startswith("events.") else "events.out.tfevents.*" for f in os.listdir(out))

    with tempfile.TemporaryDirectory() as root:
        n = write_fake_shards(f"{root}/shards")
        common = [f"dataset.tarfiles=[{root}/shards/coyo_*/*.tar]", "train.seed=0", "train.amp=True",
                  "train.amp_dtype=bfloat16", "train.ddp_fp16_compression=False", "train.total_batch_size=4",
                  "train.num_workers=0", "optim.lr_scheduler.total_steps=500000"]
        print(f"{n} synthetic samples in 4 shards; overrides {[o.replace(root, '<tmp>') for o in common]}")

        section("run A: --output-dir <tmp>/runs/A --checkpoint-period 4 --log-period 2 --no-eval, train.num_iterations=6")
        out = f"{root}/runs/A"
        dt = run(out, ["--checkpoint-period", "4", "--log-period", "2", "--no-eval"], common + ["train.num_iterations=6"])
        print(f"  finished in {dt:.0f} s; files in the output dir: {files(out)}")
        print(f"  nothing written to the generated default dir: {not os.path.exists('train_results')}")
        n_lines = show_log(out)
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        ea = EventAccumulator(out, size_guidance={"scalars": 0})
        ea.Reload()
        tags = ea.Tags()["scalars"]
        by_prefix: dict[str, int] = {}
        for t in tags:
            by_prefix[t.split("/")[0] if "/" in t else t] = by_prefix.get(t.split("/")[0] if "/" in t else t, 0) + 1
        print(f"  TensorBoard: {len(tags)} scalar tags by prefix {by_prefix}")
        print(f"    train/* tags: {sorted(t for t in tags if t.startswith('train/'))}")
        for t in ("lr", "amp_scale", "train/grad_norm", "train/amp_skipped_total", "alpha/visual_000",
                  "alpha/textual_063", "curv/curv_000"):
            print(f"    {t:24s} " + "  ".join(f"step {e.step}: {e.value:.6g}" for e in ea.Scalars(t)))

        section("run B: the same command with --resume and train.num_iterations=8")
        dt = run(out, ["--resume", "--checkpoint-period", "4", "--log-period", "2", "--no-eval"],
                 common + ["train.num_iterations=8"])
        print(f"  finished in {dt:.0f} s; files: {files(out)}")
        show_log(out, skip=n_lines)
        shutil.rmtree(out)

        section("run C: no --no-eval (upstream behaviour), --checkpoint-period 2, train.num_iterations=2")
        out = f"{root}/runs/C"
        dt = run(out, ["--checkpoint-period", "2", "--log-period", "2"], common + ["train.num_iterations=2"])
        print(f"  finished in {dt:.0f} s (includes the failing evaluate.py subprocess); files: {files(out)}")
        show_log(out)
        shutil.rmtree(out)

        section("run D: non-finite gradient in the bf16 setting (logit_scale set to NaN after build_model)")
        out = f"{root}/runs/D"
        orig = LazyFactory.build_model

        def nan_model(cfg, device=None):
            m = orig(cfg, device)
            m.logit_scale.data.fill_(float("nan"))
            return m

        LazyFactory.build_model = staticmethod(nan_model)
        try:
            run(out, ["--checkpoint-period", "4", "--log-period", "1", "--no-eval"], common + ["train.num_iterations=3"])
            print("  main() returned: UNEXPECTED, the non-finite gradient did not stop the run")
        except RuntimeError as e:
            print(f"  main() raised RuntimeError at iteration 1: {str(e).splitlines()[0]}")
        finally:
            LazyFactory.build_model = staticmethod(orig)
        print(f"  files: {files(out)}  (no checkpoint written)")
        alive = multiprocessing.active_children()
        print(f"  child processes still alive after main() raised: {len(alive)} "
              f"(the tensorboard and evaluation workers of scripts/train.py:159-174, non-daemon, blocked on their queues)")
        for p in alive:
            p.terminate()
            p.join()


if __name__ == "__main__":
    print(f"python {sys.version.split()[0]}  torch {torch.__version__}  timm {timm.__version__}  "
          f"TIMM_USE_NAFLEXVIT={os.environ.get('TIMM_USE_NAFLEXVIT')!r}")
    print(f"TF32 state after importing phyclip/timm (4.3): {tf32_state()}")
    for c in CONFIGS:
        inspect_config(c)
    check_dataset_and_overrides()
    check_ddp()
    check_resume_roundtrip()
    check_train_main()
    print(f"\nTF32 state at the end (4.3): {tf32_state()}")
