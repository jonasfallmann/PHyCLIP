# CONFORMANCE: PHyCLIP (second pass: approved fixes applied, not committed)

- Repo: `PHyCLIP` @ `0bf13d6` ("update README.md"), the official code of Yoshikawa & Matsubara, ICLR 2026.
  - The working tree adds the pass-2 fixes F2, F3 and F6–F9, uncommitted, in 3 files (`git diff HEAD --numstat`, + / −):
    - `scripts/train.py`: +37 −14 (F3b/c, F6, F7, F8, F9);
    - `configs/train_phyclip_vit_l.py`: +2 −1 (F2b, F3a);
    - `phyclip/optim.py`: +1 −1 (F2a).
  - F1, F4 and F5 are launch overrides or flags, written out in every command below. F10 and F11 are skipped.
- **Line numbers** refer to the patched working tree unless marked `@0bf13d6`. Shifts against pass 1:
  - `scripts/train.py`: +2 for old lines 88–237, +3 for 238–282, +10 for 287–299, +18 for 300–311, +22 for 312–335, +23 from 336 on. Old 283–286 (backward … update) are now 286–296.
  - `configs/train_phyclip_vit_l.py`: +1 from old line 91 on (F3a inserts line 91).
  - Every other file the audit cites (`phyclip/models.py`, `lorentz.py`, `config.py`, `data/`, `encoders/`, `utils/`) is unchanged.
- Scope: the method PHyCLIP with `configs/train_phyclip_vit_s.py` and `configs/train_phyclip_vit_b.py`.
  - Each config only sets `model.visual.arch`. It imports `dataset`, `model`, `optim` and `train` from `configs/train_phyclip_vit_l.py` (line 1). The inspection confirms that ViT-S and ViT-B share dataset, optim and train.
  - The repo also ships CLIP, MERU and HyCoCLIP configs. They are not audited here, because the run grid trains those methods from `hycoclip`.
- Checklist: `../REPRO_CHECKLIST.md`. Pass 1: 2026-12-07. Pass 2: 2026-12-11.
- **Decisions (pass 2):**
  - Apply F1–F9; skip F10 and F11.
  - **Q1:** checkpoint period 50,000 (F5), as for hycoclip.
  - **Q2:** keep the released per-factor alphas (64 + 64 at 1/√8); the paper's two scalars at 1/√512 are not implemented (F10 skipped).
  - **Q3:** the in-training evaluation stays in the code but is disabled in our pretraining by a flag. F9 is therefore a `--no-eval` flag, not the deletion of pass 1's plan; every command passes it.
  - **Q4:** one output directory per run through a new `--output-dir` argument (F6).
  - **Q5:** F11 (the 64 per-step `.item()` syncs) skipped for now.
  - GPU server: 4 × H100 80GB per run, so the per-GPU batch is 192. The paper trained on 4 × A100 (C.3).
- Paper: arXiv 2510.08919 v2 (HTML). §3, §4.1 and Appendix C.2/C.3 were read; quotes from C.3 are verbatim.
- CPU environment: conda env `hvlm`, Python 3.14.10, torch 2.14.1 (CPU build), timm 1.0.31, torchvision 0.29.1, webdataset 1.0.2, numpy 2.5.4, omegaconf 2.3.1.
  - **Every import of the training path succeeds**: the config, models, data mapper (including `wordsegment`), tokenizer, checkpointing, the tensorboard worker, and `scripts/train.py`.
  - `phyclip` is not pip-installed in `hvlm`. Commands set `PYTHONPATH`; the dtype checker puts the repo on `sys.path` itself.
  - **Missing packages, evaluation only:** `pandas` and `tensorflow_datasets` (`phyclip/data/evaluation.py:18-19`) and `nltk` (`phyclip/evaluation/hierarchical_metrics.py:9`). Only the in-training evaluation needs them, and `--no-eval` (F9) keeps it from running. `open_clip`, `cv2`, `albumentations`, `seaborn` and `vl_checklist` are only used by analysis scripts that training never runs.
- Helper files (untracked; training never imports them):
  - `conformance_adapter.py`: adapted from `../conformance_adapter_hycoclip.py`; unchanged in pass 2. It calls the PHyCLIP forward with 1 box crop and 1 phrase per image, as `scripts/train.py:258-266` does.
  - `conformance_inspect.py`: the CPU inspection. Pass 2 changed it in four ways:
    - the override check uses the full run-grid override list of the commands below;
    - it evaluates the `train.amp_dtype` switch with the expressions it reads from `scripts/train.py`, and parses a launch command (`--output-dir`, `--no-eval`, `--resume`);
    - the pass-1 simulation of F2 is now compared with the real optimizer groups;
    - it runs `scripts/train.py` `main()` itself on the CPU, in one process, on 4 synthetic HyCoCLIP-format shards (runs A–D, see "CPU re-run").
  - `conformance_inspect.txt`: the pass-2 output of the inspection.

## §1 to §5 and 6.1

Status: OK, or **FIXED (Fn)**. FIXED means the item was DIFFERS in pass 1 and conforms now that the fix is applied or the launch override is set.

| item | target | what the repo does (file:line) | status | fix |
|---|---|---|---|---|
| 1.1 Data | all 2,000 shards in `/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar`; no extra preprocessing or filtering | **Path:** the config default `datasets/train/GRIT/processed/*.tar` (`configs/train_phyclip_vit_l.py:35`) is replaced in every command by `'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]'`. It parses into a one-element list (inspection); patterns are globbed and sorted (`phyclip/data/webdataset_mapper.py:61-67`).<br>**Fields read:** `child.jpg`, `child.txt`, `numparents.txt`, and `parentNNN.jpg/.txt` for one box drawn uniformly at random (`webdataset_mapper.py:122-133`). `wds.decode("pil")` decodes every jpg of the sample before the mapper picks one box (`:90`).<br>**Parts per image per step:** 1 box crop and its phrase; both go through the encoders (`scripts/train.py:258-266`, `phyclip/models.py:1029-1038`).<br>**Filtering:** the decode handler `warn_and_continue` drops undecodable samples (`:90`). There is no other filter. `utils/prepare_GRIT_webdataset.py` is offline preprocessing that training does not run. | **FIXED (F1)** | launch override |
| 1.2 Augmentation | `RandomResizedCrop(224, scale=(0.5,1), BICUBIC)` → `ToTensor`, independent per image and crop [confirm] | Exactly that (`configs/train_phyclip_vit_l.py:37-42`), with the default ratio (3/4, 4/3) and antialias=True. The same `Compose` is called separately for the image and for the box (`webdataset_mapper.py:127,130`). No jitter, grayscale or flip.<br>**Side effect:** `LazyConfig.save` (`scripts/train.py:191`, `phyclip/config.py:188-211`) rewrites the interpolation in the live config to the integer 3. This happens before `build_dataloader` (`:213`). torchvision 0.29.1 maps 3 to BICUBIC: the inspection builds the dataset after the save and prints `interpolation=bicubic`. | OK [confirm] | none |
| 1.3 Normalisation | ImageNet mean/std, applied once | Applied once, in the model (`models.py:90`); the transform has no `Normalize`. Defaults are `(0.485, 0.456, 0.406)` / `(0.229, 0.224, 0.225)` (`:38-39, 202-203, 584-585`).<br>`PHyCLIP.__init__` passes its arguments positionally to `MERU.__init__` (`:587-598`). In this repo `MERU` has a `lorentz_eps` parameter, so the order matches (`:192-204`). That rules out the hycoclip positional bug. The inspection prints the ImageNet mean/std for ViT-S and ViT-B. | OK | none |
| 1.4 Shuffle buffer | 4000, initial 4000 | `buffer_size=4000` (`configs/train_phyclip_vit_l.py:44`) → `wds.shuffle(4000, initial=4000, rng=...)` (`webdataset_mapper.py:84-87`). Each DataLoader worker keeps its own buffer. | OK | none |
| 1.5 Tokenizer | CLIP BPE, 49408, ftfy, HTML unescape, whitespace collapse, lower case, 77 incl. SOT/EOT; truncation keeps the first 77 and overwrites the last with EOT | Byte-identical to hycoclip's `tokenizer.py`.<br>**Vocab:** 512 byte tokens + 48,894 merges + 2 specials = 49,408 (`phyclip/tokenizer.py:45-55`).<br>**Cleanup:** `ftfy.fix_text` → `html.unescape` ×2 → `\s+`→" " → strip, lower (`:86-89`). SOT/EOT are added (`:98-100`).<br>**Truncation:** done in the model; it keeps the first 77 tokens and writes EOT at the last position (`models.py:107-113`). Right padding to the batch maximum (`:116`), EOT pooling by argmax (`:124-126`). | OK | none |
| 1.6 Data order | shards split by rank and worker, `num_workers=4`, GPUs×4 divides 2000 [confirm] | Same code as hycoclip.<br>**Rank split:** `tarfiles[rank::world_size]` of the sorted list (`webdataset_mapper.py:73`).<br>**Shard order:** `SimpleShardList(seed=seed)`, the same seed on every rank (`:79`).<br>**Worker split:** `split_by_worker` (`:80`), with `num_workers=4` (`configs/train_phyclip_vit_l.py:96`, also set in every command).<br>**Buffer RNG:** `random.Random(seed)` (`:77`).<br>**Passes:** the pipeline is deep-copied (`:93-97`), so every pass replays the identical order, as in the MERU family.<br>**With 4 GPUs:** 500 shards per rank and 125 per worker.<br>**Workers are spawned, not forked:** `scripts/train.py:22-27` forces the `spawn` start method. PyTorch seeds the workers the same way under both methods. | OK [confirm] | none |
| 2.1 Image encoder | timm arch, token pool, fixed 2D sin-cos pos (no grad), LayerNorm eps 1e-5, no pretrained, no dropout or drop path; ViT-S registered as 384/12/12 | `timm.create_model(arch, num_classes=0, global_pool="token", class_token=True, norm_layer=nn.LayerNorm)` (`phyclip/encoders/image_encoders.py:52-63`).<br>**Pos embedding:** MoCo-v3 sin-cos, `requires_grad=False` (`:74-100`). `indexing="ij"` (`:78`) equals hycoclip's default.<br>**Inspection:** LayerNorm eps 1e-5, dropout p=0 everywhere, drop path Identity, qkv bias.<br>**ViT-S:** `vit_small_mocov3_patch16_224` is registered as 384/12/12 (`:14-28`). ViT-B is timm's `vit_base_patch16_224`.<br>`TIMM_USE_NAFLEXVIT` is unset here and must stay unset on the server (shell setup below). | OK | none |
| 2.2 Text encoder | pre-LN, 12 layers, width 512, 8 heads, MLP 2048, exact GELU, causal, EOT pool, learned pos, ctx 77, final LN | Same code as hycoclip. Pre-LN blocks with `nn.MultiheadAttention` (`phyclip/encoders/text_encoders.py:19-51`). `L12_W512` gives 512 // 64 = 8 heads (`:88-94`).<br>**MLP:** 2048 with exact `nn.GELU()` (`:39`; inspection: `approximate='none'`).<br>**Mask:** bool causal mask, strict upper triangle (`:112-115`).<br>**Rest:** learned `posit_embed` (`:101`), `ln_final` (`:108,150`), context 77. EOT pooling at `models.py:124-126`. | OK | none |
| 2.3 Projections | to 512, no bias | `nn.Linear(width, 512, bias=False)` (`models.py:60-61`). | OK | none |
| 2.4 No pretrained weights | none loaded | No `pretrained=True` and no `from_pretrained` in the training path. The only `torch.load` is the resume path (`phyclip/utils/checkpointing.py:145`). | OK | none |
| 2.5 Shared scalars | logit scale 1/0.07, ≤100; alphas 512^-0.5, ≤1; curvature 1.0, learnable, [0.1, 10] | **logit_scale:** `log(1/0.07)` (`models.py:68`); the forward uses 14.2857. Clamped to log ≤ 4.6052 (`:1007`). The paper agrees (C.3).<br>**Curvature:** 64 per-factor curvatures `curvs` (`:619-624`): init 1.0, learnable, each clamped to [0.1, 10] (`:993-998` with `_curv_minmax` `:222-225`). This matches the paper (C.3). They are a method part (§7).<br>**Alphas, code:** 64 + 64 per-factor `visual_concept_alphas` / `textual_concept_alphas` (`:627-638`), init `8^-0.5` = 0.353553, clamped ≤ 1 (`:1000-1003`).<br>**Alphas, paper:** C.3 says "scaled by learnable scalars c_img and c_txt … initialized to c_img = c_txt = 1/√512", two scalars, the checklist target.<br>**Unused MERU scalars:** `curv` (`:217-219`), `visual_alpha` and `textual_alpha` (`:233-234`, init 0.044194) are built but never used by PHyCLIP's forward; they get no gradient. | UNCLEAR in pass 1; **kept as released (your decision, Q2)** | none (F10 skipped) |
| 2.6 Init | MERU family [confirm] | Same as hycoclip.<br>**Text encoder (measured std):** token embedding 0.0200, position embedding 0.0101, in-proj 0.0442, out-proj and MLP out 0.00902, MLP in 0.0313 (`text_encoders.py:118-126`).<br>**Projections:** std width^-0.5 (`models.py:64-65`).<br>**ViT:** timm default (trunc_normal(0.02) Linear layers, cls token N(0, 1e-6)).<br>**Per-factor scalars:** as in 2.5. | OK [confirm] | none |
| 3.1 Optimizer | AdamW 5e-4, (0.9, 0.98), eps 1e-8, wd 0.2, one LR | `configs/train_phyclip_vit_l.py:70-80`; eps is the default 1e-8. All three groups share the LR at every inspected step. | OK | none |
| 3.2 Scalars wd 0 | every learnable scalar | **Matching:** `phyclip/optim.py:110` now tests each exclude substring against the dotted name `f"{prefix}.{name}"` (pass 1: the local name, which for `ParameterList` entries is a bare index `"0"`…`"63"`).<br>**Exclude list:** `["logit_scale", "visual_alpha", "textual_alpha", "curv", "concept_alphas"]` (`configs/train_phyclip_vit_l.py:75`).<br>**Inspection, both configs:** the wd-0 group holds exactly the 196 scalars: `logit_scale`, the 3 unused MERU scalars, `curvs.0..63`, `visual_concept_alphas.0..63` and `textual_concept_alphas.0..63`. Every excluded parameter is 0-dim, and every 0-dim trainable parameter is excluded. The groups equal the pass-1 simulation; the gain/bias group is unchanged (197). Groups: 102 / 197 / 196 tensors at wd 0.2 / 0.2 / 0 (pass 1: 294 / 197 / 4).<br>**Paper (C.3):** "We applied weight decay of 0.2 to model parameters but not to scalar parameters." | **FIXED (F2)** | 1 code line + 1 config line |
| 3.3 Gains and biases | wd 0.2 effective [confirm] | The config sets `gain_bias_decay=0.0` (`configs/train_phyclip_vit_l.py:74`), which becomes **0.2** through `optim.py:89`. 197 tensors. | OK [confirm] | none |
| 3.4 Everything else | wd 0.2 | The wd-0.2 regular group now holds exactly the 102 non-scalar tensors, including `visual.cls_token`, `textual.token_embed.weight` and `textual.posit_embed`. `visual.pos_embed` is frozen. | OK | none |
| 3.5 LR schedule | warmup 0→5e-4 over 4000 steps, cosine to 0 at 500k; one scheduler step per optimizer step incl. skipped | `LinearWarmupCosineDecayLR` (`optim.py:48-57`) with `total_steps="${...train.num_iterations}"` and warmup 4000 (`configs/train_phyclip_vit_l.py:81-83`). Every command also sets `optim.lr_scheduler.total_steps=500000`, so the 50-step smoke run keeps the grid's schedule.<br>`scheduler.step()` runs every iteration, right after the 6.2 block (`scripts/train.py:296`), including steps the scaler skips.<br>LR at steps 1, 2, 4000, 4001, 250000 and 500000: 0, 1.25e-7, 4.99875e-4, 5e-4, 2.53168e-4 and 5.01e-15, the reference values, for both configs (unchanged from pass 1). | OK | none |
| 3.6 Grad clipping | none [confirm] | None. The 6.2 snippet calls `clip_grad_norm_` with `max_norm=float("inf")`, so it clips nothing (`scripts/train.py:288-291`). | OK [confirm] | none |
| 3.7 EMA, label smoothing, LLRD, LR scaling | none | None. | OK | none |
| 4.1 bf16 autocast, no scaling | `torch.autocast("cuda", dtype=bfloat16)`, switch `train.amp_dtype` | **Switch:** `train.amp_dtype="bfloat16"` (`configs/train_phyclip_vit_l.py:91`); every command also sets it.<br>**Autocast:** `torch.autocast(device_type="cuda", dtype={"bfloat16": torch.bfloat16, "float16": torch.float16}[_C.train.amp_dtype], enabled=_C.train.amp)` (`scripts/train.py:249`).<br>**Scaler:** `GradScaler(enabled=_C.train.amp and _C.train.amp_dtype == "float16")` (`:220-222`; `torch.amp.grad_scaler.GradScaler`, device "cuda", all other arguments default).<br>**Inspection** (expressions read from the script): the default gives bf16 autocast and a disabled scaler; `train.amp_dtype=float16` gives fp16 autocast and the default scaler (init 65536, growth 2, backoff 0.5, interval 2000); `train.amp=False` turns both off.<br>No `.half()`, `set_default_dtype` or O2-style mode. | **FIXED (F3)** | code + config |
| 4.2 fp32 region | lift, distances, angles, apertures, logits, losses in fp32 | Unchanged by pass 2, and **confirmed on the H100** (`checks/PHyCLIP/*.json`: PASS, every geometric tensor fp32).<br>**Lift:** `exp_map0_batch` runs inside `torch.autocast(device, dtype=torch.float32)` (`models.py:664-676, 704-716` → `phyclip/lorentz.py:193-218` → `exp_map0` `:185-190`).<br>**Losses:** everything after the lift runs in one fp32 region (`models.py:1061-1094`): the product-metric distances (`:721-832` → `lorentz.py:126-165`, with `bmm` at `:90,93`), `cross_entropy` on fp32 logits (`:785-787, 825-827`), the angles and apertures (`:834-964` → `lorentz.py:450-534`) and the entailment terms.<br>**bf16 before the region:** the encoder outputs and projections (`models.py:91-92, 120-127`).<br>**Alpha scaling** (`:660-662, 700-702`): bf16 features × an fp32 tensor of shape (1, 64, 1). Type promotion makes the product fp32, from bf16-rounded features, so the exp-map input is already fp32 (unlike MERU's 0-dim `alpha.exp()`).<br>**Curvatures and logit scale:** exponentiated from fp32 parameters outside the region (`:1008, 1011`), so they are fp32. | OK (GPU-confirmed) | none |
| 4.3 TF32 off | matmul TF32 off | No `allow_tf32`, `set_float32_matmul_precision` or `fp32_precision` call in the repo, its configs or the launch commands. The GPU checks report `matmul.allow_tf32=False`, precision `"highest"` and `matmul.fp32_precision="none"` before and after the forward. `cudnn.allow_tf32=True` is the PyTorch default and affects fp32 convolutions only. | OK | none |
| 4.4 Gathered negatives | autograd all-gather, rows vs all 768 columns | `torch.distributed.nn.all_gather` (`phyclip/utils/distributed.py:23,145-158`) on the fp32 lifted features (`models.py:1041-1054`). Targets are offset by rank (`:1057-1059`). The box rows are contrasted against the gathered image and caption columns (`:795-807`). | OK | none |
| 4.5 Batch-coupled terms | flag terms coupling the local batch; report per-GPU batch | Only the contrastive losses couple samples, and their negatives are global. The entailment terms are per-sample means over batch and factors (`models.py:868-873`). No BatchNorm.<br>**Per-GPU batch:** `768 // 4 = 192` (`phyclip/config.py:234`), with no remainder; every command sets `train.total_batch_size=768`. | OK | none |
| 4.6 DDP compression | off [confirm], no hook | Every command sets `train.ddp_fp16_compression=False`, so `phyclip/config.py:251-252` registers no hook. The config default stays `True` (`configs/train_phyclip_vit_l.py:100`). | **FIXED (F4)** | launch override |
| 4.7 Same GPUs and versions | cc ≥ 8.0, recorded [confirm] | **GPU checks:** NVIDIA H100 80GB HBM3, cc 9.0, torch 2.14.1+cu130, CUDA 13.0, the training GPU type (unlike UNCHA's pass-1 checks).<br>**Training:** 4 × H100 per run, `hvlm` (same torch, torchvision and timm as the hycoclip and UNCHA runs). The launcher records cuDNN, `nvidia-smi -L` and `pip freeze` (6.4). | OK [confirm] | none |
| 4.8 Hard-coded fp16 | each fp16 reference is part of the switch, DIFFERS, or a method constant | **Part of the 4.1 switch:** `scripts/train.py:220-222` (`GradScaler`) and `:249` (autocast). `:248` is a commented-out `amp.autocast` line, inert.<br>**Overridden at launch:** `configs/train_phyclip_vit_l.py:100` with `phyclip/config.py:251-252` (`fp16_compress_hook`, F4).<br>**Method constant (§7):** `lorentz.py:188` (`asinh(2**15)`).<br>Nothing else: no `float16`, `half`, `65504` or `finfo` in the training path. | **FIXED (F3, F4)** | switch + launch override |
| 5.1 Seed | grid seed from the command line reaches every consumer | `train.seed` (default 0, `configs/train_phyclip_vit_l.py:89`). `dataset.seed="${..train.seed}"` (`:45`) follows it: with the full grid override list and `train.seed=7`, `dataset.seed` is 7 (inspection). `scripts/train.py:184-186` seeds with seed + rank. Every command sets `train.seed`.<br>**Output directory:** one per run and seed through `--output-dir` (6.1, F6).<br>**Resume:** the saved `config.yaml` has `dataset.seed` baked in (6.1), so a resume must repeat the same `train.seed`. The resume command is the run's own command, so it does. | OK | `train.seed=<s>` |
| 5.2 RNGs | all seeded | **Main process:** `random`, numpy and torch get seed + rank (`scripts/train.py:184-186`).<br>**Workers:** DataLoader workers get base_seed + k from the main torch RNG.<br>**Data:** shard shuffle (`webdataset_mapper.py:79`) and buffer (`:77`) use `Random(seed)`; the box choice uses the worker's `random` (`:124`).<br>No RNG is unseeded. The CPU runs A and C (below) start from the same seed and log identical values at iteration 2. | OK | none |
| 5.3 cudnn | benchmark True, deterministic False | `configs/train_phyclip_vit_l.py:94-95` → `scripts/train.py:187-188`. | OK | none |
| 6.1 Checkpoints and resume | every 10k; resume restores model, optimizer, scheduler and scaler; report step 500k | **Period:** every command passes `--checkpoint-period 50000` (your decision Q1, as for hycoclip; the target is 10k). The default is also 50,000 (`scripts/train.py:58`). 500,000 is a multiple of 50,000, so `checkpoint_00500000.pth` is written, followed by `checkpoint_final.pth` with the same state. That one is the reported model.<br>**Output directory:** `--output-dir` (`scripts/train.py:88`) sets it (`:129`); the generated name (`phyclip/utils/directory.py:135-164`), which has no seed in it, is now only the fallback. CPU run A: everything lands in the given directory, and nothing in `train_results/`.<br>**Who saves:** rank 0 only (`:355`).<br>**Saved and restored:** model (unwrapped from DDP), optimizer, scheduler, scaler and iteration (`phyclip/utils/checkpointing.py:58-89,128-177`; `scripts/train.py:224-231`). A state dict that does not fit raises (`load_state_dict` is strict, `checkpointing.py:162-165`). CPU run B: `--resume` found `checkpoint_00000004.pth`, loaded model, optimizer, scheduler and scaler, and continued at iteration 5.<br>**Resume config:** resume reloads the saved `config.yaml` and re-applies the CLI overrides (`scripts/train.py:135-151`). The saved file holds resolved values (`dataset.seed`, `weight_decay`, `total_steps`, interpolation 3) as a side effect of `LazyConfig.save`; the inspection reloads it and rebuilds the same dataset, model, optimizer (now 102 / 197 / 196) and scheduler.<br>**Kept:** `keep_recent=100` (`checkpointing.py:39`), about 1.02 GB per ViT-S checkpoint (measured).<br>**Not restored:** data position, RNG state and `amp_skipped_total`; the stream restarts from the seed.<br>**Evaluation:** `--no-eval` (`scripts/train.py:89`, F9) stops the per-checkpoint evaluation job (`:358-369`). | **DIFFERS (period 50k, your decision)**; output directory FIXED (F6) | launch flag + 2 code lines |

[confirm] items, kept as targets: 1.2, 1.6, 2.6, 3.3 (effective wd 0.2 on gains and biases), 3.6, 4.6, 4.7, and the 6.2 stop on non-finite gradients.

**Other observations (not checklist items):**
- **DDP and unused parameters:** DDP is built with `static_graph=True, broadcast_buffers=False` (`configs/train_phyclip_vit_l.py:97-99`, `phyclip/config.py:248`). The 3 unused MERU scalars therefore do not break DDP: two DDP training steps on a 1-process gloo group ran, and the 3 scalars had no gradient both times (inspection). `clip_grad_norm_` skips parameters whose `.grad` is `None`. torch 2.14.1 warns that `broadcast_buffers` is deprecated; that is harmless. The 4-GPU smoke run is the real test.
- **Training-loop dispatch:** `scripts/train.py:253-258` unwraps DDP before `isinstance(actual_model, HyCoCLIP) or isinstance(actual_model, PHyCLIP)`. The inspection evaluates it as True on a DDP-wrapped PHyCLIP, so hycoclip's F9 bug is not present.
- **Per-step syncs:** the forward logs `"curv": [curv.exp().item() for curv in self.curvs]` (`models.py:1110`): 64 host syncs per training step on every rank. F11 would remove them; skipped (Q5).
- **Process-group port:** `--dist-url` is ignored. The script draws a random port in 2000–19999 and uses the host IP (`scripts/train.py:81,397-400`). One run at a time per server is unaffected.

## Fix plan (status after pass 2)

| ID | item | change | status |
|---|---|---|---|
| F1 | 1.1 | Launch override `'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]'` | in every command below |
| F2 | 3.2 | (a) `phyclip/optim.py:110`: `if any([exclude_name in f"{prefix}.{name}" for exclude_name in exclude_params]):`<br>(b) `configs/train_phyclip_vit_l.py:75`: `exclude_params=["logit_scale", "visual_alpha", "textual_alpha", "curv", "concept_alphas"],` | applied |
| F3 | 4.1, 4.8 | (a) `configs/train_phyclip_vit_l.py:91`: `amp_dtype="bfloat16",  # "bfloat16" (default) or "float16" (upstream fp16 recipe)`<br>(b) `scripts/train.py:221`: `enabled=_C.train.amp and _C.train.amp_dtype == "float16",` (inside the unchanged `GradScaler(` … `)` call, `:220-222`)<br>(c) `scripts/train.py:249`: `with torch.autocast(device_type="cuda", dtype={"bfloat16": torch.bfloat16, "float16": torch.float16}[_C.train.amp_dtype], enabled=_C.train.amp):` | applied |
| F4 | 4.6, 4.8 | Launch override `train.ddp_fp16_compression=False` | in every command below |
| F5 | 6.1 | Launch flag `--checkpoint-period 50000` (Q1) | in every command below |
| F6 | 6.1, 5.1 | `scripts/train.py:88`: `parser.add_argument("--output-dir", default=None, help=…)`; `:129`: `output_dir = _A.output_dir or generate_output_dir_name(_C)` (Q4) | applied |
| F7 | 6.2 | The 6.2 snippet verbatim at `scripts/train.py:286-295` (a diff against the checklist text is empty), then `scheduler.step()` at `:296`; `amp_skipped_total = 0` at `:240`, before the loop | applied |
| F8 | 6.3 | `scripts/train.py:310-317` (stdout) and `:330-333` (TensorBoard), the pass-1 plan code unchanged | applied |
| F9 | other (GENERIC) | **Changed per Q3:** instead of deleting the block, a flag. `scripts/train.py:89`: `parser.add_argument("--no-eval", action="store_true", help=…)`; `:359`: `if not _A.no_eval:` guards the unchanged, re-indented try/except that queues the evaluation (`:360-369`). Without the flag the behaviour is upstream's. The evaluation worker process still starts and exits at the end. | applied (as a flag; every command passes `--no-eval`) |
| F10 | 2.5, §7 | paper's two global alphas | **skipped** (Q2) |
| F11 | other (throughput) | no per-step `.item()` in the curvature logging | **skipped** (Q5) |

Not changed (not in the plan): the commented-out `amp.autocast` line (`scripts/train.py:248`); the random process-group port (`:81`); the in-repo MERU and HyCoCLIP configs (see note 2 after pass 2); the GENERIC items in §7.

## GPU dtype checks before the fixes (`checks/PHyCLIP/*.json`, pass-1 code)

| file | GPU | result | seed sites | geometric dtypes | matmul dtypes | violations | loss |
|---|---|---|---|---|---|---|---|
| `phyclip_vits_bf16.json` | H100 80GB HBM3, cc 9.0 | PASS | `phyclip/lorentz.py:185 (exp_map0) linalg_vector_norm` ×4 | float32 ×356 | bfloat16 196, float32 8 | none | 3.4003 |
| `phyclip_vitb_bf16.json` | H100 80GB HBM3, cc 9.0 | PASS | the same ×4 | float32 ×356 | bfloat16 196, float32 8 | none | 3.4003 |

**There is no violation to map to a fix.** `violations`, `low_precision_parameters`, `foreign_low_precision`, `repo_code_from_site_packages` and `failures` are empty in both files.
- **Expectation:** every number matches what pass 1 predicted: 4 seed sites (the 4 lifts), only float32 geometric tensors, 8 float32 matmuls (the `bmm` pair at `lorentz.py:90,93` in 4 pairwise-distance calls) and no violation at the alpha scaling (`models.py:660, 700`).
- **TF32:** matmul TF32 off before and after the forward.
- **Losses:** finite. Both checks ran with torch 2.14.1+cu130, CUDA 13.0, batch 13.
- ViT-S and ViT-B report the same matmul count because both have 12 blocks; the widths differ.

The checks open bf16 autocast themselves, so they say nothing about the switch in `scripts/train.py`. F3 and the smoke run cover that. Pass 2 changes no file the checker runs (`models.py`, `lorentz.py`, the encoders and the adapter are unchanged), so the pre-flight below must reproduce these results.

## CPU re-run after the fixes (pass 2)

**Inspection** (`conformance_inspect.txt`). Compared with pass 1, only these changed:
- **resolved config:** `exclude_params` ends with `concept_alphas` (F2b), and `train` contains `amp_dtype: bfloat16` (F3a).
- **parameter groups:** the 192 per-factor scalars moved from group 0 (wd 0.2) to group 2 (wd 0). Groups: 102 / 197 / 196 tensors (pass 1: 294 / 197 / 4). Group 0 has 192 elements fewer: 85,072,768 for ViT-S and 149,265,664 for ViT-B. The new F2 line confirms that the real groups equal the pass-1 simulation.
- **resume path:** the reloaded config builds the optimizer with the new groups.
- **new checks:** the grid override list, the `train.amp_dtype` switch in three settings, the GradScaler defaults, the parsing of a launch command and runs A–D below.
- **line references:** the dispatch is now `scripts/train.py:258`; the scheduler step is `:296`; the scaler is `:220-222`.

These are unchanged: model structure, pixel buffers, encoder facts, init statistics, scalar values, LR values, the DDP dispatch and its two step losses (1.5081, 1.5817), the parameters without a gradient (the 3 MERU scalars), the checkpoint round trip, and the TF32 state (`matmul.allow_tf32=False`, `"highest"`).

**`scripts/train.py` `main()` on the CPU** (new in pass 2). The runs use 1 process with a 1-process gloo group (`phyclip/utils/distributed.py:154` calls `torch.distributed.get_world_size()` directly, so the forward needs a group; on the server `dist.launch` creates it). Batch 4, `num_workers=0`, 4 synthetic shards, and the grid overrides apart from the shard path and size. On the CPU, `autocast("cuda")` and `GradScaler("cuda")` switch themselves off, so this tests the code path and not precision.
- **Run A** (`--output-dir …/A --checkpoint-period 4 --log-period 2 --no-eval`, 6 iterations):
  - **Files:** `checkpoint_00000004.pth`, `checkpoint_final.pth`, `config.yaml`, `last_checkpoint.txt`, `log-rank0.txt` and the TensorBoard events, all in the given directory. No `train_results/` was created (F6).
  - **Log line at iterations 2, 4 and 6:** the 7 loss and scale entries, then `[lr 2.5e-07]` / `5e-07` / `7.5e-07`, a finite `grad_norm` (3.88, 5.24, 4.28), `[amp_skipped_total 0]` and the min/mean/max of `curv` (1.000), `visual_alpha` and `textual_alpha` (0.354) (F7, F8).
  - **TensorBoard:** 203 scalar tags: `lr`, `amp_scale` (1.0), 9 `train/*` (the 7 entries plus `train/grad_norm` and `train/amp_skipped_total`), 128 `alpha/*` and 64 `curv/*`.
  - **Evaluation:** no evaluation job queued (F9).
- **Run B** (the same command with `--resume`, 8 iterations): the saved `config.yaml` is reloaded (stderr: "Resuming training. Loading saved config"). It loaded `checkpoint_00000004.pth` (model, optimizer, scheduler, scaler), logged iterations 6 and 8 (lr 7.5e-07, 1e-06) and wrote `checkpoint_00000008.pth` and a new final checkpoint.
- **Run C** (without `--no-eval`, 2 iterations, period 2): "Queued evaluation job for iteration 2". The worker ran `scripts/evaluate.py` three times, and each run failed (here: `phyclip` not on the subprocess path). So the flag switches the upstream behaviour on and off. Its iteration-2 log values equal run A's (same seed).
- **Run D** (logit scale set to NaN after `build_model`, bf16 setting): `main()` raised `RuntimeError: The total norm of order 2.0 for gradients from parameters is non-finite` at iteration 1. No checkpoint was written. **The tensorboard and evaluation worker processes of rank 0 (`scripts/train.py:159-174`) were still alive afterwards**; see note 1 after pass 2.

**dtype_checker on CPU** (`python ../dtype_checker.py --repo . --device cpu --autocast-dtype bfloat16 --config …`, both configs): no SETUP ERROR; "PASS (not representative: not CUDA)". The structure is identical to pass 1 and to the H100 checks: seed sites `phyclip/lorentz.py:185 (exp_map0) linalg_vector_norm` ×4, float32 geometric ×356, matmuls bfloat16 196 + float32 8. Loss 3.398 (ViT-S) and 3.402 (ViT-B). The checker does not seed its random batch, so the loss differs slightly from run to run. **No change from pass 1, as expected:** pass 2 touched only the optimizer grouping, the config's `optim`/`train` and the training script, and the checker uses none of them.

## Instrumentation and pre-flight (6.2 to 6.5)

- **6.2 (F7, applied):** the snippet replaces the old `scaler.scale(loss).backward()` / `scaler.step(optimizer)` / `scheduler.step()` / `scaler.update()` without changes at `scripts/train.py:286-295`. `scheduler.step()` follows at `:296`, and `amp_skipped_total = 0` is at `:240`.
  - No variable names needed adapting.
  - Moving `scheduler.step()` after `scaler.update()` changes nothing, because the scheduler does not read the scaler.
  - The 3 unused MERU scalars have `.grad = None`; `clip_grad_norm_` skips them.
  - Exercised on the CPU (runs A–D). The bf16 path with a disabled scaler is the one that runs there; the GPU smoke run is still the real test (6.5).
- **6.3 (F8, applied):** every `--log-period` the log line (`scripts/train.py:306-319`) carries:
  - **the model's `logging` dict** (`models.py:1102-1111`): `contrastive_loss`, `text_image_entailment_loss`, `box_text_image_entailment_loss`, `cross_image_entailment_loss`, `cross_text_entailment_loss`, `entailment_loss`, `logit_scale`;
  - **then:** `lr`, `grad_norm`, `amp_skipped_total`, and min/mean/max of the 64 curvatures the forward used and of the 64 + 64 alphas (`exp` of the parameters after the step; the next forward clamps them to ≤ 1).

  TensorBoard (`:321-339`) gets each of them separately: `lr`, `amp_scale`, `train/<entry>`, `train/grad_norm`, `train/amp_skipped_total`, `curv/curv_000..063` and `alpha/visual_000..063`, `alpha/textual_000..063`. The 3 unused MERU scalars are not logged; they never change.
- **6.4 Provenance the repo writes:**
  - `config.yaml`, with values resolved as a side effect of `LazyConfig.save` (6.1);
  - `log-rank{R}.txt` with the config YAML and all CLI args, including `output_dir` and `no_eval` (`scripts/train.py:194-203`);
  - the TAR counts (`webdataset_mapper.py:68,74`);
  - resume messages ("Found last checkpoint …", "Rank r: Loading … from …");
  - TensorBoard `lr` and `amp_scale`.

  The launcher captures everything else: git SHA, status and diff, TF32 flags, `pip freeze`, versions, `nvidia-smi -L`, the shard list and resume events.
- **6.5:** the commands are below.

### Precision-check notes (instruction 4)

- **Lifts per training forward: 4.** These are image, caption, box crop and phrase, one `exp_map0_batch` call each (`models.py:1017-1018, 1030-1031`). Each call lifts B × 64 factor points.
- **Seed site:** `phyclip/lorentz.py:185 (exp_map0) linalg_vector_norm [transcendental] x4`, the `torch.norm` of the exp map, called 4 times. The H100 checks report exactly this.
- **`--no-seed-in`:** not needed. The repo's encoder files use no `exp`, `log`, `sqrt` or `tanh` in their forward. The sin/cos in `image_encoders.py:86-91` runs once at build time.

## §7 Method parts (keep as upstream)

Checked against arXiv 2510.08919 v2 (§3, §4.1, App. C.2/C.3). Unchanged by pass 2.

- **Space:** an ℓ1 product of k = 64 Lorentz factors of dimension d = 8 (`configs/train_phyclip_vit_l.py:61,67`, `models.py:610-616`). The paper agrees (§4.1).
- **Score:** −d_avg × exp(logit_scale). d_avg is the mean over the 64 factors of the per-factor geodesic distances (`models.py:752-787`, `lorentz.py:126-165`). This is the paper's Eq. 2-3 (d_avg = d1 / k). `product_metric="l2"` exists in code as an ablation.
- **Contrastive loss:** 0.5·[0.5·(i→t + t→i) + 0.5·(box i→t + box t→i)] = ¼·Σ of 4 terms (`models.py:784-830`). The ¼ weighting matches the paper's Eq. 4; the box terms do not (below).
  - **Box terms, code:** box crops are contrasted against the gathered full captions, and phrases against the gathered full images (`models.py:795-807`), with the targets of the full pairs. A crop's positive is the caption of its own image; its negatives are the other captions. Box features are never gathered anywhere in `phyclip/`, so no code path contrasts crops with phrases; they meet only in the phrase ⪰ crop entailment term. This is HyCoCLIP's hCC loss (Pal et al., 2025, Eq. 6: L(I^box, T) + L(T^box, I)), implemented in hycoclip at `models.py:489-490`. The repo's own `HyCoCLIP` class (`models.py:458-463`) is the same.
  - **Paper vs code:** Eq. 4 of the paper (arXiv v1 and v2; checked on the rendered PDF) writes the box terms as L({I^box_b}, {T^box_b}) + L({T^box_b}, {I^box_b}), with I^box the crops and T^box "the corresponding nouns/phrases within the text T" (§3). With Eq. 3, the phrases would be the columns for the crops. The code does not do this.
    - Likely cause: a notation slip in the paper. PHyCLIP follows "the official implementations of HyCoCLIP" (§4.1), and HyCoCLIP leaves out box–box contrast on purpose, because boxes of different images in a batch can show the same object and would become false negatives (Pal et al., 2025, before Eq. 6).
    - Not reported upstream as of 2026-12-10: `tksmatsubara/PHyCLIP` has no issues or PRs, and no paper we found mentions it. The OpenReview reviews (forum `I3Ct1eDmVI`) were not checked.
  - **Decision (2026-12-10): kept as released; Eq. 4 is not implemented.**
    1. Checklist rule 7: method parts stay as upstream (§7).
    2. The released code is the authors' implementation of the published model.
    3. PHyCLIP and HyCoCLIP then use the same box contrast, so it is not a confounder between them. Implementing Eq. 4 would create a difference that neither released model has.
    4. Eq. 4 as printed would be a new variant whose details the paper does not give (gathering box features across GPUs; whether phrases of other images are negatives for a crop).

    UNCHA does have a crop–phrase term (its "local contrastive", `../UNCHA/CONFORMANCE.md` §7). That is a method part of UNCHA and stays too. Project record: `claude/phyclip-box-contrastive-decision-2026-12-10.md`.
- **Entailment loss:**
  - Per-factor cones; `clamp(angle − η·aperture, 0)` averaged over batch and factors (`models.py:834-873`). This is the paper's Eq. 5.
  - **Pairs:** caption ⪰ image (η = 0.7), phrase ⪰ box crop (0.7), box crop ⪰ image (1.2), phrase ⪰ caption (1.2) (`:903-948`, constants at `:904-905`).
  - **Combination:** 0.5·Σ of the 4 terms (`:951-956`), weighted by `entail_weight=0.2` (`configs/train_phyclip_vit_l.py:64`, `models.py:1092-1094`).
  - **Paper vs code:**
    - Weight: the paper (Eq. 1, 6, C.3) uses γ = 0.2 with a plain sum of the 4 pairs. The code's effective weight per pair is 0.1, half the paper's formula.
    - η: C.3 follows the η values with "These scalars are learned on a logarithmic scale". The code keeps η as fixed constants. The sentence may refer to the scaling scalars instead.

    Both are kept as released.
- **Aperture:** K = `min_radius` = 0.1 (`lorentz.py:502`). This is the paper's Eq. 13.
- **Per-factor curvatures:** 64, init 1.0, learnable, clamped to [0.1, 10] (`models.py:619-624, 993-998`). The paper agrees (C.3). Weight decay 0 since F2 (3.2).
- **Per-factor alphas:** 64 + 64, init 8^-0.5, clamped ≤ 1 (`models.py:627-638, 1000-1003`). The paper (C.3) describes 2 scalars at 1/√512 instead; kept as released (2.5, Q2). Weight decay 0 since F2.
- **Numerical constants:**
  - `lorentz_eps=1e-6` (`configs/train_phyclip_vit_l.py:66`) in every acosh, acos and asin clamp. MERU uses 1e-8.
  - The exp-map clamp `asinh(2**15)` (`lorentz.py:188`), chosen for the fp16 range.
  - The `1 + eps` acosh floor (`lorentz.py:157`).
- **Extra stream:** 1 box crop and its phrase per image, drawn uniformly (`webdataset_mapper.py:123-132`), with `use_boxes=True` (`configs/train_phyclip_vit_l.py:65`). The paper does not state the count.
- **Unused parameters:** MERU's `curv`, `visual_alpha` and `textual_alpha` (`models.py:217-219, 233-234`). They stay at their init values and appear in every checkpoint.
- **GENERIC:** no loss term. The in-training evaluation (`scripts/train.py:358-369`, `phyclip/utils/worker.py:46-128`) is generic training-loop machinery, not a method part; disabled by `--no-eval` (F9, Q3).

## Commands for the GPU server (4 × H100 80GB, conda env `hvlm`, no pip installs)

### Shell setup (once per shell, before every block below; use a fresh shell, not one set up for hycoclip or UNCHA)

```bash
conda activate hvlm
BASE=/system/user/publicwork/fallmann/busemannclip/baselines
export PYTHONPATH=$BASE/PHyCLIP       # phyclip is not pip-installed in hvlm
unset TIMM_USE_NAFLEXVIT              # 2.1: otherwise timm 1.0.31 builds NaFlexVit
export CUDA_VISIBLE_DEVICES=0,1,2,3   # the 4 H100s of one run
RUNS=$BASE/../runs/PHyCLIP            # adapt; one directory per run below it
```

- `BASE` comes from the `repo` field of the pass-1 check JSONs.
- Copy the untracked `PHyCLIP/conformance_adapter.py` to the server together with the patched repo.
- The launcher captures provenance (6.4) around each command.
- `--resume`, `--no-eval` and every other `--flag` must come **before** the first `key=value` override. The overrides are an `argparse.REMAINDER` positional (`scripts/train.py:90-92`); a flag after them is silently taken as an override (inspection).
- Run the training commands from `$BASE/PHyCLIP`: the config paths are relative.

### 1. dtype pre-flight (patched code; once, before the first launch)

Run from `$BASE`. The pass-1 results in `checks/PHyCLIP/*.json` are kept; the new ones go to `checks/PHyCLIP/preflight/`.

```bash
cd $BASE && mkdir -p checks/PHyCLIP/preflight
python dtype_checker.py --repo PHyCLIP --config configs/train_phyclip_vit_s.py --autocast-dtype bfloat16 --json checks/PHyCLIP/preflight/phyclip_vits_bf16.json
python dtype_checker.py --repo PHyCLIP --config configs/train_phyclip_vit_b.py --autocast-dtype bfloat16 --json checks/PHyCLIP/preflight/phyclip_vitb_bf16.json
```

**Expected:** both **PASS**, the same as the pass-1 checks:
- `"gpu": "NVIDIA H100 80GB HBM3"` and `"compute_capability": "9.0"`.
- **Seed sites:** `phyclip/lorentz.py:185 (exp_map0) linalg_vector_norm` ×4.
- **Dtypes:** geometric float32 ×356; matmuls bfloat16 196 and float32 8.
- **Other checks:** TF32 off, no low-precision parameters, no foreign low-precision tensors, no violations.
- **Loss:** finite, about 3.40 (unseeded batch).

The checker does not see the train loop, so the switch at `scripts/train.py:220-222,249` is tested by the smoke run. A FAIL means the launch must not happen. Send me the JSON.

### 2. Smoke run: 50 steps, 4 GPUs, log interval 10 (6.5)

Run from `$BASE/PHyCLIP`. It uses the same overrides as the grid except `train.num_iterations=50`. `optim.lr_scheduler.total_steps=500000` keeps the grid's LR schedule.

```bash
cd $BASE/PHyCLIP
python scripts/train.py --config configs/train_phyclip_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/smoke/phyclip_vits_s0_bf16 --checkpoint-period 50000 --log-period 10 --no-eval \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=0 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=50 optim.lr_scheduler.total_steps=500000
```

Optional memory check, the same for ViT-B. Each GPU encodes 192 images + 192 crops and 192 captions + 192 phrases per step, as in HyCoCLIP:

```bash
cd $BASE/PHyCLIP
python scripts/train.py --config configs/train_phyclip_vit_b.py --num-gpus 4 \
  --output-dir $RUNS/smoke/phyclip_vitb_s0_bf16 --checkpoint-period 50000 --log-period 10 --no-eval \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=0 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=50 optim.lr_scheduler.total_steps=500000
```

**Check in `log-rank0.txt` … `log-rank3.txt`:**
- **Setup lines:** `World size: 4`, so the per-GPU batch is 192 (4.5); `ImageTextWebDataset found 2000 TARs.`; and `RANK r will load 500 TARs.` in each rank's file. The `no_eval` and `output_dir` args are listed under "Command line args".
  - If it says `found 0 TARs`, stop the run: the shard path does not exist on this node.
- **No DDP error** about unused parameters (the 3 MERU scalars; `static_graph=True`).
- **Log lines at iterations 10, 20, …, 50:**
  - the 7 `logging` entries, finite; `logit_scale` ≈ 14.29;
  - `lr` 1.25e-06 at 10 and 6.25e-06 at 50;
  - a finite `grad_norm`;
  - `amp_skipped_total` 0;
  - `curv min/mean/max` ≈ 1.000 and `visual_alpha` / `textual_alpha` min/mean/max ≈ 0.354.
- **TensorBoard:** `amp_scale` 1.0 (bf16, scaler disabled), `train/grad_norm`, `train/amp_skipped_total`, `alpha/*`, `curv/*`.
- **Speed and memory:** the `[GPU … MB]` field is `torch.cuda.max_memory_allocated()` of that rank so far, and `Time (sec): … data, … model` splits the step time. Send me, for each run, the largest GPU value over the 4 ranks at iteration 50, the model time and the ETA. If the step time is clearly above hycoclip's HyCoCLIP smoke run of the same backbone, the 64 per-step syncs (F11, skipped) are the first suspect.
- **Output:** only `checkpoint_final.pth` (about 1 GB for ViT-S, 1.8 GB for ViT-B), written by rank 0. No periodic checkpoint at period 50000, and no evaluation job.
- **Weight decay of the scalars in the saved optimizer** (F2):

  ```bash
  python -c "import torch; g=torch.load('$RUNS/smoke/phyclip_vits_s0_bf16/checkpoint_final.pth', map_location='cpu', weights_only=False)['optimizer']['param_groups']; print([(len(x['params']), x['weight_decay']) for x in g])"
  ```

  It must print `[(102, 0.2), (197, 0.2), (196, 0.0)]`.

Delete the smoke directories afterwards.

### 3. Run grid (bf16; ViT-S seeds 0, 1, 2 and ViT-B seed 0; 4 runs)

```bash
cd $BASE/PHyCLIP

python scripts/train.py --config configs/train_phyclip_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/phyclip_vits_s0_bf16 --checkpoint-period 50000 --log-period 100 --no-eval \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=0 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_phyclip_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/phyclip_vits_s1_bf16 --checkpoint-period 50000 --log-period 100 --no-eval \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=1 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_phyclip_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/phyclip_vits_s2_bf16 --checkpoint-period 50000 --log-period 100 --no-eval \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=2 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000

python scripts/train.py --config configs/train_phyclip_vit_b.py --num-gpus 4 \
  --output-dir $RUNS/phyclip_vitb_s0_bf16 --checkpoint-period 50000 --log-period 100 --no-eval \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=0 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000
```

Disk: 11 checkpoints per run (10 periodic + final), about 11 GB per ViT-S run and 20 GB for the ViT-B run, about 53 GB in total.

### 4. fp16 precision run

None from this repo. The checklist's precision run is MERU ViT-S/16 seed 0 only, and it is trained from `../hycoclip` (`hycoclip/CONFORMANCE.md`, commands §4). PHyCLIP has the 4.1 switch (`train.amp_dtype=float16` enables the default GradScaler, inspection), but its fp16 path is not exercised.

### 5. Resume

Re-run the run's own command unchanged (same config, output directory and overrides) with `--resume` among the flags, before the first override. Example for PHyCLIP ViT-S seed 1:

```bash
cd $BASE/PHyCLIP
python scripts/train.py --config configs/train_phyclip_vit_s.py --num-gpus 4 \
  --output-dir $RUNS/phyclip_vits_s1_bf16 --resume --checkpoint-period 50000 --log-period 100 --no-eval \
  'dataset.tarfiles=[/local00/bioinf/fallmann/grit-processed-031226/coyo_*/*.tar]' \
  train.seed=1 train.amp=True train.amp_dtype=bfloat16 train.ddp_fp16_compression=False \
  train.total_batch_size=768 train.num_workers=4 \
  train.num_iterations=500000 optim.lr_scheduler.total_steps=500000
```

**What happens on resume:**
- **Config:** `config.yaml` in the output directory is reloaded and the command's overrides are applied on top (`scripts/train.py:135-151`). With every override written out, the result equals the original config. The saved file has `dataset.seed` baked in, so `train.seed` must be the run's own seed, as in its command.
- **Checkpoint:** `--resume` reads `last_checkpoint.txt` and loads that checkpoint (the latest multiple of 50,000) on every rank. It restores model, optimizer, scheduler, scaler and iteration N; the log shows "Found last checkpoint …" and one "Rank r: Loading …" line per object. Training continues at N + 1. A checkpoint that does not fit the model raises.
- **No checkpoint yet:** before step 50,000 there is no `last_checkpoint.txt`. The script logs `No checkpoint found …` and starts from step 0.
- **Not restored:** the data stream and all RNGs restart from the seed (6.1), and `amp_skipped_total` restarts at 0. The launcher records every resume.
- **Logs:** the `log-rank*.txt` files are appended to, and TensorBoard starts a new event file in the same directory.
- **Non-finite gradient (6.2):** every rank stops with `RuntimeError: The total norm … is non-finite` from `clip_grad_norm_` (the gradients are all-reduced first, so all ranks see it). Resume once from the last checkpoint. If it stops again, report the run as diverged. Before resuming, check for leftover worker processes (note 1).

## Notes after pass 2 (no open questions block the launch)

1. **Leftover worker processes after a crash (new finding; no fix applied).** Rank 0 starts two non-daemon `multiprocessing` workers, tensorboard and evaluation (`scripts/train.py:159-174`). They exit only when they receive `None` at the normal end of training (`:376-380`). After an exception in `main()` they stay alive (CPU run D: 2 children still running). I emulated the launch structure on the CPU (`torch.multiprocessing.spawn(daemon=False)` with 2 ranks and the same 2 workers on rank 0; a helper script, not repo code):
   - **Every rank raises** (the non-finite-gradient case): the launcher returned after 2.6 s, but one rank-0 worker survived as an orphan (parent PID 1). It holds the run's TensorBoard event file open but no GPU memory (it never touches CUDA).
   - **Only rank 0 raises** (e.g. a failed checkpoint write; only rank 0 saves): rank 0 hung at exit, joining its workers, and the launcher did not return within 60 s. On the GPU the other ranks should then time out in their next NCCL collective, which ends the launcher; I could not test that here.

   For the launcher: start each run in its own session, `setsid python scripts/train.py …`. After the run ends, run `pkill -s <session id>` to remove anything left. If you prefer a code fix: `daemon=True` on the two `mp.Process` calls (`:162-165`, `:170-173`) lets them die with rank 0. The normal end is unaffected, because rank 0 sends `None` and joins them first. That would be a new F12; say if you want it.
2. **The repo's own MERU and HyCoCLIP configs** (`configs/train_meru_vit_l.py`, `configs/train_hycoclip_vit_l.py`) define their own `train` dict without `amp_dtype`. `scripts/train.py:221,249` now needs it, so those configs fail unless the command adds `train.amp_dtype=bfloat16` (the overrides are an `OmegaConf.merge`, which can add keys). The in-repo CLIP config imports `train` from the PHyCLIP config and has the key. The grid trains none of them from this repo.
3. **F11 skipped:** the 64 `.item()` syncs per step stay. The smoke-run step time against hycoclip's HyCoCLIP shows what they cost.
4. **The pass-1 GPU checks ran on the training GPU** (H100, cc 9.0). The pre-flight is still required because the checklist asks for it on the patched code; since the checker runs no patched file, its result should repeat pass 1.
5. **Shard path across repos.** These commands use the checklist path `/local00/bioinf/fallmann/grit-processed-031226/`. `hycoclip/CONFORMANCE.md` still writes `/restricteddata/hypeme/grit/grit-processed-031226/` in 9 places; all baselines must read the same copy (1.1).
