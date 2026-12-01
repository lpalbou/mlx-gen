import argparse
import gc
import hashlib
import json
import math
import re
import time
from collections.abc import Callable
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten
from safetensors import safe_open

from mflux.cli.defaults import defaults as ui_defaults
from mflux.models.common.config.inference_defaults import default_inference_steps
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.resolution.path_resolution import PathResolution
from mflux.models.common.tokenizer import TokenizerLoader
from mflux.models.common.weights.loading.weight_loader import WeightLoader
from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
from mflux.models.flux3.flux3_initializer import Flux3Initializer
from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator
from mflux.models.flux3.model.flux3_text_encoder.prompt_encoder import Flux3PromptEncoder
from mflux.models.flux3.model.flux3_transformer.flux3_transformer import Flux3Transformer
from mflux.models.flux3.variants.flux3_klein import Flux3Klein
from mflux.models.flux3.weights.flux3_weight_definition import Flux3WeightDefinition

# Measures FLUX.3 Image Klein quantization variants against the bfloat16 source. Every subcommand writes under
# --out, prints one JSON line per result and keeps a report JSON. Each result carries `computed_from` (everything
# that determines it) and its `signature`; a result is reused only when its signature equals the one the request
# would produce, otherwise it is measured again and replaced. `stamp <stage>` signs results of earlier versions of
# this tool, which carry no signature or one without the module widths, once every check against the request passes.
COMPONENTS = ("transformer", "text_encoder", "vae")
REPORT_ROWS = ("floor", "replay")


class Variant:
    # `bf16` (or `stored`: run what --model holds, as loaded), `qN` (every family at N), `qN:family=W,...`
    # (families of Flux3WeightDefinition.FAMILIES, `te=W` for the whole text encoder, `edgeN=W` for the first and
    # last N single-stream blocks), or `policy:N` (the shipped policy for -q N, WIDE_AT_4 included). Widths go
    # through Flux3WeightDefinition.module_bits, the code the shipped policy runs: a kept family stays unquantized
    # unless the variant names it (`q8:vae=8`).
    def __init__(self, name: str, spec: str, bits: int | None, widths: dict[str, int]):
        self.name, self.spec, self.bits, self.widths = name, spec, bits, widths

    @staticmethod
    def parse(spec: str, name: str | None = None) -> "Variant":
        if spec in ("bf16", "stored"):
            return Variant(name or spec, spec, None, {})
        if spec.startswith("policy:"):
            bits = int(spec.partition(":")[2])
            return Variant(name or f"policy{bits}", spec, bits, dict(Flux3WeightDefinition.widths(bits)))
        base, _, listed = spec.partition(":")
        choices = sorted(ui_defaults.QUANTIZE_CHOICES)
        if not re.fullmatch(r"q\d", base) or int(base[1:]) not in choices:
            raise ValueError(
                f"{spec!r}: a variant starts with bf16, stored, policy:N or qN (N in {', '.join(map(str, choices))})"
            )
        widths = {}
        for entry in filter(None, listed.split(",")):
            key, _, value = entry.partition("=")
            if not value.isdigit():
                raise ValueError(f"{spec!r}: {entry!r} is not family=width")
            widths[key] = int(value)
        Flux3WeightDefinition.validate_widths(widths)
        default_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", spec.replace("=", ""))
        return Variant(name or default_name, spec, int(base[1:]), widths)

    @staticmethod
    def read(items: list[str]) -> list["Variant"]:
        # Each item is a variants file (one `[name] spec` per line, # comments) or a spec.
        variants = []
        for item in items:
            lines = Path(item).read_text().splitlines() if Path(item).is_file() else [item]
            for line in lines:
                fields = line.split("#")[0].split()
                if len(fields) > 2:
                    raise ValueError(f"{line!r}: a variant line is `[name] spec`")
                if fields:
                    variants.append(Variant.parse(fields[-1], fields[0] if len(fields) == 2 else None))
        names = [variant.name for variant in variants]
        if len(set(names)) != len(names):
            raise ValueError(f"Variant names must be unique: {names}")
        if set(names) & set(REPORT_ROWS):
            raise ValueError(f"{', '.join(REPORT_ROWS)} name report rows, not variants")
        return variants

    def quantize(self, module: nn.Module) -> None:
        if self.bits is not None:
            predicate = Flux3WeightDefinition.predicate_for_widths(self.bits, self.widths)
            nn.quantize(module, bits=self.bits, class_predicate=predicate)

    def describe(self) -> dict:
        return {"variant": self.name, "spec": self.spec, "bits": self.bits, "widths": self.widths}

    def signed(self, modules: dict[str, nn.Module]) -> dict:
        # What the family names resolve to joins the signature: a changed family definition measures again.
        if self.bits is None:
            return {}
        return {"module_widths": Signature.of(self.module_widths(modules))}

    def module_widths(self, modules: dict[str, nn.Module], every_family: bool = False) -> dict[str, int | None]:
        # The width of each quantizable module, None where it keeps its precision. `every_family` resolves the
        # variant as a result this version did not sign was measured: every family the variant does not name at
        # its width, kept families included.
        if self.bits is None:
            return {}
        kept = {family: self.bits for family in Flux3WeightDefinition.KEPT_FAMILIES} if every_family else {}
        widths = {**kept, **self.widths}
        return {
            f"{name}.{path}": Flux3WeightDefinition.module_bits(path, self.bits, widths)
            for name, module in modules.items()
            for path, child in module.named_modules()
            if hasattr(child, "to_quantized")
        }

    def checks(self, stored: dict, modules: dict[str, nn.Module]) -> dict[str, tuple]:
        checks = {key: (stored.get(key), value) for key, value in self.describe().items() if key != "variant"}
        return {**checks, **self.measured_widths_check(modules)}

    def measured_widths_check(self, modules: dict[str, nn.Module]) -> dict[str, tuple]:
        if self.bits is None:
            return {}
        same = self.module_widths(modules, every_family=True) == self.module_widths(modules)
        return {"module widths unchanged since measured": (same, True)}


class Signature:
    @staticmethod
    def of(computed_from: dict) -> str:
        return hashlib.sha256(json.dumps(computed_from, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def text(value: str) -> str:
        return hashlib.sha256(value.encode()).hexdigest()

    @staticmethod
    def file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 24), b""):
                digest.update(block)
        return digest.hexdigest()

    @staticmethod
    def files(paths: list[str] | None) -> list[dict]:
        return [{"path": str(path), "sha256": Signature.file(Path(path))} for path in paths or []]


class Results:
    # Decides per result whether it is done. In a stamp run an unsigned result that passes every check is signed
    # with the request's signature, all or nothing: one refused result leaves every file as it was.
    def __init__(self, stage: str, stamping: bool):
        self.stage, self.stamping = stage, stamping
        self.stamps, self.refused, self.missing = [], [], []

    @staticmethod
    def sign(computed_from: dict) -> dict:
        return {"computed_from": computed_from, "signature": Signature.of(computed_from)}

    def done(
        self,
        label: dict,
        stored: dict | None,
        signature: str | None,
        computed_from: dict,
        checks: dict[str, tuple],
        save: Callable[[dict], None],
        previous: dict | None = None,
    ) -> bool:
        # `previous` is what the previous signature format signed, without the module widths: a stamp run signs a
        # result that carries it as one that carries no signature.
        signed = Results.sign(computed_from)
        if stored and signature == signed["signature"]:
            Probe.emit({"stage": self.stage, **label, "skipped": True})
            return True
        if not self.stamping:
            return False
        name = ", ".join(f"{key} {value}" for key, value in label.items())
        if not stored:
            self.missing.append(name)
        elif signature is not None and signature != Signature.of(computed_from if previous is None else previous):
            self.refused.append(f"{name}: signed for another request")
        else:
            problems = [
                f"{key} is {found!r}, the request gives {wanted!r}"
                for key, (found, wanted) in checks.items()
                if found != wanted
            ]
            if problems:
                self.refused.append(f"{name}: {'; '.join(problems)}")
            else:
                self.stamps.append((label, save, signed))
        return True

    def finish(self) -> None:
        if not self.stamping:
            return
        if self.refused:
            raise SystemExit(f"Nothing stamped for the {self.stage} stage:\n  " + "\n  ".join(self.refused))
        for label, save, signed in self.stamps:
            save(signed)
            Probe.emit({"stage": self.stage, **label, "stamped": True})
        Probe.emit({"stage": self.stage, "stamped": len(self.stamps), "missing": self.missing})


class OneComponent:
    # A weight definition reduced to one component, so a stage loads only the weights it measures.
    def __init__(self, name: str):
        self.component = next(c for c in Flux3WeightDefinition.get_components() if c.name == name)

    def get_components(self):
        return [self.component]

    def get_download_patterns(self) -> list[str]:
        prefix = f"{self.component.hf_subdir}/"
        return [pattern for pattern in Flux3WeightDefinition.get_download_patterns() if pattern.startswith(prefix)]


class Source:
    def __init__(self, model: str, base_model: str | None):
        self.model, self.base_model = model, base_model
        self.config = ModelConfig.from_name(model, base_model=base_model)
        Flux3Initializer.require_flux3_config(self.config)
        self.root = PathResolution.resolve(path=model, patterns=Flux3WeightDefinition.get_download_patterns())
        self.bits = Source.stored_bits(self.root)
        self.identity = self.identify()
        self.built: dict[str, nn.Module] = {}

    def require_bfloat16(self, stage: str) -> None:
        if self.bits is not None:
            raise SystemExit(
                f"{self.model} holds {self.bits}-bit weights; the {stage} stage measures against the bfloat16 source."
            )

    def require_variants(self, variants: list[Variant]) -> None:
        refused = [variant.name for variant in variants if variant.spec != "stored"]
        if self.bits is not None and refused:
            raise SystemExit(
                f"{self.model} holds {self.bits}-bit weights; only the variant `stored` runs it as it is "
                f"(refused: {', '.join(refused)})."
            )

    def identify(self) -> dict:
        # A Hugging Face snapshot links each file to a blob named by its hash; a local file is known by its size
        # and modification time.
        files = sorted(
            {path for pattern in Flux3WeightDefinition.get_download_patterns() for path in self.root.glob(pattern)}
        )
        listing = [
            [str(path.relative_to(self.root)), path.stat().st_size]
            + [path.resolve().name if path.is_symlink() else path.stat().st_mtime_ns]
            for path in files
        ]
        return {
            "model": self.model,
            "base_model": self.base_model,
            "checkpoint": self.config.model_name,
            "root": str(self.root),
            "revision": self.root.name if self.root.parent.name == "snapshots" else None,
            "bits": self.bits,
            "files_sha256": Signature.of({"files": listing}),
        }

    def build(self, name: str) -> nn.Module:
        if name == "transformer":
            return Flux3Transformer(**self.config.transformer_overrides)
        if name == "text_encoder":
            return Qwen3TextEncoder(**self.config.text_encoder_overrides)
        return Flux2VAE()

    def modules(self, names: tuple[str, ...]) -> dict[str, nn.Module]:
        # Built lazily, for their module paths: no parameter is ever evaluated.
        for name in names:
            self.built.setdefault(name, self.build(name))
        return {name: self.built[name] for name in names}

    def component(self, name: str, variant: Variant) -> tuple[nn.Module, int, float]:
        self.require_bfloat16(name)
        started = time.perf_counter()
        module = self.build(name)
        weights = WeightLoader.load(weight_definition=OneComponent(name), model_path=str(self.root))
        tree = weights.components[name]
        expected = {key for key, _ in tree_flatten(module.parameters())}
        expected -= Flux3Initializer.COMPUTED_PARAMETERS.get(name, frozenset())
        loaded = {key for key, _ in tree_flatten(tree)}
        if expected - loaded or loaded - expected:
            raise SystemExit(
                f"{name} weights at {self.root} do not match the model: missing {sorted(expected - loaded)[:5]}, "
                f"unexpected {sorted(loaded - expected)[:5]}"
            )
        module.update(tree, strict=False)
        del weights, tree
        variant.quantize(module)
        mx.eval(module.parameters())
        return module, Probe.nbytes(module), round(time.perf_counter() - started, 1)

    def pipeline(self, variant: Variant) -> Flux3Klein:
        self.require_variants([variant])
        model = Flux3Klein(model_config=self.config, model_path=self.model)
        for name in COMPONENTS:
            variant.quantize(getattr(model, name))
            mx.eval(getattr(model, name).parameters())
        if variant.bits is not None:
            model.bits = variant.bits
        return model

    @staticmethod
    def stored_bits(root: Path) -> int | None:
        for component in Flux3WeightDefinition.get_components():
            shards = sorted(
                p for p in (root / component.hf_subdir).glob("*.safetensors") if not p.name.startswith("._")
            )
            for shard in shards[:1]:
                with safe_open(str(shard), framework="numpy") as handle:
                    level = (handle.metadata() or {}).get("quantization_level")
                if level not in (None, "None", "null", ""):
                    return int(level)
        return None


class TransformerRecorder(nn.Module):
    # Stands in for the transformer during a capture run and stores the inputs and velocity of chosen calls.
    def __init__(self, transformer: Flux3Transformer):
        super().__init__()
        self.inner = transformer
        self.flow_map = transformer.flow_map
        self.run = None

    def __call__(self, **inputs):
        velocity = self.inner(**inputs)
        self.run.record(inputs, velocity)
        return velocity


class CaptureRun:
    def __init__(self, folder: Path, scene: str, steps: set[int], calls_per_step: int, prompts: tuple[str, str]):
        self.folder, self.scene, self.steps = folder, scene, steps
        self.calls_per_step, self.prompts = calls_per_step, prompts
        self.calls = 0
        self.records = []

    def record(self, inputs: dict, velocity: mx.array) -> None:
        step, call = divmod(self.calls, self.calls_per_step)
        self.calls += 1
        if step not in self.steps:
            return
        kind = ("cond", "uncond")[call]
        name = f"{self.scene}.step{step + 1:02d}.{kind}.npz"
        arrays = {key: value for key, value in inputs.items() if value is not None}
        arrays["velocity"] = velocity
        Probe.save_arrays(self.folder / name, arrays)
        self.records.append({"file": name, "step": step + 1, "kind": kind, "prompt": self.prompts[call]})


class LatentsRecorder:
    def __init__(self):
        self.latents, self.config = None, None

    def call_after_loop(self, seed, prompt, latents, config) -> None:
        self.latents, self.config = latents, config


class Probe:
    FLOOR_NOISE = 1e-3
    # Replaying a captured call through the bfloat16 transformer must give back the captured velocity: a tenth of
    # the floor's prompt noise is the most a capture may differ by and still be read against this model.
    REPLAY_TOLERANCE = 1e-4

    @staticmethod
    def capture(args) -> None:
        source = Source(args.model, args.base_model)
        source.require_bfloat16("capture")
        folder = Path(args.out) / "captures"
        results = Results("capture", args.stamp)
        model, recorder, latents = None, None, LatentsRecorder()
        for scene in json.loads(Path(args.scenes).read_text()):
            prompt = Path(scene["prompt_file"]).read_text().strip()
            steps = scene.get("steps", args.steps) or default_inference_steps(source.config, fallback=4)
            guidance = scene.get("guidance", args.guidance)
            uses_cfg = Flux3Klein.uses_cfg(source.config, Flux3Klein.resolve_guidance(source.config, guidance))
            kinds = ("cond", "uncond")[: 2 if uses_cfg else 1]
            wanted = sorted({steps if s == "last" else int(s) for s in str(args.capture_steps).split(",")})
            wanted = [step for step in wanted if 1 <= step <= steps]
            computed_from = {
                "stage": "capture",
                "source": source.identity,
                "scene": scene["id"],
                "prompt_sha256": Signature.text(prompt),
                "images": Signature.files(scene.get("images")),
                "seed": scene["seed"],
                "width": scene["width"],
                "height": scene["height"],
                "steps": steps,
                "guidance": guidance,
                "capture_steps": wanted,
            }
            meta_path = folder / f"{scene['id']}.json"
            stored = Probe.read_json(meta_path)
            records = stored.get("captures", [])
            files = [record["file"] for record in records] + [f"{scene['id']}.latents.npz", f"{scene['id']}.png"]
            checks = {
                "model": (stored.get("model"), args.model),
                "prompt": (stored.get("prompt"), prompt),
                "images": (stored.get("images") or None, scene.get("images") or None),
                **{key: (stored.get(key), scene[key]) for key in ("seed", "width", "height")},
                "steps": (stored.get("steps"), steps),
                "guidance": (stored.get("guidance"), guidance),
                "captured calls": (
                    sorted([record["step"], record["kind"]] for record in records),
                    sorted([step, kind] for step in wanted for kind in kinds),
                ),
                "files present": (all((folder / name).exists() for name in files), True),
            }
            save = Probe.saver(meta_path, stored)
            if results.done({"scene": scene["id"]}, stored, stored.get("signature"), computed_from, checks, save):
                continue
            folder.mkdir(parents=True, exist_ok=True)
            if model is None:
                model = Flux3Klein(model_config=source.config, model_path=args.model)
                recorder = TransformerRecorder(model.transformer)
                model.transformer = recorder
                model.callbacks.register(latents)
            recorder.run = CaptureRun(folder, scene["id"], {s - 1 for s in wanted}, len(kinds), (prompt, ""))
            started = time.perf_counter()
            image = model.generate_image(
                seed=scene["seed"],
                prompt=prompt,
                num_inference_steps=steps,
                width=scene["width"],
                height=scene["height"],
                guidance=guidance,
                image_paths=scene.get("images") or None,
            )
            image.image.save(folder / f"{scene['id']}.png")
            Probe.save_arrays(folder / f"{scene['id']}.latents.npz", {"latents": latents.latents})
            meta = {
                **scene,
                "prompt": prompt,
                "model": args.model,
                "steps": steps,
                "guidance": guidance,
                "canvas": [latents.config.height, latents.config.width],
                "wall_seconds": round(time.perf_counter() - started, 1),
                "captures": recorder.run.records,
                **Results.sign(computed_from),
            }
            Probe.write_json(meta_path, meta)
            Probe.emit({"stage": "capture", "scene": scene["id"], "captures": len(recorder.run.records)})
        results.finish()

    @staticmethod
    def transformer(args) -> None:
        source = Source(args.model, args.base_model)
        source.require_bfloat16("transformer")
        captures = Probe.captures(Path(args.captures or Path(args.out) / "captures"))
        capture_set = Probe.capture_set(captures)
        report_path = Path(args.out) / "transformer_report.json"
        report = Probe.read_json(report_path)
        names = sorted(capture["file"] for _, capture in captures)
        # Results of the previous tool carry the replay check in the floor row.
        floor = report.get("floor", {})
        replayed = floor.get("bf16_replay_max")
        replay_check = (
            replayed is not None and replayed <= Probe.REPLAY_TOLERANCE and sorted(floor.get("captures", {})) == names,
            True,
        )
        base = {"stage": "transformer", "source": source.identity, "captures": capture_set}
        jobs = [] if args.no_floor else [("floor", None, {**base, "floor_noise": Probe.FLOOR_NOISE})]
        jobs += [
            (variant.name, variant, {**base, "variant": variant.describe()}) for variant in Variant.read(args.variants)
        ]
        results = Results("transformer", args.stamp)
        modules = source.modules(("transformer",))
        pending = []
        for name, variant, previous in jobs:
            computed_from = {**previous, **variant.signed(modules)} if variant else previous
            stored = report.get(name, {})
            checks = {"captures": (sorted(stored.get("captures", {})), names), "bfloat16 replay": replay_check}
            if variant:
                checks.update(variant.checks(stored, modules))
            else:
                checks["noise"] = (stored.get("noise"), Probe.FLOOR_NOISE)
            save = Probe.updater(stored)
            label = {"variant": name}
            if not results.done(label, stored, stored.get("signature"), computed_from, checks, save, previous):
                pending.append((name, variant, computed_from))
        results.finish()
        if args.stamp and results.stamps:
            Probe.write_json(report_path, report)
        if args.stamp or not pending:
            return

        model, size, load_seconds = source.component("transformer", Variant.parse("bf16"))
        report["replay"] = {**Probe.replay(model, captures), "computed_from": base}
        Probe.write_json(report_path, report)
        Probe.gate(report["replay"])
        for name, variant, computed_from in pending:
            if variant is None:
                rows = {}
                for index, (folder, capture) in enumerate(captures):
                    inputs = Probe.load_arrays(folder / capture["file"])
                    reference = inputs.pop("velocity")
                    inputs["encoder_hidden_states"] = Probe.perturb(inputs["encoder_hidden_states"], index)
                    rows[capture["file"]] = Probe.relative_rms(model(**inputs), reference)
                described = {"variant": "floor", "noise": Probe.FLOOR_NOISE}
                Probe.record(report, report_path, name, rows, size, load_seconds, described, computed_from)
        del model
        Probe.free()
        for name, variant, computed_from in pending:
            if variant is None:
                continue
            model, size, load_seconds = source.component("transformer", variant)
            rows = {}
            for folder, capture in captures:
                inputs = Probe.load_arrays(folder / capture["file"])
                reference = inputs.pop("velocity")
                rows[capture["file"]] = Probe.relative_rms(model(**inputs), reference)
            Probe.record(report, report_path, name, rows, size, load_seconds, variant.describe(), computed_from)
            del model
            Probe.free()

    @staticmethod
    def text_encoder(args) -> None:
        source = Source(args.model, args.base_model)
        source.require_bfloat16("text-encoder")
        out = Path(args.out) / "text_encoder"
        prompts = {path.stem: path.read_text().strip() for path in sorted(Path(args.prompts).glob("*.txt"))}
        captures = Probe.captures(Path(args.captures or Path(args.out) / "captures")) if args.velocity else []
        for _, capture in captures:
            prompts[Probe.capture_key(capture)] = capture["prompt"]
        if not prompts:
            raise SystemExit(f"No *.txt prompt file in {args.prompts}")
        variants = [Variant.parse("bf16")] + [v for v in Variant.read(args.variants) if v.name != "bf16"]
        hashes = {key: Signature.text(prompt) for key, prompt in prompts.items()}
        report_path = Path(args.out) / "text_encoder_report.json"
        report = Probe.read_json(report_path)
        results = Results("text-encoder", args.stamp)
        modules = source.modules(("text_encoder",))
        embedded, previous_embedded, pending = {}, {}, []
        for variant in variants:
            folder = out / variant.name
            previous = {"stage": "text-encoder", "source": source.identity, "variant": variant.describe()}
            previous["prompts"] = hashes
            computed_from = {**previous, **variant.signed(modules)}
            embedded[variant.name] = Signature.of(computed_from)
            previous_embedded[variant.name] = Signature.of(previous)
            stored = Probe.read_json(folder / "size.json")
            checks = variant.checks(stored, modules)
            checks["embeddings present"] = (all((folder / f"{key}.npz").exists() for key in prompts), True)
            save = Probe.saver(folder / "size.json", stored)
            label = {"variant": variant.name, "result": "embeddings"}
            if not results.done(label, stored, stored.get("signature"), computed_from, checks, save, previous):
                pending.append((variant, computed_from))
        velocity_pending = []
        if captures:
            capture_set = Probe.capture_set(captures)
            names = sorted(capture["file"] for _, capture in captures)
            for variant in variants:
                entry = report.setdefault(variant.name, {})
                previous = {"stage": "text-encoder velocity", "source": source.identity}
                previous.update(embeddings=previous_embedded[variant.name], captures=capture_set)
                computed_from = {**previous, "embeddings": embedded[variant.name]}
                stored = {key: entry[key] for key in ("velocity", "velocity_signature") if key in entry}
                checks = {"velocity captures": (sorted(stored.get("velocity", {})), names)}
                save = Probe.velocity_saver(entry)
                label = {"variant": variant.name, "result": "velocity"}
                signature = stored.get("velocity_signature")
                if not results.done(label, stored, signature, computed_from, checks, save, previous):
                    velocity_pending.append((variant, computed_from))
        results.finish()

        tokenizer = None
        for variant, computed_from in pending:
            tokenizer = tokenizer or TokenizerLoader.load_all(Flux3WeightDefinition.get_tokenizers(), str(source.root))
            encoder, size, load_seconds = source.component("text_encoder", variant)
            folder = out / variant.name
            folder.mkdir(parents=True, exist_ok=True)
            for key, prompt in prompts.items():
                embeds, _ = Flux3PromptEncoder.encode_prompt(
                    prompt=prompt,
                    tokenizer=tokenizer[Flux3WeightDefinition.TOKENIZER_NAME],
                    text_encoder=encoder,
                    max_sequence_length=source.config.max_sequence_length,
                )
                Probe.save_arrays(folder / f"{key}.npz", {"embeds": embeds})
            described = {"bytes": size, "load_seconds": load_seconds, **variant.describe()}
            Probe.write_json(folder / "size.json", {**described, **Results.sign(computed_from)})
            del encoder
            Probe.free()

        signed = [
            v for v in variants if Probe.read_json(out / v.name / "size.json").get("signature") == embedded[v.name]
        ]
        # Token errors are read against the bfloat16 embeddings, the first variant.
        for variant in signed if variants[0] in signed else []:
            folder = out / variant.name
            rows = {}
            for key in prompts:
                if key.startswith("capture-"):
                    continue
                value = Probe.load_arrays(folder / f"{key}.npz")["embeds"]
                reference = Probe.load_arrays(out / "bf16" / f"{key}.npz")["embeds"]
                rows[key] = Probe.token_errors(value, reference)
            entry = report.setdefault(variant.name, {})
            size = Probe.read_json(folder / "size.json")
            entry.update({key: value for key, value in size.items() if key not in ("computed_from", "signature")})
            entry["prompts"] = rows
            for metric in ("p50", "p90", "p99", "max"):
                entry[f"token_relative_{metric}_mean"] = Probe.mean(
                    [row[f"relative_{metric}"] for row in rows.values()]
                )
            entry["token_cosine_min"] = min(row["cosine_min"] for row in rows.values()) if rows else None
            entry.update(Results.sign({"embeddings": embedded[variant.name], "reference": embedded["bf16"]}))
        Probe.write_json(report_path, report)

        if velocity_pending:
            model, _, _ = source.component("transformer", Variant.parse("bf16"))
            Probe.gate(Probe.replay(model, captures))
            for variant, computed_from in velocity_pending:
                rows = {}
                for folder, capture in captures:
                    inputs = Probe.load_arrays(folder / capture["file"])
                    reference = inputs.pop("velocity")
                    embeds = Probe.load_arrays(out / variant.name / f"{Probe.capture_key(capture)}.npz")["embeds"]
                    inputs["encoder_hidden_states"] = embeds
                    rows[capture["file"]] = Probe.relative_rms(model(**inputs), reference)
                entry = report[variant.name]
                entry["velocity"] = rows
                entry["velocity_relative_rms_mean"] = Probe.mean(list(rows.values()))
                Probe.velocity_saver(entry)(Results.sign(computed_from))
                Probe.write_json(report_path, report)
            del model
            Probe.free()
        if not args.stamp:
            for variant in variants:
                hidden = ("prompts", "velocity", "computed_from", "velocity_computed_from")
                Probe.emit(
                    {"stage": "text-encoder", **{k: v for k, v in report[variant.name].items() if k not in hidden}}
                )

    @staticmethod
    def vae(args) -> None:
        source = Source(args.model, args.base_model)
        source.require_bfloat16("vae")
        captures_dir = Path(args.captures or Path(args.out) / "captures")
        scenes = Probe.scenes(captures_dir)
        ids = sorted(scene["id"] for scene in scenes)
        latents = {
            scene["id"]: {
                "latents_sha256": Signature.file(captures_dir / f"{scene['id']}.latents.npz"),
                "canvas": scene["canvas"],
            }
            for scene in scenes
        }
        out = Path(args.out) / "vae"
        report_path = Path(args.out) / "vae_report.json"
        report = Probe.read_json(report_path)
        variants = [Variant.parse("bf16")] + [v for v in Variant.read(args.variants) if v.name != "bf16"]
        results = Results("vae", args.stamp)
        modules = source.modules(("vae",))
        reference, previous_reference, pending = None, None, []
        for variant in variants:
            previous = {"stage": "vae", "source": source.identity, "variant": variant.describe(), "latents": latents}
            computed_from = {**previous, **variant.signed(modules)}
            if reference is None:
                reference, previous_reference = Signature.of(computed_from), Signature.of(previous)
            else:
                computed_from["reference"], previous["reference"] = reference, previous_reference
            stored = report.get(variant.name, {})
            checks = {"scenes": (sorted(stored.get("scenes", {})), ids), **variant.checks(stored, modules)}
            decodes = [out / name / f"{scene_id}.npy" for name in {"bf16", variant.name} for scene_id in ids]
            checks["decodes present"] = (all(path.exists() for path in decodes), True)
            save = Probe.updater(stored)
            label = {"variant": variant.name}
            if not results.done(label, stored, stored.get("signature"), computed_from, checks, save, previous):
                pending.append((variant, computed_from))
        results.finish()
        if args.stamp and results.stamps:
            Probe.write_json(report_path, report)
        if args.stamp:
            return
        for variant, computed_from in pending:
            vae, size, load_seconds = source.component("vae", variant)
            rows = {}
            for scene in scenes:
                path = out / variant.name / f"{scene['id']}.npy"
                path.parent.mkdir(parents=True, exist_ok=True)
                tokens = Probe.load_arrays(captures_dir / f"{scene['id']}.latents.npz")["latents"]
                h, w = Flux3LatentCreator.latent_shape(*scene["canvas"])
                np.save(path, Probe.pixels(Flux3LatentCreator.decode_tokens(vae, tokens, h, w)))
                rows[scene["id"]] = Probe.psnr(np.load(path), np.load(out / "bf16" / f"{scene['id']}.npy"))
            report[variant.name] = {
                **variant.describe(),
                "bytes": size,
                "load_seconds": load_seconds,
                "scenes": rows,
                "psnr_db_min": min((row["psnr_db"] for row in rows.values()), default=None, key=Probe.psnr_key),
                "mse_mean": Probe.mean([row["mse"] for row in rows.values()]),
                **Results.sign(computed_from),
            }
            Probe.write_json(report_path, report)
            Probe.emit({"stage": "vae", **Probe.headline(report[variant.name], "scenes")})
            del vae
            Probe.free()

    @staticmethod
    def e2e(args) -> None:
        source = Source(args.model, args.base_model)
        variants = Variant.read(args.variants)
        source.require_variants(variants)
        prompts = {Path(path).stem: Path(path).read_text().strip() for path in args.prompts}
        images = Signature.files(args.images)
        steps = args.steps or default_inference_steps(source.config, fallback=4)
        results = Results("e2e", args.stamp)
        modules = source.modules(COMPONENTS)
        for variant in variants:
            folder = Path(args.out) / variant.name
            signed = variant.signed(modules)
            jobs = []
            for key in prompts:
                for seed in args.seeds:
                    previous = {"stage": "e2e", "source": source.identity, "variant": variant.describe()}
                    previous.update(prompt_sha256=Signature.text(prompts[key]), seed=seed, images=images)
                    previous.update(width=args.width, height=args.height, steps=args.steps, guidance=args.guidance)
                    computed_from = {**previous, **signed}
                    stored = Probe.read_json(folder / f"{key}.s{seed}.json")
                    checks = {
                        "spec": (stored.get("spec"), variant.spec),
                        "widths": (stored.get("widths"), variant.widths),
                        "prompt": (stored.get("prompt"), prompts[key]),
                        "seed": (stored.get("seed"), seed),
                        "steps": (stored.get("steps"), steps),
                        "guidance": (stored.get("guidance"), args.guidance),
                        "images": (stored.get("images"), args.images or []),
                        "model": (stored.get("model"), args.model),
                        "base_model": (stored.get("base_model"), args.base_model),
                        "image present": ((folder / f"{key}.s{seed}.png").exists(), True),
                        **variant.measured_widths_check(modules),
                    }
                    for side in ("width", "height"):
                        if getattr(args, side) is not None:
                            checks[side] = (stored.get(side), getattr(args, side))
                    save = Probe.saver(folder / f"{key}.s{seed}.json", stored)
                    label = {"variant": variant.name, "image": f"{key}.s{seed}.png"}
                    if not results.done(label, stored, stored.get("signature"), computed_from, checks, save, previous):
                        jobs.append((key, seed, computed_from))
            if not jobs:
                continue
            folder.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            model = source.pipeline(variant)
            load_seconds = round(time.perf_counter() - started, 1)
            sizes = {name: Probe.nbytes(getattr(model, name)) for name in COMPONENTS}
            for key, seed, computed_from in jobs:
                mx.reset_peak_memory()
                started = time.perf_counter()
                image = model.generate_image(
                    seed=seed,
                    prompt=prompts[key],
                    num_inference_steps=args.steps,
                    width=args.width,
                    height=args.height,
                    guidance=args.guidance,
                    image_paths=args.images or None,
                )
                wall = round(time.perf_counter() - started, 2)
                image.image.save(folder / f"{key}.s{seed}.png")
                record = {
                    **variant.describe(),
                    "bits": model.bits,
                    "prompt_id": key,
                    "prompt": prompts[key],
                    "seed": seed,
                    "width": image.width,
                    "height": image.height,
                    "steps": image.steps,
                    "guidance": args.guidance,
                    "images": args.images or [],
                    "model": args.model,
                    "base_model": args.base_model,
                    "wall_seconds": wall,
                    "load_seconds": load_seconds,
                    "peak_memory_bytes_mlx": mx.get_peak_memory(),
                    "memory_method": "mx.get_peak_memory after mx.reset_peak_memory, per image",
                    "component_bytes": sizes,
                    **Results.sign(computed_from),
                }
                Probe.write_json(folder / f"{key}.s{seed}.json", record)
                Probe.emit(
                    {"stage": "e2e", "variant": variant.name, "image": f"{key}.s{seed}.png", "wall_seconds": wall}
                )
            del model
            Probe.free()
        results.finish()

    @staticmethod
    def report(args) -> None:
        out = Path(args.out)
        stages = {
            "transformer": ("transformer_report.json", "mean_relative_rms"),
            "text-encoder": ("text_encoder_report.json", "velocity_relative_rms_mean"),
            "vae": ("vae_report.json", "mse_mean"),
        }
        floor = Probe.read_json(out / "transformer_report.json").get("floor", {})
        if "signature" not in floor:
            floor = {}
        rows, unsigned = [], []
        for stage, (file_name, metric) in stages.items():
            report = Probe.read_json(out / file_name)
            if stage == "text-encoder" and not any(metric in entry for entry in report.values()):
                metric = "token_relative_p90_mean"
            # The velocity of a text-encoder row carries its own signature; everything else the entry's.
            key = "velocity_" if metric == "velocity_relative_rms_mean" else ""
            signed = {name: entry for name, entry in report.items() if f"{key}signature" in entry}
            unsigned += [f"{stage} {name}" for name in report if name not in signed and name not in REPORT_ROWS]
            baseline = signed.get(args.baseline)
            stage_rows = []
            for name, entry in signed.items():
                if name in REPORT_ROWS or entry.get(metric) is None:
                    continue
                computed_from = entry[f"{key}computed_from"]
                row = {"stage": stage, "variant": name, "spec": entry.get("spec"), "metric": metric}
                row["error"] = entry[metric]
                row["bytes"] = entry.get("bytes")
                # A ratio to the floor holds only for errors read on the floor's captures.
                same_captures = floor and computed_from.get("captures") == floor["computed_from"]["captures"]
                row["floor_units"] = round(row["error"] / floor["mean_relative_rms"], 2) if same_captures else None
                row["gb_saved"] = row["error_per_gb_saved"] = None
                if baseline and baseline.get(metric) is not None and row["bytes"] is not None:
                    saved = (baseline["bytes"] - row["bytes"]) / 1e9
                    row["gb_saved"] = round(saved, 4)
                    if saved > 0:
                        row["error_per_gb_saved"] = round((row["error"] - baseline[metric]) / saved, 7)
                row["signature"] = entry[f"{key}signature"]
                stage_rows.append(row)
            stage_rows.sort(key=lambda r: (r["error_per_gb_saved"] is None, r["error_per_gb_saved"] or 0, r["error"]))
            rows += stage_rows
        merged = {
            "baseline": args.baseline,
            "floor_mean_relative_rms": floor.get("mean_relative_rms"),
            "floor_signature": floor.get("signature"),
            "rows": rows,
            "left_out_unsigned": unsigned,
        }
        Probe.write_json(out / "report.json", merged)
        for row in rows:
            Probe.emit(row)
        if unsigned:
            Probe.emit({"left_out_unsigned": unsigned})

    @staticmethod
    def scenes(folder: Path) -> list[dict]:
        scenes = [json.loads(path.read_text()) for path in sorted(folder.glob("*.json"))]
        if not scenes:
            raise SystemExit(f"No capture in {folder}: run the capture stage first")
        unsigned = [scene.get("id", "?") for scene in scenes if "signature" not in scene]
        if unsigned:
            raise SystemExit(
                f"The captures of {', '.join(unsigned)} in {folder} carry no signature: run or stamp the capture stage"
            )
        return scenes

    @staticmethod
    def captures(folder: Path) -> list[tuple[Path, dict]]:
        result = [(folder, capture) for scene in Probe.scenes(folder) for capture in scene["captures"]]
        if not result:
            raise SystemExit(f"No capture in {folder}: run the capture stage first")
        return result

    @staticmethod
    def capture_set(captures: list[tuple[Path, dict]]) -> dict:
        files = {capture["file"]: Signature.file(folder / capture["file"]) for folder, capture in captures}
        return {"files": len(files), "sha256": Signature.of(files)}

    @staticmethod
    def capture_key(capture: dict) -> str:
        return f"capture-{capture['file'].removesuffix('.npz')}"

    @staticmethod
    def replay(model: nn.Module, captures: list[tuple[Path, dict]]) -> dict:
        rows = {}
        for folder, capture in captures:
            inputs = Probe.load_arrays(folder / capture["file"])
            reference = inputs.pop("velocity")
            rows[capture["file"]] = Probe.relative_rms(model(**inputs), reference)
        worst = max(rows, key=rows.get)
        return {"tolerance": Probe.REPLAY_TOLERANCE, "worst": worst, "max_relative_rms": rows[worst], "captures": rows}

    @staticmethod
    def gate(replay: dict) -> None:
        if replay["max_relative_rms"] > replay["tolerance"]:
            raise SystemExit(
                f"The bfloat16 transformer does not reproduce the captured velocity of {replay['worst']}: relative "
                f"RMS {replay['max_relative_rms']} is above {replay['tolerance']}. The captures were made with another "
                "model or were changed; capture again."
            )
        Probe.emit({"stage": "replay", **{key: replay[key] for key in ("max_relative_rms", "tolerance")}})

    @staticmethod
    def record(report, path, name, rows, size, load_seconds, described, computed_from) -> None:
        report[name] = {**Probe.summary(rows, size, load_seconds, described), **Results.sign(computed_from)}
        Probe.write_json(path, report)
        Probe.emit({"stage": "transformer", **Probe.headline(report[name], "captures")})

    @staticmethod
    def headline(entry: dict, rows: str) -> dict:
        return {key: value for key, value in entry.items() if key not in (rows, "computed_from")}

    @staticmethod
    def saver(path: Path, stored: dict) -> Callable[[dict], None]:
        return lambda signed: Probe.write_json(path, {**stored, **signed})

    @staticmethod
    def updater(stored: dict) -> Callable[[dict], None]:
        return lambda signed: stored.update(signed)

    @staticmethod
    def velocity_saver(entry: dict) -> Callable[[dict], None]:
        return lambda signed: entry.update(
            velocity_computed_from=signed["computed_from"], velocity_signature=signed["signature"]
        )

    @staticmethod
    def summary(rows: dict[str, float], size: int, load_seconds: float, described: dict) -> dict:
        return {
            **described,
            "bytes": size,
            "load_seconds": load_seconds,
            "mean_relative_rms": Probe.mean(list(rows.values())),
            "max_relative_rms": max(rows.values()),
            "captures": rows,
        }

    @staticmethod
    def perturb(text: mx.array, index: int) -> mx.array:
        # 0.1% relative noise per token: the unit the quantization errors are read in.
        values = text.astype(mx.float32)
        scale = mx.sqrt(mx.mean(values * values, axis=-1, keepdims=True)) * Probe.FLOOR_NOISE
        noise = mx.random.normal(values.shape, key=mx.random.key(1000 + index))
        return (values + noise * scale).astype(text.dtype)

    @staticmethod
    def relative_rms(value: mx.array, reference: mx.array) -> float:
        value = np.asarray(value.astype(mx.float32), dtype=np.float64).reshape(-1)
        reference = np.asarray(reference.astype(mx.float32), dtype=np.float64).reshape(-1)
        return round(float(np.sqrt(np.sum((value - reference) ** 2) / max(np.sum(reference**2), 1e-30))), 7)

    @staticmethod
    def token_errors(value: mx.array, reference: mx.array) -> dict:
        value = np.asarray(value.astype(mx.float32), dtype=np.float64).reshape(-1, value.shape[-1])
        reference = np.asarray(reference.astype(mx.float32), dtype=np.float64).reshape(-1, reference.shape[-1])
        norms = np.sqrt(np.sum(reference * reference, axis=-1))
        relative = np.sqrt(np.sum((value - reference) ** 2, axis=-1)) / np.maximum(norms, 1e-30)
        cosine = np.sum(value * reference, axis=-1) / np.maximum(np.sqrt(np.sum(value * value, axis=-1)) * norms, 1e-30)
        return {
            "tokens": int(reference.shape[0]),
            **{
                f"relative_{name}": round(float(np.percentile(relative, q)), 7)
                for name, q in (("p50", 50), ("p90", 90), ("p99", 99))
            },
            "relative_max": round(float(relative.max()), 7),
            "cosine_min": round(float(cosine.min()), 7),
        }

    @staticmethod
    def pixels(decoded: mx.array) -> np.ndarray:
        if decoded.ndim == 5:
            decoded = decoded[:, :, 0]
        values = np.asarray(mx.clip(decoded / 2 + 0.5, 0, 1).astype(mx.float32))
        return (values * 255).round().astype(np.uint8)

    @staticmethod
    def psnr(value: np.ndarray, reference: np.ndarray) -> dict:
        mse = float(np.mean((value.astype(np.float64) - reference.astype(np.float64)) ** 2))
        return {"psnr_db": None if mse == 0 else round(10 * math.log10(255.0**2 / mse), 3), "mse": mse / 255.0**2}

    @staticmethod
    def psnr_key(value: float | None) -> float:
        return math.inf if value is None else value

    @staticmethod
    def save_arrays(path: Path, arrays: dict[str, mx.array]) -> None:
        # numpy has no bfloat16: values go out as float32 (exact) with their dtype, and come back in it.
        mx.eval(*arrays.values())
        payload = {key: np.asarray(value.astype(mx.float32)) for key, value in arrays.items()}
        payload["__dtypes__"] = np.array(
            json.dumps({key: str(value.dtype).split(".")[-1] for key, value in arrays.items()})
        )
        np.savez(path, **payload)

    @staticmethod
    def load_arrays(path: Path) -> dict[str, mx.array]:
        with np.load(path) as data:
            dtypes = json.loads(str(data["__dtypes__"]))
            return {key: mx.array(data[key]).astype(getattr(mx, dtype)) for key, dtype in dtypes.items()}

    @staticmethod
    def nbytes(module: nn.Module) -> int:
        return sum(value.nbytes for _, value in tree_flatten(module.parameters()))

    @staticmethod
    def mean(values: list[float]) -> float | None:
        return round(float(np.mean(values)), 7) if values else None

    @staticmethod
    def read_json(path: Path) -> dict:
        return json.loads(path.read_text()) if path.exists() else {}

    @staticmethod
    def write_json(path: Path, data: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, indent=2))
        temporary.replace(path)

    @staticmethod
    def emit(result: dict) -> None:
        print(json.dumps(result), flush=True)

    @staticmethod
    def free() -> None:
        gc.collect()
        mx.clear_cache()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure FLUX.3 Image Klein quantization variants against the bfloat16 source. Variants: bf16, "
        "stored, policy:N, qN or qN:family=W,...,te=W,edgeN=W (families: "
        + ", ".join(f for families in Flux3WeightDefinition.FAMILIES.values() for f, _ in families)
        + "). The autoencoder stays unquantized unless a variant names it (vae=W). A variants file holds one "
        "`[name] spec` per line. A result is reused only when what produced it is the same as what the request "
        "gives; `stamp <stage>` signs results of earlier versions of this tool."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def add_common(command, captures: bool = False) -> None:
        command.add_argument("--model", required=True, help="bfloat16 source: Hugging Face id or local folder")
        command.add_argument("--base-model", help="catalog name for a local folder, e.g. flux3-image-klein-base")
        command.add_argument("--out", required=True, help="output folder; results of the same request are skipped")
        if captures:
            command.add_argument("--captures", help="folder of the capture stage (default: <out>/captures)")

    def add_stages(commands, stamp: bool) -> None:
        capture = commands.add_parser(
            "capture", help="run the bfloat16 source and store transformer inputs and velocity"
        )
        add_common(capture)
        capture.add_argument(
            "--scenes",
            required=True,
            help='JSON list of {"id", "prompt_file", "seed", "width", "height", optional "images", "steps", "guidance"}',
        )
        capture.add_argument("--steps", type=int, help="inference steps when a scene gives none (default: the model's)")
        capture.add_argument("--guidance", type=float, help="guidance when a scene gives none (base checkpoint only)")
        capture.add_argument("--capture-steps", default="1,6,12,last", help="1-based steps to store, 'last' allowed")
        capture.set_defaults(run=Probe.capture, stamp=stamp)

        transformer = commands.add_parser(
            "transformer", help="velocity error of quantized transformers on the captures"
        )
        add_common(transformer, captures=True)
        transformer.add_argument("--variants", nargs="+", required=True, help="variants files and/or specs")
        transformer.add_argument(
            "--no-floor",
            action="store_true",
            help="skip the 0.1%% prompt-noise floor row (the bfloat16 replay of the captures still runs)",
        )
        transformer.set_defaults(run=Probe.transformer, stamp=stamp)

        text_encoder = commands.add_parser("text-encoder", help="prompt embedding error of quantized text encoders")
        add_common(text_encoder, captures=True)
        text_encoder.add_argument("--variants", nargs="+", required=True, help="variants files and/or specs")
        text_encoder.add_argument("--prompts", required=True, help="folder of *.txt prompt files")
        text_encoder.add_argument(
            "--velocity", action="store_true", help="also the bfloat16 transformer's velocity error on these embeddings"
        )
        text_encoder.set_defaults(run=Probe.text_encoder, stamp=stamp)

        vae = commands.add_parser("vae", help="PSNR of quantized autoencoder decodes of the captured latents")
        add_common(vae, captures=True)
        vae.add_argument("--variants", nargs="+", required=True, help="variants files and/or specs")
        vae.set_defaults(run=Probe.vae, stamp=stamp)

        e2e = commands.add_parser(
            "e2e", help="whole images per variant: <out>/<variant>/<prompt-id>.s<seed>.png + .json"
        )
        add_common(e2e)
        e2e.add_argument("--variants", nargs="+", required=True, help="variants files and/or specs")
        e2e.add_argument("--prompts", nargs="+", required=True, help="prompt files; the id is the file stem")
        e2e.add_argument("--seeds", nargs="+", type=int, required=True)
        e2e.add_argument("--width", type=int, help="default: 1024, or the first reference's canvas for an edit")
        e2e.add_argument("--height", type=int, help="default: 1024, or the first reference's canvas for an edit")
        e2e.add_argument("--steps", type=int, help="inference steps (default: the model's)")
        e2e.add_argument("--images", nargs="+", help="reference images for an edit")
        e2e.add_argument("--guidance", type=float, help="guidance (base checkpoint only)")
        e2e.set_defaults(run=Probe.e2e, stamp=stamp)

    add_stages(commands, stamp=False)
    stamp = commands.add_parser(
        "stamp",
        help="sign the existing unsigned results of a stage with the signature of this request, after checking "
        "that they match it; measures nothing",
    )
    add_stages(stamp.add_subparsers(dest="stage", required=True), stamp=True)

    report = commands.add_parser("report", help="merge the stage reports, sorted by error per gigabyte saved")
    report.add_argument("--out", required=True, help="folder holding the stage reports")
    report.add_argument("--baseline", default="q8", help="variant the savings and error increase are measured from")
    report.set_defaults(run=Probe.report)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
